"""Two-source supervision over the existing physical Bank and DAgger collector."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from supermimic.sugarv2.command_latent_data import digest
from supermimic.sugarv2.student_dagger import AnchorReplay, DaggerReplay, imitation_loss
from supermimic.sugarv2.student_dagger_alignment import LABEL_SHAPES
from supermimic.sugarv2.student_recovery_replay import validate_snapshot
from supermimic.sugarv2.tracking_validity import finite_rows

LABELS = tuple(LABEL_SHAPES)
EXPERT_CONTRACT = {
    "version": 1, "rsi_mix": [0.40, 0.30, 0.15, 0.15], "verified_capacity": 8192,
    "foundation_source_weights": [.50, .35, .15], "batch": [1024, 1024],
    "loss_weights": [.5, .5], "online_limits": [.18, .32, .15],
}
METADATA = {"correction_source": 0, "rsi_id": -1, "verified": False,
            "failure_type": 0, "has_executed_motor": True, "reference_id": -1}


class CorrectionReplay(DaggerReplay):
    """One labelled store. Verified episodes use reserved slots in the same tensors."""

    def __init__(self, capacity, catalogue):
        super().__init__(capacity)
        self.retained_capacity = EXPERT_CONTRACT["verified_capacity"]
        self.retained_clock = 0
        self.catalogue = catalogue
        self.cached = None
        self.last_sampling = {}

    @property
    def retained_size(self):
        return min(self.retained_clock, self.retained_capacity)

    def _fields(self, batch):
        n = len(batch["history"])
        metadata = {k: torch.full((n,), default) for k, default in METADATA.items()}
        return metadata | batch

    def _allocate(self, batch):
        self.data = {k: v.new_empty((self.capacity+self.retained_capacity, *v.shape[1:]))
                     for k, v in batch.items()}

    def add(self, batch):
        if not len(batch["history"]):
            return
        data = self._fields(batch)
        data["reference_id"] = data["clip"]
        if not self.data:
            self._allocate(data)
        super().add(data)
        self.cached = None

    def add_verified(self, labels, *, teacher_executed, source, rsi_id, failure_type=0):
        n = len(labels["history"])
        if not n:
            return
        if not self.data:
            raise RuntimeError("Initialize online metadata before adding verified recovery")
        if source not in (0, 1, 2) or (source > 0) != teacher_executed:
            raise ValueError("Recovery source and executed-policy attribution disagree")
        valid = finite_rows(*(labels[k] for k in LABELS if k != "phase"))
        valid &= ((labels["clip"] >= 0) & (labels["clip"] < len(self.catalogue)) &
                  (labels["target"] >= 0) & (labels["target"] < 4) &
                  (labels["phase"] >= 0) & (labels["phase"] < 8))
        if not valid.all():
            raise ValueError("Invalid verified correction labels")
        data = {k: v.new_zeros((n,*v.shape[1:])) for k,v in self.data.items()}
        for key in (*LABELS,"clip","frame","target","executed_motor"):
            if key in labels:
                data[key].copy_(labels[key])
        data["correction_source"].fill_(source)
        data["verified"].fill_(True)
        data["teacher_executed"].fill_(teacher_executed)
        data["recoverable_window"].fill_(True)
        data["significant_deviation"].fill_(True)
        data["has_executed_motor"].fill_("executed_motor" in labels)
        data["reference_id"].copy_(labels.get("reference_id",labels["clip"]))
        for key,value in (("rsi_id",rsi_id),("failure_type",failure_type)):
            data[key][:] = value
        for key in ("episode","environment","physical_tick"):
            if key in data:
                data[key][:] = labels[key] if key in labels else -1
        if n > self.retained_capacity:
            self.retained_clock += n - self.retained_capacity
            data={k:v[-self.retained_capacity:] for k,v in data.items()}
            n=self.retained_capacity
        ids = self.capacity + torch.arange(self.retained_clock,self.retained_clock+n)%self.retained_capacity
        for k,v in data.items():
            self.data[k][ids] = v
        self.retained_clock += n
        self.cached = None

    def _eligible(self, starts):
        data = self.data
        ids = torch.arange(self.size)
        valid = (~data["teacher_executed"][ids] & data["recoverable_window"][ids] &
                 (data["tracking"][ids] <= data["tracking"].new_tensor(EXPERT_CONTRACT["online_limits"])).all(-1) &
                 (data["phase"][ids] >= 0) & (data["target"][ids] >= 0))
        ids = torch.cat((ids[valid],self.capacity+torch.arange(self.retained_size)))
        cell = data["target"][ids] * 8 + data["phase"][ids]
        freq = cell.bincount(minlength=32)
        weight = freq[cell].float().rsqrt()
        weight *= 1 + .7*data["gait_window"][ids] + .6*data["significant_deviation"][ids]
        weight *= torch.where(data["verified"][ids], 4., 1.)
        if self.retained_size:
            retained = slice(len(ids)-self.retained_size,len(ids))
            scores = data["rsi_id"][ids[retained]].unique()
            for serial in scores.tolist():
                entry=starts.entries[1].get(serial)
                if entry is not None and entry["results"] >= 3:
                    factor=.5+2*starts.difficulty(entry)
                    weight[retained][data["rsi_id"][ids[retained]]==serial] *= factor
        return ids, weight

    def draw(self, count, rng, starts):
        if self.cached is None:
            self.cached = self._eligible(starts)
        ids, weights = self.cached
        n = min(count,len(ids))
        picked = ids[torch.multinomial(weights,n,replacement=False,generator=rng)] if n else ids[:0]
        result={k:self.data[k][picked] for k in LABELS}
        self.last_sampling = {
            "correction_draws": n, "correction_eligible": len(ids),
            "correction_verified_rows": self.retained_size, "correction_verified_accepted": self.retained_clock,
            "correction_sources": self.data["correction_source"][picked].bincount(minlength=3).tolist(),
            "correction_verified_draws": int(self.data["verified"][picked].sum()),
            "correction_gait_marked": int(self.data["gait_window"][picked].sum()),
            "correction_target_phase": (self.data["target"][picked]*8+self.data["phase"][picked])
                                       .bincount(minlength=32).reshape(4,8).tolist(),
        }
        return result

    def state_dict(self):
        return {"clock":self.clock,"data":{k:v[:self.size] for k,v in self.data.items()},
                "retained_clock":self.retained_clock,
                "retained":{k:v[self.capacity:self.capacity+self.retained_size] for k,v in self.data.items()}}

    def load_state_dict(self,state):
        self.clock=state["clock"]
        self.retained_clock=state.get("retained_clock",0)
        online=self._fields(state["data"])
        if "reference_id" not in state["data"]:
            online["reference_id"] = online["clip"]
        if any(len(v)!=self.size for v in online.values()):
            raise ValueError("Unified replay capacity differs")
        self._allocate(online)
        for k,v in online.items():
            self.data[k][:self.size].copy_(v)
        for k,v in state.get("retained",{}).items():
            if len(v)!=self.retained_size:
                raise ValueError("Verified correction capacity differs")
            self.data[k][self.capacity:self.capacity+self.retained_size].copy_(v)
        self.cached=None


class FoundationExpert:
    """Stable teacher shards and the compatible historic examples under one objective."""

    def __init__(self, fixed, anchor_manifest):
        self.fixed = fixed
        path = Path(anchor_manifest).resolve()
        self.reference = {"manifest":str(path),"sha256":digest(path)}
        self.manifest = json.loads(path.read_text())
        self.anchor = None

    def load(self, contract, replay, *, initializing=None):
        if initializing is not None and digest(initializing)!=self.manifest["source_sha256"]:
            raise ValueError("Foundation history does not originate from this initialization checkpoint")
        online = {k:v[:replay.size] for k,v in replay.data.items() if k not in METADATA}
        facade = SimpleNamespace(state_dict=lambda: {"data":online})
        cfg = contract | {"gait_anchor":self.manifest["selection"]}
        self.anchor = AnchorReplay.load(self.reference,cfg,facade)

    def draw(self,count,rng):
        source = torch.multinomial(torch.tensor(EXPERT_CONTRACT["foundation_source_weights"]),
                                   count,replacement=True,generator=rng)
        counts = source.bincount(minlength=3).tolist()
        pools = []
        for name,n in zip(("normal","disturbed"),counts[:2],strict=True):
            if n:
                pools.append(self.fixed.draw(name,n,rng))
        if counts[-1]:
            pools.append(self.anchor.sample(counts[-1],rng)[0])
        return {k:torch.cat([row[k] for row in pools]) for k in LABELS},counts


def seed_verified(path, replay, starts, contract, validation_ids):
    """Import only verified reference/physical/label assets. Current practice starts fresh."""
    data = torch.load(path,map_location="cpu",mmap=True,weights_only=True)
    for key in ("student","identity","references","pool","gait_recovery"):
        if data["contract"][key]!=contract[key]:
            raise ValueError(f"Correction seed incompatible on {key}")
    from supermimic.sugarv2.student_rsi import STUDENT_RSI_CONTRACT
    if data["contract"]["student_rsi"] != STUDENT_RSI_CONTRACT:
        raise ValueError("Unsupported archived Failure RSI contract")
    by_source = {}
    cases = data["persistent_recovery"]["cases"]
    entries = data["student_rsi"]["entries"][1]
    # Pin seed identities by inserting these exact physical cases first.
    for source_id in [*cases, *(i for i in entries if i not in cases)]:
        entry = entries.get(source_id)
        if entry is None:
            continue
        validate_snapshot(entry,replay.catalogue,validation_ids)
        by_source[source_id] = starts.import_failure(source_id,entry)
    for i,item in cases.items():
        validate_snapshot(item["case"],replay.catalogue,validation_ids)
        for source,rows in enumerate(item["trajectories"]):
            labels = rows | {"episode":torch.full_like(rows["phase"],2*i+source)}
            serial = by_source.get(i)
            # Source 1 denotes actual Teacher execution under the original reference.
            replay.add_verified(labels,source=1-source,teacher_executed=(source==0),
                                rsi_id=-1 if serial is None else serial,failure_type=1)
    starts.refresh()
    return {"physical_states":len(starts.entries[1]),"seed_cases":len(cases),
            "verified_rows":replay.retained_size}


def update(student, optimizer, trainable, foundation, correction, mode):
    """Independent means. The fallback batch remains foundation-only when empty."""
    sides = [foundation] + ([correction] if len(correction["history"]) else [])
    result = {}
    for pair in ([[side] for side in sides] if mode=="alternating" else [sides]):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for batch in pair:
            name = "foundation" if batch is foundation else "correction"
            loss, terms = imitation_loss(student,batch,motion_only=True)
            losses.append(loss)
            result[f"{name}_loss"] = float(loss.detach())
            for k in ("leg","wheel","arm","action","latent"):
                result[f"{name}_{k}"] = float(terms[k].detach())
        total = torch.stack(losses).mean()
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
        optimizer.step()
        result["grad"] = max(result.get("grad",0.),float(norm))
        result["total"] = result.get("total",0.)+float(total.detach())
        result["optimizer_steps"] = result.get("optimizer_steps",0)+1
    return result
