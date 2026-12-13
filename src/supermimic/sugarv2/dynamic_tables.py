"""Load or publish content-addressed dynamics tables at Motion Bank admission."""

from time import perf_counter
import numpy as np

from supermimic.sugarv2.dynamic_priors import (
    PRIOR_INDICES, annotate_reference_prior, cache_location, control_fingerprint,
    load_prior_cache, model_fingerprint, prior_manifest, servo_parameters, write_prior_cache,
)


class DynamicsTables:
    def __init__(self, model, definition, source, directory, *, allow_compute=False):
        if source not in ("table_a", "table_b") or directory is None:
            raise ValueError("Expected table_a or table_b and a dynamics cache directory")
        self.model = model
        self.definition = definition
        self.source = source
        self.directory = directory
        self.allow_compute = allow_compute
        self.model_hash = model_fingerprint(model)
        self.control = control_fingerprint(model, definition)
        self.kp = servo_parameters(model)[2][list(PRIOR_INDICES)]

    def load(self, reference, source=None):
        source = source or self.source
        start = perf_counter()
        options = dict(floor_height_m=reference.record["scene"]["floor_height"])
        if source == "table_b":
            from supermimic.sugarv2.contact_dynamics import (
                ContactLabels, annotate_contact_prior, contact_manifest, validate_contact_labels,
            )

            manifest = contact_manifest(reference, self.model, self.definition, **options,
                                        fingerprint=self.model_hash, control=self.control)
            annotate = annotate_contact_prior
            schema = dict(label_type=ContactLabels, validate=validate_contact_labels)
        else:
            manifest = prior_manifest(reference, self.model, self.definition, **options,
                                      fingerprint=self.model_hash)
            annotate = annotate_reference_prior
            schema = {}
        path = cache_location(self.directory, manifest)
        annotated_seconds = None
        try:
            labels, digest = load_prior_cache(path, manifest, self.kp, **schema)
        except FileNotFoundError as exc:
            if not self.allow_compute:
                raise FileNotFoundError(f"{manifest['reference_id']}: annotate {source} first at {path}") from exc
            generated = annotate(self.model, reference, self.definition, **options)
            write_prior_cache(path, generated, manifest, self.kp,
                              **({"validate": schema["validate"]} if schema else {}))
            labels, digest = load_prior_cache(path, manifest, self.kp, **schema)
            annotated_seconds = perf_counter() - start
        identifier = dict(
            id=manifest["reference_id"], episode=manifest["episode_sha256"],
            record=manifest["record_sha256"], arrays=digest, source=source,
        )
        return labels, identifier, annotated_seconds

    def execution_labels(self, reference):
        labels, identity, _ = self.load(reference)
        if self.source == "table_b" and labels.fallback.any():
            table_a, a_identity, _ = self.load(reference, "table_a")
            reasons, counts = np.unique(labels.qp_status[~np.isin(labels.qp_status, ("solved", "solved inaccurate"))],
                                                         return_counts=True)
            return table_a, {**a_identity, "fallback_from": identity["arrays"],
                             "qp_status": dict(zip(reasons.tolist(), counts.tolist(), strict=True))}
        return labels, identity
