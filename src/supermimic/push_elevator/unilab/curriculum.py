"""Episode-window promotion and batched command sampling for UniLab Go2 PPO."""

import math

import torch


class VelocityCurriculum:
    """Historical VelocityCommand criteria and command mixtures."""

    def __init__(self, cfg, stage, paused, device):
        self.cfg = cfg
        self.stage = stage
        self.paused = paused
        self.ranges = torch.tensor(cfg["ranges"], dtype=torch.float32, device=device)
        self.rows = []
        self.streak = 0
        self.evaluations = 0
        self.metrics = {}

    def sample(self, count, generator):
        cfg = self.cfg
        chance = torch.rand(count, 2, device=self.ranges.device, generator=generator)
        source = torch.full((count,), self.stage, device=self.ranges.device, dtype=torch.long)
        if self.stage == 1:
            source[chance[:, 0] < cfg["retain_a_in_b"]] = 0
        if self.stage == 2:
            source[chance[:, 0] < cfg["retain_a_in_c"] + cfg["retain_b_in_c"]] = 1
            source[chance[:, 0] < cfg["retain_a_in_c"]] = 0
        bounds = self.ranges[source]
        unit = torch.rand(count, 3, device=self.ranges.device, generator=generator)
        command = bounds[..., 0] + unit * (bounds[..., 1] - bounds[..., 0])
        static = (source == 0) & (chance[:, 1] < cfg["static_fraction"])
        return command.masked_fill(static[:, None], 0), source

    def consume(self, rows):
        cfg = self.cfg
        for row in rows:
            if row[0] != self.stage:
                continue
            self.rows.append(row)
            if len(self.rows) < cfg["window"]:
                continue
            data, self.rows = self.rows, []
            moving = [r[1] for r in data if r[4]]
            yaw = [r[2] for r in data if r[5]]
            static = [r[3] for r in data if r[6]]
            directions, magnitudes = [0] * 4, [0] * 3
            for r in data:
                vx, vy = r[10:12]
                speed = math.hypot(vx, vy)
                if speed >= 0.05:
                    directions[
                        (0 if vx >= 0 else 1) if abs(vx) >= abs(vy) else (2 if vy >= 0 else 3)
                    ] += 1
                    magnitudes[0 if speed < 0.25 else (1 if speed < 0.55 else 2)] += 1
            vel_rmse = math.sqrt(sum(moving) / len(moving)) if moving else None
            yaw_rmse = math.sqrt(sum(yaw) / len(yaw)) if yaw else None
            static_speed = sum(static) / len(static) if static else None
            fall = sum(r[7] for r in data) / len(data)
            dcover = sum(n >= cfg["min_bin_episodes"] for n in directions) / 4
            mcover = sum(n >= cfg["min_bin_episodes"] for n in magnitudes) / 3
            criteria = {
                "moving_count": len(moving) >= cfg["min_moving"],
                "fall_rate": fall < cfg["fall_rate"],
            }
            if self.stage == 0:
                criteria.update(
                    xy_rmse=vel_rmse is not None and vel_rmse < cfg["a_velocity"],
                    static_speed=static_speed is not None and static_speed < cfg["a_static"],
                )
            else:
                criteria.update(
                    xy_rmse=vel_rmse is not None and vel_rmse < cfg["b_velocity"],
                    yaw_count=len(yaw) >= cfg["min_yaw"],
                    yaw_rmse=yaw_rmse is not None and yaw_rmse < cfg["b_yaw"],
                    directions=dcover == 1,
                    magnitudes=mcover >= cfg["magnitude_coverage"],
                )
            passed = all(criteria.values())
            self.evaluations += 1
            self.streak = self.streak + 1 if passed else 0
            self.metrics = {
                "stage_evaluated": "ABC"[self.stage],
                "xy_rmse": vel_rmse,
                "yaw_rmse": yaw_rmse,
                "static_speed": static_speed,
                "fall_rate": fall,
                "direction_coverage": dcover,
                "magnitude_coverage": mcover,
                "moving": len(moving),
                "yaw": len(yaw),
                "static": len(static),
                "mean_interval_steps": sum(r[8] for r in data) / len(data),
                "mean_base_height": sum(r[9] for r in data) / len(data),
                "passing_windows": self.streak,
                "evaluation": self.evaluations,
                "unmet": [key for key, ok in criteria.items() if not ok],
            }
            if not self.paused and self.stage < 2 and self.streak >= cfg["passes"]:
                self.stage += 1
                self.streak = 0

    def state_dict(self):
        return {k: getattr(self, k) for k in ("stage", "rows", "streak", "evaluations", "metrics")}

    def load_state_dict(self, state):
        for key in self.state_dict():
            setattr(self, key, state[key])


class ManipulationCurriculum:
    def __init__(self, cfg, slopes, phase, level, paused):
        self.cfg = cfg
        self.slopes = tuple(slopes)
        self.phase = phase
        self.level = level
        self.paused = paused
        self.rows = []
        self.streak = 0
        self.evaluations = 0
        self.mastered = False
        self.metrics = {}
        self.reset_counts = [[0, 0, 0] for _ in slopes]
        self.reset_success = [[0, 0, 0] for _ in slopes]

    def consume(self, rows):
        cfg = self.cfg
        success_index = 3 if self.phase == "brace" else 4
        for row in rows:
            level, reset_kind = map(int, row[:2])
            self.reset_counts[level][reset_kind] += 1
            self.reset_success[level][reset_kind] += int(row[success_index])
            if level != self.level or reset_kind == 2:
                continue
            self.rows.append(row)
            if len(self.rows) < cfg["window"]:
                continue
            data, self.rows = self.rows, []
            count = len(data)
            success = sum(r[success_index] for r in data) / count
            fall = sum(r[2] for r in data) / count
            collision = sum(r[5] for r in data) / count
            threshold = cfg[
                "minimum_brace_success" if self.phase == "brace" else "minimum_button_success"
            ]
            criteria = {
                "success": success >= threshold,
                "fall": fall <= cfg["maximum_fall"],
                "collision": collision <= cfg["maximum_collision"],
            }
            self.evaluations += 1
            self.streak = self.streak + 1 if all(criteria.values()) else 0
            braced = [r[6] for r in data if r[3]]
            self.metrics = {
                "slope_evaluated": self.slopes[level],
                "full_start_success": success,
                "fall_rate": fall,
                "collision_rate": collision,
                "seconds_to_brace": sum(braced) / len(braced) if braced else None,
                "stable_contact_seconds": sum(r[7] for r in data) / count,
                "contact_slip_mps": sum(r[8] for r in data) / count,
                "front_normal_force_n": sum(r[9] for r in data) / count,
                "base_speed_mps": sum(r[10] for r in data) / count,
                "base_angular_speed_rad_s": sum(r[11] for r in data) / count,
                "passing_windows": self.streak,
                "evaluation": self.evaluations,
                "unmet": [key for key, ok in criteria.items() if not ok],
            }
            if not self.paused and self.streak >= cfg["passes"]:
                if self.level == len(self.slopes) - 1:
                    self.mastered = True
                else:
                    self.level += 1
                self.streak = 0

    def state_dict(self):
        names = (
            "level",
            "rows",
            "streak",
            "evaluations",
            "metrics",
            "mastered",
            "reset_counts",
            "reset_success",
        )
        return {k: getattr(self, k) for k in names}

    def load_state_dict(self, state):
        for key in self.state_dict():
            setattr(self, key, state[key])
