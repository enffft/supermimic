"""mjlab action term for Piper-X’s two-finger gripper."""

from dataclasses import dataclass

import torch
from mjlab.managers import ActionTerm, ActionTermCfg

from supermimic.sugarv2.ball_task import JAW_NAMES, JAW_TRAVEL


class JawAction(ActionTerm):
    @property
    def action_dim(self):
        return 1

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.ids = self._entity.find_joints(JAW_NAMES, preserve_order=True)[0]
        self._raw = torch.ones(env.num_envs, 1, device=env.device)

    @property
    def raw_action(self):
        return self._raw

    def process_actions(self, actions):
        self._raw.copy_(actions.clamp(-1, 1))

    def apply_actions(self):
        opening = (self._raw + 1.) * (.5 * JAW_TRAVEL)
        self._entity.set_joint_position_target(opening.expand(-1, 2), joint_ids=self.ids)

    def reset(self, env_ids=None):
        self._raw[env_ids] = 1.


@dataclass(kw_only=True)
class JawCfg(ActionTermCfg):
    def build(self, env):
        return JawAction(self, env)
