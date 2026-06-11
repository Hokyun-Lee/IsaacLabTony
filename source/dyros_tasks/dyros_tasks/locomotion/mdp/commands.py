from __future__ import annotations

import math
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING
from dataclasses import MISSING

import omni.log

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from dyros_tasks.locomotion.tocabi.motion_data.motion_loader import MotionLoader

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

_COMMAND_MOTION_CACHE: dict[str, MotionLoader] = {}


def _get_motion_loader(motion_file: str, device: torch.device | str):
    if isinstance(device, str):
        device = torch.device(device)
    if motion_file not in _COMMAND_MOTION_CACHE:
        _COMMAND_MOTION_CACHE[motion_file] = MotionLoader(motion_file, device=device)
    return _COMMAND_MOTION_CACHE[motion_file]


class WalkingPhaseCommand(CommandTerm):
    """Command generator that generates a walking phase command."""

    cfg: WalkingPhaseCommandCfg
    """The configuration of the command generator."""

    def __init__(self, cfg: WalkingPhaseCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.phase_time_cmd = torch.zeros(self.num_envs, 1, device=self.device)
        self.motion = _get_motion_loader(cfg.motion_file, self.device) if cfg.motion_file is not None else None
        if self.motion is not None:
            self.metrics["deep_mimic_joint_error"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.phase_time_cmd
    
    def _update_metrics(self):
        if self.motion is None:
            return

        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max_command_time / self._env.step_dt

        phase = self._env.episode_length_buf.unsqueeze(1) * self._env.step_dt % self.cfg.motion_step_time
        joint_position_ref = self.motion.sample(1, times=phase.cpu().numpy().reshape(-1))
        joint_id_ordered = [self.robot.data.joint_names.index(joint_name) for joint_name in self.cfg.motion_asset_cfg.joint_names]
        current_joint_pos = self.robot.data.joint_pos[:, joint_id_ordered]
        joint_error = torch.norm(joint_position_ref - current_joint_pos, dim=-1)

        self.metrics["deep_mimic_joint_error"] += joint_error / max_command_step

    def _resample_command(self, env_ids: Sequence[int]):
        # sample phase time command
        r = torch.empty(len(env_ids), device=self.device)
        self.phase_time_cmd[env_ids, 0] = r.uniform_(*self.cfg.ranges.phase_time)

    def _update_command(self):
        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        pass



@configclass
class WalkingPhaseCommandCfg(CommandTermCfg):
    """Configuration for the walking phase command generator."""

    class_type: type = WalkingPhaseCommand

    asset_name: str = MISSING
    """Name of the asset in the environment for which the commands are generated."""

    motion_file: str | None = None
    """Optional reference motion file used for logging deep mimic tracking error."""

    motion_step_time: float = 1.8
    """Reference motion period in seconds."""

    motion_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
    """Robot joints used to compare the current state with the reference motion."""

    @configclass
    class Ranges:
        """Uniform distribution ranges for the walking phase commands."""

        phase_time: tuple[float, float] = MISSING
        """Range for the phase time (in s)."""

    ranges: Ranges = MISSING
    """Distribution ranges for the walking phase commands."""
