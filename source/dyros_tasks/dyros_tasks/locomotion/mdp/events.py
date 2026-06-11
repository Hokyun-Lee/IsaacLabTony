from __future__ import annotations

import numpy as np
import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

from .rewards import _get_motion_loader


def reset_reference_state(
    env,
    env_ids: torch.Tensor,
    motion_file: str,
    reference_duration: float | None = None,
    pose_range: dict[str, tuple[float, float]] | None = None,
    velocity_range: dict[str, tuple[float, float]] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Reset root and joints from a random reference-motion frame.

    This follows DeepMimic's reference state initialization for the available
    motion channels. The Tocabi reference file contains lower-body joint
    positions, so the root state is kept around the default pose while the
    configured joints are initialized from the sampled reference frame.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    motion = _get_motion_loader(motion_file, device=env.device)

    times = motion.sample_times(len(env_ids), duration=reference_duration)
    ref_joint_pos, ref_joint_vel = motion.sample_with_velocity(len(env_ids), times=times)
    _set_reference_motion_time_offsets(env, env_ids, times)

    joint_names = asset_cfg.joint_names if asset_cfg.joint_names is not None else motion.dof_names
    motion_joint_ids = [motion.dof_names.index(joint_name) for joint_name in joint_names]
    asset_joint_ids = [asset.data.joint_names.index(joint_name) for joint_name in joint_names]
    joint_pos = ref_joint_pos[:, motion_joint_ids]
    joint_vel = ref_joint_vel[:, motion_joint_ids]

    iter_env_ids = env_ids[:, None]
    joint_pos_limits = asset.data.soft_joint_pos_limits[iter_env_ids, asset_joint_ids]
    joint_vel_limits = asset.data.soft_joint_vel_limits[iter_env_ids, asset_joint_ids]
    joint_pos = joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])
    joint_vel = joint_vel.clamp_(-joint_vel_limits, joint_vel_limits)

    default_joint_pos = asset.data.default_joint_pos[env_ids].clone()
    default_joint_vel = asset.data.default_joint_vel[env_ids].clone()
    default_joint_pos[:, asset_joint_ids] = joint_pos
    default_joint_vel[:, asset_joint_ids] = joint_vel

    root_pose, root_velocity = _sample_default_root_state(env, env_ids, asset, pose_range, velocity_range)
    asset.write_root_pose_to_sim(root_pose, env_ids=env_ids)
    asset.write_root_velocity_to_sim(root_velocity, env_ids=env_ids)
    asset.write_joint_state_to_sim(default_joint_pos, default_joint_vel, env_ids=env_ids)


def _set_reference_motion_time_offsets(env, env_ids: torch.Tensor, times: np.ndarray):
    """Store the sampled reference time so phase-based terms stay aligned after reset."""
    if not hasattr(env, "_reference_motion_time_offsets"):
        env._reference_motion_time_offsets = torch.zeros(env.num_envs, 1, device=env.device)

    time_offsets = torch.tensor(times, dtype=torch.float32, device=env.device).unsqueeze(1)
    env._reference_motion_time_offsets[env_ids] = time_offsets


def _sample_default_root_state(
    env,
    env_ids: torch.Tensor,
    asset: Articulation,
    pose_range: dict[str, tuple[float, float]] | None,
    velocity_range: dict[str, tuple[float, float]] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample root state around the asset default state."""
    pose_range = pose_range or {}
    velocity_range = velocity_range or {}

    root_states = asset.data.default_root_state[env_ids].clone()
    pose_ranges = torch.tensor(
        [pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]],
        device=asset.device,
    )
    pose_samples = math_utils.sample_uniform(
        pose_ranges[:, 0], pose_ranges[:, 1], (len(env_ids), 6), device=asset.device
    )
    positions = root_states[:, 0:3] + env.scene.env_origins[env_ids] + pose_samples[:, 0:3]
    orientations_delta = math_utils.quat_from_euler_xyz(
        pose_samples[:, 3], pose_samples[:, 4], pose_samples[:, 5]
    )
    orientations = math_utils.quat_mul(root_states[:, 3:7], orientations_delta)

    velocity_ranges = torch.tensor(
        [velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]],
        device=asset.device,
    )
    velocity_samples = math_utils.sample_uniform(
        velocity_ranges[:, 0], velocity_ranges[:, 1], (len(env_ids), 6), device=asset.device
    )
    velocities = root_states[:, 7:13] + velocity_samples

    return torch.cat([positions, orientations], dim=-1), velocities
