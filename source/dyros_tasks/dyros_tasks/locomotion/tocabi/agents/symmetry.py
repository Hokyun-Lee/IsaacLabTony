"""Left-right symmetry for TOCABI HW1 locomotion (legs-only).

Policy observation layout per frame (48D):
  [0:3]   base_lin_vel
  [3:6]   base_ang_vel
  [6:9]   projected_gravity
  [9:12]  velocity_commands
  [12:24] joint_pos  (12 leg joints: L x6, R x6)
  [24:36] joint_vel  (12 leg joints)
  [36:48] last_actions (12 leg joints)

With history_length=10 -> total policy obs = 480D.
Actions are 12D (legs only).

Leg joint order (12D):
  L: [0] HipYaw, [1] HipRoll, [2] HipPitch, [3] Knee, [4] AnklePitch, [5] AnkleRoll
  R: [6] HipYaw, [7] HipRoll, [8] HipPitch, [9] Knee, [10] AnklePitch, [11] AnkleRoll

Symmetry rules under left-right (sagittal-plane) reflection:
  - Swap L <-> R joints
  - Flip sign for Yaw / Roll axes; keep sign for Pitch / Knee axes
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# Single observation frame dimension
_FRAME_DIM = 48

# Element-wise sign masks for body-state components under L-R mirror
_LIN_VEL_FLIP = torch.tensor([1.0, -1.0,  1.0])  # vy flips
_ANG_VEL_FLIP = torch.tensor([-1.0, 1.0, -1.0])  # wx (roll), wz (yaw) flip
_GRAVITY_FLIP = torch.tensor([1.0, -1.0,  1.0])  # gy flips
_CMD_FLIP     = torch.tensor([1.0, -1.0, -1.0])  # vy_cmd, yaw_cmd flip


def _flip_leg_joints(joints: torch.Tensor) -> torch.Tensor:
    """Swap L<->R leg joints and flip sign for Yaw/Roll axes.

    Args:
        joints: [..., 12] tensor of leg joint values (pos, vel, or actions).

    Returns:
        Left-right mirrored joint tensor, same shape.
    """
    f = torch.empty_like(joints)
    # Left leg -> Right leg slot
    f[..., 6]  = -joints[..., 0]   # L_HipYaw   -> R_HipYaw   (yaw:   flip)
    f[..., 7]  = -joints[..., 1]   # L_HipRoll  -> R_HipRoll  (roll:  flip)
    f[..., 8]  =  joints[..., 2]   # L_HipPitch -> R_HipPitch (pitch: keep)
    f[..., 9]  =  joints[..., 3]   # L_Knee     -> R_Knee     (keep)
    f[..., 10] =  joints[..., 4]   # L_AnklePitch -> R_AnklePitch (keep)
    f[..., 11] = -joints[..., 5]   # L_AnkleRoll -> R_AnkleRoll (roll: flip)
    # Right leg -> Left leg slot
    f[..., 0]  = -joints[..., 6]   # R_HipYaw   -> L_HipYaw   (flip)
    f[..., 1]  = -joints[..., 7]   # R_HipRoll  -> L_HipRoll  (flip)
    f[..., 2]  =  joints[..., 8]   # R_HipPitch -> L_HipPitch (keep)
    f[..., 3]  =  joints[..., 9]   # R_Knee     -> L_Knee     (keep)
    f[..., 4]  =  joints[..., 10]  # R_AnklePitch -> L_AnklePitch (keep)
    f[..., 5]  = -joints[..., 11]  # R_AnkleRoll -> L_AnkleRoll (flip)
    return f


def _flip_frame(frame: torch.Tensor) -> torch.Tensor:
    """Apply left-right flip to a single 48D observation frame.

    Args:
        frame: [B, 48] observation tensor for one timestep.

    Returns:
        Flipped frame [B, 48].
    """
    dev = frame.device
    flipped = frame.clone()
    flipped[:, 0:3]   = frame[:, 0:3]   * _LIN_VEL_FLIP.to(dev)
    flipped[:, 3:6]   = frame[:, 3:6]   * _ANG_VEL_FLIP.to(dev)
    flipped[:, 6:9]   = frame[:, 6:9]   * _GRAVITY_FLIP.to(dev)
    flipped[:, 9:12]  = frame[:, 9:12]  * _CMD_FLIP.to(dev)
    flipped[:, 12:24] = _flip_leg_joints(frame[:, 12:24])  # joint_pos
    flipped[:, 24:36] = _flip_leg_joints(frame[:, 24:36])  # joint_vel
    flipped[:, 36:48] = _flip_leg_joints(frame[:, 36:48])  # last_actions
    return flipped


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Compute left-right symmetric states for TOCABI HW1 (legs-only).

    Applies sagittal-plane (left-right) reflection to observations and actions.
    Returns the original and mirrored states concatenated along the batch dimension.

    Args:
        env: Environment instance (unused; kept for interface compatibility).
        obs: TensorDict with "policy" key of shape [B, 480].
        actions: Action tensor [B, 12].

    Returns:
        (obs_aug, actions_aug) with batch dimension doubled: [2B, ...].
        Each element is None when the corresponding input is None.
    """
    obs_aug = None
    if obs is not None:
        policy_obs = obs["policy"]                  # [B, 480]
        B, total_dim = policy_obs.shape
        num_frames = total_dim // _FRAME_DIM

        # Flip each history frame
        policy_obs_flip = policy_obs.clone()
        for i in range(num_frames):
            s = i * _FRAME_DIM
            policy_obs_flip[:, s:s + _FRAME_DIM] = _flip_frame(policy_obs[:, s:s + _FRAME_DIM])

        # Stack [original | flipped] along batch dim
        obs_aug = obs.repeat(2)
        obs_aug["policy"][:B] = policy_obs
        obs_aug["policy"][B:] = policy_obs_flip

    actions_aug = None
    if actions is not None:
        actions_aug = torch.cat([actions, _flip_leg_joints(actions)], dim=0)

    return obs_aug, actions_aug