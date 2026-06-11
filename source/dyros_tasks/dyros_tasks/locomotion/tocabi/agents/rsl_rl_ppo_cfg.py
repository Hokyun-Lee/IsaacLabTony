# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlPpoActorCriticCfg,
    RslRlSymmetryCfg,
)

from dyros_rl.rsl_rl import (
    DyrosRslRlPpoRunnerCfg,
    DyrosRslRlPpoAlgorithmCfg,
    RslRlBoundLossCfg,
    RslRlLcpLossCfg,
)

from dyros_tasks.locomotion.tocabi.agents.symmetry import compute_symmetric_states

@configclass
class TocabiPPORunnerCfg(DyrosRslRlPpoRunnerCfg):
    num_steps_per_env = 32
    max_iterations = 5000
    save_interval = 100
    experiment_name = "tocabi_walk"
    empirical_normalization = True
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = DyrosRslRlPpoAlgorithmCfg(
        value_loss_coef=5,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        lcp_loss_cfg=RslRlLcpLossCfg(
            gradient_penalty_coef=0.001,
            is_lcp=True,
        ),
        bound_loss_cfg=RslRlBoundLossCfg(
            bound_loss_coef=10,
            bound_range=1.0,
        ),
        # symmetry_cfg = RslRlSymmetryCfg(
        #     use_data_augmentation=False,
        #     use_mirror_loss=True,
        #     mirror_loss_coeff=1.0,
        #     data_augmentation_func=compute_symmetric_states,
        # ),
    )

@configclass
class TocabiHW1PPORunnerCfg(TocabiPPORunnerCfg):
    experiment_name = "tocabi_walk_hw1"

@configclass
class TocabiHW2PPORunnerCfg(TocabiPPORunnerCfg):
    experiment_name = "tocabi_walk_hw2"