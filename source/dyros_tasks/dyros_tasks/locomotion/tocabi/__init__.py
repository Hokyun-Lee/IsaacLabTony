# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Tocabi-hw1",
    entry_point="dyros.envs:DyrosManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.tocabi_hw1_cfg:TocabiHW1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TocabiHW1PPORunnerCfg",
    },
)

gym.register(
    id="Tocabi-hw2",
    entry_point="dyros.envs:DyrosManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.tocabi_hw2_cfg:TocabiHW2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TocabiHW2PPORunnerCfg",
    },
)

gym.register(
    id="Tocabi-hw1-Play",
    entry_point="dyros.envs:DyrosManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.tocabi_hw1_cfg:TocabiHW1EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TocabiHW1PPORunnerCfg",
    },
)

gym.register(
    id="Tocabi-hw2-Play",
    entry_point="dyros.envs:DyrosManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.tocabi_hw2_cfg:TocabiHW2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TocabiHW2PPORunnerCfg",
    },
)