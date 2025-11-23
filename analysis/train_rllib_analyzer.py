# Ray RLlib PPO trainer
# analysis/train_rllib_analyzer.py
import os
import numpy as np
import torch

import ray
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig

from envs.network_threat_env import NetworkThreatEnv

ENV_NAME = "NetworkThreatEnv-v0"


def env_creator(env_config):
    return NetworkThreatEnv(config=env_config)


def main():
    ray.init(ignore_reinit_error=True)

    register_env(ENV_NAME, env_creator)

    config = (
        PPOConfig()
        .environment(env=ENV_NAME, env_config={})
        .framework("torch")
        .env_runners(num_env_runners=0)  # local for demo
        .resources(num_gpus=0)
    )

    algo = config.build()
    num_iterations = 20
    checkpoint_dir = "ray_checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    print("\n=== Starting Ray RLlib PPO training ===\n")
    for i in range(num_iterations):
        result = algo.train()
        
        # New API stack uses different metric keys
        env_runner_metrics = result.get("env_runners", {})
        mean_rew = env_runner_metrics.get("episode_return_mean", 0.0)
        min_rew = env_runner_metrics.get("episode_return_min", 0.0)
        max_rew = env_runner_metrics.get("episode_return_max", 0.0)

        print(
            f"Iter {i+1:02d} | "
            f"mean reward: {mean_rew:6.2f} | "
            f"min: {min_rew:6.2f} | "
            f"max: {max_rew:6.2f}"
        )

        if (i + 1) % 5 == 0:
            chkpt_path = os.path.abspath(checkpoint_dir)
            chkpt = algo.save(chkpt_path)
            print(f"  Saved checkpoint: {chkpt}\n")

    print("\n=== Training complete ===\n")

    # Simple policy trace using new RLModule API
    print("=== Policy trace ===\n")
    env = NetworkThreatEnv()
    obs, info = env.reset()
    
    # Get the RLModule for inference
    module = algo.get_module()
    
    for t in range(10):
        # Use new RLModule API for inference
        obs_dict = {"obs": torch.tensor([obs], dtype=torch.float32)}
        with torch.no_grad():
            output = module.forward_inference(obs_dict)
        
        # Extract action from output
        if "actions" in output:
            action_int = int(output["actions"][0].item())
        else:
            # Fallback: sample from action_dist if available
            action_int = int(output["action_dist"].sample()[0].item())
        
        next_obs, reward, terminated, truncated, _ = env.step(action_int)

        print(
            f"Step {t+1:02d} | "
            f"action={action_int} | "
            f"reward={reward:5.2f} | "
            f"terminated={terminated}"
        )

        obs = next_obs
        if terminated or truncated:
            print("Episode ended, resetting.\n")
            obs, info = env.reset()

    ray.shutdown()


if __name__ == "__main__":
    main()