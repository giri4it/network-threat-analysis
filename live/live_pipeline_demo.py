# Live pipeline: DL + DRL + XAI
# live/live_pipeline_demo.py
import numpy as np
from common.utils import load_unsw_dataset
from common.model_def import ThreatClassifierNet
import torch

from envs.network_threat_env import NetworkThreatEnv
import ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env


def load_trained_classifier(model_path=None):
    X_train, X_test, y_train, y_test = load_unsw_dataset(sample_size=2000)
    input_dim = X_train.shape[1]
    model = ThreatClassifierNet(input_dim)
    # For demo we skip loading weights and just use a randomly inited net OR
    # load from torch.save if you trained earlier.
    return model.eval(), input_dim


def load_trained_policy():
    # Minimal Ray PPO instance for compute_single_action
    def env_creator(env_config):
        return NetworkThreatEnv(config=env_config)

    ray.init(ignore_reinit_error=True, include_dashboard=False)
    register_env("NetworkThreatEnv-v0", env_creator)
    algo = (
        PPOConfig()
        .environment(env="NetworkThreatEnv-v0")
        .framework("torch")
        .env_runners(num_env_runners=0)
        .resources(num_gpus=0)
        .build()
    )
    # For demo, it's untrained; in real use, call algo.restore(checkpoint)
    return algo


def simple_policy_decision(threat_prob, high=0.8, low=0.3):
    if threat_prob >= high:
        return "BLOCK"
    elif threat_prob >= low:
        return "FLAG"
    else:
        return "ALLOW"


def main():
    model, input_dim = load_trained_classifier()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    X_train, X_test, y_train, y_test = load_unsw_dataset(sample_size=50)
    env = NetworkThreatEnv()
    rl_algo = load_trained_policy()

    print("\n=== Live pipeline simulation (DL + DRL + XAI-lite) ===\n")
    for i in range(5):
        x = X_test[i : i + 1]
        x_t = torch.tensor(x, dtype=torch.float32).to(device)
        with torch.no_grad():
            logits = model(x_t)
            probs = torch.softmax(logits, dim=1)[0]
            threat_prob = float(probs[1].item())

        action = simple_policy_decision(threat_prob)
        # Optionally, you could let RL choose:
        # rl_action = rl_algo.compute_single_action(x[0])

        print(f"Flow {i}:")
        print(f"  Threat probability: {threat_prob:.2f}")
        print(f"  Recommended action: {action}")
        print(f"  (RL action not shown here for simplicity)")
        print("-" * 60)

    ray.shutdown()


if __name__ == "__main__":
    main()