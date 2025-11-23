# Gymnasium env for DRL
# envs/network_threat_env.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from common.utils import load_unsw_for_env


class NetworkThreatEnv(gym.Env):
    """
    RL environment for UNSW-NB15 threat analysis.

    State: feature vector of a single flow.
    Actions:
      0 = ALLOW
      1 = FLAG
      2 = BLOCK

    Reward shaping encodes security intuition:
      - +3  correct block of malicious
      - +2  correct flag of malicious
      - -3  miss malicious (allow)
      - -2  block benign (false positive)
      - +0.5 allow benign
    """

    metadata = {"render_modes": []}

    def __init__(self, config=None):
        super().__init__()
        self.X, self.y = load_unsw_for_env(sample_size=5000)

        self.index = 0
        self.episode_len = 64
        self.t = 0

        self.observation_space = spaces.Box(
            low=-10,
            high=10,
            shape=(self.X.shape[1],),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(3)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.index = np.random.randint(0, len(self.X))
        obs = self.X[self.index].astype(np.float32)
        self.label = self.y[self.index]
        return obs, {}

    def step(self, action):
        # Reward
        if action == 1 and self.label == 1:
            reward = 2.0    # good flag
        elif action == 2 and self.label == 1:
            reward = 3.0    # correct block
        elif action == 2 and self.label == 0:
            reward = -2.0   # false positive
        elif action == 0 and self.label == 1:
            reward = -3.0   # missed attack
        else:
            reward = 0.5    # allow benign / mild actions

        # Next sample
        self.index = (self.index + 1) % len(self.X)
        obs = self.X[self.index].astype(np.float32)
        self.label = self.y[self.index]

        self.t += 1
        terminated = self.t >= self.episode_len
        truncated = False

        return obs, reward, terminated, truncated, {}