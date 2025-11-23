from envs.network_threat_env import NetworkThreatEnv
env = NetworkThreatEnv()
obs, info = env.reset()
for i in range(5):
    action = env.action_space.sample()
    obs, reward, term, trunc, _ = env.step(action)
    print(i, action, reward, term)
