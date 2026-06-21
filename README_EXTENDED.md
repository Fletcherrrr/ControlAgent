# Extended README additions

Added features on develop branch:
- Gymnasium MetaTuningEnv for PID meta-optimization (gym_env.py)
- PPO training scaffold (train_rl.py) using stable-baselines3
- Improved controller (anti-windup PID, composite pipeline), enhanced disturbance & sensor models (control_model.py)
- Bode and sensitivity plotting utilities (bode_tools.py)
- requirements.txt listing suggested packages

Usage examples:
- Train PPO meta-tuner (requires stable-baselines3 & torch):
  python train_rl.py --cfg configs/example.yaml --timesteps 100000 --out models

- Plot Bode / sensitivity for the example config:
  from control_model import build_from_config
  from bode_tools import bode_and_sensitivity
  cfg = load_config("configs/example.yaml")
  env = build_from_config(cfg, fs=100.0)
  bode_and_sensitivity(env.plant, env.controller, fs=100.0)
