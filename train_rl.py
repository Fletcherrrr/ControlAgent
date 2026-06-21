"""train_rl.py

RL training script using stable-baselines3 PPO on the MetaTuningEnv (gymnasium).
The agent outputs PID gains per episode (meta-tuning).
"""

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback
import yaml
from gym_env import MetaTuningEnv
import argparse


def main(cfg_path: str, timesteps: int = 100000, out_dir: str = "models"):
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    def _env():
        return MetaTuningEnv(cfg, sim_time=cfg.get("sim_time", 5.0), fs=cfg.get("fs", 100.0))
    env = make_vec_env(_env, n_envs=4)
    model = PPO("MlpPolicy", env, verbose=1)
    checkpoint = CheckpointCallback(save_freq=1000, save_path=out_dir, name_prefix="ppo_checkpoint")
    model.learn(total_timesteps=timesteps, callback=checkpoint)
    model.save(f"{out_dir}/ppo_meta_tuner")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default="configs/example.yaml")
    parser.add_argument("--timesteps", type=int, default=100000)
    parser.add_argument("--out", type=str, default="models")
    args = parser.parse_args()
    main(args.cfg, timesteps=args.timesteps, out_dir=args.out)
