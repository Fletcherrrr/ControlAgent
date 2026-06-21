"""gym_env.py

Meta-tuning Gymnasium environment for PID tuning.
- Each episode: agent outputs PID gains (kp, ki, kd)
- Environment evaluates those gains by running a closed-loop simulation and returns reward = -cost

Uses Gymnasium API (reset -> obs, info; step -> obs, reward, terminated, truncated, info).
Observation is minimal (plant summary vector) but kept simple (zeros) for meta-tuning.
"""

from typing import Dict, Any, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from control_model import build_from_config


class MetaTuningEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, base_cfg: Dict[str, Any], sim_time: float = 5.0, fs: float = 100.0,
                 kp_bounds: Tuple[float, float] = (0.0, 20.0), ki_bounds: Tuple[float, float] = (0.0, 10.0),
                 kd_bounds: Tuple[float, float] = (0.0, 5.0)):
        super().__init__()
        self.base_cfg = base_cfg
        self.sim_time = sim_time
        self.fs = fs
        # action: kp, ki, kd
        low = np.array([kp_bounds[0], ki_bounds[0], kd_bounds[0]], dtype=np.float32)
        high = np.array([kp_bounds[1], ki_bounds[1], kd_bounds[1]], dtype=np.float32)
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        # observation: small fixed vector describing plant (mass, damping)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32)
        self._last_obs = np.zeros(3, dtype=np.float32)

    def reset(self, *, seed: int = None, options: Dict[str, Any] = None):
        super().reset(seed=seed)
        # build observation from base_cfg
        mass = float(self.base_cfg.get("plant", {}).get("mass", 1.0))
        damping = float(self.base_cfg.get("plant", {}).get("damping", 0.0))
        n_modes = len(self.base_cfg.get("plant", {}).get("modes", []))
        obs = np.array([mass, damping, n_modes], dtype=np.float32)
        self._last_obs = obs
        return obs, {}

    def step(self, action: np.ndarray):
        kp, ki, kd = float(action[0]), float(action[1]), float(action[2])
        # update cfg
        cfg = dict(self.base_cfg)
        # Put gains in the first pid element if exists, else create pipeline
        c = cfg.get("controller", {})
        pipeline = c.get("pipeline", None)
        if pipeline and len(pipeline) > 0:
            # find first pid element
            found = False
            for elem in pipeline:
                if elem.get("type", "pid") == "pid":
                    elem["kp"] = kp
                    elem["ki"] = ki
                    elem["kd"] = kd
                    found = True
                    break
            if not found:
                pipeline.insert(0, {"type": "pid", "kp": kp, "ki": ki, "kd": kd})
        else:
            c["pipeline"] = [{"type": "pid", "kp": kp, "ki": ki, "kd": kd}]
            cfg["controller"] = c
        env = build_from_config(cfg, fs=self.fs)
        res = env.simulate(setpoint=1.0, t_final=self.sim_time, dt=1.0/self.fs)
        e = res["e"]
        u = res["u"]
        # cost: ISE + small control penalty
        cost = np.trapz(e ** 2, res["t"]) + 0.01 * np.trapz(u ** 2, res["t"])
        reward = -float(cost)
        terminated = True
        truncated = False
        info = {"cost": float(cost)}
        return self._last_obs, reward, terminated, truncated, info

    def render(self):
        pass

    def close(self):
        pass
