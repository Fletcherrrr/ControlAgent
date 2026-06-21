"""control_model.py

Enhanced control and simulation primitives:
- PID with anti-windup (back-calculation)
- LowpassFilter, NotchFilter (unchanged)
- ModalPlant (unchanged)
- DisturbanceGenerator: multi-channel band-limited noise
- SensorModel: additive noise, bias, quantization, delay
- CompositeController: build controller pipeline from config (filters, PID, feedforward)
- build_from_config: updated to construct composite controller

Dependencies: numpy, scipy, pyyaml
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from scipy import signal
import yaml


class PID:
    """PID controller with anti-windup via back-calculation.

    Parameters:
    - kp, ki, kd: gains
    - u_min, u_max: optional actuator saturation limits
    - anti_windup: dict specifying method and parameter, e.g. {"method": "backcalc", "kw": 1.0}
    """

    def __init__(self, kp: float, ki: float, kd: float, u_min: Optional[float] = None, u_max: Optional[float] = None,
                 anti_windup: Optional[Dict[str, float]] = None):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.u_min = u_min
        self.u_max = u_max
        self._integral = 0.0
        self._prev_err = None
        # anti-windup
        self.aw_method = None
        self.aw_kw = 0.0
        if anti_windup:
            self.aw_method = anti_windup.get("method", None)
            self.aw_kw = float(anti_windup.get("kw", 0.0))
        # store last unsat and last output
        self._last_u_unsat = 0.0
        self._last_u = 0.0

    def reset(self):
        self._integral = 0.0
        self._prev_err = None
        self._last_u_unsat = 0.0
        self._last_u = 0.0

    def step(self, err: float, dt: float) -> float:
        if dt <= 0:
            return 0.0
        # derivative
        deriv = 0.0
        if self._prev_err is not None:
            deriv = (err - self._prev_err) / dt
        self._prev_err = err
        # integral update (tentative)
        self._integral += err * dt
        # compute unsaturated output
        u_unsat = self.kp * err + self.ki * self._integral + self.kd * deriv
        # saturation
        u = u_unsat
        if self.u_min is not None:
            u = max(self.u_min, u)
        if self.u_max is not None:
            u = min(self.u_max, u)
        # anti-windup back-calculation
        if self.aw_method == "backcalc" and self.aw_kw > 0.0:
            # correction proportional to (u - u_unsat)
            aw_correction = self.aw_kw * (u - u_unsat)
            # subtract correction from integral term (since ki * integral is part of u_unsat)
            # integral += aw_correction / ki  (but avoid division by zero)
            if abs(self.ki) > 1e-12:
                self._integral += aw_correction / self.ki * dt
        self._last_u_unsat = u_unsat
        self._last_u = u
        return u


class LowpassFilter:
    """First-order low-pass filter using bilinear transform discrete implementation."""
    def __init__(self, cutoff_hz: float, fs: float):
        self.cutoff_hz = cutoff_hz
        self.fs = fs
        # precompute discrete-time first-order filter coeffs
        w = 2 * np.pi * cutoff_hz
        b, a = signal.bilinear([w], [1, w], fs=fs)
        self.b = b
        self.a = a
        self.zi = signal.lfilter_zi(self.b, self.a) * 0.0

    def reset(self):
        self.zi = signal.lfilter_zi(self.b, self.a) * 0.0

    def step(self, x: float) -> float:
        y, self.zi = signal.lfilter(self.b, self.a, [x], zi=self.zi)
        return float(y[0])


class NotchFilter:
    """Second-order IIR notch filter using iirnotch."""
    def __init__(self, center_hz: float, q: float, fs: float):
        self.center_hz = center_hz
        self.q = q
        self.fs = fs
        wo = center_hz / (fs / 2)
        if wo <= 0 or wo >= 1:
            self.b = np.array([1.0])
            self.a = np.array([1.0])
        else:
            self.b, self.a = signal.iirnotch(wo, q)
        self.zi = signal.lfilter_zi(self.b, self.a) * 0.0

    def reset(self):
        self.zi = signal.lfilter_zi(self.b, self.a) * 0.0

    def step(self, x: float) -> float:
        y, self.zi = signal.lfilter(self.b, self.a, [x], zi=self.zi)
        return float(y[0])


class SecondOrderMode:
    """Simple second-order mode represented in state-space (continuous) and integrated by Euler."""
    def __init__(self, wn: float, zeta: float):
        self.wn = wn
        self.zeta = zeta
        self.x = 0.0
        self.x_dot = 0.0

    def reset(self):
        self.x = 0.0
        self.x_dot = 0.0

    def step(self, u: float, dt: float) -> float:
        x_dd = self.wn ** 2 * u - 2.0 * self.zeta * self.wn * self.x_dot - (self.wn ** 2) * self.x
        self.x_dot += x_dd * dt
        self.x += self.x_dot * dt
        return self.x


class ModalPlant:
    """Plant with a primary mass and optional additional modal dynamics."""
    def __init__(self, mass: float = 1.0, damping: float = 0.0, modes: Optional[List[Dict[str, float]]] = None):
        self.mass = mass
        self.damping = damping
        self.modes = []
        if modes:
            for m in modes:
                wn = float(m.get("wn", 10.0))
                zeta = float(m.get("zeta", 0.01))
                self.modes.append(SecondOrderMode(wn, zeta))
        self.position = 0.0
        self.velocity = 0.0

    def reset(self):
        self.position = 0.0
        self.velocity = 0.0
        for mm in self.modes:
            mm.reset()

    def step(self, force: float, dt: float) -> float:
        accel = (force - self.damping * self.velocity) / self.mass
        self.velocity += accel * dt
        self.position += self.velocity * dt
        modal_contrib = 0.0
        for mm in self.modes:
            modal_contrib += mm.step(force / (self.mass + 1e-6), dt)
        return self.position + modal_contrib

    def linear_frequency_response(self, freqs: np.ndarray) -> np.ndarray:
        """Return frequency response P(jw) for given angular frequencies (rad/s) for the linear primary mass-damper.
        Modal contributions are approximated by second-order TFs wn^2/(s^2 + 2*zeta*wn s + wn^2)
        """
        s = 1j * freqs
        # primary mass: 1/(m*s^2 + damping*s)
        P_primary = 1.0 / (self.mass * s**2 + self.damping * s + 1e-12)
        P_total = P_primary
        for mm in self.modes:
            wn = mm.wn
            zeta = mm.zeta
            Pm = wn**2 / (s**2 + 2*zeta*wn*s + wn**2)
            P_total = P_total + Pm
        return P_total


class DisturbanceGenerator:
    """Generates multi-channel band-limited disturbances by filtering white noise.
    bands: list of channel definitions. Each channel can be a list of band dicts.
    Example:
      channels:
        - - low:1 high:5 amplitude:0.1
          - low:30 high:60 amplitude:0.02
        - - low:0.1 high:2 amplitude:0.5
    """
    def __init__(self, channels: List[List[Dict[str, float]]], fs: float):
        self.fs = fs
        self.channels = channels
        self._filters = []  # per channel list of tuples (b,a,zi,amp)
        for ch in channels:
            ch_filters = []
            for bdef in ch:
                low = bdef.get("low", 0.1)
                high = bdef.get("high", fs / 2 * 0.99)
                amp = bdef.get("amplitude", 0.0)
                if amp <= 0:
                    ch_filters.append((None, None, 0.0, amp))
                    continue
                nyq = fs / 2.0
                low_n = max(0.0001, low / nyq)
                high_n = min(0.9999, high / nyq)
                if low_n >= high_n:
                    ch_filters.append((None, None, 0.0, 0.0))
                    continue
                b, a = signal.butter(4, [low_n, high_n], btype="band")
                zi = signal.lfilter_zi(b, a) * 0.0
                ch_filters.append((b, a, zi, amp))
            self._filters.append(ch_filters)

    def reset(self):
        for i, ch in enumerate(self._filters):
            new_ch = []
            for f in ch:
                b, a, zi, amp = f
                if b is None:
                    new_ch.append((None, None, 0.0, amp))
                else:
                    new_ch.append((b, a, signal.lfilter_zi(b, a) * 0.0, amp))
            self._filters[i] = new_ch

    def step(self) -> List[float]:
        out = []
        for ch in self._filters:
            total = 0.0
            for b, a, zi, amp in ch:
                if b is None:
                    continue
                w = np.random.randn()
                y, zi = signal.lfilter(b, a, [w], zi=zi)
                total += float(y[0]) * amp
            out.append(total)
        return out


class SensorModel:
    """Simple sensor model: additive Gaussian noise, bias, quantization, delay (samples)
    seedable RNG for reproducibility.
    """
    def __init__(self, noise_std: float = 0.0, bias: float = 0.0, quant_step: Optional[float] = None, delay_samples: int = 0,
                 seed: Optional[int] = None):
        self.noise_std = noise_std
        self.bias = bias
        self.quant_step = quant_step
        self.delay_samples = delay_samples
        self.buffer = [0.0] * delay_samples
        self.rng = np.random.RandomState(seed)

    def reset(self):
        self.buffer = [0.0] * self.delay_samples

    def measure(self, x: float) -> float:
        noisy = x + self.bias + self.rng.randn() * self.noise_std
        if self.quant_step and self.quant_step > 0:
            noisy = np.round(noisy / self.quant_step) * self.quant_step
        # delay
        if self.delay_samples > 0:
            self.buffer.append(noisy)
            out = self.buffer.pop(0)
            return out
        return noisy


class CompositeController:
    """Controller pipeline: sequence of elements (filters, pid, feedforward). Each element implements reset() and step(input, dt) or step(err, dt).
    For pipeline, the controller receives error and returns control output. Feedforward elements can use reference instead.
    """
    def __init__(self, elements: List[Any]):
        self.elements = elements

    def reset(self):
        for e in self.elements:
            if hasattr(e, "reset"):
                e.reset()

    def step(self, err: float, dt: float, reference: Optional[float] = None) -> float:
        # pass error through sequence; PID expects err, filters expect a signal
        signal_in = err
        for e in self.elements:
            # PID-like
            if isinstance(e, PID):
                signal_out = e.step(signal_in, dt)
                signal_in = signal_out
            # Lowpass/Notch expect signal input
            elif isinstance(e, (LowpassFilter, NotchFilter)):
                signal_out = e.step(signal_in)
                signal_in = signal_out
            # feedforward: add contribution from reference
            elif isinstance(e, Feedforward):
                ff = e.step(reference if reference is not None else 0.0)
                signal_in = signal_in + ff
            else:
                # generic callable
                try:
                    signal_in = e.step(signal_in, dt)
                except Exception:
                    pass
        return float(signal_in)


class Feedforward:
    def __init__(self, gain: float = 0.0):
        self.gain = gain

    def reset(self):
        pass

    def step(self, reference: float) -> float:
        return self.gain * reference


class ClosedLoopSystem:
    def __init__(self, controller: CompositeController, plant: ModalPlant,
                 disturbance: Optional[DisturbanceGenerator] = None, sensor: Optional[SensorModel] = None,
                 fs: float = 100.0):
        self.controller = controller
        self.plant = plant
        self.disturbance = disturbance
        self.sensor = sensor
        self.fs = fs

    def reset(self):
        if hasattr(self.controller, "reset"):
            self.controller.reset()
        self.plant.reset()
        if self.disturbance:
            self.disturbance.reset()
        if self.sensor:
            self.sensor.reset()

    def simulate(self, setpoint: float, t_final: float, dt: Optional[float] = None) -> Dict[str, np.ndarray]:
        if dt is None:
            dt = 1.0 / self.fs
        n_steps = int(np.ceil(t_final / dt))
        times = np.arange(n_steps) * dt
        y = np.zeros(n_steps)
        u = np.zeros(n_steps)
        e = np.zeros(n_steps)
        ref = np.full(n_steps, setpoint)
        self.reset()
        for k in range(n_steps):
            y_meas = y[k-1] if k > 0 else 0.0
            if self.sensor:
                y_meas = self.sensor.measure(y_meas)
            err = setpoint - y_meas
            e[k] = err
            u_k = self.controller.step(err, dt, reference=setpoint)
            u[k] = u_k
            dist = 0.0
            if self.disturbance:
                douts = self.disturbance.step()
                # sum channels for single-input plant
                dist = sum(douts)
            y_next = self.plant.step(u_k + dist, dt)
            if k + 1 < n_steps:
                y[k+1] = y_next
        return {"t": times, "y": y, "u": u, "e": e, "ref": ref}


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return data


def build_from_config(cfg: Dict[str, Any], fs: float = 100.0) -> ClosedLoopSystem:
    pconf = cfg.get("plant", {})
    mass = float(pconf.get("mass", 1.0))
    damping = float(pconf.get("damping", 0.0))
    modes = pconf.get("modes", [])
    plant = ModalPlant(mass=mass, damping=damping, modes=modes)

    # controller pipeline
    cconf = cfg.get("controller", {})
    pipeline = []
    for elem in cconf.get("pipeline", []):
        t = elem.get("type", "pid")
        if t == "lowpass":
            pipeline.append(LowpassFilter(float(elem.get("cutoff_hz", 10.0)), fs=fs))
        elif t == "notch":
            pipeline.append(NotchFilter(float(elem.get("center_hz", 50.0)), float(elem.get("q", 10.0)), fs=fs))
        elif t == "pid":
            pid = PID(float(elem.get("kp", 1.0)), float(elem.get("ki", 0.0)), float(elem.get("kd", 0.0)),
                      u_min=elem.get("u_min", None), u_max=elem.get("u_max", None),
                      anti_windup=elem.get("anti_windup", None))
            pipeline.append(pid)
        elif t == "feedforward":
            pipeline.append(Feedforward(float(elem.get("gain", 0.0))))
        else:
            raise ValueError(f"unknown pipeline element type: {t}")

    controller = CompositeController(pipeline)

    # disturbance
    dconf = cfg.get("disturbance", {})
    channels = dconf.get("channels", [])
    disturbance = DisturbanceGenerator(channels, fs=fs) if channels else None

    # sensor
    sconf = cfg.get("sensor", {})
    if sconf:
        sensor = SensorModel(noise_std=float(sconf.get("noise_std", 0.0)), bias=float(sconf.get("bias", 0.0)),
                             quant_step=sconf.get("quant_step", None), delay_samples=int(sconf.get("delay_samples", 0)),
                             seed=sconf.get("seed", None))
    else:
        sensor = None

    clsys = ClosedLoopSystem(controller, plant, disturbance=disturbance, sensor=sensor, fs=fs)
    return clsys
