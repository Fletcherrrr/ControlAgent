"""bode_tools.py

Compute frequency responses for plant and controller (linear parts) and plot Bode / sensitivity functions.
This uses scipy and numpy. For the controller, only linear elements are supported (P, I, D as linear operator; filters using designed digital approximations will be approximated by their frequency response).
"""

from typing import Dict, Any, List, Tuple
import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
from control_model import ModalPlant, PID, LowpassFilter, NotchFilter


def freq_grid(f_min=0.1, f_max=200.0, pts=500):
    return np.logspace(np.log10(f_min), np.log10(f_max), pts)


def controller_frequency_response(controller, freqs_hz: np.ndarray, fs: float) -> np.ndarray:
    """Estimate controller frequency response C(jw) for given frequencies (Hz).
    This function approximates the controller by evaluating linear elements' frequency responses and composing them.
    """
    w = 2 * np.pi * freqs_hz
    s = 1j * w
    # naive approach: if controller has a single PID element, use PID TF
    # if composite, try to multiply frequency responses of elements
    H = np.ones_like(s, dtype=complex)
    for e in controller.elements:
        if isinstance(e, PID):
            # PID: kp + ki/s + kd*s
            C = e.kp + e.ki / s + e.kd * s
            H = H * C
        elif isinstance(e, LowpassFilter):
            # compute freq response from digital b,a by freqz
            b = e.b
            a = e.a
            w_d = 2 * np.pi * freqs_hz / fs
            _, h = signal.freqz(b, a, worN=w_d)
            H = H * h
        elif isinstance(e, NotchFilter):
            b = e.b
            a = e.a
            w_d = 2 * np.pi * freqs_hz / fs
            _, h = signal.freqz(b, a, worN=w_d)
            H = H * h
        elif isinstance(e, (int, float)):
            H = H * float(e)
        else:
            # ignore others (feedforward handled elsewhere)
            pass
    return H


def bode_and_sensitivity(plant: ModalPlant, controller, fmin=0.1, fmax=200.0, pts=500, fs=100.0, plot=True) -> Dict[str, Any]:
    freqs_hz = freq_grid(fmin, fmax, pts)
    w = 2 * np.pi * freqs_hz
    P = plant.linear_frequency_response(w)
    C = controller_frequency_response(controller, freqs_hz, fs)
    L = C * P
    S = 1.0 / (1.0 + L)
    T = L / (1.0 + L)
    out = {"f": freqs_hz, "L": L, "S": S, "T": T}
    if plot:
        plt.figure()
        plt.loglog(freqs_hz, np.abs(L))
        plt.title("Open-loop magnitude |L(jw)|")
        plt.xlabel("Hz")
        plt.ylabel("|L|")
        plt.grid(True, which="both")

        plt.figure()
        plt.semilogx(freqs_hz, 20*np.log10(np.abs(S)), label="S")
        plt.semilogx(freqs_hz, 20*np.log10(np.abs(T)), label="T")
        plt.title("Sensitivity functions (dB)")
        plt.xlabel("Hz")
        plt.ylabel("dB")
        plt.legend()
        plt.grid(True, which="both")
        plt.show()
    return out
