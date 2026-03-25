"""Utility functions for signal processing."""
from __future__ import annotations
import numpy as np
from numpy.typing import NDArray


def zero_crossings(data: NDArray) -> list[int]:
    """Find indices where the signal crosses zero."""
    signs = np.sign(data)
    crossings = []
    for i in range(1, len(signs)):
        if signs[i] != signs[i - 1] and signs[i] != 0:
            crossings.append(i)
    return crossings


def rms(data: NDArray) -> float:
    """Compute root mean square."""
    return float(np.sqrt(np.mean(data ** 2)))


def energy(data: NDArray) -> float:
    """Compute signal energy."""
    return float(np.sum(data ** 2))


def snr(signal: NDArray, noise: NDArray) -> float:
    """Compute signal-to-noise ratio in dB."""
    s_power = np.mean(signal ** 2)
    n_power = np.mean(noise ** 2)
    if n_power == 0:
        return float("inf")
    return float(10 * np.log10(s_power / n_power))
