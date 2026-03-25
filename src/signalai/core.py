"""Core signal processing engine."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass
class PeakResult:
    """Detected peak or valley."""
    index: int
    value: float


class SignalAI:
    """Time series signal processing toolkit.

    Provides smoothing, peak detection, FFT analysis, and filtering
    using NumPy for all computations.
    """

    def __init__(self, sample_rate: float = 1000.0) -> None:
        self.sample_rate = sample_rate
        self._data: NDArray | None = None

    def load(self, data: list[float] | NDArray) -> NDArray:
        """Load signal data."""
        self._data = np.asarray(data, dtype=np.float64)
        return self._data

    @property
    def data(self) -> NDArray:
        """Get loaded data or raise."""
        if self._data is None:
            raise ValueError("No data loaded. Call load() first.")
        return self._data

    def smooth(self, window_size: int = 5, method: str = "moving_average") -> NDArray:
        """Smooth the signal using the specified method."""
        if method == "moving_average":
            return self.moving_average(window_size)
        elif method == "exponential":
            alpha = 2.0 / (window_size + 1)
            return self.exponential_smooth(alpha)
        raise ValueError(f"Unknown method: {method}. Use 'moving_average' or 'exponential'.")

    def detect_peaks(self, threshold: float = 0.0) -> list[PeakResult]:
        """Detect peaks (local maxima) above threshold."""
        d = self.data
        peaks = []
        for i in range(1, len(d) - 1):
            if d[i] > d[i - 1] and d[i] > d[i + 1] and d[i] > threshold:
                peaks.append(PeakResult(index=i, value=float(d[i])))
        return peaks

    def detect_valleys(self, threshold: float = 0.0) -> list[PeakResult]:
        """Detect valleys (local minima) below threshold."""
        d = self.data
        valleys = []
        for i in range(1, len(d) - 1):
            if d[i] < d[i - 1] and d[i] < d[i + 1] and d[i] < threshold:
                valleys.append(PeakResult(index=i, value=float(d[i])))
        return valleys

    def moving_average(self, window: int) -> NDArray:
        """Compute simple moving average."""
        d = self.data
        if window < 1 or window > len(d):
            raise ValueError(f"Window must be between 1 and {len(d)}")
        kernel = np.ones(window) / window
        # Use 'valid' mode padded to same length
        smoothed = np.convolve(d, kernel, mode="same")
        return smoothed

    def exponential_smooth(self, alpha: float = 0.3) -> NDArray:
        """Apply exponential smoothing."""
        d = self.data
        result = np.zeros_like(d)
        result[0] = d[0]
        for i in range(1, len(d)):
            result[i] = alpha * d[i] + (1 - alpha) * result[i - 1]
        return result

    def fft_analysis(self) -> dict[str, NDArray]:
        """Perform FFT frequency analysis."""
        d = self.data
        n = len(d)
        fft_vals = np.fft.rfft(d)
        magnitudes = np.abs(fft_vals) / n
        frequencies = np.fft.rfftfreq(n, d=1.0 / self.sample_rate)
        dominant_idx = np.argmax(magnitudes[1:]) + 1  # skip DC
        return {
            "frequencies": frequencies,
            "magnitudes": magnitudes,
            "dominant_frequency": float(frequencies[dominant_idx]),
            "dominant_magnitude": float(magnitudes[dominant_idx]),
        }

    def bandpass_filter(
        self, low: float, high: float, sample_rate: float | None = None
    ) -> NDArray:
        """Apply a simple FFT-based bandpass filter."""
        sr = sample_rate or self.sample_rate
        d = self.data
        n = len(d)
        fft_vals = np.fft.rfft(d)
        freqs = np.fft.rfftfreq(n, d=1.0 / sr)
        mask = (freqs >= low) & (freqs <= high)
        fft_vals[~mask] = 0
        return np.fft.irfft(fft_vals, n=n)

    def normalize(self) -> NDArray:
        """Normalize signal to [0, 1] range."""
        d = self.data
        d_min, d_max = d.min(), d.max()
        if d_max == d_min:
            return np.zeros_like(d)
        return (d - d_min) / (d_max - d_min)

    def get_stats(self) -> dict[str, float]:
        """Get basic statistics of the signal."""
        d = self.data
        return {
            "mean": float(np.mean(d)),
            "std": float(np.std(d)),
            "min": float(np.min(d)),
            "max": float(np.max(d)),
            "median": float(np.median(d)),
            "length": len(d),
            "rms": float(np.sqrt(np.mean(d ** 2))),
        }

    def export(self, fmt: str = "json") -> str:
        """Export signal data and stats."""
        stats = self.get_stats()
        if fmt == "json":
            return json.dumps({"stats": stats, "length": len(self.data)}, indent=2)
        elif fmt == "csv":
            lines = ["index,value"]
            for i, v in enumerate(self.data):
                lines.append(f"{i},{v:.6f}")
            return "\n".join(lines)
        return str(stats)
