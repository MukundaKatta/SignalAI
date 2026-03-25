"""Tests for SignalAI."""
import numpy as np
from signalai.core import SignalAI
from signalai.utils import zero_crossings, rms, energy


class TestSignalAI:
    def test_load_and_stats(self) -> None:
        s = SignalAI()
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        s.load(data)
        stats = s.get_stats()
        assert stats["mean"] == 3.0
        assert stats["min"] == 1.0
        assert stats["max"] == 5.0

    def test_smooth_moving_average(self) -> None:
        s = SignalAI()
        s.load(np.array([1, 2, 10, 2, 1], dtype=float))
        smoothed = s.smooth(window_size=3)
        assert len(smoothed) == 5
        assert smoothed[2] < 10  # peak should be reduced

    def test_detect_peaks(self) -> None:
        s = SignalAI()
        data = np.sin(np.linspace(0, 4 * np.pi, 100))
        s.load(data)
        peaks = s.detect_peaks(threshold=0.5)
        assert len(peaks) >= 1
        for p in peaks:
            assert p.value > 0.5

    def test_detect_valleys(self) -> None:
        s = SignalAI()
        data = np.sin(np.linspace(0, 4 * np.pi, 100))
        s.load(data)
        valleys = s.detect_valleys(threshold=-0.5)
        assert len(valleys) >= 1

    def test_fft_analysis(self) -> None:
        s = SignalAI(sample_rate=100)
        t = np.linspace(0, 1, 100, endpoint=False)
        data = np.sin(2 * np.pi * 10 * t)  # 10 Hz signal
        s.load(data)
        result = s.fft_analysis()
        assert abs(result["dominant_frequency"] - 10.0) < 2.0

    def test_bandpass_filter(self) -> None:
        s = SignalAI(sample_rate=100)
        t = np.linspace(0, 1, 100, endpoint=False)
        data = np.sin(2 * np.pi * 5 * t) + np.sin(2 * np.pi * 30 * t)
        s.load(data)
        filtered = s.bandpass_filter(low=3, high=10)
        assert len(filtered) == len(data)

    def test_normalize(self) -> None:
        s = SignalAI()
        s.load(np.array([10, 20, 30], dtype=float))
        norm = s.normalize()
        assert norm[0] == 0.0
        assert norm[-1] == 1.0

    def test_export_json(self) -> None:
        s = SignalAI()
        s.load(np.array([1.0, 2.0, 3.0]))
        out = s.export("json")
        assert "mean" in out


class TestUtils:
    def test_zero_crossings(self) -> None:
        data = np.array([-1, -0.5, 0.5, 1, -1])
        zc = zero_crossings(data)
        assert len(zc) >= 1

    def test_rms(self) -> None:
        data = np.array([1.0, -1.0, 1.0, -1.0])
        assert abs(rms(data) - 1.0) < 0.01

    def test_energy(self) -> None:
        data = np.array([1.0, 2.0, 3.0])
        assert energy(data) == 14.0
