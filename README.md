# SignalAI

> Time series signal processing — filtering, smoothing, peak detection, frequency analysis

[![CI](https://github.com/MukundaKatta/SignalAI/actions/workflows/ci.yml/badge.svg)](https://github.com/MukundaKatta/SignalAI/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)]()

## What is SignalAI?

SignalAI is a lightweight Python library for time series signal processing. It provides smoothing, peak/valley detection, FFT analysis, and bandpass filtering using NumPy — no heavy DSP libraries required.

## Quick Start

```bash
pip install signalai
```

```python
from signalai import SignalAI
import numpy as np

signal = SignalAI()
data = np.sin(np.linspace(0, 4 * np.pi, 200)) + np.random.normal(0, 0.1, 200)
signal.load(data)

smoothed = signal.smooth(window_size=10)
peaks = signal.detect_peaks(threshold=0.5)
stats = signal.get_stats()
print(f"Found {len(peaks)} peaks, mean={stats['mean']:.3f}")
```

## Architecture

```mermaid
graph TD
    A[Raw Signal] --> B[SignalAI]
    B --> C[Smoothing]
    B --> D[Peak Detection]
    B --> E[FFT Analysis]
    B --> F[Bandpass Filter]
    C & D & E & F --> G[Processed Output]
```

## Inspired By

Inspired by signal processing and time series analysis trends but built as a lightweight NumPy-only toolkit.

---

**Built by [Officethree Technologies](https://github.com/MukundaKatta)** | Made with love and AI
