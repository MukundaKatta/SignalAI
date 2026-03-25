"""Configuration for SignalAI."""
from __future__ import annotations
import os
from dataclasses import dataclass

@dataclass
class SignalConfig:
    log_level: str = "INFO"
    default_sample_rate: float = 1000.0
    default_window: int = 5

    @classmethod
    def from_env(cls) -> SignalConfig:
        return cls(
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            default_sample_rate=float(os.getenv("DEFAULT_SAMPLE_RATE", "1000")),
        )
