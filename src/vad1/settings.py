"""Built-in listener settings, and named presets saved beside them."""

import json
from dataclasses import dataclass, fields
from pathlib import Path

PRESETS_DIR = Path(__file__).with_name("presets")


@dataclass(frozen=True)
class Settings:
    """Values used by a plain `python -m vad1` run."""

    sample_rate: int = 16000
    frame_s: float = 0.04
    hop_s: float = 0.02
    calibration_s: float = 0.5
    consecutive: int = 5
    release_consecutive: int = 6
    gap_frames: int = 1
    silence_s: float = 2.0
    noise_multiplier: float = 3.0
    min_level: float = 0.0001
    min_harmonicity: float = 0.35
    pitch_low_hz: float = 70.0
    pitch_high_hz: float = 400.0
    min_f0_hz: float = 75.0
    max_f0_hz: float = 360.0
    min_fund_share: float = 0.12
    max_fund_share: float = 0.95
    max_peak_ratio: float = 0.5
    harmonic_band_hz: float = 45.0


def load_preset(name: str) -> Settings:
    """Load presets/<name>.json. The file must list every setting."""
    path = PRESETS_DIR / f"{name}.json"
    if not path.is_file():
        known = sorted(item.stem for item in PRESETS_DIR.glob("*.json"))
        listed = ", ".join(known) if known else "none"
        raise FileNotFoundError(f"No preset '{name}'. Available: {listed}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must be a JSON object")
    expected = {item.name for item in fields(Settings)}
    missing = expected - set(data)
    unknown = set(data) - expected
    if missing or unknown:
        parts = []
        if missing:
            parts.append("missing " + ", ".join(sorted(missing)))
        if unknown:
            parts.append("unknown " + ", ".join(sorted(unknown)))
        raise ValueError(f"{path.name}: {'; '.join(parts)}")
    return Settings(**data)
