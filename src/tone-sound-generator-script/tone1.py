"""Play a WAV or MP3 file when speech starts.

The file is decoded once. Playback is best-effort: a missing output device
prints a line and listening continues.
"""

import subprocess
from pathlib import Path

import numpy as np

_clip: np.ndarray | None = None
_sample_rate = 0


def load_sound(path: Path) -> None:
    """Decode a .wav or .mp3 file for later playback."""
    global _clip, _sample_rate
    source = Path(path)
    sample_rate, channels = _probe(source)
    decoded = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(source),
            "-f",
            "f32le",
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            "pipe:1",
        ],
        capture_output=True,
    )
    if decoded.returncode != 0:
        message = decoded.stderr.decode().strip() or f"Could not decode {source}"
        raise RuntimeError(message)
    audio = np.frombuffer(decoded.stdout, dtype=np.float32).copy()
    if channels > 1:
        audio = audio.reshape(-1, channels)
    if audio.size == 0:
        raise RuntimeError(f"No audio in {source}")
    _clip = audio
    _sample_rate = sample_rate


def play_sound() -> None:
    """Play the loaded file on the default output device. Never raises."""
    if _clip is None:
        print("Sound failed: no file loaded")
        return
    try:
        import sounddevice as sd

        sd.play(_clip, _sample_rate, blocking=False)
    except Exception as exc:
        print(f"Sound failed: {exc}")


def _probe(path: Path) -> tuple[int, int]:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    fields = probe.stdout.strip().split(",")
    if probe.returncode != 0 or len(fields) != 2:
        message = probe.stderr.strip() or f"Could not read {path}"
        raise RuntimeError(message)
    return int(fields[0]), int(fields[1])
