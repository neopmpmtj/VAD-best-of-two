"""Open the microphone, play tone1.wav when speech starts, then tone2.wav after silence."""

import sys

import numpy as np

from .onset import OnsetDetector
from .settings import Settings, load_preset
from .voice import frame_rms, is_voiced, play_tone, play_tone2


def mic_frames(sample_rate: int, hop: int):
    import sounddevice as sd

    print("Listening on the default microphone. Ctrl+C to stop.")
    print("Stay quiet for a moment while the room noise is measured.")
    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        blocksize=hop,
    ) as stream:
        while True:
            data = stream.read(hop)[0]
            yield np.asarray(data, dtype=np.float32).reshape(-1)


def main(settings: Settings) -> None:
    hop = int(settings.sample_rate * settings.hop_s)
    frame_n = int(settings.sample_rate * settings.frame_s)
    calibrate_frames = int(round(settings.calibration_s / settings.hop_s))
    buffer = np.zeros(frame_n, dtype=np.float32)
    filled = 0
    levels: list[float] = []
    detector = OnsetDetector(
        settings.consecutive,
        settings.release_consecutive,
        settings.gap_frames,
    )
    ready = False
    count = 0
    listening_for_voice = True
    silence_s = 0.0
    busy_s = 0.0
    try:
        for block in mic_frames(settings.sample_rate, hop):
            buffer = np.roll(buffer, -hop)
            buffer[-hop:] = block
            filled += hop
            if filled < frame_n:
                continue
            level = frame_rms(buffer)
            if not ready:
                levels.append(level)
                if len(levels) < calibrate_frames:
                    continue
                noise = float(np.median(levels))
                level_floor = max(noise * settings.noise_multiplier, settings.min_level)
                ready = True
                print(f"Ready. Room level {noise:.4f}.")
                continue
            if busy_s > 0.0:
                busy_s = max(0.0, busy_s - settings.hop_s)
                continue
            voiced = is_voiced(buffer, settings.sample_rate, level_floor, settings)
            if listening_for_voice:
                if detector.update(voiced):
                    count += 1
                    print(f"[{count}] voice started")
                    busy_s = play_tone()
                    listening_for_voice = False
                    silence_s = 0.0
                continue
            if voiced:
                silence_s = 0.0
                continue
            silence_s += settings.hop_s
            if silence_s < settings.silence_s:
                continue
            print(f"[{count}] silence")
            busy_s = play_tone2()
            listening_for_voice = True
            silence_s = 0.0
            detector.reset()
    except KeyboardInterrupt:
        print("\nStopping...")


def settings_from_args(argv: list[str]) -> tuple[str, Settings]:
    if len(argv) == 1:
        return "built-in", Settings()
    if len(argv) == 2:
        return argv[1], load_preset(argv[1])
    print("Usage: python -m vad1 [preset]")
    raise SystemExit(2)


if __name__ == "__main__":
    try:
        preset_name, settings = settings_from_args(sys.argv)
    except (FileNotFoundError, ValueError) as exc:
        print(exc)
        raise SystemExit(1)
    print(f"Settings: {preset_name}")
    main(settings)
