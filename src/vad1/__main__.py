"""Open the microphone, play tone1.wav when speech starts, then tone2.wav after silence."""

import numpy as np

from .onset import OnsetDetector
from .voice import frame_rms, is_voiced, play_tone, play_tone2

SAMPLE_RATE = 16000
FRAME_S = 0.040
HOP_S = 0.020
CALIBRATION_S = 0.5
# Three hops is about 60 ms, enough for a short word such as "okay".
CONSECUTIVE = 3
# 120 ms of no voice before the next word can count.
RELEASE_CONSECUTIVE = 6
# After tone1, this much speech-free audio plays tone2.
SILENCE_S = 3.0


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


def main() -> None:
    hop = int(SAMPLE_RATE * HOP_S)
    frame_n = int(SAMPLE_RATE * FRAME_S)
    calibrate_frames = int(round(CALIBRATION_S / HOP_S))
    buffer = np.zeros(frame_n, dtype=np.float32)
    filled = 0
    levels: list[float] = []
    detector = OnsetDetector(CONSECUTIVE, RELEASE_CONSECUTIVE)
    ready = False
    count = 0
    listening_for_voice = True
    silence_s = 0.0
    busy_s = 0.0
    try:
        for block in mic_frames(SAMPLE_RATE, hop):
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
                level_floor = max(noise * 3.0, 1e-4)
                ready = True
                print(f"Ready. Room level {noise:.4f}.")
                continue
            if busy_s > 0.0:
                busy_s = max(0.0, busy_s - HOP_S)
                continue
            voiced = is_voiced(buffer, SAMPLE_RATE, level_floor)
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
            silence_s += HOP_S
            if silence_s < SILENCE_S:
                continue
            print(f"[{count}] silence")
            busy_s = play_tone2()
            listening_for_voice = True
            silence_s = 0.0
            detector.reset()
    except KeyboardInterrupt:
        print("\nStopping...")


if __name__ == "__main__":
    main()
