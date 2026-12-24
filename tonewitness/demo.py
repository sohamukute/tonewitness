"""A small catalogue that belongs to nobody else: a three minute audio film, spoken by espeak-ng over made-up music, with its subtitles, and three made-up pieces of music.
usage: python3 tonewitness/demo.py FOLDER       writes film.wav, film.vtt, music-1.wav to music-3.wav"""
import subprocess, sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile

SR = 32000
TEXT = """The harbour is quiet tonight.
A single lamp still burns above the boat house.
Mira has kept it lit for eleven years.
She counts the waves between two turns of the light.
Seven, when the wind comes from the west.
Nine, when it comes from the open sea.
Tonight she counts to twelve, and stops.
Something out there is holding back the water.
She takes the old brass key from its hook.
The stairs know her steps better than she does.
At the top, the glass is warm.
Far out, a second light answers hers.
Once. Twice. Then nothing.
She turns the lamp by hand, a quarter of a circle.
The second light turns with it.
It is not a ship, she says aloud.
It is the other shore, and it has been waiting.
She writes the time in the book. Four minutes past two.
Under it she writes one word.
Coming."""


def note(f, d, rng, bright):
    t = np.arange(int(d * SR)) / SR; return sum(np.sin(2 * np.pi * f * h * (1 + 2e-4 * h) * t + rng.uniform(0, 6.3)) / h ** bright * np.exp(-t * (1.2 + .8 * h) / d) for h in range(1, 13) if f * h < 13000) * np.minimum(1, t / .008) * np.minimum(1, (d - t) / .05)


def music(seconds, seed):
    """Chords, a wandering tune, a soft beat: never twice the same bar."""
    rng, y = np.random.default_rng(seed), np.zeros(int((seconds + 8) * SR)); beat, root, t = 60 / rng.uniform(66, 118), 110 * 2 ** (rng.integers(0, 12) / 12), 0.0; scale = [0, 2, 3, 5, 7, 8, 10] if rng.random() < .5 else [0, 2, 4, 5, 7, 9, 11]
    def put(at, x, g): i = max(0, int(at * SR)); y[i:i + len(x)] += g * x[:max(0, len(y) - i)]
    pitch = lambda k: root * 2 ** (k // 7 + scale[k % 7] / 12)
    while t < seconds:
        c = int(rng.integers(0, 7)); [put(t + rng.uniform(0, .02), note(pitch(c + k), 4 * beat, rng, 1.6), .16) for k in (0, 2, 4)]; k = c + 14
        for b in np.arange(0, 4, .5):
            if rng.random() < .7: k += int(rng.integers(-2, 3)); put(t + b * beat + rng.normal() * .006, note(pitch(k), rng.uniform(.4, 1.4), rng, 1.1), rng.uniform(.08, .2))
            if rng.random() < .6: n = rng.normal(size=int(.09 * SR)); put(t + b * beat, n * np.exp(-np.arange(len(n)) / SR * rng.uniform(40, 90)), rng.uniform(.02, .06))
        t += 4 * beat
    y = y[:int(seconds * SR)]; return y / np.abs(y).max()


def spoken(line):
    b = subprocess.run(["espeak-ng", "-v", "en-gb", "-s", "128", "-p", "38", "--stdout", line], capture_output=True, check=True).stdout; y = np.frombuffer(b[44:], np.int16) / 32768; n = len(y) * SR // 22050; return np.interp(np.arange(n) * 22050 / SR, np.arange(len(y)), y)


def film():
    rng, at, said, cues = np.random.default_rng(1), 6.0, [], []
    for line in TEXT.split("\n"): y = spoken(line); said.append((at, y)); cues.append((at, at + len(y) / SR + .6, line)); at += len(y) / SR + rng.uniform(2.5, 5.5)
    y = music(at + 6, 9) * .22; [np.add.at(y, slice(int(a * SR), int(a * SR) + len(s)), s * .8) for a, s in said]; return y / np.abs(y).max() * .8, cues


def write(folder):
    from engine import clock
    d = Path(folder); d.mkdir(parents=True, exist_ok=True); y, cues = film(); wavfile.write(d / "film.wav", SR, (y * 32767).astype(np.int16)); (d / "film.vtt").write_text("WEBVTT\n\n" + "\n".join(f"{clock(a)} --> {clock(z)}\n{l}\n" for a, z, l in cues))
    for i in (1, 2, 3): wavfile.write(d / f"music-{i}.wav", SR, (music(95 + 20 * i, 100 + i) * .7 * 32767).astype(np.int16))
    return len(y) / SR


if __name__ == "__main__": print(f"film of {write(sys.argv[1]):.0f} s and three pieces of music in {sys.argv[1]}")
