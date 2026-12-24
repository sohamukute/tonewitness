"""v2 pairing rule, on the pairing errors the C12 audits found and on pairs they confirmed."""
import csv
import math
from pathlib import Path

from speed_ratios import figures, v2_pair

CASES = [  # (edited title, original title, original artist, kept by v2)
    ("Girls Like You (Sped Up Version)", "Girls Like You (Switching Vocals)", "A", False),
    ("Cupid - Twin Ver. (Slowed Down Version)", "Cupid", "A", False),
    ("Cupid - Twin Ver. (FIFTY FIFTY) [Sped Up Version]", "Cupid", "A", False),
    ("MTG - VINGANÇA (Slowed + Reverb)", "MTG - VIAGEM CÓSMICA", "A", False),
    ("Black Out Days (Future Islands Remix (Slowed))", "Black Out Days", "A", False),
    ("Faded (Slowed Remix)", "Faded", "A", False),
    ("Never Let Go (Of Me) [Slowed Extended Version]", "Never Let Go (Of Me)", "A", False),
    ("Alone, Pt. II (Sped up Remix)", "Alone, Pt. II", "A", False),
    ("Sex, Drugs, Etc. (Sped Up Version)", "Sex, Drugs, Etc. (Stripped Down)", "A", False),
    ("Bad Liar (Sped Up Version)", "Bad Liar", "Fly By Nightcore", False),
    ("Novacaine (Sad Song) [speed up]", "Novacaine (Sad Song)", "moody, Shiloh Dynasty & sped up nightcore", False),
    ("Don't Talk to Me (feat. Lycia Faith) [Sped-Up Version]", "Don't Talk To Me (feat. Lycia Faith)", "A", True),
    ("Perfect Strangers (feat. JP Cooper) [Sped Up Version]", "Perfect Strangers (feat. JP Cooper)", "A", True),
    ("Sex, Drugs, Etc. (Sped Up Version)", "Sex, Drugs, Etc.", "A", True),
    ("Отключаю телефон (Slowed)", "Отключаю телефон", "A", True),
    ("Kiss Me (Super Sped Up)", "Kiss Me", "A", True),
    ("tell me what it is (sped up nightcore)", "tell me what it is", "A", True),
    ("MONTAGEM SORTILÉGIO (Sped Up)", "MONTAGEM SORTILÉGIO", "A", True),
    ("Sweater Weather - Sped Up", "Sweater Weather", "A", True),
]


def test_v2_pairing_cases():
    for edited, original, artist, want in CASES:
        keep, why = v2_pair({"trackName": edited, "trackTimeMillis": 180_000},
                            [{"trackName": original, "artistName": artist, "trackTimeMillis": 200_000}])
        assert bool(keep) == want, (edited, original, why)


def test_originals_must_agree_in_length():
    t = {"trackName": "Song (Sped Up)", "trackTimeMillis": 180_000}
    same = [{"trackName": "Song", "artistName": "A", "trackTimeMillis": ms} for ms in (200_000, 202_000)]
    apart = [{"trackName": "Song", "artistName": "A", "trackTimeMillis": ms} for ms in (200_000, 230_000)]
    assert v2_pair(t, same)[0] and v2_pair(t, apart) == ([], "lengths differ")


def test_figures_reproduce_the_brief_on_v1(capsys):
    rows = [{**r, "alpha": float(r["alpha"])} for r in csv.DictReader(open(Path(__file__).with_name("speed_ratios.csv")))]
    figures("v1", rows)
    text = capsys.readouterr().out
    assert "199 pairs from 150 artists, 180 sped up, 19 slowed; 7 inside ±2% (96.5% outside), 185 beyond 5%" in text
    assert "median x1.135, half x1.100 to x1.201, 90% x1.002 to x1.394" in text
    assert "faster by over 5% 91%, over 10% 72%; 2 semitones or more 58%" in text  # the brief's 93% and 77% used |speed - 1|
    assert "21% on a 5% step, 23% on a whole semitone, 0 on both" in text
    assert "slowed: median x0.833, 0 inside ±2%" in text
    assert math.isclose(12 * math.log2(1.122), 2, abs_tol=0.01)  # the brief's two-semitone preset
