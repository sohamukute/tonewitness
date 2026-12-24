"""Retrace v11: v10 with one more count in the judge. In attack A19 v9 named strangers: one song had nothing but the clicks of its beat above 2.4 kHz, and
a click fills every bin at once, in every song in the same way. So ten clicks that agree by luck looked like the agreement of hundreds of bins. v9 has a
guard against that (alike): it moves the recording against the song and sees how much the evidence spreads. But only one move in 32 puts beats on beats.
v11 works the number out instead: Bartlett's law, which v9 uses for sounds that come back in time, once more over the bins. Keys, search, first guess and
bar are those of v9 and v10, and the evidence can only get smaller.
    v11.ask(collection, recordings)          (importing this file gives v9 the new law)
usage: python3 v11.py            a check on made-up sound"""
import numpy as np
import v10
import v9

BLOCK = 25                                                     # bins looked at together, 800 Hz: with a few loud frames two single bins often agree by accident
v9_law, v9_alike = v9.law, v9.alike


def together(u, Y, s, w):
    """How many bins of each band say one thing because one hit fills them all. u, Y: recording and song, frames x bins; s: how much a bin counts. Two bins
    of unrelated sounds agree with each other by chance as far as they move together in the song and also in the recording, where the song is loud."""
    k = w // v9.W                                              # long frames have four times as many bins: every fourth
    Y, u, s = Y[:, ::k], u[:, ::k], s[::k]
    A = np.abs(Y)
    e = (A ** 2).sum(0) + 1e-9
    few = np.sqrt((A ** 4).sum(0)) / e
    few = np.minimum(np.outer(few, few), 0.9)                  # what a few loud frames give without any reason, to be taken off
    i = np.arange(0, len(s), BLOCK)
    n, both = np.diff(np.r_[i, len(s)]), 1.0
    for M in (Y, A * u):
        g = (v9.power(M.conj().T @ M) / np.outer(e, e) - few) / (1 - few)
        both = both * np.maximum(np.add.reduceat(np.add.reduceat(g, i, 0), i, 1) / np.outer(n, n), 0)
    both = np.repeat(np.repeat(both, n, 0), n, 1)
    np.fill_diagonal(both, 0)
    band = np.searchsorted(v9.EDGES, v9.bins(w)[2][::k], "right") - 1
    return 1.94 + k * np.bincount(band, s * (both @ s)) / (np.bincount(band, s ** 2) + 1e-9)


def law(way, drift):
    """v9's law, the bins that say one thing counted by the stricter of the two ways."""
    w, q, u, Y, _ = way
    if not q:
        u = u * np.exp(-2j * np.pi * v9.bins(w)[2] * drift * (np.arange(len(Y)) * w / 2 / v9.SR)[:, None]).astype(np.complex64)
    v9.alike = lambda g, s, w: np.maximum(v9_alike(g, s, w), together(u, Y, s, w))
    return v9_law(way, drift)


v9.law = law


def ask(collection, xs, not_in=None):
    return v9.ask(collection, xs, v10.Everywhere(), not_in)


def check():
    """Clicks on clicks are one thing, noise is as many things as it has bins. Two trains of clicks whose signs agree by luck: enough for a name in v9, not
    here. A song in three times as much noise: nothing is lost."""
    rng, f = np.random.default_rng(0), v9.bins(v9.W)[2]
    signs = rng.choice([-1, 1], 20)[:, None]
    noise = lambda: (rng.normal(size=(639, len(f))) + 1j * rng.normal(size=(639, len(f)))).astype(np.complex64)

    def clicks(at):
        S = 1e-3 * noise()
        S[::32] += signs * np.exp(-2j * np.pi * f * at)
        return S

    def both(x, y):
        u = (x / np.abs(x)).conj()
        way = v9.W, 0, u, y, v9.power((u * y).sum(0))
        return together(u, y, np.ones(len(f)), v9.W)[-1], v9_law(way, 0.0), law(way, 0.0)

    y = noise()
    a, b, c, d = both(clicks(.01), clicks(.02)), both(noise(), clicks(.02)), both(noise(), y), both(y + 3 * noise(), y)
    for name, r in zip(("clicks on clicks", "noise on clicks", "noise on noise", "song in noise"), (a, b, c, d)):
        print(f"{name:<16}  bins of the highest band that say one thing: {r[0]:5.1f}; nats in v9 {r[1]:6.1f}, here {r[2]:6.1f}")
    assert a[0] > 200 and max(b[0], c[0], d[0]) < 8 and a[1] > 28 > 15 > a[2] and max(b[2], c[2]) < 5 and d[2] > .95 * d[1] > 28


if __name__ == "__main__":
    check()
