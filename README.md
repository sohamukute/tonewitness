# Tonewitness

**Naming a song from a bad phone recording by the phase of its sound.**

Soham Kute, independent researcher | GitHub: [@sohamukute](https://github.com/sohamukute)

A phone can name a song from a few seconds of sound, but in loud places this often fails. Almost all known systems compare how loud the tones are and throw their phase away, because a room is said to destroy it. This project asks whether that is true. The answer is no: a room turns each tone by one fixed angle, and that angle can be taken out.

![Arrows of one band put head to tail: at the right place of the song they walk away in one direction, at wrong places they wander around the start](paper/figures/arrows.png)

This is one narrow band of a real phone recording of 10 s. For each short moment the phase of the recording is compared with the phase of the song, and the difference is drawn as a small arrow. The arrows are put head to tail. At the right place of the right song they walk away in one direction (blue), at 20 wrong places they wander around the start (grey). Only 7% of the sound in this band belongs to the song, and the direction is still clear. The program adds up 402 such bands.

| Read | What it is |
|---|---|
| [Paper (PDF)](paper/tonewitness.pdf), [LaTeX source](paper/tonewitness.tex) | method, all tests with their limits, failures and sources, 12 pages |
| [Slides (PowerPoint)](slides/tonewitness.pptx) | a talk of 18 slides with speaker notes |

## Results

"Right" means that the right song comes first. Version 10 is the one to use.

| Test | Tonewitness v10 | To compare |
|---|---|---|
| Real phone recordings (SD-RR), 711 recordings of 237 songs that the program never learned from, 10 s | **100%** | best published system 84.6% (on all 1,488 recordings) |
| One recording of each of these songs, only the first 2 s | **97.9%** | old pair hash 19.0% |
| The same with the first 1 s | **90.3%** | old pair hash 8.4% |
| A crowd of voices 5 dB louder than the recording | **92%** | version 9: 43% |
| Athens recordings, noise near the microphone, 2 s | **97.5%** | old pair hash 64.1% among the same songs |
| Adverts in shops, put together by computer, down to 10 dB below the shop's noise | **173 of 173** plays logged once | no real shop was visited |

![Right song first with 10 s of SD-RR: Tonewitness v10 100%, best published system 84.6%](paper/figures/systems.png)

Blue is this project, grey is everything else. Versions 8 to 10 were asked about the 711 recordings that were kept closed, all others about all 1,488.

### What failed

- **London recordings:** 85.9% right, the limit was 95%. Recordings that begin before the song does were missed. With silence in front of every song it is 96.7%, but on the same recordings that had shown the fault.
- **Songs built to be confused:** version 9 gave 15 of 800 made-up songs a wrong name, 1 was allowed. Version 11 was built against that and gave 16 of 800. Still open.
- **Crowd:** version 9 was right in 53% where the limit was 85%. Version 10 is the repair.
- **Short and easy cases:** with 10 s and little noise an old pair hash is as good. The same holds for adverts that are no more than 5 dB quieter than the shop.
- **Walking and walls** (computed): 7 of 16 and 5 of 16 songs named.
- Real bars, concerts, moving phones and more than 86 hours of music were not tested. Nobody else has repeated the tests yet.

## How it works

1. **Keys.** Steps of the phase in narrow bands, rounded to a quarter turn, point to a few places in the songs.
2. **Judge.** At these places one free complex number for each of 402 bands takes out loudspeaker, room and phone. What is left is agreement or chance.
3. **Limit.** A song is named only if the evidence is above a limit. The limit follows from the number of places searched and was not fitted to any recording.
4. **Everywhere.** If nothing is sure, the same question is asked at every place of every song with Fourier transforms. This is what version 10 added.

## Try it

Needs Python (tested with 3.14), ffmpeg, gcc and a processor with AVX2.

```bash
pip install numpy scipy
```

A check on made-up sound, a few seconds:

```bash
python3 versions/v10.py
```

The program for daily use, first with an example that it makes itself:

```bash
python3 tonewitness/demo.py example
```

```bash
python3 tonewitness -c example/catalogue add example/film.wav example/music-1.wav example/music-2.wav
```

```bash
python3 tonewitness -c example/catalogue ask example/music-1.wav
```

It can also write a log of what played when, line up takes with a master, run as a web service and listen in a web page. All commands are in [tonewitness/README.md](tonewitness/README.md).

## Folders

| Folder | Content |
|---|---|
| [`versions/`](versions) | the fingerprint programs, versions 1 to 11. `v10.py` is the one to use |
| [`tonewitness/`](tonewitness) | the program for other people, its tests, and a kit for a day in a real shop |
| [`tests/`](tests) | one script for each test, attack and closer look. The first lines say what it does |
| [`results/`](results) | the stored answers from which the numbers are worked out |
| [`paper/`](paper), [`slides/`](slides) | the paper and the talk |
| [`data/`](data) | empty, with a list of where the songs and recordings come from |

Most tests print their result again from the stored answers, for example `python3 tests/v10_bench.py show ask closed 10 5 3 2 1`. For that the songs of the set have to be in `data/`.

## How I worked

1. Write down the question and the limits for green and red.
2. Freeze the program and note its SHA-256.
3. Ask the test recordings once.
4. Write down the result, red ones first, and look for the cause.
5. Try to break every green result.

37 tests (F1 to F37) and 22 attacks (A1 to A22) went this way. The numbers are also used in the scripts and in the paper.

| Version | Idea | Outcome |
|---|---|---|
| 1, 2 | certificates with a mathematical guarantee | red: 12 wrong names in 6,250 questions |
| 3 to 6 | one search for sped-up, slowed and shifted songs | good on own tests, two versions repaired |
| 7 | the same through a real phone | red: 60.0% on SD-RR |
| 8 | no keys, every peak that survives is weighed | green: 95.8% on songs it had not seen |
| 9 | only the phase, one free number for each band | green: 99.4%, but red in a crowd |
| 10 | asks the phase at every place of every song | green: 92% in the crowd |
| 11 | a click that fills all bands counts once | red: 16 of 800 wrong names |

The project was called Retrace until 24 December 2026, and the older programs keep that name. The repository was put together on 25 December 2026. Its commits follow the order of the work, their dates do not.

## With respect to Avery Li-Chun Wang

In 2003 Avery Li-Chun Wang published [An Industrial-Strength Audio Search Algorithm](https://doi.org/10.5281/zenodo.1416340), the method behind Shazam: keep only the peaks that survive the noise, join them in pairs, and look the pairs up in a table. It finds one song among more than a million from a short phone recording, and for me everything began there. Versions 1 to 8 of this project work with such peaks, and the pair hash in the table above is my own copy of that method. With ten seconds and little noise it is still as good as anything I built. Thank you.

## Data

The songs and recordings are not in this repository, because their licences do not allow passing them on. All of them were published by others and can be downloaded: SD-RR from Zenodo, the Free Music Archive clips from the FMA dataset, and the London, Athens, room, noise and shop sets. Which set goes into which folder is written in [data/README.md](data/README.md). Large caches are left out too, the scripts make them again.

## Licence

[Tonewitness No-AI License 1.0](LICENSE). People may use, change, share and sell the work free of charge if they keep the notice. AI companies may not use it at all, and nobody may use it to train an AI model. It is my own variant of the [MITNC-1.0](https://github.com/the-shop/mitnc) licence, not the official text, and it is not an open source licence in the sense of the OSI. The songs and recordings of others keep their own licences.

Questions, errors, or an idea for a test in a real shop, bar or concert: please open an issue here.
