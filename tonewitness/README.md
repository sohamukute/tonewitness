# Tonewitness

Tonewitness knows your own titles in any recording. It says which title is playing and at which place in it, also with little sound and much noise, and it stays silent when it is not sure. It runs on your own computer. No sound leaves it.

You bring the titles: films, adverts, songs, station jingles, lessons, a show. Tonewitness does not come with a music collection and does not name songs it was not given.

What was measured, and where it fails, is in the [paper](../paper/tonewitness.pdf).

## Seven questions

| Question | Command | Answer |
|---|---|---|
| Which title is this, and where in it are we? | `ask` | title, second, evidence |
| What played from when to when, and how loud was it? | `log` | a list, as CSV, JSON, Audacity labels, CUE sheet or SRT |
| Where does this take begin in the master, and how far off is its clock? | `sync` | place to about 0.1 ms, clock in millionths |
| Is this one of the titles, played faster or slower? | `speed` | title, exact speed |
| Which of my titles could be mixed up? | `check` | pairs of titles that sound alike somewhere, with the place |
| How far off is the clock of this recorder? | `clock` | millionths, for `--clock` in every later question |
| Is this title playing at this place? | `ask` with `--title` and `--at` | one place instead of a search: some milliseconds |

## First steps

You need Python (tested with 3.14) with numpy and scipy, ffmpeg, and gcc for the first start. The processor must know AVX2 (Intel since 2013, AMD since 2015). The page for the browser has no such need.

Make a small example that belongs to nobody else: a spoken film of two and a half minutes with subtitles, and three pieces of music.

```bash
python3 tonewitness/demo.py example
```

```bash
python3 tonewitness -c example/catalogue add example/film.wav --name "The Lamp" --subtitles example/film.vtt
```

```bash
python3 tonewitness -c example/catalogue add example/music-1.wav example/music-2.wav example/music-3.wav
```

```bash
python3 tonewitness -c example/catalogue ask some_recording.mp3
```

The answer is one line of JSON:

```json
{"title": "The Lamp", "at": 61.5078, "evidence": 3716.7, "over": 3693.2, "ppm": 0, "step": 1}
```

`at` is the second of the title at which the recording begins. It can be negative if the recording begins before the title does. `evidence` is in nats, `over` is what lies above the limit. The limit follows from the size of the catalogue and needs no setting. If nothing is sure enough the program says so and ends with exit code 3.

Where a take begins in a master recording:

```bash
python3 tonewitness sync master.wav take.wav
```

```json
{"take.wav": {"at": 12.34497, "ppm": 0, "evidence": 3614.1}}
```

That take was cut at 12.345 s, sent through a low-pass filter and an echo.

A piece of music that was played ten percent faster:

```json
{"title": "music-1", "speed": 1.1, "at": 19.999, "evidence": 3450.6, "over": 3418.1}
```

No two clocks run alike. Phones and sound cards differ from each other by a few to some ten millionths, and Tonewitness looks for up to 60 to each side by itself. Some recorders and wireless loudspeakers are worse; then much of the evidence is lost, and in loud noise titles are missed. For such a device measure it once, with a recording in which a title is clear, and give the number from then on:

```bash
python3 tonewitness -c example/catalogue clock some_recording.mp3
```

```bash
python3 tonewitness -c example/catalogue --clock 400 log long_recording.wav
```

Titles that hold the same sound can be mixed up: two adverts with one jingle, two songs built on one loop, a film and its trailer. The research also made music by computer that shares only a beat or a series of chords and still got a wrong name in 2 of 100 cases. So check a catalogue once before you rely on it. Every 30 s a piece of each title is asked while the title itself is left out:

```bash
python3 tonewitness -c example/catalogue check
```

**Reading the log.** `log` and the monitor write one entry for each play:

```json
{"title": "Spot 14", "start": 707.79, "end": 734.89, "seconds": 27.11, "begins_at": 0, "level": -0.7, "evidence": 3846.4, "windows": 6, "also": []}
```

`level` says how loud the title was at the microphone against everything else, in dB and weighted like the ear. It matters because the program hears titles that no customer could understand: 10 dB below the noise of a shop it misses hardly any. In published hearing tests with steady noise people understand half of the sentences at about -3 to -5 dB ([Nilsson and others 1994](https://doi.org/10.1121/1.408469), [Miles and others 2020](https://doi.org/10.1121/10.0000780)). Above 0 dB the number is too low, and where the sound goes through a compressor and a codec, as in most shops, it ends at about 5, however loud the title is: what they change in the title counts as "everything else". Many microphones work on the sound by themselves. One such path, put together by computer as it is used for calls, did little harm (attack A22 in the paper); others, above all those that were trained on speech, were not tried. So switch off noise suppression and automatic level where you can.

Several versions of one spot can be in the catalogue. The log follows all of them and decides at the end by the whole play. `also` names the others if they explain the play as well, for example because the sound stopped before the versions differ.

A title of three hours was taken in within a minute and needed 3 GB of memory while that was done. Shorter ones need less.

## Connecting it to other programs

**Web service.** Only Python's own library, no framework.

```bash
python3 tonewitness -c example/catalogue serve --port 8420 --listen mic
```

`--listen` takes `mic`, `mic:NAME`, a file, or the address of a radio stream. The page at http://127.0.0.1:8420/ shows what plays now and what has played.

| Address | What it does |
|---|---|
| `GET /api/titles` | the catalogue |
| `PUT /api/titles/NAME` | takes the sound file in the body into the catalogue |
| `DELETE /api/titles/NAME` | takes it out |
| `POST /api/ask` | which title is the sound file in the body |
| `POST /api/ask?title=NAME&at=SECOND` | a second opinion: is it this title, about from this second on |
| `POST /api/log?as=csv` | what played when in a long recording; also json, labels, cue, srt |
| `GET /api/now` | what plays now, and where in the title |
| `GET /api/plays` | everything the monitor has heard |
| `GET /api/events` | start, place and end as they happen (server-sent events) |

Without a token the service listens on its own computer only. For any other address set `TONEWITNESS_TOKEN` first; every call then needs `Authorization: Bearer TOKEN`. Put a proxy with https in front of it before it faces a network you do not control.

**A second opinion for another recogniser.** Any program that already proposes a title and a second can ask whether the sound really agrees. Only a quarter of a second to each side is tried, so no search is needed and the limit is about 14 nats instead of 24 or more. What this is worth in noise was read off stored answers (test F26: real phone recordings of 10 s with a crowd of voices as loud as the recording and 5, 10 and 15 dB louder, 100 each): at the right place the evidence was over this limit in 88, 82, 70 and 60 of them, and the complete search named 86, 77, 69 and 58. So the gain is the search that is saved, and only a little in noise:

```bash
python3 tonewitness -c example/catalogue ask some_recording.mp3 --title "The Lamp" --at 61.5
```

**Webhook.** `--webhook https://your.program/plays` sends each start and end as JSON. With `TONEWITNESS_SECRET` set, the header `X-Tonewitness-Signature` holds `sha256=` and the HMAC of the body. A message that nobody takes is sent again for a day. Checking it in Python:

```python
import hashlib, hmac
good = hmac.compare_digest(signature, "sha256=" + hmac.new(secret, body, hashlib.sha256).hexdigest())
```

**Timecode for lights and players.** `--timecode 192.168.1.255` sends Art-Net timecode, 25 frames a second, with the place in the title. Lighting desks that follow timecode then run in step with whatever is played in the room, without a cable to the player. When the sound stops the timecode runs on for up to 20 s, so that a quiet passage does not stop the lights. In the first seconds of a stream that starts late the time may be off.

**A page that listens by itself.** This writes a folder that can be put on any web space:

```bash
python3 tonewitness -c example/catalogue web site
```

The page asks for the microphone, finds the title within a few seconds, shows its subtitles in time and follows it. The search runs on the visitor's device. After the first visit it also works without a network. An hour of titles takes about 20 MB. A page that holds it in a frame gets messages:

```javascript
addEventListener("message", e => { if (e.data.tonewitness) console.log(e.data.tonewitness.what, e.data.tonewitness.title, e.data.tonewitness.at) })
```

Browsers only give the microphone to pages with https, or to http://localhost for a try.

**Assistants.** Tonewitness speaks the Model Context Protocol, so an assistant that knows this protocol can use six tools: identify, play_log, line_up, changed_speed, list_titles and add_title. It starts the program with:

```bash
python3 /path/to/tonewitness -c /path/to/catalogue mcp
```

**Editing programs.** `log --as labels` goes into Audacity by File, Import, Labels. `--as cue` gives the chapters of a mix or a concert. `--as srt` works in video editors.

## Safety

- Uploads are read by ffmpeg with a short list of sound formats. Playlists are not on it, because they could name other files on the computer.
- At most 512 MB for an upload, and only a few questions are worked on at the same time. The others wait.
- Names of titles never become names of files.
- CSV files cannot smuggle formulas into a spreadsheet.

These points are checked by `python3 tonewitness/test_product.py`, which breaks the product where a customer or an attacker would. `python3 tonewitness/test_core.py` checks that the engine for the browser gives the same evidence as the one for the computer.

## What is in the folder

| File | Content |
|---|---|
| `engine.py` | catalogue and the questions; search and judge are version 10 of the research, unchanged |
| `service.py`, `assistant.py`, `webpage.py`, `speed.py` | web service and monitor, assistant, page export, changed speed |
| `web/core.c` | the engine for browsers and small computers in one C file, 400 lines, no libraries |
| `web/index.html`, `web/desk.html` | the listening page, the page of the service |
| `demo.py`, `test_product.py`, `test_core.py` | example, tests |
| `pilot/` | a day in a real shop: what to do, a sheet to write on, and a script that compares the sheet with the log and says passed or failed |
