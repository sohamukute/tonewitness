# A day in a real shop

So far no shop has been visited. The shop test of 25 December 2026 used real adverts, real shop sound and measured shop rooms, but put them together in a computer (test F37 in the [paper](../../paper/tonewitness.pdf)). This folder is for the test that is still missing. One person can do it in half a day.

## Before you go

1. **Ask.** The shop has to agree in writing; [letter.docx](letter.docx) is one page to fill in, with a text for the sign at the door. A microphone in a public room can hear people talk, and in some countries recording them without their consent is a crime. The way described here stores no sound: the program listens, keeps the last three minutes at most in memory and writes down titles, times and loudness only. Ask a lawyer or the data protection officer whether a sign at the door is enough where you are.
2. **Bring** a laptop with the program, a USB microphone with a cable of 3 m, the spots of the campaign as files, printed copies of the table below, and a watch set to the laptop's clock.
3. **Take the spots in** and see whether two of them can be mixed up:

```bash
python3 tonewitness -c spots add campaign/*.mp3
python3 tonewitness -c spots check --every 5
```

## In the shop

4. **Place the microphone** 2 to 4 m from a loudspeaker, on a shelf, away from fridges and tills. It must stand where a customer would hear the spot. Switch off noise suppression, echo cancellation and automatic level in the sound settings of the laptop and of the microphone. One such path, put together by computer, did little harm (attack A22 in the paper), but nobody has tried yours.
5. **Try it.** Record ten seconds while a spot plays and ask once. `clock` says by how many millionths the clocks of player and microphone differ; if it is more than 20, start the program with `--clock N`. The letter promises that no sound is stored, so the ten seconds go to `/dev/shm`, a folder in the laptop's memory, and are deleted at once.

```bash
ffmpeg -f pulse -i default -t 10 /dev/shm/try.wav
python3 tonewitness -c spots clock /dev/shm/try.wav
rm /dev/shm/try.wav
```

6. **Start the program.** Its page at http://localhost:8420 shows what it hears. Do not look at it while you write.

```bash
python3 tonewitness -c spots serve --listen mic
```

7. **Write down** every spot from the campaign, on paper or straight into `sheet.csv`: the title, when it began by the watch, and how you heard it from where the microphone stands:
   - `clear`: you understood the words
   - `faint`: you noticed that something played, but not the words
   - `no`: the shop's player says it played, and you heard nothing

   Go on until 60 plays were clear. Choose hours with few and with many customers.
8. **Turn the shop's loudspeakers off for one hour** while the player goes on. The program must write down nothing. Then stop it with Ctrl+C and wait until it has ended: a spot that is still playing is written down too, and that takes a few seconds.

## Afterwards

9. **Count:**

```bash
python3 tonewitness/pilot/compare.py sheet.csv spots/plays.jsonl
```

The script says passed, failed or not enough. Passed means: at least 95% of the clear plays were logged exactly once, and nothing was logged that nobody heard. These limits stand in the script. Do not change them after you have seen the numbers. If all 60 of 60 are found, the true share is at least 95.1% with 95% confidence. The script also shows how loud the program heard the clear and the faint plays. Where the two groups part is the loudness from which on people in this shop understand a spot, and that is the number to agree on with an advertiser.

10. **Keep** the sheet, `plays.jsonl` and a note on the shop, the microphone and the distance to the loudspeaker. A failed day is worth as much as a passed one: send both with the offer.
