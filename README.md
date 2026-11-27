# UkeTabPro

Turn a ukulele video, an audio file or a YouTube link into a playable **tab with rhythm**: stems, beams,
ties and rests under the fret numbers, chord names, strum arrows and tremolo marks.

Runs on **Windows and Linux**. Works fully offline without any AI; an optional **AI review** step (Claude,
with your own Anthropic API key) cleans up the transcription and adds sections and repeat signs.

## What you get

For every song, in the output folder:

| File | What it is |
|---|---|
| `Song.pdf` | Engraved tab with full rhythm notation (needs LilyPond, see below) |
| `Song.musicxml` | Open in MuseScore, TuxGuitar, Guitar Pro, ... to listen, edit or re-arrange |
| `Song.txt` | Plain-text tab with chords and beat counts |
| `Song.json` | All data (notes, strings, frets, chords, timing) for scripts |
| `Song.ly` | LilyPond source of the PDF |

## Install

Python 3.10 or newer:

```bash
pip install git+https://github.com/Xinon232/uketabpro
```

On Linux the window needs tkinter (`sudo apt install python3-tk` on Debian/Ubuntu). FFmpeg is bundled;
nothing else is required. For PDF output, install LilyPond once:

```bash
uketabpro setup-lilypond
```

(or click **Get LilyPond** in the window, or install it from [lilypond.org](https://lilypond.org/download.html)).

Standalone builds that need no Python are produced by the CI workflow (see *Building*).

## Use it

### Window

```bash
uketabpro
```

Paste a YouTube link or pick a video/audio file, choose where to save, click **Make tab**.

To use the AI review: tick **Turn on AI review**, paste your Anthropic API key (from
console.anthropic.com → API keys) and click **Save key**. The key is stored in Windows Credential Manager
or the Linux keyring (Secret Service/KWallet); if neither is available it goes into the settings file in
your user config folder. You can also set the `ANTHROPIC_API_KEY` environment variable instead.

### Command line

```bash
uketabpro tab "https://youtu.be/..."            # YouTube link
uketabpro tab song.mp4 -o tabs/                  # local video or audio (mp4, mkv, mov, mp3, wav, ...)
uketabpro tab song.mp4 --title "Ohne Dich" --start 12 --end 95
uketabpro tab song.mp3 --instrument ukulele-lowg --beats 3   # force 3/4 (default: detected)
uketabpro tab song.mp4 --tempo 70                # if the tempo comes out doubled or halved
uketabpro tab song.mp4 --no-llm                  # force offline mode
```

AI review settings:

```bash
uketabpro key set            # paste the key (hidden input), turns AI review on
uketabpro llm on|off         # switch AI review on or off
uketabpro llm --model claude-sonnet-5-5 --effort medium
uketabpro key show | clear
```

Other:

```bash
uketabpro doctor             # check the installation
uketabpro config             # show settings; `uketabpro config sensitivity 0.6` to change one
```

Tunings: `ukulele` (G C E A, high G, default), `ukulele-lowg`, `baritone` (D G B E).

## How it works

1. **Audio**: the file is decoded with FFmpeg; YouTube links are downloaded with yt-dlp (audio only).
2. **Notes**: Spotify's Basic Pitch model (bundled, runs on CPU with ONNX Runtime) detects every note,
   including several at once.
3. **Rhythm**: the tempo comes from the spacing of the detected notes (the shortest regular note value),
   and a beat tracker with that tempo fixed builds an 8th-note grid. Bar lines are placed by dynamic
   programming over chord changes, accents and bass notes; bars one 8th longer/shorter are allowed (with a
   penalty), so a beat-tracking slip does not shift every following bar line. 3/4 vs 4/4 is chosen by
   which bar lines fit the music better. Notes are snapped to 16ths.
4. **Clean-up**: octave overtones (an upper octave clearly quieter than its fundamental), duplicates and
   quiet ghost notes are removed; at most one note per string.
5. **Techniques**: tremolo passages (4+ bars of notes re-picked faster than the 16th grid, with the same
   note repeating) are rewritten as held melody notes with a *trem.* line; strummed bars get strum arrows;
   the loudest chord hits get accents.
6. **Chords and key**: chroma templates with a key-aware preference for chords that fit the song; the key
   is checked against the chords (do they fit, does the piece start and end on the home chord).
7. **Fingering**: every way to place each chord/note on the strings is scored (stretch, position,
   open strings) and a Viterbi search picks the sequence that moves the hand least.
8. **AI review (optional)**: the notes and chords are sent to Claude as JSON. It returns corrected bars,
   sections (Intro/Verse/...), repeats and a clean title. **Every corrected bar is checked against the
   recording**: a change is only kept if the bar still matches the audio at least as well as before.
   Requests use Claude Opus 5.5 by default, with structured JSON output and the server-side refusal
   fallback enabled.
9. **Output**: LilyPond PDF, MusicXML, text and JSON.

Without the AI step, repeat signs are only used for passages that are played nearly identically.

## Limits

- Best on solo ukulele recordings. Singing, other instruments or heavy effects reduce accuracy.
- Slow songs with many 16th notes and fast songs with 8th notes can look identical to a computer
  (for example 67 BPM vs 134 BPM). If the tab has twice or half the expected number of bars, set the
  tempo (field in the window, or `--tempo`).
- Chord names come from the notes that sound, so a melody note on top of a chord can produce names like
  Dsus4 where an arranger would write G. The AI review usually fixes these.
- Only 3/4 and 4/4 are detected automatically; set other time signatures with `--beats`. Bars that
  change time signature in the middle of a song (a single 2/4 bar) are not detected.
- Fingering is chosen for playability, not read from the video; the player may use different positions.
- Strum direction is inferred from the rhythm (down on the beat, up between), not measured.
- Expect to touch up the result: the MusicXML file opens in MuseScore for quick edits.
- YouTube sometimes blocks downloads from servers or VPNs ("confirm you're not a bot"); download the
  video in your browser and open the file instead.
- The AI review sends the transcribed notes (not the audio) to the Anthropic API and is billed to your key.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The tests include an end-to-end run on a synthesized plucked-string recording and LLM tests with a fake
API client (no key or network needed).

## Building standalone apps

```bash
pip install . pyinstaller
python scripts/build_app.py        # result: dist/UkeTabPro/
```

Run it on the system you are building for (Windows builds on Windows, Linux on Linux). The GitHub
Actions workflow in `.github/workflows/ci.yml` runs the tests on both systems on every push. The
standalone apps (several hundred MB each) are built and uploaded when you start the workflow by hand
(Actions → CI → Run workflow) or push a version tag such as `v0.2.0`.

## Credits

Note detection uses Spotify's [Basic Pitch](https://github.com/spotify/basic-pitch) (Apache 2.0);
see `THIRD_PARTY_NOTICES.md`.
