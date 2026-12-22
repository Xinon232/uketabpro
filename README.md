# UkeTabPro

**Tab what a ukulele plays, or turn any song into a ukulele arrangement.**

- **Ukulele recording:** someone plays the ukulele; you get a tab of exactly what they play.
- **Any music:** a band, piano or singer; you get a new ukulele version of the song (tune + chords, in an easy key).

Turn a ukulele video, an audio file or a YouTube link into a playable **tab with rhythm**: stems, beams,
ties and rests under the fret numbers, chord names, strum arrows and tremolo marks.

It also **arranges any other music for ukulele** (a band, a piano, a singer): it finds the tune and the
chords, keeps the song's key and writes a fingerstyle arrangement (tune on top
of a picked accompaniment), a simple chord-melody, the melody alone, or chords with strumming.

Runs on **Windows, Linux and macOS** (Apple Silicon), completely offline (only YouTube links need the internet). No account,
no API key, nothing is uploaded anywhere.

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

Standalone builds that need no Python are produced by the CI workflow (see *Building*). The macOS app is not
signed by Apple: the first time, right-click **UkeTabPro.app → Open** (or run
`xattr -dr com.apple.quarantine UkeTabPro.app`).

## Use it

### Window

```bash
uketabpro
```

Paste a YouTube link or pick a video/audio file, choose where to save, click **Make tab**.

The window shows only the main choices: *Ukulele recording* or *Any music*, the ukulele tuning and the
difficulty. Everything else (arrangement style, beats per bar, note sensitivity, title, tempo, the clean-up
switches and the Any music extras) is in **Settings...**, in three tabs, with **Reset to defaults**.

While a song is being worked on, the button says **Cancel**; it stops after the current step. **Open folder** shows
the folder with your tabs.

**Settings... > General > Show hidden files when browsing** (off by default) also lists hidden files and folders in
the file windows. On Linux the file window has the same switch. On Windows, *off* means "as set in Windows
Explorer". On macOS the system decides: press Cmd+Shift+. in the file window.

**What is in the recording?** (always starts at *Ukulele recording*)

| Choice | What you get |
|---|---|
| Ukulele recording | A transcription: exactly what the ukulele in the recording plays. |
| Any music | An arrangement for ukulele of a song played by other instruments or sung. Pick the style: **Fingerstyle** (default: the tune on top of a picked accompaniment - see below), **Chord-melody (simple)** (the tune with a chord shape on beat 1 and at chord changes), **Melody only**, or **Chords + strumming** (chord shapes with a strum pattern from the song's rhythm). The arrangement always stays in the song's key, so you can play along with the recording (only the tune's octave is chosen to fit the fretboard). |

**Fingerstyle** arranges the way ukulele arrangers do: the tune is always the top note; a thumb bass goes under
melody notes on the beat and the full chord under beat 1; while the tune holds a note the fingers keep picking
chord notes underneath (a ukulele can't sustain like a voice); when the singer rests the whole chord is picked,
with a short run up the chord at the end of a phrase; intros and gaps are filled instead of left empty. The
picking pattern fits the song: flowing arpeggios for ballads, alternating thumb for medium tempos, pinches for
fast songs, bass-chord-chord for waltzes. Every note comes from one hand position (at most 3 frets wide),
low positions are preferred, and whole phrases of the tune are moved by octaves so there is room for the
accompaniment under them.

Like a human arranger, it also changes the texture with the song's sections (from the recording's loudness):
quiet parts get held chords under the tune, normal parts the picking pattern, the loudest parts strummed
chords with the tune on top (with chucks on 2 and 4 when the drums play a backbeat). Quick steps of the tune
on one string become hammer-ons (H), pull-offs (P) or slides, long tune notes get a 3rd or 6th underneath, and
chord changes after a pause get a short walk-up run into the new bass note.

**Extras for Any music** (switches in **Settings... > Any music extras** and on the command line; the preset is recommended).
*Difficulty* (Easy / Medium / Advanced, default Medium) decides how much of the switched-on extras goes in:
how often fills come and how long they are, how many hammer-ons/pull-offs, how many bass notes, whether
long notes get tremolo. Easy also leaves out double stops and walk-ups.

| Switch | Default | What it does |
|---|---|---|
| Ending | on | One more bar with the home chord: held (Easy), rolled (Medium), rolled and then harmonics at fret 12 when they fit the chord (C6 / Am7 on gCEA), otherwise tremolo (Advanced). |
| Swing patterns | on | Swung songs get picking with a note on every off-beat and down-up shuffle strumming, so the long-short feel is heard. |
| Fills between phrases | on | When the singer rests: a scale run into the next tune note, an echo of the last tune notes, or a rolled chord, changing from fill to fill. Easy: rolled chords only, now and then. Brooklyn Baby, 153 bars: 10 fills on Easy, 19 on Medium, 27 on Advanced. |
| Campanella runs (high G) | on | Fill runs are fingered so each note is on another string than the one before and they ring into each other, like a harp (the classic re-entrant ukulele sound). Only with the High G tuning. |
| Bass line (low G) | on | The low G string plays the bass of the recording (84% of the beats in Brooklyn Baby; the chord root where the bass is unclear): beat 1 (Easy), beats 1 and 3 (Medium) or every beat (Advanced). Only with the Low G tuning. |
| Expression marks | on | "let ring" where picked sections start, an accent on the highest note of each phrase, tremolo on long tune notes in slow songs (Advanced). |
| Vary repeated parts | off | Music heard before is played with another picking pattern the 2nd time and fuller from the 3rd time. Fewer passages can then be written with repeat signs. |
| Intro riff (experimental) | off | Stretches of 2+ bars without singing follow the top line of the instruments when it clearly stands out and moves. |
| Richer chords (experimental) | off | sus4 (resolving to major), add9 and maj7 only where the accompaniment clearly sounds that note. |
| Plan hand positions | on | Fingerings are chosen for whole phrases at once, so the hand stays in one place instead of bouncing between fret 1 and fret 8. |
| Free the hand at leaps | on | Next to a fast jump up or down the neck, the pressed chord notes are left out (the tune and open strings stay), so the hand has time to move. |
| Easy: first position | on | On Easy, whole phrases are moved an octave where that puts them in frets 0-5; single notes are never moved alone, so the tune keeps its shape. |
| Low bass only (low G) | on | Bass notes on the low G string only use frets 0-4; C, C# and D go on the C string instead. |
| Split repeated sung notes | on | A note sung twice in a row is written twice, even when the singer joins the two without a gap. |

In test songs with drums, bass, piano and a sung melody (4 songs, 4 keys, 3/4 and 4/4) the chords came out
right in 60 of 60 bars, and 79-100% of the melody notes were found (the rest are mostly repeated notes
that run together). Real band recordings with loud guitars, backing vocals or effects will be less accurate.

**Tuning:** choose *High G* (gCEA, re-entrant: the G string is higher than the C string), *Low G* (GCEA) or
*Baritone* (DGBE) in the window. The app never guesses the tuning from the recording; the choice decides which
strings and frets the tab uses, in both modes (for "Any music" a low G string gives the arrangement deeper bass notes).

**Swing:** when 8th notes are played long-short (as in the Addams Family theme), the tab says *Swing* next to the
tempo and the notes are written as straight 8ths (the usual way to write swung music); MusicXML files carry the swing
ratio, so notation programs play them back swung.

**Automatic clean-up** (switches in **Settings... > Clean-up**; the preset is recommended):

| Switch | Default | What it does |
|---|---|---|
| Use repeat signs | on | Passages played (nearly) the same several times in a row are written once with repeat signs. |
| Fix notes using repeated parts | on | Compares every repetition of a passage: quiet notes that only some repetitions have are removed as detection errors, notes most repetitions have but one missed are added back when the audio shows them. |
| Chucks and knocks | on | Muted strums ("chucks") are written as an X on every string, taps on the body as "knock". Found 15 of 17 chucks in a published Addams Family tab, and none in songs without them. |
| Hammer-ons and pull-offs | on | Notes sounded by the fretting hand alone (a much weaker attack than a picked note, right after a note 1-4 semitones away on the same string) are written H / P and slurred. Found 12 of 15 in an Addams Family cover; 2 false marks in a 69-bar strummed and picked Hey Jude. |
| Tidy video titles | on | "Hey Jude (Beatles Ukulele Cover)" becomes "Hey Jude (Beatles)". |
| Mark sections (experimental) | off | Labels sections A, B, C... with playing hints (fingerpicked / strummed / tremolo). Useful, but the boundaries are not always where a musician would put them. |

### Command line

```bash
uketabpro tab "https://youtu.be/..."            # YouTube link
uketabpro tab song.mp4 -o tabs/                  # local video or audio (mp4, mkv, mov, mp3, wav, ...)
uketabpro tab song.mp4 --title "Ohne Dich" --start 12 --end 95
uketabpro tab song.mp3 --instrument ukulele-lowg --beats 3   # force 3/4 (default: detected)
uketabpro tab song.mp4 --tempo 70                # if the tempo comes out doubled or halved
uketabpro tab band.mp3 --mode arrange            # any music: fingerstyle arrangement for ukulele
uketabpro tab band.mp3 --mode arrange --style chords   # or: chordmelody, melody
uketabpro tab band.mp3 --mode arrange --difficulty advanced --no-fills --vary-repeats
```

Extras for `--mode arrange`: `--difficulty easy|medium|advanced`, `--no-ending`, `--no-swing-feel`, `--no-fills`,
`--no-campanella`, `--no-bass-line`, `--no-expression`, `--vary-repeats`, `--intro-riff`, `--rich-chords`,
`--no-hand-planning`, `--no-free-hand`, `--no-easy-position`, `--no-low-bass`, `--no-split-repeats`.

Automatic features can be switched per run: `--no-repeats`, `--no-voting`, `--no-percussive`, `--no-legato`, `--no-title-cleanup`,
`--sections` (turn on section labels).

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
8. **Song form**: every bar is compared with every other bar (sound and notes). Matching runs of bars are
   repetitions; they are used for repeat signs, for voting on notes (see the table above) and, if
   switched on, for section labels.
9. **Output**: LilyPond PDF, MusicXML, text and JSON.

For **Any music**, steps 4-8 are replaced by an arrangement: the melody is tracked through the note
activations (a Viterbi search that prefers the strongest voice on top, smooth motion and long notes; stretches
where no voice stands out above the accompaniment are left empty), the chords are named from the
accompaniment alone (so melody notes don't change chord names), and the key/octave is chosen so the chord
shapes are easy and the tune fits the fretboard. Fingerstyle then builds the picked accompaniment described
above; Chord-melody (simple) only puts a chord shape under the tune at each chord change and on beat 1.


## Limits

- Transcription is best on solo ukulele recordings (use *Any music* for everything else). Singing, other instruments or heavy effects reduce accuracy.
- Slow songs with many 16th notes and fast songs with 8th notes can look identical to a computer
  (for example 67 BPM vs 134 BPM). If the tab has twice or half the expected number of bars, set the
  tempo (field in **Settings... > General**, or `--tempo`).
- Chord names come from the notes that sound, so a melody note on top of a chord can produce a different
  name than an arranger would write (for example Dm where the arranger writes G7).
- Only 3/4 and 4/4 are detected automatically; set other time signatures with `--beats`. Bars that
  change time signature in the middle of a song (a single 2/4 bar) are not detected.
- Fingering is chosen for playability, not read from the video; the player may use different positions.
- Strum direction is inferred from the rhythm (down on the beat, up between), not measured.
- Expect to touch up the result: the MusicXML file opens in MuseScore for quick edits.
- YouTube sometimes blocks downloads from servers or VPNs ("confirm you're not a bot"); download the
  video in your browser and open the file instead.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The tests include end-to-end runs on synthesized recordings, a link download from a local web server and
regression tests for every bug found with real recordings.

## Building standalone apps

```bash
pip install . pyinstaller
python scripts/build_app.py        # result: dist/UkeTabPro/
```

Run it on the system you are building for (Windows builds on Windows, Linux on Linux, macOS on macOS;
on macOS the result is `dist/UkeTabPro.app`). The GitHub
Actions workflow in `.github/workflows/ci.yml` runs the tests on both systems on every push. The
standalone apps (several hundred MB each) are built and uploaded when you start the workflow by hand
(Actions → CI → Run workflow) or push a version tag such as `v0.2.0`.

## Credits

Note detection uses Spotify's [Basic Pitch](https://github.com/spotify/basic-pitch) (Apache 2.0);
see `THIRD_PARTY_NOTICES.md`.
