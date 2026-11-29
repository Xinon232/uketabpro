# Third-party notices

## Basic Pitch (Spotify) — Apache License 2.0

`src/uketabpro/vendor/basic_pitch/` contains the Basic Pitch note-detection model (`nmp.onnx`) and a
trimmed, modified copy of its inference and note-decoding code from
[spotify/basic-pitch](https://github.com/spotify/basic-pitch) version 0.4.0, Copyright 2022 Spotify AB.
Only the ONNX inference path and polyphonic note decoding were kept, so the package installs without
TensorFlow. The full license and NOTICE are in that folder (`LICENSE`, `NOTICE`).

## Runtime dependencies

Installed from PyPI, each under its own license: numpy, scipy, librosa, soundfile, onnxruntime,
imageio-ffmpeg (bundles an FFmpeg binary, LGPL/GPL depending on build), yt-dlp (Unlicense),
platformdirs, deno (JavaScript runtime used by yt-dlp for YouTube, MIT), yt-dlp-ejs.

## LilyPond

PDF output uses [LilyPond](https://lilypond.org) (GPL v3), which is run as a separate program and is not
bundled. `uketabpro setup-lilypond` downloads the official release from lilypond.org's GitLab.
