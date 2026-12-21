# reel-reframe

Reframe a 16:9 (or any) video to 1080x1920 vertical, with the crop
following the speaker's face. Four modes: `track` (one face),
`split` (two speakers side by side), `general` (centre crop, no
face), `center` (static centre crop). Pure Python, no dependencies
— ffmpeg does the cutting, and OpenCV is optional.

## Install

ffmpeg is required at runtime — it does the actual video cutting.
Install it first:

```bash
# Ubuntu / Debian
sudo apt-get install -y ffmpeg

# macOS
brew install ffmpeg
```

Then install the package:

```bash
pip install reel-reframe
```

## Example

```python
from reel_reframe import reframe_clip

result = reframe_clip("talk.mp4", 0, 30, "talk-vertical.mp4", mode="track")
print(result)
# e.g. {'path': 'talk-vertical.mp4', 'mode': 'track', 'face_track': [...],
#  'faces_found': 42, 'fallback': None} — faces_found depends on your video
```

Or from the command line:

```bash
reel-reframe talk.mp4 talk-vertical.mp4 --start 0 --end 30 --mode track
# e.g. {"path": "talk-vertical.mp4", "mode": "track", "face_track": [...], "faces_found": 42, "fallback": null}
```

### Tracking options

| CLI flag | Python keyword | Default | What it controls |
| --- | --- | --- | --- |
| `--sticky-seconds` | `sticky_seconds` | 1 | How long to wait before switching to another face. Use 0 to switch at the next sample. |
| `--sample-fps` | `sample_fps` | 2 | Frames per second to check for faces. Must be positive. Does not change the output frame rate. |

For example, add `--sticky-seconds 0.5 --sample-fps 4` to sample four
times a second and wait half a second before switching subjects.

## Modes

| Mode | What it does | Fallback |
| --- | --- | --- |
| `track` | Crop follows the largest face and keeps that subject for the sticky window (1s by default) | No face found → static centre crop |
| `split` | Two speakers side by side, one in each vertical half | Fewer than 2 faces → single-face track |
| `general` | Centre crop, no face detection | — |
| `center` | Static centre crop | — |

When the source is already vertical, no crop is needed: the frame
is padded with a blurred copy of itself instead.

## Who this is for

If you make Instagram Reels, TikTok videos, or YouTube Shorts from
a horizontal recording — a podcast, a talk, a two-person interview
— you already know the failure mode: a plain centre crop cuts the
speaker out of frame the moment they move, and re-cutting by hand
takes longer than recording did. This package is the one-command
fix: point it at the horizontal clip and get a 1080x1920 vertical
file where the crop follows the person speaking.

It is also useful as the reframe step inside a bigger reel
pipeline: feed it a clip and the mode you want, and it returns the
output path, the mode actually used, the face track, and any
fallback it took, so the pipeline can log exactly what happened to
each clip instead of guessing.

## Honest limits

- **ffmpeg is required.** Without it nothing works — the CLI exits
  with a clear error and `reframe_clip` raises `RuntimeError`.
- **Face tracking needs OpenCV plus a ~1 MB YuNet model download
  on first use** (downloaded automatically into
  `~/.cache/reel-reframe/models`, with a progress message, never
  silently). Without OpenCV, `track` mode falls back to a static
  centre crop — the output is still a valid 1080x1920 video, it
  just does not follow anyone. The result dict says so in
  `fallback`, so you always know what happened.
- Face detection samples frames at 2 fps by default, so a speaker who moves
  very fast between samples can lag behind the crop for a moment.
- `split` mode cuts the left and right halves of the frame, so it
  works best when the two speakers really are on opposite sides.
- No audio processing: the output is video-only (`-an`).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Good first issues are
labelled `good first issue`.

## Licence

MIT. See [LICENSE](LICENSE).
