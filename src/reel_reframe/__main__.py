"""CLI: reel-reframe in.mp4 out.mp4 [--start 0] [--end 30]
[--mode track|split|general|center] [--keep-audio]

Prints the result of reframe_clip as JSON. Exits non-zero with a
clear error if ffmpeg is missing or the video cannot be probed.
"""
import argparse
import json
import shutil
import sys

from .reframe import _probe, reframe_clip


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="reel-reframe",
        description="Reframe a video to 1080x1920 vertical, face-tracked.")
    p.add_argument("input", help="input video file")
    p.add_argument("output", help="output mp4 file (1080x1920)")
    p.add_argument("--start", type=float, default=0.0,
                   help="start time in seconds (default 0)")
    p.add_argument("--end", type=float, default=None,
                   help="end time in seconds (default: end of video)")
    p.add_argument("--mode", default="track",
                   choices=["track", "split", "general", "center"],
                   help="reframe mode (default track)")
    p.add_argument("--keep-audio", action="store_true",
                   help="include the first source audio track if present")
    args = p.parse_args(argv)

    if shutil.which("ffmpeg") is None:
        print("error: ffmpeg is required but was not found on PATH. "
              "Install it first (e.g. sudo apt-get install -y ffmpeg).",
              file=sys.stderr)
        return 2
    if shutil.which("ffprobe") is None:
        print("error: ffprobe is required but was not found on PATH. "
              "Install ffmpeg (it ships ffprobe).", file=sys.stderr)
        return 2
    if args.end is None:
        try:
            info = _probe(args.input)
        except Exception:
            print(f"error: cannot probe video: {args.input}",
                  file=sys.stderr)
            return 2
        if not info["width"] or not info["height"]:
            print(f"error: cannot probe video: {args.input}",
                  file=sys.stderr)
            return 2
        args.end = info["duration"]
    if args.end <= args.start:
        print("error: --end must be greater than --start", file=sys.stderr)
        return 2
    try:
        result = reframe_clip(args.input, args.start, args.end,
                              args.output, mode=args.mode, keep_audio=args.keep_audio)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
