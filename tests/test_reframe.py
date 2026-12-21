"""Tests for reel-reframe. All runnable WITHOUT opencv installed:
face-tracking tests use canned samples, and the video tests use
ffmpeg testsrc footage (skipped gracefully if ffmpeg is absent).
"""
import json
import shutil
import subprocess
import sys

import pytest

from reel_reframe import detect_faces, ensure_model, reframe_clip, smooth_track
from reel_reframe import reframe as reframe_mod

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
HAS_VIDEO_TOOLS = bool(FFMPEG and FFPROBE)
needs_video = pytest.mark.skipif(not HAS_VIDEO_TOOLS,
                                 reason="ffmpeg/ffprobe not installed")


def _skip_if_opencv():
    """These tests cover the no-opencv fallback path; skip if cv2 exists."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        return
    pytest.skip("opencv is installed; this test covers the no-opencv path")


def face(cx, cy, w=100, h=100, score=0.95):
    return {"x": cx - w / 2, "y": cy - h / 2, "w": w, "h": h, "score": score}


# --- smooth_track -------------------------------------------------------

def test_smooth_track_empty_input():
    assert smooth_track([]) == []


def test_smooth_track_no_faces_anywhere():
    samples = [{"t": 0.0, "faces": []}, {"t": 0.5, "faces": []}]
    assert smooth_track(samples) == []


def test_smooth_track_picks_largest_face_first():
    samples = [{"t": 0.0, "faces": [face(100, 100, 50, 50),
                                    face(500, 100, 200, 200)]}]
    track = smooth_track(samples)
    assert len(track) == 1
    assert track[0]["x"] == 500.0  # centre of the larger face


def test_smooth_track_sticky_within_window():
    # Subject A at t=0, only a far-away face B at t=0.5 (inside the
    # 1s sticky window): the crop must NOT jump to B.
    samples = [{"t": 0.0, "faces": [face(100, 100)]},
               {"t": 0.5, "faces": [face(900, 100)]}]
    track = smooth_track(samples)
    assert [p["x"] for p in track] == [100.0, 100.0]


def test_smooth_track_switches_after_sticky_window():
    # A vanishes; B is the only face at t=2.0, more than 1s after A
    # was last seen, so the subject switches to B.
    samples = [{"t": 0.0, "faces": [face(100, 100)]},
               {"t": 0.5, "faces": [face(900, 100)]},
               {"t": 2.0, "faces": [face(910, 100)]}]
    track = smooth_track(samples)
    assert track[0]["x"] == 100.0
    assert track[-1]["x"] == 505.0  # smoothed (100 + 910) / 2, i.e. switched


def test_smooth_track_three_sample_smoothing():
    # Raw centres 100, 200, 300 -> moving average over 3 samples.
    samples = [{"t": 0.0, "faces": [face(100, 100, 50, 50)]},
               {"t": 0.5, "faces": [face(200, 100, 50, 50)]},
               {"t": 1.0, "faces": [face(300, 100, 50, 50)]}]
    track = smooth_track(samples)
    assert [p["x"] for p in track] == [150.0, 200.0, 250.0]
    assert [p["y"] for p in track] == [100.0, 100.0, 100.0]


# --- _track_expr ---------------------------------------------------------

def test_track_expr_single_point_is_constant():
    expr = reframe_mod._track_expr([(0.0, 100.0)], 1280, 400)
    assert expr == "min(max(100.0,0),880)"


def test_track_expr_two_points_linear():
    expr = reframe_mod._track_expr([(0.0, 0.0), (2.0, 100.0)], 1280, 400)
    assert expr == "min(max(if(lt(t,2.0),0.0+50.00*(t-0.0),100.0),0),880)"


def test_track_expr_clamps_output_to_frame():
    # Even a track point far outside the frame is clamped by the
    # outer min/max, so ffmpeg can never crop outside the picture.
    expr = reframe_mod._track_expr([(0.0, 5000.0)], 1280, 400)
    assert expr.startswith("min(max(")
    assert expr.endswith(",880)")


# --- _crop_filter ---------------------------------------------------------

def test_crop_filter_vertical_source_scales_not_crops():
    # Source already 9:16 or narrower: no horizontal crop needed.
    f = reframe_mod._crop_filter([], 540, 1920)
    assert f.startswith("scale=1080:1920")


def test_crop_filter_no_track_is_centre_crop():
    f = reframe_mod._crop_filter([], 1280, 720)
    assert f == "crop=405:720:(in_w-405)/2:0,scale=1080:1920"


def test_crop_filter_tracked_contains_moving_expression():
    track = [{"t": 0.0, "x": 640.0, "y": 360.0},
             {"t": 1.0, "x": 700.0, "y": 360.0}]
    f = reframe_mod._crop_filter(track, 1280, 720)
    assert f.startswith("crop=405:720:x='min(max(if(lt(t,1.0),")
    assert f.endswith("':y=0,scale=1080:1920")


def test_crop_filter_clamps_track_to_frame():
    # Face centre at x=2000 on a 1280-wide frame: crop x clamps to
    # src_w - crop_w = 875.
    track = [{"t": 0.0, "x": 2000.0, "y": 360.0}]
    f = reframe_mod._crop_filter(track, 1280, 720)
    assert "875.0" in f


# --- ensure_model / detect_faces ------------------------------------------

def test_ensure_model_existing_file(monkeypatch, tmp_path):
    model = tmp_path / "face_detection_yunet_2023mar.onnx"
    model.write_bytes(b"fake-model")
    monkeypatch.setattr(reframe_mod, "MODEL_PATH", model)
    assert ensure_model() == model


def test_ensure_model_download_failure_returns_none(monkeypatch, tmp_path):
    monkeypatch.setattr(reframe_mod, "MODEL_PATH",
                        tmp_path / "face_detection_yunet_2023mar.onnx")
    monkeypatch.setattr(reframe_mod, "MODEL_DIR", tmp_path)
    monkeypatch.setattr("urllib.request.urlretrieve",
                        lambda *a, **k: (_ for _ in ()).throw(
                            RuntimeError("no network")))
    assert ensure_model() is None


def test_detect_faces_without_opencv_returns_empty(tmp_path):
    _skip_if_opencv()
    assert detect_faces(str(tmp_path / "x.mp4"), 0, 1) == []


@pytest.mark.parametrize("flags, fps, expected_x", [
    ([], 2, 100),
    (["--sticky-seconds", "0", "--sample-fps", "4.5"], 4.5, 500),
])
def test_tracking_options(monkeypatch, tmp_path, capsys, flags, fps, expected_x):
    from reel_reframe.__main__ import main

    def detect(path, start, end, sample_fps=2, progress_cb=None):
        assert sample_fps == fps
        return [{"t": 0.0, "faces": [face(100, 100)]},
                {"t": 0.5, "faces": [face(900, 100)]}]

    monkeypatch.setattr(shutil, "which", lambda tool: tool)
    monkeypatch.setattr(reframe_mod, "_probe", lambda path: {"width": 1280, "height": 720})
    monkeypatch.setattr(reframe_mod, "detect_faces", detect)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0))
    out = tmp_path / "out.mp4"
    out.touch()
    assert main(["in.mp4", str(out), "--end", "1", *flags]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["face_track"][-1]["x"] == expected_x


@pytest.mark.parametrize("key, value", [
    ("sample_fps", 0), ("sample_fps", -1), ("sample_fps", float("inf")),
    ("sticky_seconds", -1), ("sticky_seconds", float("nan")),
])
def test_invalid_tracking_options(key, value, monkeypatch, capsys):
    from reel_reframe.__main__ import main

    with pytest.raises(ValueError, match=key):
        reframe_clip("in.mp4", 0, 1, "out.mp4", **{key: value})
    monkeypatch.setattr(shutil, "which", lambda tool: tool)
    flag = "--" + key.replace("_", "-")
    assert main(["in.mp4", "out.mp4", "--end", "1", flag, str(value)]) == 2
    assert key in capsys.readouterr().err


# --- reframe_clip on real (generated) video --------------------------------

@pytest.fixture(scope="module")
def src_video(tmp_path_factory):
    if not HAS_VIDEO_TOOLS:
        pytest.skip("ffmpeg/ffprobe not installed")
    d = tmp_path_factory.mktemp("videos")
    wide = d / "wide.mp4"
    subprocess.run([FFMPEG, "-y", "-f", "lavfi",
                    "-i", "testsrc=duration=2:size=1280x720:rate=30",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(wide)],
                   check=True, capture_output=True)
    tall = d / "tall.mp4"
    subprocess.run([FFMPEG, "-y", "-f", "lavfi",
                    "-i", "testsrc=duration=2:size=720x1280:rate=30",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(tall)],
                   check=True, capture_output=True)
    return {"wide": wide, "tall": tall}


def probe_dims(path):
    r = subprocess.run([FFPROBE, "-v", "error", "-show_entries",
                        "stream=width,height", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True)
    st = json.loads(r.stdout)["streams"][0]
    return st["width"], st["height"]


@needs_video
def test_reframe_center_mode(src_video, tmp_path):
    out = tmp_path / "out.mp4"
    result = reframe_clip(str(src_video["wide"]), 0, 1, str(out), mode="center")
    assert result["mode"] == "center"
    assert result["fallback"] is None
    assert result["faces_found"] == 0
    assert probe_dims(out) == (1080, 1920)


@needs_video
def test_reframe_general_mode(src_video, tmp_path):
    out = tmp_path / "out.mp4"
    result = reframe_clip(str(src_video["wide"]), 0, 1, str(out), mode="general")
    assert result["mode"] == "general"
    assert probe_dims(out) == (1080, 1920)


@needs_video
def test_reframe_track_falls_back_without_opencv(src_video, tmp_path):
    _skip_if_opencv()
    out = tmp_path / "out.mp4"
    result = reframe_clip(str(src_video["wide"]), 0, 1, str(out), mode="track")
    assert result["mode"] == "center"
    assert result["faces_found"] == 0
    assert result["face_track"] == []
    assert "no face detected" in (result["fallback"] or "")
    assert probe_dims(out) == (1080, 1920)


@needs_video
def test_reframe_split_falls_back_without_opencv(src_video, tmp_path):
    _skip_if_opencv()
    out = tmp_path / "out.mp4"
    result = reframe_clip(str(src_video["wide"]), 0, 1, str(out), mode="split")
    assert result["mode"] == "center"
    assert "no face detected" in (result["fallback"] or "")
    assert probe_dims(out) == (1080, 1920)


@needs_video
def test_reframe_vertical_source_blurred_pad(src_video, tmp_path):
    out = tmp_path / "out.mp4"
    result = reframe_clip(str(src_video["tall"]), 0, 1, str(out), mode="center")
    assert result["mode"] == "center"
    assert probe_dims(out) == (1080, 1920)


@needs_video
def test_reframe_invalid_video_raises(tmp_path):
    bad = tmp_path / "not-a-video.mp4"
    bad.write_text("this is not a video")
    with pytest.raises(RuntimeError, match="cannot probe video"):
        reframe_clip(str(bad), 0, 1, str(tmp_path / "out.mp4"))


@needs_video
def test_reframe_result_keys(src_video, tmp_path):
    out = tmp_path / "out.mp4"
    result = reframe_clip(str(src_video["wide"]), 0, 1, str(out), mode="center")
    assert set(result) == {"path", "mode", "face_track", "faces_found",
                           "fallback"}
    assert result["path"] == str(out)


# --- CLI -------------------------------------------------------------------

@needs_video
def test_cli_center_mode_prints_json(src_video, tmp_path):
    out = tmp_path / "out.mp4"
    r = subprocess.run([sys.executable, "-m", "reel_reframe",
                        str(src_video["wide"]), str(out),
                        "--start", "0", "--end", "1", "--mode", "center"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    result = json.loads(r.stdout)
    assert result["mode"] == "center"
    assert probe_dims(out) == (1080, 1920)


@needs_video
def test_cli_missing_video_exits_nonzero(tmp_path):
    r = subprocess.run([sys.executable, "-m", "reel_reframe",
                        str(tmp_path / "nope.mp4"), str(tmp_path / "o.mp4")],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "error" in r.stderr.lower()


def test_cli_missing_ffmpeg_exits_nonzero(monkeypatch, tmp_path):
    from reel_reframe.__main__ import main
    monkeypatch.setattr(shutil, "which", lambda *a, **k: None)
    rc = main([str(tmp_path / "in.mp4"), str(tmp_path / "out.mp4")])
    assert rc == 2
