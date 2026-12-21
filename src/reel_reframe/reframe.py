"""reframe — 16:9 (or any) source to 1080x1920, face-tracked.

Uses OpenCV YuNet ONNX face detection (model downloaded on first use,
with progress, into ~/.cache/reel-reframe/models — never silently).
Sticky subject: once a face is chosen it stays chosen unless it leaves
the frame for longer than the sticky window (1s by default).
Modes: track (one face), split (two speakers side by side),
general (centre crop, no face), center (static centre crop).
Fallbacks: no face found -> centre crop; split with <2 faces -> track.
Blurred-background fallback: when the source is already vertical,
pad with a blurred copy of the frame instead of cropping hard.

OpenCV is optional: without it, face detection returns no faces and
track mode falls back to a static centre crop. ffmpeg is required
at runtime (it does the actual cutting).
"""
import json
import math
import shutil
import subprocess
import urllib.request
from pathlib import Path

MODEL_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
MODEL_DIR = Path.home() / ".cache" / "reel-reframe" / "models"
MODEL_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"

W, H = 1080, 1920


def ensure_model(progress_cb=None):
    """Download the YuNet model on first use. Returns path or None."""
    if MODEL_PATH.exists():
        return MODEL_PATH
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        if progress_cb:
            progress_cb("downloading YuNet face model (~1 MB, first use only)")
        tmp = MODEL_PATH.with_suffix(".tmp")
        urllib.request.urlretrieve(MODEL_URL, str(tmp))
        tmp.replace(MODEL_PATH)
        return MODEL_PATH
    except Exception:
        return None


def _probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=width,height,r_frame_rate",
                        "-show_entries", "format=duration",
                        "-of", "json", str(path)],
                       capture_output=True, text=True, timeout=30)
    d = json.loads(r.stdout or "{}")
    st = (d.get("streams") or [{}])[0]
    fps = st.get("r_frame_rate", "30/1")
    try:
        num, den = fps.split("/")
        fps = float(num) / float(den)
    except Exception:
        fps = 30.0
    return {"width": int(st.get("width", 0)), "height": int(st.get("height", 0)),
            "fps": fps, "duration": float((d.get("format") or {}).get("duration", 0))}


def detect_faces(video_path, start, end, sample_fps=2, progress_cb=None):
    """Sample frames across [start, end]; return list of
    {t, faces: [{x, y, w, h, score}]} in source-pixel coords.
    Empty list if OpenCV / model unavailable — the caller falls back."""
    try:
        import cv2
    except ImportError:
        return []
    model = ensure_model(progress_cb)
    if model is None:
        return []
    try:
        detector = cv2.FaceDetectorYN.create(str(model), "", (320, 320),
                                             0.9, 0.3, 5000)
    except Exception:
        return []
    info = _probe(video_path)
    sw, sh = info["width"], info["height"]
    if not sw or not sh:
        return []
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    out, t = [], start
    step = 1.0 / sample_fps
    while t <= end:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (320, 320))
        detector.setInputSize((320, 320))
        _, faces = detector.detect(small)
        fl = []
        if faces is not None:
            for f in faces:
                x, y, w, h = [float(v) for v in f[:4]]
                fl.append({"x": x / 320 * sw, "y": y / 320 * sh,
                           "w": w / 320 * sw, "h": h / 320 * sh,
                           "score": float(f[-1])})
        out.append({"t": round(t, 2), "faces": fl})
        t += step
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    cap.release()
    return out


def smooth_track(samples, sticky_seconds=1.0):
    """Sticky subject + smoothing. samples: [{t, faces}].
    Returns [{t, x, y}] = crop-centre x/y in source pixels, one per sample.
    The chosen face is the largest face in the first frame with a face;
    it stays chosen while any face is near it; if it vanishes for more
    than sticky_seconds the largest visible face takes over."""
    track, current = [], None
    last_seen = None
    for s in samples:
        faces = s["faces"]
        if current is not None and faces:
            near = [f for f in faces
                    if abs((f["x"] + f["w"] / 2) - current[0]) < 400
                    and abs((f["y"] + f["h"] / 2) - current[1]) < 400]
            if near:
                pick = max(near, key=lambda f: f["w"] * f["h"])
                current = (pick["x"] + pick["w"] / 2, pick["y"] + pick["h"] / 2)
                last_seen = s["t"]
            elif last_seen is not None and s["t"] - last_seen > sticky_seconds:
                pick = max(faces, key=lambda f: f["w"] * f["h"])
                current = (pick["x"] + pick["w"] / 2, pick["y"] + pick["h"] / 2)
                last_seen = s["t"]
        elif faces:
            pick = max(faces, key=lambda f: f["w"] * f["h"])
            current = (pick["x"] + pick["w"] / 2, pick["y"] + pick["h"] / 2)
            last_seen = s["t"]
        if current is not None:
            track.append({"t": s["t"], "x": round(current[0], 1),
                          "y": round(current[1], 1)})
    if not track:
        return []
    # Smooth: simple moving average over 3 samples (kills jitter).
    xs = [p["x"] for p in track]
    ys = [p["y"] for p in track]
    for i, p in enumerate(track):
        lo, hi = max(0, i - 1), min(len(track), i + 2)
        p["x"] = round(sum(xs[lo:hi]) / (hi - lo), 1)
        p["y"] = round(sum(ys[lo:hi]) / (hi - lo), 1)
    return track


def _crop_filter(track, src_w, src_h):
    """ffmpeg crop filter with a moving x that follows the smoothed track.
    Crop window is src_h tall, 9:16 wide (crop_w = src_h*9/16); x moves
    with the face, clamped to the frame. If the source is already
    vertical (src_w/src_h <= 9/16), no horizontal crop is needed."""
    crop_w = int(src_h * 9 / 16)
    if src_w <= crop_w:
        return f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
    if not track:
        return (f"crop={crop_w}:{src_h}:(in_w-{crop_w})/2:0,"
                f"scale={W}:{H}")
    pts = []
    for p in track:
        cx = min(max(p["x"] - crop_w / 2, 0), src_w - crop_w)
        pts.append((p["t"], cx))
    expr = _track_expr(pts, src_w, crop_w)
    return (f"crop={crop_w}:{src_h}:x='{expr}':y=0,scale={W}:{H}")


def _track_expr(pts, src_w, crop_w):
    """Build an ffmpeg expression for crop x following the track.
    Uses nested if(lt(t,...)) so commas inside if() are escaped by ffmpeg
    itself; we pass the whole filter as one argv element, so literal
    commas are fine — only ':' and "'" need care. We avoid ':' by using
    lt()/between() with commas only."""
    # x(t) = x0 for t<t1, linear between, xN after tN.
    expr = f"{pts[-1][1]:.1f}"
    for (t0, x0), (t1, x1) in reversed(list(zip(pts, pts[1:]))):
        if t1 <= t0:
            continue
        slope = (x1 - x0) / (t1 - t0)
        expr = (f"if(lt(t,{t1}),{x0:.1f}+{slope:.2f}*(t-{t0}),{expr})")
    return f"min(max({expr},0),{src_w - crop_w})"


def reframe_clip(video_path, start, end, out_path, mode="track",
                 progress_cb=None, *, sticky_seconds=1.0, sample_fps=2):
    """Reframe [start,end] of video_path to a 1080x1920 mp4 at out_path.
    Returns {path, mode, face_track, faces_found, fallback}.
    Modes: track (face), split (two faces side-by-side, falls back to
    track when <2 faces), general (centre crop), center (static).
    sample_fps controls face detection, not the output frame rate.
    sticky_seconds is the delay before switching to a different face."""
    if not math.isfinite(sticky_seconds) or sticky_seconds < 0:
        raise ValueError("sticky_seconds must be finite and non-negative")
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("sample_fps must be finite and positive")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required but was not found on PATH. "
                           "Install it first (e.g. sudo apt-get install -y ffmpeg).")
    info = _probe(video_path)
    sw, sh = info["width"], info["height"]
    if not sw or not sh:
        raise RuntimeError(f"cannot probe video: {video_path}")
    dur = end - start
    faces_found = 0
    track = []
    used_mode = mode
    fallback = None
    if mode in ("track", "split"):
        samples = detect_faces(video_path, start, end, sample_fps=sample_fps,
                               progress_cb=progress_cb)
        faces_found = sum(len(s["faces"]) for s in samples)
        track = smooth_track(samples, sticky_seconds=sticky_seconds)
        if mode == "split":
            two = any(len(s["faces"]) >= 2 for s in samples)
            if not two:
                used_mode, fallback = "track", (
                    "split requested but fewer than 2 faces found — "
                    "fell back to single-face track")
        if not track:
            used_mode, fallback = "center", (
                "no face detected — fell back to static centre crop")
    if sw / sh <= 9 / 16 + 0.01:
        # Already vertical: blurred-background pad instead of cropping.
        vf = (f"split[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,"
              f"crop={W}:{H},gblur=sigma=40[bg];[b]scale={W}:{H}:"
              f"force_original_aspect_ratio=decrease[fg];"
              f"[bg][fg]overlay=(W-w)/2:(H-h)/2")
        # The blurred pad is what actually happened, even when no face
        # was found — so report it, not the stale centre-crop fallback.
        fallback = "source already vertical — blurred-background pad used"
    elif used_mode == "track":
        vf = _crop_filter(track, sw, sh)
    elif used_mode == "split":
        # Two speakers: crop each half of the frame into a vertical half.
        cw = int(sh * 9 / 16)
        vf = (f"split[l][r];[l]crop={cw}:{sh}:0:0,scale=540:{H}[lt];"
              f"[r]crop={cw}:{sh}:{sw - cw}:0,scale=540:{H}[rt];"
              f"[lt][rt]hstack")
    else:
        cw = int(sh * 9 / 16)
        vf = (f"crop={cw}:{sh}:(in_w-{cw})/2:0,scale={W}:{H}"
              if sw > cw else f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}")
    cmd = ["ffmpeg", "-y", "-ss", str(start), "-i", str(video_path),
           "-t", str(dur), "-vf", vf, "-r", "30", "-c:v", "libx264",
           "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an",
           str(out_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0 or not Path(out_path).exists():
        raise RuntimeError("reframe ffmpeg failed: "
                           + (r.stderr or "")[-600:])
    return {"path": str(out_path), "mode": used_mode,
            "face_track": [{"t": p["t"], "x": p["x"], "y": p["y"]}
                           for p in track],
            "faces_found": faces_found, "fallback": fallback}
