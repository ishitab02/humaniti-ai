"""Face, 8x8 background and lighting checks on sampled frames. Runs locally (D5).

Zoom shows the active speaker, so frames count as the teacher's only when the
transcript says the teacher was talking (D11).
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .transcript import Transcript, fmt_ts

ASSETS = Path(__file__).with_name("assets")
WIDTH = 1280
THUMB = (0.80, 0.0, 1.0, 0.24)  # speaker thumbnail during screen share
LOGO_THRESHOLD = 0.70  # logo frames score ~0.9, others <= 0.52
LOGO_SCALES = [round(0.10 + 0.04 * i, 2) for i in range(13)]
FACE_SCORE = 0.75


@dataclass
class FrameObs:
    t: float
    layout: str  # camera | share | camera_off
    face: bool
    logo: bool
    face_brightness: float | None
    speaker_role: str | None = None


@dataclass
class VisualSummary:
    frames: int
    share_pct: float
    teacher_frames: int
    teacher_face_visible_pct: float | None
    branded_background_pct: float | None
    teacher_camera_off_pct: float | None
    face_brightness: float | None
    not_visible_at: list[str] = field(default_factory=list)
    attributed_by_transcript: bool = True

    def to_text(self) -> str:
        if not self.frames:
            return "- No frames could be sampled from the video."
        who = "while the teacher was speaking" if self.attributed_by_transcript else "across the class"
        lines = [f"- Frames sampled every 30 s: {self.frames}; screen share visible in {self.share_pct:.0%} of them."]
        if self.teacher_frames:
            lines.append(
                f"- {who} ({self.teacher_frames} frames): a face is visible in "
                f"{self.teacher_face_visible_pct:.0%}; the branded 8x8 background/logo in "
                f"{self.branded_background_pct:.0%}; camera off or face not visible in "
                f"{self.teacher_camera_off_pct:.0%}"
                + (f" (e.g. at {', '.join(self.not_visible_at[:6])})" if self.not_visible_at else "") + "."
            )
        if self.face_brightness is not None:
            lines.append(f"- Median brightness of the visible face: {self.face_brightness:.2f} "
                         "(0 = dark, 1 = bright; below ~0.35 suggests poor lighting).")
        if not self.attributed_by_transcript:
            lines.append("- No speaker labels were available, so faces may belong to children as well.")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "teacher_face_visible_pct": self.teacher_face_visible_pct,
            "branded_background_pct": self.branded_background_pct,
            "teacher_camera_off_pct": self.teacher_camera_off_pct,
            "face_brightness": self.face_brightness,
            "share_pct": self.share_pct,
        }


_PTS = re.compile(r"pts_time:\s*([\d.]+)")


def sample_frames(video: str | Path, every: float = 30.0, width: int = WIDTH) -> list[tuple[float, np.ndarray]]:
    """Keyframes only, about one every `every` seconds."""
    with tempfile.TemporaryDirectory() as tmp:
        vf = f"select='isnan(prev_selected_t)+gte(t-prev_selected_t\\,{every})',showinfo,scale={width}:-2"
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "info", "-skip_frame", "nokey", "-i", str(video),
             "-vf", vf, "-fps_mode", "vfr", "-q:v", "3", f"{tmp}/f_%05d.jpg"],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg could not read video frames: {proc.stderr[-400:]}")
        times = [float(m) for m in _PTS.findall(proc.stderr)]
        files = sorted(Path(tmp).glob("f_*.jpg"))
        out = []
        for t, f in zip(times, files):
            img = cv2.imread(str(f))
            if img is not None:
                out.append((t, img))
        return out


class Detectors:
    def __init__(self) -> None:
        self.face = cv2.FaceDetectorYN.create(
            str(ASSETS / "face_detection_yunet_2023mar.onnx"), "", (320, 320), FACE_SCORE, 0.3, 50)
        self.glyph = cv2.imread(str(ASSETS / "logo_8_glyph.png"), cv2.IMREAD_GRAYSCALE)

    def faces(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        self.face.setInputSize((w, h))
        _, faces = self.face.detect(img)
        return faces if faces is not None else np.empty((0, 15))

    def logo(self, gray: np.ndarray, heights: list[int]) -> float:
        """Best template match of the '8' glyph."""
        best = 0.0
        for gh in heights:
            if gh < 12 or gh >= gray.shape[0] or gh * 0.66 >= gray.shape[1]:
                continue
            tpl = cv2.resize(self.glyph, (max(8, int(self.glyph.shape[1] * gh / self.glyph.shape[0])), gh),
                             interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
            best = max(best, float(res.max()))
        return best


def analyse_frame(img: np.ndarray, det: Detectors) -> FrameObs:
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # camera-off tile; stricter than a dark 8x8 background (~85-90% dark)
    dark_share = float((gray < 40).mean())
    if dark_share > 0.96 and float(gray.std()) < 30:
        return FrameObs(0.0, "camera_off", False, False, None)

    faces = det.faces(img)
    x0, y0, x1, y1 = (int(THUMB[0] * w), int(THUMB[1] * h), int(THUMB[2] * w), int(THUMB[3] * h))
    thumb = img[y0:y1, x0:x1]
    thumb_up = cv2.resize(thumb, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    thumb_faces = det.faces(thumb_up)

    big_face = any(f[3] > 0.15 * h for f in faces)
    # large scales only, or the thumbnail logo matches too
    full_logo = det.logo(gray, [int(h * r) for r in LOGO_SCALES if r >= 0.18])
    thumb_gray = cv2.cvtColor(thumb_up, cv2.COLOR_BGR2GRAY)
    thumb_logo = det.logo(thumb_gray, [int(thumb_gray.shape[0] * r) for r in LOGO_SCALES])

    camera_view = big_face or full_logo >= LOGO_THRESHOLD
    layout = "camera" if camera_view else "share"
    if camera_view:
        face = big_face
        logo = full_logo >= LOGO_THRESHOLD
        box = max(faces, key=lambda f: f[3]) if len(faces) else None
        region = img
    else:
        face = len(thumb_faces) > 0
        logo = thumb_logo >= LOGO_THRESHOLD
        box = max(thumb_faces, key=lambda f: f[3]) if len(thumb_faces) else None
        region = thumb_up

    brightness = None
    if face and box is not None:
        bx, by, bw, bh = (int(max(0, v)) for v in box[:4])
        crop = region[by:by + bh, bx:bx + bw]
        if crop.size:
            brightness = float(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 2].mean() / 255)
    return FrameObs(0.0, layout, face, logo, brightness)


def _role_at(t: float, transcript: Transcript | None, lag: float = 4.0) -> str | None:
    """Role of whoever spoke last within `lag` seconds."""
    if transcript is None:
        return None
    role = None
    for s in transcript.segments:
        if s.start > t:
            break
        if s.end >= t - lag and s.role in ("teacher", "student"):
            role = s.role
    return role


def analyse_video(video: str | Path, transcript: Transcript | None = None, every: float = 30.0,
                  progress=None) -> tuple[VisualSummary, list[FrameObs]]:
    frames = sample_frames(video, every)
    det = Detectors()
    obs: list[FrameObs] = []
    for i, (t, img) in enumerate(frames):
        o = analyse_frame(img, det)
        o.t = t
        o.speaker_role = _role_at(t, transcript)
        obs.append(o)
        if progress:
            progress((i + 1) / max(len(frames), 1))
    return summarise(obs, attributed=transcript is not None and transcript.source == "vtt"), obs


def summarise(obs: list[FrameObs], attributed: bool = True) -> VisualSummary:
    if not obs:
        return VisualSummary(0, 0.0, 0, None, None, None, None, attributed_by_transcript=attributed)
    share = sum(o.layout == "share" for o in obs) / len(obs)
    teacher = [o for o in obs if o.speaker_role == "teacher"] if attributed else obs
    if not teacher:
        return VisualSummary(len(obs), share, 0, None, None, None, None, attributed_by_transcript=attributed)
    n = len(teacher)
    face = sum(o.face for o in teacher) / n
    logo = sum(o.logo for o in teacher) / n
    # not visible = no face while the teacher talks
    off = [o for o in teacher if not o.face]
    br = [o.face_brightness for o in teacher if o.face_brightness is not None]
    return VisualSummary(
        frames=len(obs), share_pct=round(share, 2), teacher_frames=n,
        teacher_face_visible_pct=round(face, 2), branded_background_pct=round(logo, 2),
        teacher_camera_off_pct=round(len(off) / n, 2),
        face_brightness=round(float(np.median(br)), 2) if br else None,
        not_visible_at=[fmt_ts(o.t) for o in off], attributed_by_transcript=attributed,
    )
