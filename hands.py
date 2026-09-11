"""Hand tracking for the activity recogniser.

Wraps the MediaPipe HandLandmarker and reports one point per hand: the
midpoint of the thumb and index fingertips. That pinch point is where a cube
is actually gripped, so hand-to-cube distance measured there tracks grasping
far more closely than the wrist does -- the wrist can sit a whole cube width
away while the fingers are already on the cube.

MediaPipe 1.x ships only the Tasks API, which needs a model asset on disk
(`models/hand_landmarker.task`). Everything is imported lazily so the rest of
the pipeline, and its tests, run without MediaPipe installed.
"""

import os

from activity import Hand

THUMB_TIP = 4
INDEX_TIP = 8
WRIST = 0

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "models", "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")


class HandTracker:
    """Callable: BGR frame -> list of Hand in pixel coordinates.

    Runs in VIDEO mode, which tracks between frames instead of re-detecting,
    so it is both faster and steadier than per-image detection. That mode
    requires strictly increasing timestamps; pass `frame_index` and `fps`, or
    let the tracker count frames itself.
    """

    def __init__(self, model_path=DEFAULT_MODEL, max_hands=2,
                 detection_conf=0.4, presence_conf=0.4, tracking_conf=0.4,
                 fps=30.0):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"MediaPipe hand model not found at {model_path}.\n"
                f"Download it with:\n  curl -sSL -o {model_path} {MODEL_URL}")

        import mediapipe as mp                       # noqa: PLC0415 (lazy)
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._fps = fps or 30.0
        self._frame = 0
        # detect_for_video() demands timestamps that increase over the whole
        # life of the landmarker, not just within one clip, so reset() shifts
        # a base forward rather than rewinding to zero.
        self._ts_base = 0
        self._last_ts = -1
        self._landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=detection_conf,
                min_hand_presence_confidence=presence_conf,
                min_tracking_confidence=tracking_conf,
            ))

    def __call__(self, frame, frame_index=None):
        import cv2                                   # noqa: PLC0415 (lazy)
        h, w = frame.shape[:2]
        if frame_index is None:
            frame_index = self._frame
        self._frame = frame_index + 1
        ts_ms = self._ts_base + int(1000 * frame_index / self._fps)
        ts_ms = max(ts_ms, self._last_ts + 1)      # never repeat or rewind
        self._last_ts = ts_ms

        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = self._landmarker.detect_for_video(image, ts_ms)
        if not res.hand_landmarks:
            return []

        out = []
        for i, pts in enumerate(res.hand_landmarks):
            # Pinch point: where the grip actually happens.
            x = (pts[THUMB_TIP].x + pts[INDEX_TIP].x) / 2 * w
            y = (pts[THUMB_TIP].y + pts[INDEX_TIP].y) / 2 * h
            label, conf = "right", 1.0
            if res.handedness and i < len(res.handedness) and res.handedness[i]:
                c = res.handedness[i][0]
                label, conf = c.category_name.lower(), float(c.score)
            out.append(Hand(x=x, y=y, label=label, conf=conf))

        # Both hands can be given the same handedness label on a bad frame,
        # and the recogniser keys its state machines by label, so disambiguate.
        seen = {}
        for i, hd in enumerate(out):
            n = seen.get(hd.label, 0)
            seen[hd.label] = n + 1
            if n:
                out[i] = Hand(hd.x, hd.y, f"{hd.label}{n + 1}", hd.conf)
        return out

    def reset(self):
        """Start a new clip. The clock moves forward, never back."""
        self._frame = 0
        self._ts_base = self._last_ts + 1000

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def null_tracker(frame, frame_index=None):
    """Stand-in when hand tracking is disabled; keeps the object path alive."""
    return []
