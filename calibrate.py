"""Teach the assistant where your desk is. Run once per camera position.

Put all four cubes flat on the desk, spread out -- some near the camera, some
further back -- with nothing stacked. The tool watches for a few seconds,
learns how a cube's apparent size relates to where it sits in frame, and
saves that as `desk_calibration.json`.

    python calibrate.py                  # default camera
    python calibrate.py --seconds 8
    python calibrate.py --source clip.mp4 --headless

Afterwards `live_demo.py` and `check_setup.py` pick the file up automatically.
It fixes two things nothing else can:

  * a cube standing *behind* another stops reading as stacked *on* it, and
  * anything off the desk -- a red t-shirt above all -- stops being a cube.

Re-run it whenever the camera or the desk moves.
"""

import argparse
import time

import cv2

from camera import BLANK_HELP, is_blank, open_camera
from desk import CALIBRATION_FILE, DeskCalibrator, DeskPlane
from run_trial import yolo_detector
from stack_verifier import CLASS_NAMES, StackParams, plausible_cube

BGR = {"green": (0, 200, 0), "yellow": (0, 215, 255),
       "red": (0, 0, 220), "blue": (220, 60, 0)}
WINDOW = "Desk calibration"


def draw(frame, dets, seen, remaining):
    for d in dets:
        c = BGR[d.name]
        x1, y1 = int(d.x - d.w / 2), int(d.y - d.h / 2)
        x2, y2 = int(d.x + d.w / 2), int(d.y + d.h / 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        cv2.line(frame, (x1, y2), (x2, y2), (255, 255, 255), 2)
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 96), (28, 28, 28), -1)
    cv2.putText(frame, "CALIBRATING THE DESK", (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 2, cv2.LINE_AA)
    cv2.putText(frame,
                "all four cubes flat on the desk, spread near and far, "
                "nothing stacked",
                (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
                cv2.LINE_AA)
    missing = [c for c in CLASS_NAMES.values() if c not in seen]
    msg = (f"{remaining:.0f}s left    seeing: {', '.join(sorted(seen)) or '-'}"
           + (f"    still need: {', '.join(missing)}" if missing else ""))
    cv2.putText(frame, msg, (14, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (140, 200, 140) if not missing else (140, 170, 220), 1,
                cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--out", default=CALIBRATION_FILE)
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap, info = open_camera(source, on_status=lambda m: print(f"  {m}"))
    if cap is None:
        raise SystemExit(info["error"])
    if not info["live"]:
        print("\n" + BLANK_HELP + "\n")

    detect = yolo_detector(args.weights, args.conf, args.imgsz, args.device)
    params = StackParams(min_conf=args.conf)
    calib = DeskCalibrator()
    seen = set()

    if not args.headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, 720)

    print(f"\nPlace all four cubes flat on the desk, spread near and far.")
    print(f"Watching for {args.seconds:.0f} seconds. Press q to stop early.\n")

    t0 = time.perf_counter()
    try:
        while time.perf_counter() - t0 < args.seconds:
            ok, frame = cap.read()
            if not ok:
                break
            if is_blank(frame):
                continue
            dets = [d for d in detect(frame) if plausible_cube(d, params)]
            for d in dets:
                seen.add(d.name)
            calib.add(dets, frame.shape)
            if not args.headless:
                left = args.seconds - (time.perf_counter() - t0)
                cv2.imshow(WINDOW, draw(frame.copy(), dets, seen, left))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    plane, message = calib.fit()
    print(f"\n{message}")
    if plane is None:
        raise SystemExit("calibration failed -- nothing was saved")

    missing = [c for c in CLASS_NAMES.values() if c not in seen]
    if missing:
        print(f"warning: never saw {', '.join(missing)}. The desk region is "
              f"fitted only where cubes were seen, so a cube placed outside "
              f"it will be ignored. Consider re-running with all four in view.")

    path = plane.save(args.out)
    x0, y0, x1, y1 = (round(v) for v in plane.region)
    print(f"\nsaved {path}")
    print(f"  desk region  x {x0}-{x1}, y {y0}-{y1} of "
          f"{plane.frame_size[0]}x{plane.frame_size[1]}")
    print(f"  surface      bottom_y = {plane.slope:.2f} * height "
          f"+ {plane.intercept:.0f}")
    print("\nlive_demo.py and check_setup.py will use it automatically. "
          "Re-run this if the camera or desk moves.")


if __name__ == "__main__":
    main()
