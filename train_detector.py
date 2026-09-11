"""Retrain the cube detector on the auto-labelled, trial-grouped dataset.

Trained at imgsz=1280 deliberately. The shipped weights were trained at 640,
which is why the yellow cube -- the most foreshortened level of the tower --
fell below the detector's scale and was missed in 60% of top-diagonal frames.
Training and inference at the same higher resolution removes that gap.

    python train_detector.py                 # from the pretrained yolo11n
    python train_detector.py --from best.pt  # continue from current weights
"""

import argparse, os, shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_auto/data.yaml")
    ap.add_argument("--from", dest="weights", default="yolo11n.pt",
                    help="starting weights")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=8,
                    help="8 GB of VRAM at 1280 does not take much more")
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="cubes_1280")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--out", default="best_v2.pt")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        name=args.name,
        patience=args.patience,
        # The corpus is one bench under steady light, so heavy colour jitter
        # would only blur the one cue that actually separates the classes.
        hsv_h=0.010, hsv_s=0.30, hsv_v=0.25,
        degrees=5.0, translate=0.08, scale=0.35, shear=0.0,
        # Mirroring is safe here: the detector only localises coloured cubes,
        # and the stacking order is decided downstream from geometry.
        fliplr=0.5,
        mosaic=0.5, mixup=0.0,
        seed=1337, val=True, plots=True,
    )

    src = os.path.join("runs", "detect", args.name, "weights", "best.pt")
    if os.path.exists(src):
        shutil.copy(src, args.out)
        print(f"\ncopied {src} -> {args.out}")
    else:
        print(f"\nexpected weights at {src} but they are not there")


if __name__ == "__main__":
    main()
