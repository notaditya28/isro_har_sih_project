"""A learned model of the work surface, calibrated once per camera position.

Two failures motivate this, and a single idea fixes both.

Looking across a desk, image height encodes depth as well as height, so a cube
standing *behind* another reads as standing *on* it. Apparent size does not
always separate them: two cubes at similar depth are similar sizes whether one
is behind the other or on top of it.

Separately, anything in the room that is roughly cube-shaped and cube-coloured
-- a red t-shirt above all -- gets detected as a cube.

Both dissolve once the system knows where the work surface is. For a fixed
camera, cubes resting on the desk obey a lawful relationship between apparent
size and how low they sit in frame: further away means smaller *and* higher,
together. Fit that line and a cube's height above the desk can be measured in
cube-heights. A cube behind another measures ~0 and is on the desk; a cube on
top of another measures ~1. Anything outside the calibrated desk region is not
on the desk at all, which is where the t-shirt goes.
"""

import json
import os
from dataclasses import dataclass, field

CALIBRATION_FILE = "desk_calibration.json"

# Below this the fit is not a plausible work surface; see fit().
MIN_SLOPE = 0.25


@dataclass
class DeskPlane:
    """Where the work surface is, in image terms.

    `slope`/`intercept` map a cube's apparent height to the y of its bottom
    edge when it rests on the desk. `region` is the area of the frame the desk
    occupies, as (x0, y0, x1, y1) with a margin already applied.
    """

    slope: float
    intercept: float
    region: tuple
    samples: int = 0
    residual: float = 0.0
    frame_size: tuple = (0, 0)

    # -- geometry ---------------------------------------------------------
    def desk_y(self, height):
        """Where a cube of this apparent height would sit if on the desk."""
        return self.slope * height + self.intercept

    def elevation(self, det):
        """How far a cube is above the desk, in its own cube-heights.

        ~0 means resting on the surface, ~1 means one level up.
        """
        if det.h <= 0:
            return 0.0
        bottom = det.y + det.h / 2
        return (self.desk_y(det.h) - bottom) / det.h

    def in_region(self, det):
        x0, y0, x1, y1 = self.region
        return x0 <= det.x <= x1 and y0 <= det.y <= y1

    # -- persistence ------------------------------------------------------
    def to_dict(self):
        return {"slope": self.slope, "intercept": self.intercept,
                "region": list(self.region), "samples": self.samples,
                "residual": self.residual, "frame_size": list(self.frame_size)}

    def save(self, path=CALIBRATION_FILE):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        return path

    @classmethod
    def load(cls, path=CALIBRATION_FILE):
        if not os.path.exists(path):
            return None
        with open(path) as fh:
            d = json.load(fh)
        return cls(slope=d["slope"], intercept=d["intercept"],
                   region=tuple(d["region"]), samples=d.get("samples", 0),
                   residual=d.get("residual", 0.0),
                   frame_size=tuple(d.get("frame_size", (0, 0))))


@dataclass
class DeskCalibrator:
    """Collects cubes seen resting on the desk and fits a plane to them."""

    margin: float = 0.12          # fraction of frame added around the region
    levels: int = 4               # tallest tower the region must still cover
    samples: list = field(default_factory=list)

    def add(self, dets, frame_shape):
        self.frame_shape = frame_shape
        for d in dets:
            if d.w > 0 and d.h > 0:
                self.samples.append((d.h, d.y + d.h / 2, d.x, d.y))

    def fit(self):
        """-> (DeskPlane, message). Plane is None when the data is unusable."""
        n = len(self.samples)
        if n < 8:
            return None, (f"only {n} cube sightings; leave all four cubes on "
                          f"the desk, in view, and try again")

        heights = [s[0] for s in self.samples]
        if max(heights) - min(heights) < 0.08 * max(heights):
            return None, ("every cube looked the same size, so the desk's "
                          "slope cannot be measured -- spread the cubes out, "
                          "some near the camera and some further back")

        # Least squares on bottom_y = slope * height + intercept.
        mean_h = sum(heights) / n
        mean_b = sum(s[1] for s in self.samples) / n
        sxx = sum((h - mean_h) ** 2 for h in heights)
        sxy = sum((s[0] - mean_h) * (s[1] - mean_b) for s in self.samples)
        if sxx <= 0:
            return None, "cube sizes did not vary enough to fit the surface"
        slope = sxy / sxx
        intercept = mean_b - slope * mean_h

        # A camera looking down at a surface sees distant cubes as smaller AND
        # higher in frame, so the bottom edge must rise with apparent size:
        # slope > 0, always. A flat or negative slope means the samples were
        # not all cubes resting on the desk -- typically because stacking had
        # already begun -- and a wrong surface is far worse than none, because
        # it rejects the real tower's links.
        if slope < MIN_SLOPE:
            return None, (
                f"the fitted surface is impossible (slope {slope:.2f}, needs "
                f"to be at least {MIN_SLOPE}). Almost always this means a cube "
                f"was stacked or held during calibration. Lay all four flat on "
                f"the desk, spread near and far, and run it again.")
        residual = (sum((s[1] - (slope * s[0] + intercept)) ** 2
                        for s in self.samples) / n) ** 0.5

        h, w = self.frame_shape[:2]
        xs = [s[2] for s in self.samples]
        ys = [s[3] for s in self.samples]
        mx, my = self.margin * w, self.margin * h
        # Calibration sees cubes lying flat, but a finished tower rises well
        # above them. Without headroom the region would clip the top of the
        # very stack it exists to measure.
        headroom = self.levels * max(heights)
        region = (max(0, min(xs) - mx), max(0, min(ys) - my - headroom),
                  min(w, max(xs) + mx), min(h, max(ys) + my))

        plane = DeskPlane(slope=slope, intercept=intercept, region=region,
                          samples=n, residual=round(residual, 1),
                          frame_size=(w, h))
        # A cube's own height is the unit of elevation, so the fit has to be
        # tight relative to that or "one level up" is not measurable.
        typical = sum(heights) / n
        if residual > 0.45 * typical:
            return plane, (f"fit is loose (residual {residual:.0f}px against a "
                           f"typical cube height of {typical:.0f}px). It will "
                           f"work, but keep the camera still and re-run if "
                           f"stacking reads wrongly.")
        return plane, (f"fitted from {n} sightings, residual {residual:.0f}px "
                       f"against a typical cube height of {typical:.0f}px")
