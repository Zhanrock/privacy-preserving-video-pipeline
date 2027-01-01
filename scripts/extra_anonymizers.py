"""
extra_anonymizers.py -- two published anonymizers that do not come from our searches (run 2026-12-26-a)
=====================================================================================================
Imported by eval_scaled.py --extra and --opacity. No LLM calls.

Why: mock review 2 asks (S2) whether differentially private pixelization (DP-Pix; Fan, DBSec 2018) would change the
re-identification picture, and (S4) whether our "no-search" default is free of hindsight. These settings are fixed by
their published sources, not by anything we measured:

* DP-Pix (Fan 2018, Section 4): the region is cut into b x b cells, each cell's mean is released with Laplace noise of
  scale 255 m / (b^2 eps), and values are truncated to [0, 255]. m is the number of pixels in which neighbouring
  images may differ. Fan's defaults (Table 1): b = 16, m = 16, eps = 0.5. Fan works on grey images and extends to RGB
  "by considering each channel separately": one noise draw per cell and channel here. Applied to the padded face
  region only (Fan pixelizes whole images); the noise is seeded from the region's pixels and the setting key, so a run
  is repeatable.
* deface 1.5.0 (ORB-HD, the pip tool), its defaults: the face box grown by mask_scale 1.3 (scale_bb moves each edge
  out by 0.3 of the box size, so the region is 1.6 times the box), a box (mean) filter with a kernel of half the grown
  box in each dimension (cv2.blur, "bf = 2"), pasted inside the inscribed ellipse; "--boxes" pastes the whole box;
  "--replacewith mosaic" fills cells of mosaicsize 20 px with the cell's top-left pixel colour. Reimplemented from
  deface/deface.py (draw_det, scale_bb) of the 1.5.0 wheel. deface finds faces with CenterFace; here the filter is
  applied to the same face boxes as every other setting, so only the filter is compared.
* semi-transparent mask (run 2026-12-29-b; Korshunov et al., SPIE 8856, 2013, who recommend 90 % opacity because faces
  stay detectable): a black box blended over the padded face region, y = round((1 - opacity) x) in 8 bits. The
  "invert" variant is what an attacker who knows the opacity sees after dividing by (1 - opacity) again; only the
  8-bit rounding is lost.
* average face (run 2026-12-30-a): an opaque black mask over the padded region with one fixed picture drawn into the face
  box, the average of several thousand aligned LFW faces (scripts/make_average_face.py). The limiting case of k-Same (Newton
  et al., 2005) with k = everybody: no pixel of the region depends on the person; only the box does, as for a solid mask.
* average head (run 2026-12-30-b, keys avghead_q25, blackbox_q25): the same average cut wider, so that the region is the face box
  grown on every side by q % of the face width and has no black rim; blackbox is a black mask over the same region.
"""

from __future__ import annotations

import functools
import os
import zlib
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ExtraSpec:
    method: str            # dppix | deface_blur | deface_mosaic
    strength: float = 16   # dppix: cell size b in px (absolute) or cells across the face (relative); mosaic: cell px
    mode: str = "absolute"
    padding: int = 8       # dppix only; deface uses its own mask scale
    m: int = 16            # dppix
    eps: float = 0.5       # dppix
    mask_scale: float = 1.3
    ellipse: bool = True
    invert: bool = False   # opacity only: the attacker's view after undoing the blend
    jpeg: int = 0          # opacity only: JPEG quality of the released frame (0 = uncompressed; run 2026-12-29-c)

    @property
    def key(self) -> str:
        if self.method in ("dp2body", "personmask", "personbox"):
            return self.method
        if self.method == "dp2face":
            return "dp2face" + (f"_q{self.strength:.0f}" if self.strength else "")
        if self.method in ("avghead", "blackbox", "bgonly", "flatbox"):
            return f"{self.method}_q{self.strength:g}"
        if self.method == "avgface":
            return f"avgface_p{self.padding}"
        if self.method == "opacity":
            return f"opacity_{self.strength:g}_p{self.padding}" + (f"_j{self.jpeg}" if self.jpeg else "") + ("_inv" if self.invert else "")
        if self.method == "dppix":
            return f"dppix_{self.mode[0]}{self.strength:g}_m{self.m}_e{self.eps:g}_p{self.padding}"
        if self.method == "deface_blur":
            return f"deface_blur_s{self.mask_scale:g}_{'ellipse' if self.ellipse else 'box'}"
        return f"deface_mosaic_{self.strength:g}_s{self.mask_scale:g}"


def laplace_scale(b: int, m: int, eps: float) -> float:
    """Fan (2018): sensitivity of the cell mean is 255 m / b^2, so the Laplace scale is 255 m / (b^2 eps)."""
    return 255.0 * m / (b * b * eps)


def _region(frame, box, padding):
    h, w = frame.shape[:2]
    x, y, bw, bh = box
    x1, y1 = max(0, int(x) - padding), max(0, int(y) - padding)
    x2, y2 = min(w, int(x) + int(bw) + padding), min(h, int(y) + int(bh) + padding)
    return x1, y1, x2, y2


def dppix(frame, box, spec: ExtraSpec):
    out = frame.copy()
    x1, y1, x2, y2 = _region(frame, box, spec.padding)
    if x2 <= x1 or y2 <= y1:
        return out
    b = int(round(spec.strength)) if spec.mode == "absolute" else max(1, int(round(box[2] / max(spec.strength, 1e-6))))
    roi = out[y1:y2, x1:x2].astype(np.float64)
    seed = zlib.crc32(np.ascontiguousarray(frame[y1:y2, x1:x2]).tobytes()) ^ zlib.crc32(spec.key.encode())
    rng = np.random.default_rng(seed)
    scale = laplace_scale(b, spec.m, spec.eps)
    for cy in range(0, roi.shape[0], b):
        for cx in range(0, roi.shape[1], b):
            cell = roi[cy:cy + b, cx:cx + b]
            # Fan divides by b^2 for every cell; edge cells of a cropped region are smaller, so use their own area
            mean = cell.reshape(-1, cell.shape[-1]).mean(0)
            cell[...] = np.clip(mean + rng.laplace(0.0, scale, size=mean.shape), 0, 255)
    out[y1:y2, x1:x2] = np.round(roi).astype(frame.dtype)
    return out


def scale_bb(x1, y1, x2, y2, mask_scale=1.0):
    """deface 1.5.0 scale_bb, verbatim in effect."""
    s = mask_scale - 1.0
    h, w = y2 - y1, x2 - x1
    return np.round([x1 - w * s, y1 - h * s, x2 + w * s, y2 + h * s]).astype(int)


def deface_filter(frame, box, spec: ExtraSpec):
    out = frame.copy()
    H, W = frame.shape[:2]
    x, y, bw, bh = (int(v) for v in box)
    x1, y1, x2, y2 = scale_bb(x, y, x + bw, y + bh, spec.mask_scale)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)   # deface's numpy slicing clips the same way
    if x2 - x1 < 2 or y2 - y1 < 2:
        return out
    if spec.method == "deface_blur":
        roi = out[y1:y2, x1:x2]
        blurred = cv2.blur(roi, (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)))
        if spec.ellipse:
            hh, ww = y2 - y1, x2 - x1
            yy, xx = np.ogrid[:hh, :ww]
            cy, cx, ry, rx = hh // 2, ww // 2, max(hh // 2, 1), max(ww // 2, 1)
            inside = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1      # skimage.draw.ellipse: strict interior
            roi[inside] = blurred[inside]
        else:
            out[y1:y2, x1:x2] = blurred
        return out
    if spec.method == "deface_mosaic":
        size = int(spec.strength)
        for yy in range(y1, y2, size):
            for xx in range(x1, x2, size):
                colour = frame[yy, xx].copy()
                out[yy:min(y2, yy + size - 1) + 1, xx:min(x2, xx + size - 1) + 1] = colour   # cv2.rectangle is inclusive
        return out
    raise ValueError(spec.method)


def opacity_mask(frame, box, spec: ExtraSpec):
    out = frame.copy()
    x1, y1, x2, y2 = _region(frame, box, spec.padding)
    if x2 <= x1 or y2 <= y1:
        return out
    keep = 1.0 - spec.strength / 100.0
    if not 0.0 < keep <= 1.0:
        raise ValueError("opacity must be in [0, 100)")
    out[y1:y2, x1:x2] = np.round(out[y1:y2, x1:x2].astype(np.float64) * keep).astype(frame.dtype)
    if spec.jpeg:                                   # the whole released frame is compressed, as a stream would be
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, spec.jpeg])
        assert ok
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if spec.invert:
        out[y1:y2, x1:x2] = np.clip(np.round(out[y1:y2, x1:x2].astype(np.float64) / keep), 0, 255).astype(frame.dtype)
    return out


AVERAGE_FACE = os.environ.get("AVERAGE_FACE", "/tmp/average_face.png")


@functools.lru_cache(maxsize=2)
def _average_face(path):
    im = cv2.imread(path)
    if im is None:
        raise FileNotFoundError(f"{path}: run scripts/make_average_face.py first")
    return im


def average_face_mask(frame, box, spec: ExtraSpec, path=None):
    """Nothing but the frame's size, the box and whether the frame is grey enters the padded region."""
    out, face = frame.copy(), _average_face(path or AVERAGE_FACE)
    x1, y1, x2, y2 = _region(frame, box, spec.padding)
    if x2 <= x1 or y2 <= y1:
        return out
    out[y1:y2, x1:x2] = 0
    x, y, w, h = (int(v) for v in box)
    if np.array_equal(frame[..., 0], frame[..., 1]) and np.array_equal(frame[..., 1], frame[..., 2]):
        face = cv2.cvtColor(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    face = cv2.resize(face, (w, h), interpolation=cv2.INTER_AREA if w < face.shape[1] else cv2.INTER_LINEAR)
    H, W = frame.shape[:2]
    a, b, c, d = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    out[b:d, a:c] = face[b - y:d - y, a - x:c - x]
    return out


MARGIN = 0.6                                        # of the face width: how far the wide average reaches beyond the box


def region_mask(frame, box, spec: ExtraSpec, path=None):
    """avghead / blackbox: the box grown by strength % of its width on every side."""
    out, (x, y, w, h) = frame.copy(), (int(v) for v in box)
    m = int(round(w * spec.strength / 100))
    H, W = frame.shape[:2]
    a, b, c, d = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
    if c <= a or d <= b:
        return out
    if spec.method == "blackbox":
        out[b:d, a:c] = 0
        return out
    if spec.method == "bgonly":                      # control (run 2026-12-30-c): the whole column of the head and the body is black
        out[b:, a:c] = 0
        return out
    if spec.strength > 100 * MARGIN:
        raise ValueError("the average does not reach that far")
    wide = _average_face((path or AVERAGE_FACE).replace(".png", "_wide.png"))
    if np.array_equal(frame[..., 0], frame[..., 1]) and np.array_equal(frame[..., 1], frame[..., 2]):
        wide = cv2.cvtColor(cv2.cvtColor(wide, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    M = int(round(MARGIN * w))
    wide = cv2.resize(wide, (w + 2 * M, h + 2 * M), interpolation=cv2.INTER_AREA if w + 2 * M < wide.shape[1] else cv2.INTER_LINEAR)
    out[b:d, a:c] = wide[b - y + M:d - y + M, a - x + M:c - x + M]
    if spec.method == "flatbox":                     # control (run 2026-12-31-f): the average head without the head, one mean colour
        out[b:d, a:c] = np.round(out[b:d, a:c].reshape(-1, 3).mean(0)).astype(np.uint8)
    return out


@functools.lru_cache(maxsize=1)
def _rel_landmarks(path):
    return np.load(path)


def box_landmarks(box, path=None):
    """Where the five landmarks lie in an average face box: what an attacker who sees only the box can align on."""
    rel = _rel_landmarks((path or AVERAGE_FACE).replace(".png", "_landmarks.npy"))
    return (np.array(box[:2]) + rel * np.array(box[2:])).astype(np.float32)


def view(im, box, k, size):
    """A square of k face widths centred on the box, black outside the image, resized to size x size; k = 0: the whole image."""
    if k:
        x, y, w, h = box
        r = k * w / 2
        x1, y1 = int(round(x + w / 2 - r)), int(round(y + h / 2 - r))
        n = max(int(round(2 * r)), 2)
        out = np.zeros((n, n, 3), im.dtype)
        a, b, c, d = max(0, x1), max(0, y1), min(im.shape[1], x1 + n), min(im.shape[0], y1 + n)
        if c > a and d > b:
            out[b - y1:d - y1, a - x1:c - x1] = im[b:d, a:c]
        im = out
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA if im.shape[1] > size else cv2.INTER_LINEAR)


def person_view(im, box):
    """Head and body: 2.5 face widths wide, from half a face width above the box down to 5 face widths, cut at the frame."""
    x, y, w, h = box
    x0, y0 = int(round(x + w / 2 - 1.25 * w)), int(round(y - 0.5 * w))
    return im[max(y0, 0):max(y0 + int(round(5 * w)), 2), max(x0, 0):max(x0 + int(round(2.5 * w)), 2)]


def anonymize(frame, box, spec: ExtraSpec):
    if spec.method in ("avghead", "blackbox", "bgonly", "flatbox"):
        return region_mask(frame, box, spec)
    if spec.method in ("dp2body", "personmask", "personbox"):      # every person in the frame, found by a detector; the face box is not used (run 2027-01-01-b)
        from third_party import whole_person

        return whole_person(frame, spec.method)
    if spec.method == "dp2face":                     # published generative anonymizer (run 2026-12-31-a)
        from third_party import dp2face

        m = int(round(spec.strength / 100 * box[2]))
        return dp2face(frame, (box[0] - m, box[1] - m, box[2] + 2 * m, box[3] + 2 * m))
    if spec.method == "avgface":
        return average_face_mask(frame, box, spec)
    if spec.method == "opacity":
        return opacity_mask(frame, box, spec)
    return dppix(frame, box, spec) if spec.method == "dppix" else deface_filter(frame, box, spec)


def extra_grid() -> list:
    """The settings of run 2026-12-26-a, fixed before the run from the two sources above (plus controls)."""
    from privacy_pipeline.attacks.reid_eval import AnonSpec

    return [AnonSpec("clear"), AnonSpec("solid"),
            ExtraSpec("dppix", 16, "absolute", 8, 16, 0.5),          # Fan's defaults (registered)
            ExtraSpec("dppix", 16, "absolute", 8, 16, 0.1),          # Fan's eps sweep, ends
            ExtraSpec("dppix", 16, "absolute", 8, 16, 1.0),
            ExtraSpec("dppix", 16, "absolute", 8, 1, 0.5),           # one-pixel neighbourhood: weakest guarantee
            AnonSpec("pixelate", 16, "absolute", 8),                 # the same cells without noise
            ExtraSpec("dppix", 7, "relative", 8, 16, 0.5),           # our 29 px cap setting's cells, with DP noise
            ExtraSpec("dppix", 7, "relative", 8, 1, 0.5),
            ExtraSpec("deface_blur", mask_scale=1.3, ellipse=True),  # deface default (registered)
            ExtraSpec("deface_blur", mask_scale=1.3, ellipse=False), # --boxes
            ExtraSpec("deface_mosaic", 20, mask_scale=1.3)]          # --replacewith mosaic


def opacity_grid() -> list:
    """The settings of run 2026-12-29-b, fixed before the run: 90 % is the published recommendation (registered)."""
    from privacy_pipeline.attacks.reid_eval import AnonSpec

    return [AnonSpec("clear"), AnonSpec("solid")] + [
        ExtraSpec("opacity", o, "relative", 8, invert=inv) for o in (80, 90, 95, 98) for inv in (False, True)]


def opacity_jpeg_grid() -> list:
    """The settings of run 2026-12-29-c, fixed before the run: the masks of 29-b after JPEG compression of the frame."""
    from privacy_pipeline.attacks.reid_eval import AnonSpec

    return [AnonSpec("clear"), AnonSpec("solid")] + [
        ExtraSpec("opacity", o, "relative", 8, invert=inv, jpeg=q) for o in (90, 95) for q in (75, 50, 30) for inv in (False, True)]
