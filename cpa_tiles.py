"""Collagen proportionate area (CPA) of whole slides, computed tile by tile.

Ported from topo_i2i/tools/cpa_eval.py. The stitched pipeline

    reconstruct.py -> nnUNetv2_predict (Dataset314_SR_light) -> apply_he_mask.py
        -> fill_tissue_holes.py -> compare_psr.py

writes a reconstructed slide, nnU-Net's whole-slide output and two more full
size masks per member per slide. CPA is a ratio of PIXEL COUNTS, so it only
needs, per tile, how many pixels are tissue and how many are SR -- summed over
the slide. This computes those counts without ever holding or writing a slide:

  stitch      tiles are upscaled saved_size -> tile_size with Lanczos, as
              utils.reconstruct_wsi does, onto the same non-overlapping grid. A
              grid cell without a tile is zeros, as on the stitched canvas.
  nnU-Net     2D nnU-Net predicts with a sliding window over the WHOLE image,
              so a bare tile would be predicted without its surroundings. The
              window walks the slide exactly as nnU-Net's would -- same crop to
              the nonzero bounding box, same steps (step 0.5), same Gaussian,
              same mirroring -- but the image is streamed one band of tile rows
              at a time and logits are held for one band plus a patch.
              ZScoreNormalization is over the whole cropped image, so the mean
              and std come from a first pass over the slide's tiles; per-tile
              statistics would change the prediction.
  H&E mask    pixelwise, so per tile is exact. --he_masks takes the same
              whole-slide masks apply_he_mask.py takes (resized nearest-neighbour
              to the canvas, as apply_mask does); without it the per-tile masks
              in <case>/masks/ are used.
  fill holes  a hole can span tiles. Each tile labels its background
              (4-connected, as binary_fill_holes) and keeps only its four edge
              rows; a union-find joins regions across tile edges, and any joined
              region that never reaches the slide border is a hole. Filling turns
              background into tissue (label 1, as fill_tissue_holes.py), so only
              the tissue count changes.

    CPA = sr / (tissue + sr + hole)      == compare_psr.compute_psr_fraction
                                            on the filled whole-slide mask

What can differ from the stitched run is floating-point arithmetic in the
logit accumulation. --check_old measures it against finished whole-slide masks.

    python cpa_tiles.py \\
        --he_tiles  /path/tiles/testA --pred /path/inference/model_01 \\
        --he_masks  /path/HE_tissue \\
        --nnunet_model /path/nnUNet_results/Dataset314_SR_light/nnUNetTrainer__nnUNetPlans__2d \\
        --data_range 1,5 --outdir /path/cpa_tiles/model_01

--pred is any tree of <case>/images/<tile>.<ext> on the H&E tiling's grid:
generated SR, or real SR tiles cut on the same grid.

Saved under --outdir (a few MB):
  slides/<case>.json          counts, CPA, timing, normalisation for one slide
  slides/<case>_tiles.csv     per tile: tissue, SR and filled-hole pixels
  thumbs/<case>.png / .npy    the final label map at 1/--thumb scale
  cpa_wsi.csv                 one row per slide

A slide whose slides/<case>.json exists is skipped (--force redoes it), so a
job that ran out of time resumes where it stopped. cpa_ensemble.py turns the
per-member outputs into ensemble mean, variance and MAE against real SR.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None
EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")


def slide_key(name: str, strip_prefix: bool) -> str:
    """Matching key for a slide file name: no extension, no quotes, and with
    --strip_prefix no first '_' token -- the rule of apply_he_mask.py and
    compare_psr.py, so SR_slide and HE_slide meet on 'slide'."""
    stem = os.path.splitext(os.path.basename(name))[0].strip("'\"")
    if strip_prefix:
        parts = stem.split("_", 1)
        if len(parts) > 1:
            return parts[1]
    return stem


# --------------------------------------------------------------------- tiling

class Slide:
    """One case of the H&E tiling: its grid and where each tile lives."""

    def __init__(self, he_root: str, case: str):
        self.case = case
        self.he_dir = os.path.join(he_root, case)
        meta = os.path.join(self.he_dir, "tiles_metadata.csv")
        with open(meta, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError("%s is empty" % meta)
        sources = {r["source_file"] for r in rows}
        if len(sources) != 1:
            raise ValueError("%s: more than one source_file %s" % (meta, sorted(sources)))
        self.source = sources.pop().strip("'\"")
        sizes = {int(r["tile_size"]) for r in rows}
        if len(sizes) != 1:
            raise ValueError("%s: mixed tile sizes %s" % (meta, sorted(sizes)))
        self.ts = sizes.pop()
        self.tiles: Dict[Tuple[int, int], str] = {}          # (row, col) -> tile name
        self.xy: Dict[str, Tuple[int, int]] = {}
        for r in rows:
            x, y = int(r["x"]), int(r["y"])
            if x % self.ts or y % self.ts:
                raise ValueError("%s: tile %s at (%d, %d) is off the %d px grid"
                                 % (meta, r["tile_name"], x, y, self.ts))
            name = os.path.splitext(r["tile_name"])[0]
            self.tiles[(y // self.ts, x // self.ts)] = name
            self.xy[name] = (x, y)
        # The stitched canvas ends at the last tile, as in reconstruct_wsi.
        self.R = max(rc[0] for rc in self.tiles) + 1
        self.C = max(rc[1] for rc in self.tiles) + 1
        self.H, self.W = self.R * self.ts, self.C * self.ts

    def check_grid(self, pred_root: str) -> None:
        """If the prediction side carries its own tiling metadata (real SR
        does), it must put every tile where the H&E does -- else the H&E mask
        cuts out the wrong tissue."""
        meta = os.path.join(pred_root, self.case, "tiles_metadata.csv")
        if not os.path.isfile(meta):
            return
        with open(meta, newline="") as f:
            other = {os.path.splitext(r["tile_name"])[0]: (int(r["x"]), int(r["y"]))
                     for r in csv.DictReader(f)}
        bad = [t for t, xy in self.xy.items() if other.get(t) != xy]
        if bad or len(other) != len(self.xy):
            raise ValueError("%s: grid differs from the H&E's (%d of %d tiles disagree, %d vs %d "
                             "tiles)" % (meta, len(bad), len(self.xy), len(other), len(self.xy)))


def find_file(directory: str, stem: str, ext_hint: List[str]) -> Optional[str]:
    """<directory>/<stem><ext>, trying the extension that worked last first."""
    for ext in ext_hint + [e for e in EXTS if e not in ext_hint]:
        p = os.path.join(directory, stem + ext)
        if os.path.isfile(p):
            if ext_hint[:1] != [ext]:
                ext_hint[:] = [ext]
            return p
    return None


class WholeSlideMask:
    """A whole-slide H&E tissue mask, served tile by tile.

    Resized to the stitched canvas exactly as apply_he_mask.apply_mask resizes
    it to the reconstructed PSR mask (nearest-neighbour on the >0 footprint),
    so the tissue cut out here is the tissue cut out there."""

    def __init__(self, path: str, H: int, W: int):
        import tifffile

        a = tifffile.imread(path)
        if a.ndim > 2:
            a = a[..., 0]
        tissue = a > 0
        if tissue.shape != (H, W):
            img = Image.fromarray(tissue.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)
            tissue = np.asarray(img) > 0
        self.path = path
        self.tissue = tissue

    def tile(self, rc: Tuple[int, int], ts: int) -> np.ndarray:
        r, c = rc
        return self.tissue[r * ts:(r + 1) * ts, c * ts:(c + 1) * ts]


class TileSource:
    """Loads a slide's tiles at stitched resolution, as reconstruct places them."""

    def __init__(self, slide: Slide, pred_root: str, workers: int,
                 he_mask: Optional[WholeSlideMask] = None):
        self.slide = slide
        self.img_dir = os.path.join(pred_root, slide.case, "images")
        self.mask_dir = os.path.join(slide.he_dir, "masks")
        self.he_mask = he_mask
        self.pool = ThreadPoolExecutor(workers)
        self._img_ext: List[str] = []
        self._mask_ext: List[str] = []
        self.missing_pred: List[str] = []
        self.missing_mask = 0

    def rgb(self, rc: Tuple[int, int]) -> Optional[np.ndarray]:
        name = self.slide.tiles.get(rc)
        if name is None:
            return None
        path = find_file(self.img_dir, name, self._img_ext)
        if path is None:
            self.missing_pred.append(name)
            return None
        with Image.open(path) as im:
            im = im.convert("RGB")
            ts = self.slide.ts
            if im.size != (ts, ts):
                im = im.resize((ts, ts), Image.LANCZOS)
            return np.asarray(im, dtype=np.uint8)

    def tissue(self, rc: Tuple[int, int]) -> Optional[np.ndarray]:
        if self.he_mask is not None:
            return self.he_mask.tile(rc, self.slide.ts)
        name = self.slide.tiles.get(rc)
        if name is None:
            return None
        path = find_file(self.mask_dir, name, self._mask_ext)
        if path is None:
            self.missing_mask += 1
            return None
        with Image.open(path) as im:
            ts = self.slide.ts
            if im.size != (ts, ts):
                im = im.resize((ts, ts), Image.NEAREST)
            a = np.asarray(im)
        return (a[..., 0] if a.ndim == 3 else a) > 0

    def row(self, r: int) -> List[Optional[np.ndarray]]:
        return list(self.pool.map(self.rgb, [(r, c) for c in range(self.slide.C)]))


# ------------------------------------------------------- pass 1: crop + z-score

def slide_stats(src: TileSource) -> Tuple[Tuple[int, int, int, int], np.ndarray, np.ndarray]:
    """nnU-Net crops to the bounding box of nonzero pixels, then z-scores each
    channel over that box. Every nonzero pixel is inside the box, so the sums
    over the whole canvas ARE the sums over the box; only the pixel count
    needs the box. -> (y0, y1, x0, x1), mean[3], std[3]."""
    s = np.zeros(3)
    q = np.zeros(3)
    y0 = x0 = 1 << 60
    y1 = x1 = -1
    ts = src.slide.ts
    for r in range(src.slide.R):
        for c, a in enumerate(src.row(r)):
            if a is None:
                continue
            f = a.reshape(-1, 3).astype(np.float64)
            s += f.sum(0)
            q += (f * f).sum(0)
            nz = a.any(axis=2)
            rows, cols = np.flatnonzero(nz.any(1)), np.flatnonzero(nz.any(0))
            if rows.size:
                y0, y1 = min(y0, r * ts + rows[0]), max(y1, r * ts + rows[-1] + 1)
                x0, x1 = min(x0, c * ts + cols[0]), max(x1, c * ts + cols[-1] + 1)
    if y1 < 0:
        raise ValueError("slide %s is entirely zero" % src.slide.case)
    n = float((y1 - y0) * (x1 - x0))
    mean = s / n
    std = np.sqrt(np.maximum(q / n - mean * mean, 0.0))
    return (int(y0), int(y1), int(x0), int(x1)), mean, std


# ------------------------------------------------------ pass 2: sliding window

def stream_slide(src: TileSource, bbox, mean, std, predict: Callable, to_seg: Callable,
                 patch: int, steps: Tuple[List[int], List[int]], gaussian, batch: int,
                 device, on_band: Callable) -> None:
    """Walk nnU-Net's windows over the slide, top to bottom, holding only the
    logits of one tile row plus a patch. When the next window row starts
    below a tile row, nothing can add to that row any more: it is turned
    into labels and handed to on_band(row, labels[ts, W]) -- outside the
    crop box (no window ever covered it) the label is 0, as nnU-Net leaves it
    when it reverts the crop."""
    import torch

    ts, W = src.slide.ts, src.slide.W
    y0, y1, x0, x1 = bbox
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device).view(3, 1, 1)
    std_t = torch.tensor(np.maximum(std, 1e-8), dtype=torch.float32, device=device).view(3, 1, 1)
    gauss = gaussian.to(device=device, dtype=torch.float32)

    hb = ts + patch
    logits = weight = None
    buf_y0 = 0
    cache: Dict[int, np.ndarray] = {}

    def tile_row(r: int) -> np.ndarray:
        if r not in cache:
            out = np.zeros((ts, W, 3), dtype=np.uint8)
            for c, a in enumerate(src.row(r)):
                if a is not None:
                    out[:, c * ts:(c + 1) * ts] = a
            cache[r] = out
        return cache[r]

    def finalize() -> None:
        nonlocal buf_y0
        r = buf_y0 // ts
        if logits is None:
            on_band(r, np.zeros((ts, W), dtype=np.uint8))
        else:
            w = weight[:ts]
            band = to_seg(logits[:, :ts] / w.clamp_min(1e-12))
            band = torch.where(w > 0, band, torch.zeros_like(band))
            on_band(r, band.to("cpu").numpy().astype(np.uint8))
            logits[:, :hb - ts] = logits[:, ts:].clone()
            logits[:, hb - ts:] = 0
            weight[:hb - ts] = weight[ts:].clone()
            weight[hb - ts:] = 0
        for k in [k for k in cache if k <= r]:
            del cache[k]
        buf_y0 += ts

    for sy in steps[0]:
        y = y0 + sy
        while buf_y0 + ts <= y:
            finalize()
        # The window rows [y, y + patch) of the crop box, normalised.
        r0, r1 = y // ts, (y + patch - 1) // ts
        strip = np.concatenate([tile_row(r) for r in range(r0, r1 + 1)], axis=0)
        strip = strip[y - r0 * ts: y - r0 * ts + patch, x0:x1]
        img = torch.from_numpy(np.ascontiguousarray(strip)).to(device)
        img = (img.permute(2, 0, 1).float() - mean_t) / std_t
        for i in range(0, len(steps[1]), batch):
            xs = steps[1][i:i + batch]
            out = predict(torch.stack([img[:, :, sx:sx + patch] for sx in xs]))
            if logits is None:
                logits = torch.zeros((out.shape[1], hb, W), dtype=torch.float32, device=device)
                weight = torch.zeros((hb, W), dtype=torch.float32, device=device)
            yy = y - buf_y0
            for j, sx in enumerate(xs):
                xx = x0 + sx
                logits[:, yy:yy + patch, xx:xx + patch] += out[j].float() * gauss
                weight[yy:yy + patch, xx:xx + patch] += gauss
    while buf_y0 < src.slide.H:
        finalize()


# ---------------------------------------------------------- per-tile counting

class Counter:
    """H&E mask, counts and the hole bookkeeping, one tile at a time.

    A tile keeps its tissue / SR counts, the size of each 4-connected
    background region and the region labels along its four edges -- a few KB
    -- instead of its mask."""

    def __init__(self, src: TileSource, thumb: int):
        self.src = src
        s = src.slide
        self.k = thumb
        self.thumb = np.zeros((math.ceil(s.H / thumb), math.ceil(s.W / thumb)), dtype=np.uint8)
        self.counts: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self.sizes: Dict[Tuple[int, int], np.ndarray] = {}
        self.edges: Dict[Tuple[int, int], Tuple[np.ndarray, ...]] = {}

    def band(self, r: int, labels: np.ndarray) -> None:
        ts, k = self.src.slide.ts, self.k
        for c in range(self.src.slide.C):
            seg = labels[:, c * ts:(c + 1) * ts].copy()
            tissue = self.src.tissue((r, c))
            if tissue is None:
                seg[:] = 0                       # no H&E mask tile: zero, as on the canvas
            else:
                seg[~tissue] = 0
            self.add((r, c), seg)
            self.thumb[(r * ts) // k:((r + 1) * ts) // k,
                       (c * ts) // k:((c + 1) * ts) // k] = seg[::k, ::k]

    def add(self, rc: Tuple[int, int], seg: np.ndarray) -> None:
        self.counts[rc] = (int((seg == 1).sum()), int((seg == 2).sum()))
        lab, n = ndimage.label(seg == 0)         # default structure: 4-connected
        self.sizes[rc] = np.bincount(lab.ravel(), minlength=n + 1)[1:].astype(np.int64)
        self.edges[rc] = (lab[0].copy(), lab[-1].copy(), lab[:, 0].copy(), lab[:, -1].copy())

    def holes(self) -> Dict[Tuple[int, int], int]:
        """Filled-hole pixels per tile: background regions, joined across tile
        edges, that never touch the slide border."""
        R, C = self.src.slide.R, self.src.slide.C
        offset, total = {}, 0
        for rc in sorted(self.sizes):
            offset[rc] = total
            total += len(self.sizes[rc])
        parent = np.arange(total)

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def join(a: np.ndarray, oa: int, b: np.ndarray, ob: int) -> None:
            keep = (a > 0) & (b > 0)
            for u, v in set(zip(a[keep].tolist(), b[keep].tolist())):
                ru, rv = find(oa + u - 1), find(ob + v - 1)
                if ru != rv:
                    parent[ru] = rv

        for (r, c), (top, bottom, left, right) in self.edges.items():
            if c + 1 < C:
                join(right, offset[(r, c)], self.edges[(r, c + 1)][2], offset[(r, c + 1)])
            if r + 1 < R:
                join(bottom, offset[(r, c)], self.edges[(r + 1, c)][0], offset[(r + 1, c)])
        outside = set()
        for (r, c), (top, bottom, left, right) in self.edges.items():
            o = offset[(r, c)]
            for edge, on_border in ((top, r == 0), (bottom, r == R - 1),
                                    (left, c == 0), (right, c == C - 1)):
                if on_border:
                    outside.update(find(o + v - 1) for v in np.unique(edge[edge > 0]).tolist())
        out = {}
        for rc, sizes in self.sizes.items():
            o = offset[rc]
            hole = [i for i in range(len(sizes)) if find(o + i) not in outside]
            out[rc] = int(sizes[hole].sum()) if hole else 0
        return out


# ------------------------------------------------------------------- nnU-Net

def load_nnunet(model_dir: str, fold: str, checkpoint: str, device, mirror: bool, amp: bool):
    """The trained network and the pieces of nnU-Net's own inference this
    reuses: patch size, mirroring axes, the Gaussian, the window steps and
    the logits -> labels conversion."""
    import itertools

    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.inference.sliding_window_prediction import (compute_gaussian,
                                                              compute_steps_for_sliding_window)

    pr = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=mirror,
                         perform_everything_on_device=True, device=device, verbose=False,
                         verbose_preprocessing=False, allow_tqdm=False)
    pr.initialize_from_trained_model_folder(model_dir, use_folds=(int(fold) if fold.isdigit() else fold,),
                                            checkpoint_name=checkpoint)
    cm = pr.configuration_manager
    norm = list(cm.normalization_schemes)
    if any(n != "ZScoreNormalization" for n in norm) or any(cm.use_mask_for_norm):
        sys.exit("this reproduces ZScoreNormalization without a mask only; the plans say %s / %s"
                 % (norm, cm.use_mask_for_norm))
    if list(pr.plans_manager.transpose_forward) != [0, 1, 2]:
        sys.exit("plans transpose the image (%s); not supported" % pr.plans_manager.transpose_forward)
    patch = list(cm.patch_size)
    if len(patch) != 2 or patch[0] != patch[1]:
        sys.exit("expected a square 2D patch, got %s" % patch)

    net = pr.network
    getattr(net, "_orig_mod", net).load_state_dict(pr.list_of_parameters[0])
    net = net.to(device).eval()
    axes = [m + 2 for m in (pr.allowed_mirroring_axes or ())] if mirror else []
    combos = [c for i in range(len(axes)) for c in itertools.combinations(axes, i + 1)]
    autocast = amp and device.type == "cuda"

    @torch.inference_mode()
    def predict(x):
        # nnU-Net's _internal_maybe_mirror_and_predict, batched.
        with torch.autocast(device.type, enabled=autocast):
            p = net(x).float()
            for ax in combos:
                p += torch.flip(net(torch.flip(x, ax)), ax).float()
        return p / (len(combos) + 1)

    @torch.inference_mode()
    def to_seg(logits):
        return pr.label_manager.convert_logits_to_segmentation(logits)

    gaussian = compute_gaussian(tuple(patch), sigma_scale=1. / 8, value_scaling_factor=10,
                                device=device)
    steps = lambda h, w: compute_steps_for_sliding_window((h, w), tuple(patch), 0.5)
    info = {"patch": patch, "mirror_axes": list(pr.allowed_mirroring_axes or ()) if mirror else [],
            "normalization": norm, "regions": bool(pr.label_manager.has_regions)}
    return predict, to_seg, patch[0], gaussian, steps, info


# --------------------------------------------------------------------- driver

def run_slide(slide: Slide, pred_root: str, predict, to_seg, patch, gaussian, steps_fn, device,
              info, he_mask: Optional[WholeSlideMask] = None, batch: int = 8, workers: int = 8,
              thumb: int = 16) -> dict:
    t0 = time.time()
    slide.check_grid(pred_root)
    src = TileSource(slide, pred_root, workers, he_mask)
    bbox, mean, std = slide_stats(src)
    if src.missing_pred:
        raise FileNotFoundError("%s: %d of %d tiles have no prediction under %s (first: %s)"
                                % (slide.case, len(src.missing_pred), len(slide.tiles),
                                   src.img_dir, src.missing_pred[0]))
    y0, y1, x0, x1 = bbox
    if y1 - y0 < patch or x1 - x0 < patch:
        raise ValueError("%s: the image is smaller than one %d px patch" % (slide.case, patch))
    t1 = time.time()
    counter = Counter(src, thumb)
    steps = steps_fn(y1 - y0, x1 - x0)
    stream_slide(src, bbox, mean, std, predict, to_seg, patch, steps, gaussian, batch,
                 device, counter.band)
    holes = counter.holes()
    t2 = time.time()

    rows = []
    tot = [0, 0, 0]
    for rc in sorted(counter.counts):
        n1, n2 = counter.counts[rc]
        h = holes.get(rc, 0)
        tot[0] += n1
        tot[1] += n2
        tot[2] += h
        name = slide.tiles.get(rc)
        if name is not None or n1 or n2 or h:
            rows.append([slide.case, name or "", rc[1] * slide.ts, rc[0] * slide.ts, n1, n2, h])
    denom = tot[0] + tot[1] + tot[2]
    return {
        "case": slide.case, "source_file": slide.source, "tiles": len(slide.tiles),
        "grid": [slide.R, slide.C], "tile_size": slide.ts, "crop_bbox": [y0, y1, x0, x1],
        "mean": mean.tolist(), "std": std.tolist(), "windows": len(steps[0]) * len(steps[1]),
        "tissue_px": tot[0], "sr_px": tot[1], "hole_px": tot[2],
        "cpa": tot[1] / denom if denom else None,
        "he_mask": he_mask.path if he_mask is not None else "per-tile <case>/masks",
        "missing_mask_tiles": src.missing_mask,
        "seconds": {"stats": round(t1 - t0, 1), "segment": round(t2 - t1, 1)},
        "nnunet": info, "_rows": rows, "_thumb": counter.thumb,
    }


def write_slide(out: str, res: dict, thumb_k: int) -> None:
    os.makedirs(os.path.join(out, "slides"), exist_ok=True)
    os.makedirs(os.path.join(out, "thumbs"), exist_ok=True)
    case = res["case"]
    with open(os.path.join(out, "slides", case + "_tiles.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case", "tile", "x", "y", "tissue_px", "sr_px", "hole_px"])
        w.writerows(res.pop("_rows"))
    thumb = res.pop("_thumb")
    np.save(os.path.join(out, "thumbs", case + ".npy"), thumb)
    palette = np.array([[255, 255, 255], [225, 205, 205], [180, 20, 40]], dtype=np.uint8)
    Image.fromarray(palette[np.minimum(thumb, 2)]).save(os.path.join(out, "thumbs", case + ".png"))
    res["thumb_scale"] = thumb_k
    tmp = os.path.join(out, "slides", case + ".json.tmp")
    with open(tmp, "w") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, os.path.join(out, "slides", case + ".json"))   # last: marks the slide done


def read_slides(out: str) -> Dict[str, dict]:
    res = {}
    for p in sorted(glob.glob(os.path.join(out, "slides", "*.json"))):
        with open(p) as f:
            d = json.load(f)
        res[d["case"]] = d
    return res


def write_wsi_csv(out: str) -> Dict[str, dict]:
    slides = read_slides(out)
    with open(os.path.join(out, "cpa_wsi.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case", "source_file", "tiles", "tissue_px", "sr_px", "hole_px", "cpa"])
        for c, d in sorted(slides.items()):
            w.writerow([c, d["source_file"], d["tiles"], d["tissue_px"], d["sr_px"], d["hole_px"],
                        "" if d["cpa"] is None else "%.6f" % d["cpa"]])
    return slides


def check_old(out: str, old_dir: str) -> List[float]:
    """This run against finished whole-slide masks (labels 0/1/2 after H&E
    masking and hole filling): CPA per slide, and label agreement on the
    thumbnail grid. Returns the per-slide CPA differences."""
    import tifffile

    slides = read_slides(out)
    if not slides:
        sys.exit("nothing computed under %s" % out)
    files = {slide_key(p, False): p for p in glob.glob(os.path.join(old_dir, "*"))
             if p.lower().endswith((".tif", ".tiff"))}
    print("%-6s %-32s %9s %9s %9s %8s %8s" % ("case", "slide", "CPA old", "CPA new", "diff",
                                            "agree", "SR Dice"))
    diffs = []
    for c, d in sorted(slides.items()):
        stem = slide_key(d["source_file"], False)
        path = files.get(stem) or files.get(stem + "_mask")
        if path is None:
            print("%-6s %-32s  no old mask in %s" % (c, stem[:32], old_dir))
            continue
        m = tifffile.imread(path)
        if m.ndim > 2:
            m = m[..., 0]
        H, W = d["grid"][0] * d["tile_size"], d["grid"][1] * d["tile_size"]
        n1, n2 = int((m == 1).sum()), int((m == 2).sum())
        old = n2 / (n1 + n2) if n1 + n2 else float("nan")
        thumb = np.load(os.path.join(out, "thumbs", c + ".npy"))
        k = d.get("thumb_scale", 16)
        o = m[::k, ::k][:thumb.shape[0], :thumb.shape[1]]
        t = thumb[:o.shape[0], :o.shape[1]]
        agree = float((o == t).mean())
        a, b = o == 2, t == 2
        dice = 2.0 * (a & b).sum() / max(a.sum() + b.sum(), 1)
        note = "" if m.shape == (H, W) else "  (old mask %dx%d, grid %dx%d)" % (m.shape[0], m.shape[1], H, W)
        diffs.append(d["cpa"] - old)
        print("%-6s %-32s %9.4f %9.4f %+9.4f %8.4f %8.4f%s"
              % (c, stem[:32], old, d["cpa"], d["cpa"] - old, agree, dice, note))
    if diffs:
        print("\n%d slides: mean |diff| %.5f, max |diff| %.5f"
              % (len(diffs), sum(map(abs, diffs)) / len(diffs), max(map(abs, diffs))))
    return diffs


def list_cases(he_tiles: str, data_range: Optional[str]) -> List[str]:
    if data_range:
        a, b = (int(v) for v in data_range.split(","))
        return ["%03d" % i for i in range(a, b + 1)]
    return sorted(d for d in os.listdir(he_tiles)
                  if os.path.isfile(os.path.join(he_tiles, d, "tiles_metadata.csv")))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--he_tiles", help="H&E tiling root: <case>/{images,masks,tiles_metadata.csv}")
    p.add_argument("--pred", help="SR tiles to segment: <case>/images/<tile>.<ext>")
    p.add_argument("--nnunet_model", help="nnU-Net trained model folder (…/nnUNetTrainer__nnUNetPlans__2d)")
    p.add_argument("--outdir", required=True)
    p.add_argument("--data_range", default=None, help="START,END: only cases NNN in [START, END]")
    p.add_argument("--he_masks", default=None,
                   help="whole-slide H&E tissue masks, as passed to apply_he_mask.py. "
                        "Default: the per-tile masks in <case>/masks/")
    p.add_argument("--strip_prefix", action="store_true",
                   help="match --he_masks with the first '_' token dropped (SR_x <-> HE_x)")
    p.add_argument("--nnunet_fold", default="0")
    p.add_argument("--checkpoint", default="checkpoint_final.pth")
    p.add_argument("--batch", type=int, default=8, help="windows per forward pass")
    p.add_argument("--no_mirror", action="store_true",
                   help="skip nnU-Net's mirroring (4x faster; the stitched pipeline mirrors)")
    p.add_argument("--amp", action="store_true", help="autocast on CUDA")
    p.add_argument("--workers", type=int, default=8, help="threads loading tiles")
    p.add_argument("--thumb", type=int, default=16, help="thumbnail downscale")
    p.add_argument("--force", action="store_true", help="redo slides already done")
    p.add_argument("--check_old", default=None, metavar="DIR",
                   help="compare --outdir with finished whole-slide masks in DIR "
                        "(e.g. a member's wsi_masks_final/)")
    args = p.parse_args()

    if args.check_old:
        check_old(args.outdir, args.check_old)
        return
    for need in ("he_tiles", "pred", "nnunet_model"):
        if not getattr(args, need):
            p.error("--%s is required" % need)

    he_index = {}
    if args.he_masks:
        for f in sorted(os.listdir(args.he_masks)):
            if f.lower().endswith((".tif", ".tiff")):
                k = slide_key(f, args.strip_prefix)
                if k in he_index:
                    sys.exit("H&E masks %s and %s both match key %r" % (he_index[k], f, k))
                he_index[k] = os.path.join(args.he_masks, f)

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases = list_cases(args.he_tiles, args.data_range)
    done = read_slides(args.outdir) if not args.force else {}
    todo = [c for c in cases if c not in done]
    print("pred   %s\nH&E    %s\nmasks  %s\nmodel  %s\nout    %s\ndevice %s  mirror %s  amp %s"
          % (args.pred, args.he_tiles, args.he_masks or "per-tile", args.nnunet_model,
             args.outdir, device, not args.no_mirror, args.amp))
    print("%d cases, %d done, %d to do" % (len(cases), len(cases) - len(todo), len(todo)))
    if todo:
        predict, to_seg, patch, gaussian, steps_fn, info = load_nnunet(
            args.nnunet_model, args.nnunet_fold, args.checkpoint, device, not args.no_mirror, args.amp)
        print("nnU-Net: patch %s, mirror axes %s, %s, regions %s"
              % (info["patch"], info["mirror_axes"], info["normalization"][0], info["regions"]))
    failed = []
    for c in todo:
        try:
            slide = Slide(args.he_tiles, c)
            he_mask = None
            if args.he_masks:
                k = slide_key(slide.source, args.strip_prefix)
                if k not in he_index:
                    raise FileNotFoundError("%s: no H&E mask for %r in %s"
                                            % (c, k, args.he_masks))
                he_mask = WholeSlideMask(he_index[k], slide.H, slide.W)
            res = run_slide(slide, args.pred, predict, to_seg, patch, gaussian, steps_fn, device,
                            info, he_mask=he_mask, batch=args.batch, workers=args.workers,
                            thumb=args.thumb)
        except (FileNotFoundError, ValueError) as e:
            print("[FAIL] %s: %s" % (c, e))
            failed.append(c)
            continue
        write_slide(args.outdir, res, args.thumb)
        print("%s  %-34s %5d tiles  CPA %.4f  (holes %d px, %d masks missing)  %ss + %ss"
              % (c, res["source_file"][:34], res["tiles"], res["cpa"] or float("nan"),
                 res["hole_px"], res["missing_mask_tiles"],
                 res["seconds"]["stats"], res["seconds"]["segment"]), flush=True)
    for c, d in sorted(write_wsi_csv(args.outdir).items()):
        print("%-6s %-34s %9s" % (c, d["source_file"][:34],
                                 "-" if d["cpa"] is None else "%.4f" % d["cpa"]))
    if failed:
        sys.exit("failed: %s" % " ".join(failed))


if __name__ == "__main__":
    main()
