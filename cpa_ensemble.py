"""Ensemble CPA per slide: mean, variance over members, and MAE against real SR.

Reads the per-member outputs of cpa_tiles.py -- one --fold per training subset,
each holding model_NN/ directories -- and reports per slide:

  mean_cpa          the ensemble's CPA: the mean over every member
  var_members       plain sample variance over every member (ddof=1)
  var_procedural    E_fold[ Var_seed ], the spread between seeds
  var_data          Var_fold( E_seed ) minus the procedural leak, the spread
                    between training subsets -- undefined with one --fold
  var_total_anova   var_procedural + var_data

The three ANOVA terms are uncertainty_phi.decompose.decompose() with CPA as the
only descriptor, so they are the same estimator the φ pipeline used. The two
totals are not the same number: var_members ignores the fold structure.

Against the real SR (--real_masks or --real_tiles) it adds real_cpa, the
signed error mean_cpa - real_cpa, and in summary.json the MAE of the ensemble
mean over slides, its signed bias, Pearson and Spearman.

    python cpa_ensemble.py \\
        --fold /path/ensemble_grid/cyclegan/data_001_007/model_small/cpa_tiles \\
        --fold /path/ensemble_grid/cyclegan/data_008_014/model_small/cpa_tiles \\
        ... \\
        --real_masks /path/psr_masks/real/psr_masks_wsi_final --strip_prefix \\
        --outdir /path/ensemble_grid/cyclegan/cpa_ensemble

Slides are matched by their source file name (cpa_tiles.slide_key), not by
the NNN case folder, so the real side may be numbered differently. A member
missing a slide is an error, not a smaller ensemble: the variance would
silently rest on fewer members for that slide only.

Outputs per_member.csv, per_slide.csv and summary.json.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

from cpa_tiles import read_slides, slide_key
from uncertainty_phi.decompose import decompose


def load_members(fold_dir: str, member_glob: str) -> List[Tuple[str, str]]:
    return [(os.path.basename(p), p) for p in sorted(glob.glob(os.path.join(fold_dir, member_glob)))
            if os.path.isdir(p)]


def member_cpa(member_dir: str, strip_prefix: bool) -> Tuple[Dict[str, float], Dict[str, object]]:
    """slide key -> CPA for one cpa_tiles.py output, and the settings it ran with."""
    out, settings = {}, set()
    for d in read_slides(member_dir).values():
        if d["cpa"] is None:
            continue
        out[slide_key(d["source_file"], strip_prefix)] = float(d["cpa"])
        he = d.get("he_mask", "")
        settings.add((os.path.dirname(he) if os.path.isabs(he) else he,
                      tuple(d.get("nnunet", {}).get("mirror_axes", []))))
    return out, settings


def real_from_masks(mask_dir: str, strip_prefix: bool) -> Dict[str, float]:
    """CPA of finished whole-slide masks (0 background, 1 tissue, 2 SR, holes
    already filled into 1) -- compare_psr.compute_psr_fraction."""
    import tifffile

    out = {}
    for p in sorted(glob.glob(os.path.join(mask_dir, "*"))):
        if not p.lower().endswith((".tif", ".tiff")):
            continue
        m = tifffile.imread(p)
        if m.ndim > 2:
            m = m[..., 0]
        n1, n2 = int((m == 1).sum()), int((m == 2).sum())
        k = slide_key(p, strip_prefix)
        if k in out:
            sys.exit("real masks: two files match key %r" % k)
        if n1 + n2:
            out[k] = n2 / (n1 + n2)
    return out


def correlations(a: np.ndarray, b: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None, None
    from scipy.stats import pearsonr, spearmanr
    return float(pearsonr(a, b)[0]), float(spearmanr(a, b)[0])


def summarise(folds: List[Tuple[str, List[Tuple[str, Dict[str, float]]]]],
              real: Optional[Dict[str, float]]) -> Tuple[List[dict], List[dict], dict]:
    """folds: [(fold label, [(member, {slide: cpa})])]. -> per_member rows,
    per_slide rows, summary."""
    slides = sorted(set().union(*(set(c) for _, ms in folds for _, c in ms)))
    missing = [(f, m, s) for f, ms in folds for m, c in ms for s in slides if s not in c]
    if missing:
        lines = "\n".join("  %s/%s: %s" % x for x in missing[:20])
        sys.exit("%d (member, slide) pairs have no CPA -- finish those cpa_tiles runs first:\n%s%s"
                 % (len(missing), lines, "\n  ..." if len(missing) > 20 else ""))

    per_member = [{"fold": f, "member": m, "slide": s, "cpa": c[s]}
                  for f, ms in folds for m, c in ms for s in slides]
    arr = [np.array([[c[s] for s in slides] for _, c in ms])[:, :, None] for _, ms in folds]
    allm = np.concatenate([a[:, :, 0] for a in arr], axis=0)            # [M, n_slides]
    vc = decompose(arr)
    mean = allm.mean(axis=0)
    var_m = allm.var(axis=0, ddof=1) if allm.shape[0] > 1 else np.full(len(slides), np.nan)

    rows = []
    for i, s in enumerate(slides):
        row = {"slide": s, "n_members": allm.shape[0], "mean_cpa": mean[i],
               "var_members": var_m[i], "sd_members": float(np.sqrt(var_m[i])),
               "var_procedural": vc.procedural[i],
               "var_data": None if vc.data is None else vc.data[i],
               "var_total_anova": None if vc.data is None else vc.total[i]}
        for j, (f, _) in enumerate(folds):
            row["fold%d_mean" % (j + 1)] = arr[j][:, i, 0].mean()
            row["fold%d_sd" % (j + 1)] = (arr[j][:, i, 0].std(ddof=1)
                                          if arr[j].shape[0] > 1 else None)
        if real is not None:
            r = real.get(s)
            row["real_cpa"] = r
            row["error"] = None if r is None else mean[i] - r
            row["abs_error"] = None if r is None else abs(mean[i] - r)
        rows.append(row)

    def nanmean(v):
        v = [x for x in v if x is not None and np.isfinite(x)]
        return float(np.mean(v)) if v else None

    summary = {
        "n_slides": len(slides),
        "folds": [{"fold": f, "members": [m for m, _ in ms]} for f, ms in folds],
        "n_members": int(allm.shape[0]),
        "mean_var_members": nanmean(var_m.tolist()),
        "mean_var_procedural": nanmean(vc.procedural.tolist()),
        "mean_var_data": None if vc.data is None else nanmean(vc.data.tolist()),
        "data_component": "undefined (single fold)" if vc.data is None else "estimated",
    }
    if real is not None:
        scored = [r for r in rows if r["real_cpa"] is not None]
        summary["slides_without_real"] = [r["slide"] for r in rows if r["real_cpa"] is None]
        summary["n_scored"] = len(scored)
        if scored:
            e = np.array([r["error"] for r in scored])
            pr, sr = correlations(np.array([r["mean_cpa"] for r in scored]),
                                  np.array([r["real_cpa"] for r in scored]))
            summary.update({"mae_mean_cpa": float(np.abs(e).mean()), "bias_mean_cpa": float(e.mean()),
                            "pearson": pr, "spearman": sr})
    return per_member, rows, summary


def write_csv(path: str, rows: List[dict]) -> None:
    keys = list(rows[0]) if rows else []
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else ("%.6g" % v if isinstance(v, float) else v))
                        for k, v in r.items()})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fold", action="append", required=True,
                   help="a training subset's cpa_tiles root, holding model_NN/ (repeat per subset)")
    p.add_argument("--member_glob", default="model_*")
    p.add_argument("--expect_members", type=int, default=None,
                   help="members each fold must have; fewer is an error")
    real = p.add_mutually_exclusive_group()
    real.add_argument("--real_masks", help="finished real-SR whole-slide masks (psr_masks_wsi_final/)")
    real.add_argument("--real_tiles", help="a cpa_tiles.py output for real SR tiles")
    p.add_argument("--strip_prefix", action="store_true",
                   help="match slides with the first '_' token dropped (SR_x <-> HE_x)")
    p.add_argument("--outdir", required=True)
    args = p.parse_args()

    folds, settings = [], set()
    for fd in args.fold:
        members = load_members(fd, args.member_glob)
        if not members:
            sys.exit("no %s under %s" % (args.member_glob, fd))
        if args.expect_members and len(members) != args.expect_members:
            sys.exit("%s holds %d members, expected %d" % (fd, len(members), args.expect_members))
        loaded = []
        for m, path in members:
            cpa, st = member_cpa(path, args.strip_prefix)
            settings |= st
            loaded.append((m, cpa))
        label = os.path.basename(os.path.dirname(os.path.dirname(fd.rstrip("/")))) or fd
        folds.append((label, loaded))
    if len(settings) > 1:
        sys.exit("members ran with different H&E mask sources / mirroring: %s" % sorted(settings))

    ref = None
    if args.real_masks:
        ref = real_from_masks(args.real_masks, args.strip_prefix)
    elif args.real_tiles:
        ref, _ = member_cpa(args.real_tiles, args.strip_prefix)

    per_member, per_slide, summary = summarise(folds, ref)
    summary["inputs"] = {"folds": args.fold, "real_masks": args.real_masks,
                         "real_tiles": args.real_tiles, "strip_prefix": args.strip_prefix,
                         "member_settings": [list(s) for s in sorted(settings)]}
    os.makedirs(args.outdir, exist_ok=True)
    write_csv(os.path.join(args.outdir, "per_member.csv"), per_member)
    write_csv(os.path.join(args.outdir, "per_slide.csv"), per_slide)
    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("%d slides x %d members over %d fold(s)" % (summary["n_slides"], summary["n_members"],
                                                       len(folds)))
    print("%-30s %8s %8s %10s %10s %10s" % ("slide", "mean", "real", "sd", "sd_proc", "sd_data"))
    sd = lambda v: "-" if v is None or not np.isfinite(v) or v < 0 else "%.4f" % np.sqrt(v)
    for r in per_slide:
        print("%-30s %8.4f %8s %10s %10s %10s"
              % (r["slide"][:30], r["mean_cpa"],
                 "-" if r.get("real_cpa") is None else "%.4f" % r["real_cpa"],
                 sd(r["var_members"]), sd(r["var_procedural"]), sd(r["var_data"])))
    if "mae_mean_cpa" in summary:
        print("\nensemble-mean CPA vs real, %d slides: MAE %.4f  bias %+.4f  Pearson %s  Spearman %s"
              % (summary["n_scored"], summary["mae_mean_cpa"], summary["bias_mean_cpa"],
                 summary["pearson"], summary["spearman"]))
    if summary.get("slides_without_real"):
        print("no real CPA for: %s" % " ".join(summary["slides_without_real"]))


if __name__ == "__main__":
    main()
