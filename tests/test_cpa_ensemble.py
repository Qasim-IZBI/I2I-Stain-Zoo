"""cpa_ensemble.py: ensemble mean, variance components and MAE against real SR."""

import json
import os
import sys

import numpy as np
import pytest
import tifffile

import cpa_ensemble
from uncertainty_phi.decompose import decompose

SLIDES = ["HE_a.tif", "HE_b.tif", "HE_c.tif", "HE_d.tif"]


def write_member(root, cpas, cases=None):
    os.makedirs(os.path.join(root, "slides"), exist_ok=True)
    for i, (src, cpa) in enumerate(zip(SLIDES, cpas)):
        case = (cases or ["%03d" % (j + 1) for j in range(len(SLIDES))])[i]
        with open(os.path.join(root, "slides", case + ".json"), "w") as f:
            json.dump({"case": case, "source_file": src, "cpa": cpa,
                       "he_mask": "/x/HE_tissue/" + src, "nnunet": {"mirror_axes": [0, 1]}}, f)


def grid(tmp_path, n_folds=3, n_seeds=4, seed=0):
    rng = np.random.default_rng(seed)
    truth = np.array([0.05, 0.10, 0.20, 0.30])
    vals, folds = [], []
    for f in range(n_folds):
        shift = rng.normal(0, 0.02, size=4)
        fold_root = tmp_path / ("data_%03d" % f) / "model_small" / "cpa_tiles"
        fv = []
        for s in range(n_seeds):
            v = truth + shift + rng.normal(0, 0.01, size=4)
            write_member(str(fold_root / ("model_%02d" % (s + 1))), v.tolist())
            fv.append(v)
        vals.append(np.array(fv))
        folds.append(str(fold_root))
    return folds, vals, truth


def load(folds, strip=True):
    return [(os.path.basename(os.path.dirname(os.path.dirname(fd))),
             [(m, cpa_ensemble.member_cpa(p, strip)[0])
              for m, p in cpa_ensemble.load_members(fd, "model_*")]) for fd in folds]


def test_mean_and_variances_match_the_decomposition(tmp_path):
    folds, vals, truth = grid(tmp_path)
    _, rows, summary = cpa_ensemble.summarise(load(folds), None)
    allm = np.concatenate(vals)
    vc = decompose([v[:, :, None] for v in vals])
    for i, r in enumerate(rows):
        assert r["mean_cpa"] == pytest.approx(allm[:, i].mean())
        assert r["var_members"] == pytest.approx(allm[:, i].var(ddof=1))
        assert r["var_procedural"] == pytest.approx(vc.procedural[i])
        assert r["var_data"] == pytest.approx(vc.data[i])
        assert r["var_total_anova"] == pytest.approx(r["var_procedural"] + r["var_data"])
    assert summary["n_members"] == 12 and summary["n_slides"] == 4


def test_mae_of_the_ensemble_mean_against_real_masks(tmp_path):
    folds, vals, truth = grid(tmp_path)
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    real = {}
    for src, t in zip(SLIDES, truth):
        m = np.ones((40, 50), dtype=np.uint8)
        m[:, :int(round(t * 50))] = 2                       # CPA = t exactly on this grid
        m[:3] = 0                                           # background does not count
        tifffile.imwrite(real_dir / src.replace("HE_", "SR_"), m)
        real[src] = int(round(t * 50)) / 50
    ref = cpa_ensemble.real_from_masks(str(real_dir), True)
    _, rows, summary = cpa_ensemble.summarise(load(folds), ref)
    mean = np.concatenate(vals).mean(0)
    r = np.array([real[s] for s in SLIDES])
    assert summary["mae_mean_cpa"] == pytest.approx(np.abs(mean - r).mean())
    assert summary["bias_mean_cpa"] == pytest.approx((mean - r).mean())
    assert summary["n_scored"] == 4


def test_single_fold_leaves_the_data_component_undefined(tmp_path):
    folds, _, _ = grid(tmp_path, n_folds=1)
    _, rows, summary = cpa_ensemble.summarise(load(folds), None)
    assert all(r["var_data"] is None for r in rows)
    assert summary["data_component"].startswith("undefined")


def test_member_missing_a_slide_is_an_error(tmp_path):
    folds, _, _ = grid(tmp_path)
    os.remove(os.path.join(folds[1], "model_02", "slides", "003.json"))
    with pytest.raises(SystemExit):
        cpa_ensemble.summarise(load(folds), None)


def test_cli_writes_outputs(tmp_path, monkeypatch):
    folds, _, _ = grid(tmp_path)
    real = tmp_path / "real_tiles"
    write_member(str(real), [0.05, 0.1, 0.2, 0.3], cases=["011", "012", "013", "014"])
    out = tmp_path / "out"
    argv = ["cpa_ensemble.py", "--real_tiles", str(real), "--outdir", str(out),
            "--expect_members", "4"]
    for f in folds:
        argv += ["--fold", f]
    monkeypatch.setattr(sys, "argv", argv)
    cpa_ensemble.main()
    s = json.loads((out / "summary.json").read_text())
    assert s["n_scored"] == 4                           # matched by name, not case number
    assert [f["fold"] for f in s["folds"]] == ["data_000", "data_001", "data_002"]
    assert (out / "per_slide.csv").is_file() and (out / "per_member.csv").is_file()
