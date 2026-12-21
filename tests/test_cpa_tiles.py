"""cpa_tiles.py streams a slide tile by tile; it must give the counts the
stitched pipeline gives: reconstruct -> one sliding window over the whole image
-> H&E mask -> binary_fill_holes -> count."""

import csv
import os

import numpy as np
import pytest
import tifffile
import torch
from PIL import Image
from scipy.ndimage import binary_fill_holes

import cpa_tiles
from apply_he_mask import apply_mask
from fill_tissue_holes import fill_holes

TS, SAVED, PATCH, R, C = 32, 16, 24, 4, 5
MISSING = {(0, 4), (3, 0)}          # grid cells with no tile: zeros on the canvas


def steps_for(image_size, tile, step=0.5):
    """nnU-Net's compute_steps_for_sliding_window."""
    out = []
    for i, k in zip(image_size, tile):
        n = int(np.ceil((i - k) / (k * step))) + 1
        size = (i - k) / (n - 1) if n > 1 else 99999999999
        out.append([int(np.round(size * j)) for j in range(n)])
    return out


def gaussian():
    ax = np.arange(PATCH) - (PATCH - 1) / 2
    g = np.exp(-(ax[:, None] ** 2 + ax[None] ** 2) / (2 * (PATCH / 8) ** 2))
    return torch.tensor(g / g.max() * 10 + 1e-3, dtype=torch.float32)


def fake_net():
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(3, 3, 5, padding=2)

    @torch.no_grad()
    def predict(x):
        return conv(x)

    def to_seg(logits):
        return logits.argmax(0).to(torch.uint8)
    return predict, to_seg


def ring(H, W):
    yy, xx = np.mgrid[:H, :W]
    d = np.hypot(yy - H / 2, xx - W / 2)
    return (d > 18) & (d < 55)                  # an annulus crossing many tiles


def make_slide(tmp_path, with_tile_masks=True):
    rng = np.random.default_rng(1)
    H, W = R * TS, C * TS
    big = (rng.random((H // 8, W // 8, 3)) * 255).astype(np.uint8)
    canvas = np.asarray(Image.fromarray(big).resize((W, H), Image.BICUBIC)).copy()
    canvas[:11], canvas[:, :13] = 0, 0          # black margin: nnU-Net's crop box is smaller
    he = tmp_path / "he" / "001"
    pred = tmp_path / "pred" / "001" / "images"
    (he / "masks").mkdir(parents=True)
    pred.mkdir(parents=True)
    tissue = ring(H, W)
    rows = []
    for r in range(R):
        for c in range(C):
            if (r, c) in MISSING:
                continue
            name = "%07d" % (r * C + c + 1)
            tile = canvas[r * TS:(r + 1) * TS, c * TS:(c + 1) * TS]
            Image.fromarray(tile).resize((SAVED, SAVED), Image.LANCZOS).save(pred / (name + ".tif"))
            if with_tile_masks:
                m = tissue[r * TS:(r + 1) * TS, c * TS:(c + 1) * TS]
                Image.fromarray(m.astype(np.uint8) * 255).save(he / "masks" / (name + ".tif"))
            rows.append({"source_file": "HE_slideA.tif", "tile_name": name, "x": c * TS,
                         "y": r * TS, "tile_size": TS, "saved_size": SAVED})
    with open(he / "tiles_metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return str(tmp_path / "he"), str(tmp_path / "pred"), tissue


def stitched_reference(pred_root, tissue):
    """The old pipeline in one piece: the stitched canvas, one sliding window
    over the cropped image, then the H&E mask and hole filling."""
    H, W = R * TS, C * TS
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    for r in range(R):
        for c in range(C):
            if (r, c) in MISSING:
                continue
            p = os.path.join(pred_root, "001", "images", "%07d.tif" % (r * C + c + 1))
            canvas[r * TS:(r + 1) * TS, c * TS:(c + 1) * TS] = np.asarray(
                Image.open(p).convert("RGB").resize((TS, TS), Image.LANCZOS))
    nz = canvas.any(2)
    ys, xs = np.flatnonzero(nz.any(1)), np.flatnonzero(nz.any(0))
    y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    crop = canvas[y0:y1, x0:x1].astype(np.float64)
    mean, std = crop.reshape(-1, 3).mean(0), crop.reshape(-1, 3).std(0)
    img = torch.tensor(((crop - mean) / std).transpose(2, 0, 1), dtype=torch.float32)
    predict, to_seg = fake_net()
    g = gaussian()
    h, w = y1 - y0, x1 - x0
    logits, weight = torch.zeros((3, h, w)), torch.zeros((h, w))
    sy, sx = steps_for((h, w), (PATCH, PATCH))
    for y in sy:
        for x in sx:
            logits[:, y:y + PATCH, x:x + PATCH] += predict(img[None, :, y:y + PATCH, x:x + PATCH])[0] * g
            weight[y:y + PATCH, x:x + PATCH] += g
    seg = np.zeros((H, W), dtype=np.uint8)
    seg[y0:y1, x0:x1] = to_seg(logits / weight).numpy()
    seg = apply_mask(seg, tissue)
    return fill_holes(seg)


def run(he_root, pred_root, he_mask=None):
    predict, to_seg = fake_net()
    slide = cpa_tiles.Slide(he_root, "001")
    return cpa_tiles.run_slide(slide, pred_root, predict, to_seg, PATCH, gaussian(),
                               lambda h, w: steps_for((h, w), (PATCH, PATCH)),
                               torch.device("cpu"), {}, he_mask=he_mask, batch=3, workers=2,
                               thumb=4)


def test_streamed_counts_equal_the_stitched_pipeline(tmp_path):
    he_root, pred_root, tissue = make_slide(tmp_path)
    ref = stitched_reference(pred_root, tissue)
    res = run(he_root, pred_root)
    n1, n2 = int((ref == 1).sum()), int((ref == 2).sum())
    assert res["sr_px"] == n2
    assert res["tissue_px"] + res["hole_px"] == n1
    assert res["cpa"] == pytest.approx(n2 / (n1 + n2), abs=1e-12)
    # the case worth testing: the filled holes cross tile edges, so no single
    # tile could have found them
    assert res["hole_px"] > 0
    ys, xs = np.nonzero(binary_fill_holes(tissue) & ~tissue)
    assert len({(y // TS, x // TS) for y, x in zip(ys, xs)}) > 1


def test_whole_slide_he_mask_matches_apply_he_mask(tmp_path):
    he_root, pred_root, tissue = make_slide(tmp_path, with_tile_masks=False)
    H, W = R * TS, C * TS
    # stored at a different size, as HE_tissue masks are: both sides resize it
    low = np.asarray(Image.fromarray(tissue.astype(np.uint8) * 255).resize((W // 2 + 3, H // 2 + 1),
                                                                          Image.NEAREST))
    path = tmp_path / "HE_slideA.tif"
    tifffile.imwrite(path, low)
    he_mask = cpa_tiles.WholeSlideMask(str(path), H, W)
    res = run(he_root, pred_root, he_mask=he_mask)
    ref = stitched_reference(pred_root, low)
    n1, n2 = int((ref == 1).sum()), int((ref == 2).sum())
    assert (res["sr_px"], res["tissue_px"] + res["hole_px"]) == (n2, n1)


def test_missing_prediction_tile_is_an_error(tmp_path):
    he_root, pred_root, _ = make_slide(tmp_path)
    os.remove(os.path.join(pred_root, "001", "images", "0000002.tif"))
    with pytest.raises(FileNotFoundError):
        run(he_root, pred_root)


def test_slide_key_matches_apply_he_mask_rule():
    assert cpa_tiles.slide_key("'SR_w10_BDL+A_M7'.tif", True) == "w10_BDL+A_M7"
    assert cpa_tiles.slide_key("HE_w10_BDL+A_M7.tif", True) == "w10_BDL+A_M7"
    assert cpa_tiles.slide_key("/a/HE_x.tiff", False) == "HE_x"


def test_write_and_read_back(tmp_path):
    he_root, pred_root, _ = make_slide(tmp_path)
    res = run(he_root, pred_root)
    out = str(tmp_path / "out")
    cpa_tiles.write_slide(out, res, 4)
    back = cpa_tiles.write_wsi_csv(out)
    assert back["001"]["cpa"] == pytest.approx(res["cpa"])
    assert os.path.isfile(os.path.join(out, "cpa_wsi.csv"))
