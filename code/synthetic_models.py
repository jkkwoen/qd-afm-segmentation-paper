#!/usr/bin/env python3
"""Generator of synthetic AFM images of quantum dots with known ground truth (Section 2.5 of the paper).

All models give 256 x 256 pixel images of 1 um x 1 um.
  parabolic  parabolic caps on an elliptical base, random placement; the model of Figure 7 and Table 2
The other models are used only for the robustness check mentioned in Section 3.5 (robustness_checks.py):
  gaussian   Gaussian-shaped dots (long, shallow skirts)
  flattop    spherical-cap-like dots (steep edges, flat top)
  tip        narrower dots imaged by a parabolic tip (morphological dilation instead of blurring)
  rows       parabolic dots arranged in tilted rows
  template   dot shape taken from the measured image (mean shape of isolated dots)
  scanline   parabolic dots with strong scan-line noise and row offsets
"""
import sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthetic_benchmark as sb
N, PX, BG, GT_MIN = sb.N, sb.PX, sb.BG, sb.GT_MIN
MODELS = ['parabolic', 'gaussian', 'flattop', 'tip', 'rows', 'template', 'scanline']
_template = None

def real_image():
    from qdseg.io import load_height_nm
    h, meta = load_height_nm(str(HERE.parent / 'data' / 'q1134_x15y15_1um.xqd'))
    return sb.preprocess(h)

def get_template():
    """Mean normalized shape of isolated dots in the real image (segmentation-free: local maxima only)."""
    global _template
    if _template is None:
        from skimage.feature import peak_local_max
        from scipy.spatial import cKDTree
        z = real_image(); rc = peak_local_max(z, min_distance=3, threshold_abs=7.0, exclude_border=9)
        nn = cKDTree(rc).query(rc, k=2)[0][:, 1] * PX
        iso = rc[nn > 40.0]; w = 9
        stack = []
        for r, c in iso:
            p = z[r - w:r + w + 1, c - w:c + w + 1] - 2.6
            stack.append(p / p[w, w])
        t = np.clip(np.median(stack, axis=0), 0, None)
        rr = np.hypot(*np.mgrid[-w:w + 1, -w:w + 1])
        t[(rr > w) | (t < 0.06)] = 0.0
        _template = (t / t.max(), len(iso))
    return _template

def _positions(rng, n_dots, rad, model):
    if model == 'rows':
        # tilted rows: row spacing ~44 nm, spacing along the row ~ 1e6 / (n * 44) nm, with jitter
        ang = np.radians(25.0); d_row = 44.0; d_along = 1e6 / (n_dots * d_row)
        u = np.arange(-800, 1800, d_along); v = np.arange(-800, 1800, d_row)
        U, V = np.meshgrid(u, v); U = U + rng.uniform(0, d_along, (len(v), 1))
        U = U + rng.normal(0, 0.16 * d_along, U.shape); V = V + rng.normal(0, 0.10 * d_row, V.shape)
        x = U * np.cos(ang) - V * np.sin(ang); y = U * np.sin(ang) + V * np.cos(ang)
        k = (x >= 0) & (x < 1000) & (y >= 0) & (y < 1000)
        xy = np.column_stack([x[k], y[k]]); rng.shuffle(xy)
        return xy, np.arange(len(xy)) % len(rad)
    xy = np.zeros((0, 2)); keep = []
    for i in range(n_dots):
        for _ in range(4000):
            p = rng.random(2) * 1000.0
            if len(keep) == 0 or np.all(np.hypot(*(xy - p).T) >= sb.PACK * (rad[keep] + rad[i])):
                xy = np.vstack([xy, p]); keep.append(i); break
    return xy, np.array(keep)

def make(model, n_dots=450, noise=0.15, seed=0, return_extra=False, h_small=(4.0, 0.75), h_large=(8.0, 0.6), h_min=2.0):
    """Return (image, gt_labels, gt_apex_rc, gt_ids). Image is not yet preprocessed."""
    rng = np.random.default_rng(seed * 1000 + n_dots + MODELS.index(model) * 17)
    small = rng.random(n_dots) < 0.33
    h = np.where(small, rng.normal(h_small[0], h_small[1], n_dots), rng.normal(h_large[0], h_large[1], n_dots)).clip(h_min, None)
    diam = (sb.D_REF * (2.56 * (h + 2.6) + 12.0) / (2.56 * (sb.H_REF + 2.6) + 12.0) + rng.normal(0, 2.0, n_dots)).clip(20, None)
    rad = diam / 2
    asp = np.exp(rng.normal(np.log(1.2), 0.10, n_dots)).clip(1.0, None)
    theta = np.radians(rng.normal(15.0, 15.0, n_dots))
    xy, idx = _positions(rng, n_dots, rad, model)
    h, rad, asp, theta = h[idx], rad[idx], asp[idx], theta[idx]
    surf = np.zeros((N, N)); owner = np.zeros((N, N), dtype=np.int32)
    W = 14                                                  # half window [pixels]
    if model == 'tip':
        tr = np.hypot(*np.mgrid[-4:5, -4:5]) * PX
        tip = -(tr ** 2) / (2 * 12.0)                       # parabolic tip, apex radius 12 nm
    if model == 'template':
        T, _ = get_template()
    for k, ((x0, y0), hk, rk, ak, tk) in enumerate(zip(xy, h, rad, asp, theta), start=1):
        c0, r0 = int(x0 / PX), int(y0 / PX)
        rs, cs = slice(max(0, r0 - W), min(N, r0 + W + 1)), slice(max(0, c0 - W), min(N, c0 + W + 1))
        yy, xx = np.mgrid[rs, cs]; dx, dy = (xx + 0.5) * PX - x0, (yy + 0.5) * PX - y0
        if model == 'template':
            s = (2 * rk) / sb.D_REF                         # lateral scale relative to the mean dot
            w = (T.shape[0] - 1) / 2
            prof = hk * ndi.map_coordinates(T, [dy / PX / s + w, dx / PX / s + w], order=1, mode='constant')
        else:
            scale = {'flattop': 0.707 / 0.866, 'tip': 0.62}.get(model, 1.0)
            u = (dx * np.cos(tk) + dy * np.sin(tk)) / (rk * scale * np.sqrt(ak)); v = (-dx * np.sin(tk) + dy * np.cos(tk)) / (rk * scale / np.sqrt(ak))
            q = u * u + v * v
            if model == 'gaussian':
                prof = np.where(q < 3.2, hk * np.exp(-q / (2 * 0.60 ** 2)), 0.0)
            elif model == 'flattop':
                prof = hk * np.sqrt(np.clip(1.0 - q, 0.0, None))
            else:
                prof = hk * np.clip(1.0 - q, 0.0, None)
            if model == 'tip':
                prof = np.clip(ndi.grey_dilation(prof, structure=tip), 0.0, None)
        upd = prof > surf[rs, cs]
        surf[rs, cs][upd] = prof[upd]; owner[rs, cs][upd] = k
    gt = np.where(surf > GT_MIN, owner, 0)
    apex = np.column_stack([(xy[:, 1] / PX).astype(int).clip(0, N - 1), (xy[:, 0] / PX).astype(int).clip(0, N - 1)])
    vis = gt[apex[:, 0], apex[:, 1]] == np.arange(1, len(h) + 1)
    img = surf if model in ('tip', 'template') else ndi.gaussian_filter(surf, 0.4)
    img = img + BG + ndi.gaussian_filter(rng.normal(0, 1, (N, N)), 4) * 2.0 + rng.normal(0, noise, (N, N))
    if model == 'scanline':
        img = img + np.cumsum(rng.normal(0, 0.12, N))[:, None] + rng.normal(0, 0.25, (N, 1)) + ndi.gaussian_filter1d(rng.normal(0, 0.5, (N, N)), 6, axis=1)
    ids = np.arange(1, len(h) + 1)[vis]
    if return_extra:      # clean surface, ownership of every pixel, true heights (index = label - 1)
        return img, np.where(np.isin(gt, ids), gt, 0), apex[vis], ids, dict(surf=surf, owner=owner, h=h)
    return img, np.where(np.isin(gt, ids), gt, 0), apex[vis], ids
