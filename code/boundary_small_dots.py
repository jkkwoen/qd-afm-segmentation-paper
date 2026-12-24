#!/usr/bin/env python3
"""Per-dot measurements on synthetic images: whether each true dot was detected, and the error of its
half-height diameter (diameter of the circle with the area of the pixels above half of the dot height,
measured identically in the true and in the predicted region). Low dots: true height < 7 nm.
"""
import sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthetic_benchmark as sb
PX = sb.PX; SUB = sb.P5_REAL          # substrate level after re-levelling [nm]
H_SPLIT = 7.0

def half_height_diam(z, mask):
    v = z[mask]; thr = SUB + 0.5 * (v.max() - SUB)
    return 2 * np.sqrt((v > thr).sum() * PX * PX / np.pi)

def per_dot(z, pred, gt, apex, ids, extra):
    surf, owner, h = extra['surf'], extra['owner'], extra['h']
    lab_at = pred[apex[:, 0], apex[:, 1]]
    cnt = np.bincount(lab_at, minlength=int(pred.max()) + 1)
    match = {int(i): int(l) for i, l in zip(ids, lab_at) if l > 0 and cnt[l] == 1}     # true id -> predicted label
    inv = {l: i for i, l in match.items()}
    # border pixels shared between two true dots (4-neighbourhood)
    border = np.zeros(int(owner.max()) + 1)
    for ax in (0, 1):
        a = gt.take(range(0, gt.shape[ax] - 1), axis=ax); b = gt.take(range(1, gt.shape[ax]), axis=ax)
        e = (a != b) & (a > 0) & (b > 0)
        border += np.bincount(a[e], minlength=len(border)) + np.bincount(b[e], minlength=len(border))
    rows = []
    sl = ndi.find_objects(gt)
    for i in ids:
        s = sl[i - 1]
        if s is None: continue
        g = gt[s] == i; hk = h[i - 1]
        core = g & (surf[s] > 0.5 * hk)
        r = dict(h=float(hk), low=bool(hk < H_SPLIT), found=i in match, touching=border[i] > 0)
        if i in match:
            p = pred[s]; own = p == match[i]
            other_matched = np.isin(p, [l for l in np.unique(p[g]) if l > 0 and l != match[i]])
            r['core_kept'] = float((core & own).sum() / max(core.sum(), 1))
            r['core_to_neighbour'] = float((core & other_matched).sum() / max(core.sum(), 1))
            r['core_to_background'] = float((core & (p == 0)).sum() / max(core.sum(), 1))
            if border[i] > 0:
                r['boundary_shift_nm'] = float((g & other_matched).sum() * PX * PX / (border[i] * PX))
            pm = pred == match[i]
            r['diam_true'] = float(half_height_diam(z, gt == i)); r['diam_err'] = float(half_height_diam(z, pm) - r['diam_true'])
            r['height_err'] = float(z[pm].max() - z[gt == i].max())
        rows.append(r)
    return rows
