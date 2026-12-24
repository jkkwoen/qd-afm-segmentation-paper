#!/usr/bin/env python3
"""Common definitions for the evaluation on synthetic AFM images (Sections 2.5 and 3.5 of the paper):
image format, calibration constants, preprocessing, and the evaluation metrics.
"""
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
from qdseg.corrections import AFMCorrections

N = 256                      # pixels (as the 1 um scans)
PX = 1000.0 / N              # nm per pixel
META = {'pixel_nm': (PX, PX)}
BG = 3.4                     # background level after baseline correction [nm] (measured on Q1134)
GT_MIN = 0.5                 # a pixel belongs to a dot if the dot rises > GT_MIN nm above background



# ---- calibration on the measured image (Q1134, 1 um scan) --------------------
# measured on the real image: half-height diameter 32 nm, 80%-height diameter 21 nm (=> parabolic
# cap, base diameter ~46 nm), aspect ratio ~1.2 with the long axis along the fast-scan (x) direction,
# nearest-neighbour distance 26 / 35 / 46 nm (5 / 50 / 95 %), peak height above the substrate
# 5.0 / 8.3 / 9.9 nm (5 / 50 / 95 %), bimodal.
D_REF, H_REF = 46.0, 8.3     # base diameter [nm] of a dot of height H_REF [nm]
PACK = 0.63                  # minimum centre distance = PACK * (Ri + Rj)  (dots overlap at the base)
P5_REAL = 2.54               # 5th percentile of the pixel values of the real image [nm]


def preprocess(img, synthetic=False):
    c = AFMCorrections()
    z = c.correct_baseline(c.correct_flat(c.correct_3rd(c.correct_2nd(c.correct_1st(img)))))
    return z if not synthetic else z - np.percentile(z, 5) + P5_REAL


def evaluate(pred, z, gt, apex_rc, gt_ids):
    pred_ids = np.unique(pred); pred_ids = pred_ids[pred_ids > 0]
    n_pred, n_gt = len(pred_ids), len(gt_ids)
    out = dict(n_pred=n_pred, n_gt=n_gt)
    # --- apex-based detection: a region is correct if it contains exactly one true apex
    lab_at_apex = pred[apex_rc[:, 0], apex_rc[:, 1]]
    cnt = np.bincount(lab_at_apex, minlength=int(pred.max()) + 1) if n_pred else np.zeros(1, int)
    per_region = cnt[pred_ids] if n_pred else np.zeros(0, int)
    tp = int(np.sum(per_region == 1))
    out['missed'] = int(np.sum(lab_at_apex == 0))                  # true dots with no region
    out['merged'] = int(np.sum(per_region[per_region >= 2] - 1))   # true dots lost by merging
    out['spurious'] = int(np.sum(per_region == 0))                 # regions without a dot (splits/noise)
    p = tp / n_pred if n_pred else 0.0; r = tp / n_gt
    out['apex_P'], out['apex_R'] = p, r
    out['apex_F1'] = 2 * p * r / (p + r) if p + r else 0.0
    # --- IoU-based matching (IoU >= 0.5)
    if n_pred:
        m = (gt > 0) & (pred > 0)
        pair, inter = np.unique(np.stack([gt[m], pred[m]]), axis=1, return_counts=True)
        a_gt = np.bincount(gt.ravel()); a_pr = np.bincount(pred.ravel())
        iou = inter / (a_gt[pair[0]] + a_pr[pair[1]] - inter)
        good = iou >= 0.5
        tp_iou = int(good.sum()); out['mean_IoU_matched'] = float(iou[good].mean()) if tp_iou else 0.0
    else:
        tp_iou = 0; out['mean_IoU_matched'] = 0.0
    p = tp_iou / n_pred if n_pred else 0.0; r = tp_iou / n_gt
    out['iou_F1'] = 2 * p * r / (p + r) if p + r else 0.0
    # --- height statistics: maximum height of each region
    gt_h = np.asarray(ndi.maximum(z, gt, gt_ids))
    pr_h = np.asarray(ndi.maximum(z, pred, pred_ids)) if n_pred else np.zeros(0)
    out['std_true'] = float(gt_h.std()); out['std_pred'] = float(pr_h.std()) if n_pred else 0.0
    out['mean_true'] = float(gt_h.mean()); out['mean_pred'] = float(pr_h.mean()) if n_pred else 0.0
    return out


def mean_metrics(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
