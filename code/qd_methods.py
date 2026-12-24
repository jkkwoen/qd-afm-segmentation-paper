"""The two segmentation methods compared in the paper, called through the public QDSeg API.

segment_rule_based : rule-based pipeline (Gaussian smoothing, Otsu threshold, distance transform,
                     DBSCAN clustering of the peaks, seeded Voronoi partition); QDSeg method 'advanced'.
                     Defaults: gaussian_sigma=1.0 pixel, min_area_px=10, min_peak_separation_nm=10.
segment_cellpose   : Cellpose-SAM (Cellpose v4) with its default settings; QDSeg method 'cellpose'.
                     Defaults: no rescaling (diameter=None), flow_threshold=0.4, cellprob_threshold=0.0.
"""
from qdseg import segment


def segment_rule_based(height, meta=None, **kwargs):
    return segment(height, meta, method='advanced', **kwargs)


def segment_cellpose(height, meta=None, **kwargs):
    return segment(height, meta, method='cellpose', **kwargs)
