# Code and data for "AFM Segmentation of InAs/GaAs Quantum Dots Using Deep Learning-Based Models"

J. Kwoen, M. Kakuda, and Y. Arakawa

This repository contains the scripts that generate Figures 1-4, 6, and 7 and Table 2 of the paper, i.e. the
figure scripts, the code of the quantitative evaluation on synthetic images, and the AFM image analyzed
in Figures 2-4.
The segmentation itself is done with [QDSeg](https://github.com/jkkwoen/qdseg) v0.4.1
(Zenodo DOI: 10.5281/zenodo.19424802), which is installed as a dependency.

## Contents

| Path | Content |
|---|---|
| `code/fig1.py` | Figure 1: schematic of the layer structure |
| `code/fig2.py` | Figure 2: segmentation overview of the measured AFM image |
| `code/fig3.py` | Figure 3: detail views of the two segmentations |
| `code/fig4.py` | Figure 4: height distributions |
| `code/fig6.py` | Figure 6: example of a synthetic AFM image and its segmentation |
| `code/fig7_table2_benchmark.py` | Figure 7 and Table 2: evaluation on synthetic images |
| `code/cellpose_optimization.py` | Optimization of the Cellpose settings reported in Section 3.5 |
| `code/robustness_checks.py` | Checks reported in Section 3.5: other dot shapes and arrangements, unimodal control |
| `code/synthetic_models.py` | Generator of the synthetic AFM images |
| `code/synthetic_benchmark.py` | Image format, preprocessing, and evaluation metrics |
| `code/boundary_small_dots.py` | Per-dot detection and half-height diameter error |
| `code/paper_style.py` | Colors and font shared by all figures |
| `code/qd_methods.py` | The two segmentation methods, called through the public QDSeg API |
| `code/figure_style.mplstyle` | Matplotlib style of Figures 2-4 |
| `data/q1134_x15y15_1um.xqd` | AFM image of Figures 2-4 (1 um x 1 um, 256 x 256 pixels, raw instrument file) |
| `results/` | Output of the runs reported in the paper, for comparison |

## Installation

Python 3.12 is required (QDSeg v0.4.1 supports Python 3.12 only).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the paper. The weights of the Cellpose-SAM model are
downloaded by Cellpose on first use. A GPU (CUDA or Apple MPS) is used for Cellpose if available;
without one the scripts still run, but Cellpose takes from seconds to minutes per image on a CPU,
depending on the machine.

## Reproducing the figures and tables

Run the scripts from the `code` directory. The output is written to `output/`.

```bash
cd code
python fig1.py
python fig2.py
python fig3.py
python fig4.py
python fig6.py
python fig7_table2_benchmark.py
python robustness_checks.py
python cellpose_optimization.py
```

Expected results:

- `fig2.py`, `fig3.py`, `fig4.py`: 479 regions with the rule-based pipeline and 465 regions with Cellpose.
  `fig4.py` prints the standard deviation of the region heights shown in the figure
  (1.38 nm for the rule-based pipeline and 1.60 nm for Cellpose, after removal of the regions that deviate
  from the mean by more than three standard deviations).
- `fig6.py`: the first test image of the synthetic evaluation (450 dots); 417 regions with the rule-based
  pipeline and 438 regions with Cellpose, both with default parameters.
- `fig7_table2_benchmark.py` prints Table 2 and writes Figure 7. The default arguments are the values
  used in the paper (450 dots; heights 4.0 +- 0.75 nm and 8.0 +- 0.6 nm). The printed output of the run
  reported in the paper is in `results/fig7_table2_benchmark.txt`. The grid search over the 160
  parameter combinations of the rule-based pipeline is carried out on 10 training images; the selected
  parameters (no smoothing, minimum area of 3 pixels, proximity threshold of 12 nm) are then fixed and
  all methods are evaluated on 20 other images. Cellpose is evaluated with its default settings and with
  the settings selected by `cellpose_optimization.py` (object diameter of 10 pixels, flow threshold of 0.8,
  cell probability threshold of -1), which are fixed in the script.
- `cellpose_optimization.py` repeats the parameter search for Cellpose (24 combinations on the same training
  images) and evaluates the default and the selected settings on the test images; the reference output is
  in `results/cellpose_optimization.txt`. It takes about 40 minutes with a GPU.
- `robustness_checks.py` prints the comparison for the other generation models and the unimodal
  control; the reference output is in `results/robustness_checks.txt`.

All random numbers are seeded, so the synthetic images are identical from run to run. The results of
Cellpose can differ slightly between devices (CPU, CUDA, MPS) because of floating-point differences;
for the AFM image of Figure 2 we obtained 465 regions with CUDA and with MPS, and 464 regions on a CPU.
The reference results in `results/` were obtained with the MPS backend (Apple M3).

The figures use Helvetica Neue; if it is not installed, the scripts fall back to Helvetica, Arial, or
the default font of Matplotlib, so that the lettering can differ slightly from the published figures.
The colors and the font shared by all figures are defined in `code/paper_style.py`.

## Parameters

Both methods use the same preprocessed image (QDSeg `AFMCorrections`: `correct_1st`, `correct_2nd`,
`correct_3rd`, `correct_flat`, and `correct_baseline`, applied in this order).

- Rule-based pipeline (QDSeg method `advanced`): Gaussian smoothing with a standard deviation of
  1 pixel, Otsu threshold, distance transform, DBSCAN clustering of the peaks with a proximity
  threshold of 10 nm, seeded Voronoi partition, minimum region area of 10 pixels (default values).
  Optimized values used in Section 3.5: no smoothing, 3 pixels, 12 nm.
- Cellpose (QDSeg method `cellpose`): Cellpose-SAM model of Cellpose v4.1.1 with the default settings
  (no rescaling of the image, flow threshold 0.4, cell probability threshold 0.0); the input is
  normalized using the 1st and 99.8th percentiles.

## Data that are not included

Figure 5 is computed from the AFM scans and PL spectra of six samples. These data and the script of
Figure 5 are not part of this repository; they are available from the corresponding author upon
reasonable request.

The execution times of Table 1 depend on the hardware and are not reproduced here.

## License

The code and the data in this repository are released under the MIT License, the same license as QDSeg; see `LICENSE`.
