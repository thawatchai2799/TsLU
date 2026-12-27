# TsLU: the Tsallis linear unit

TsLU is a one-parameter family of gated activations whose gate is the cumulative
distribution function of a symmetric law with the Tsallis q-exponential as its
survival function:

```
TsLU_q(x)     = x * G_q(x) = relu(x) - 0.5 * |x| * e_q(-|x|)
e_q(-t)       = [1 - (1 - q) t]_+ ** (1 / (1 - q))      (q != 1),    e_1(-t) = exp(-t)
TsLU_{q,s}(x) = s * TsLU_q(x / s) = relu(x) - 0.5 * |x| * e_q(-|x| / s)       (dilation s > 0)
```

The family contains two earlier activations of the same research group as members:

| member | q | s | note |
|---|---|---|---|
| LapLU (b = 1) | 1 | 1 | exponential kernel |
| LapLU (b = 1/2) | 1 | 1/2 | |
| pSigLU_2 | 3/2 | 1/2 | power-law kernel (1 + \|x\|)^-2 |
| pSigLU_{2,2} | 3/2 | 1 | the dilated pSigLU of the Symmetry paper |
| TsLU_{2/3} | 2/3 | 1 | cubic-spline gate, exactly ReLU for \|x\| >= 3 |

Every member has origin slope 1/2 and origin curvature f''(0) = 1/s. Along the
path s = 1 the curvature is fixed and only the profile of the kernel changes:
compact support for q < 1 (the activation is *exactly* ReLU outside [-s/(1-q), s/(1-q)]),
exponential tail at q = 1, power-law tail |x|^(-1/(q-1)) for q > 1. The family is
C^2 on the whole line exactly for 1/2 < q < 2 (Theorem 1 of the manuscript).

This repository contains the code, the raw per-seed results and the statistics script
of the accompanying manuscript on TsLU.

## The activation

```python
import torch, torch.nn as nn

class TsLU(nn.Module):
    """TsLU_{q,s}(x) = relu(x) - 0.5 * |x| * e_q(-|x| / s)   (fixed q; see scripts/tslu.py for learnable q)."""
    def __init__(self, q=1.0, s=1.0):
        super().__init__()
        self.q, self.s = float(q), float(s)
    def forward(self, x):
        ax = x.abs()
        t = ax / self.s
        if self.q == 1.0:
            g = torch.exp(-t)
        elif self.q > 1.0:
            g = (1.0 + (self.q - 1.0) * t).pow(-1.0 / (self.q - 1.0))
        else:
            g = torch.relu(1.0 - (1.0 - self.q) * t).pow(1.0 / (1.0 - self.q))   # exactly 0 outside the support (q >= 1/2)
        return torch.relu(x) - 0.5 * ax * g
```

`scripts/tslu.py` is the reference implementation used by every experiment. It adds a
learnable q (one parameter per layer, q = 1/2 + (3/2) sigmoid(theta), with a kernel
written so that the value and its gradient in q are smooth through q = 1), the name
parser used by the scripts, and the exact-sparsity statistics of Section 4.5.

Activation names accepted by every script:

```
tslu_<q>            q as a fraction "2d3" (= 2/3) or a decimal "0.4";  s = 1      e.g. tslu_2d3, tslu_1, tslu_3d2
tslu_<q>_s<s>       with dilation s                                           e.g. tslu_3d2_s0.5 (= pSigLU_2)
tslu_learn          learnable q, initialised at q = 1 (LapLU)
laplu laplub05 psiglu psiglus2      aliases of tslu_1, tslu_1_s0.5, tslu_3d2_s0.5, tslu_3d2
relu gelu elu swish
```

## Repository layout

```
scripts/
  tslu.py                 the activation, name parsing, learnable q, exact-sparsity statistics (python tslu.py runs a self-check)
  verify_tslu.py          symbolic / numerical check of every closed form of the manuscript (Propositions 1-8, Theorem 1, Tables 1 and A1, Appendix B)
  tslu_compact_cnn.py     compact CNN on CIFAR-10 / CIFAR-100: q-sweep, (q, s) grid, learnable q, dead-zone statistics
  tslu_resnet18.py        ResNet-18 (CIFAR variant) on CIFAR-100
  tslu_sobolev.py         Sobolev gradient-matching task (double backpropagation), incl. the support-edge sweep q = 0.4 ... 0.7
  tslu_eikonal.py         Eikonal signed-distance PINN, unit circle, rounded box and L-shaped polygon
  tslu_timing.py          forward + backward cost per element
  run_all.py              the main programme in one resumable command
  run_extra_tslu.py       the additional runs (see below) in one resumable command
  run_extra2_tslu.py      the repeated Sobolev reference (see below) in one resumable command
  run_extra3_tslu.py      the two remaining ResNet-18 members q = 5/4, 7/4 (see below) in one resumable command
  run_extra4_tslu.py      the ResNet-18 reference and the two heavy-tailed members trained together in one job (see below)
  run_extra5_tslu.py      TsLU_{2/3} with s = 1/2 and its curvature-matched reference on the compact network (see below)
  stats_tslu.py           every table of the manuscript (and one diagnostic figure per panel) from results/, incl. the wide-window
                          learnable q and the repeated-run check
  make_paper_figures.py   the multi-panel result figures of the manuscript (Figures 4-8) from results/tables and the q histories
  make_figures.py         the data-free figures of the manuscript (Figures 1-3)
figures/                  Figures 1-3 (PNG 600 dpi and PDF), written by make_figures.py
results/                  raw per-seed results, per-epoch histories, tables and figures of every run reported in the manuscript
requirements.txt
```

## Requirements

Python 3.9 or newer, PyTorch with CUDA and torchvision (install these first from
https://pytorch.org/get-started/locally/ for your CUDA version, e.g.
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`),
then numpy, pandas, scipy, sympy, matplotlib:

```
pip install -r requirements.txt
```

## Reproducing the experiments

Everything is resumable: every script writes `checkpoint.jsonl` into its output folder
after each finished run (and a per-epoch / per-step checkpoint during a run) and skips
finished runs when re-started. The CNN scripts work seed by seed (every activation on
every dataset before the next seed), so a job stopped early leaves a balanced set of
seeds on which the paired tests are valid.

```
cd scripts
python tslu.py                        # self-check of the implementation (seconds)
python run_all.py --smoke             # 2-minute CPU check of every stage with fake data
python run_all.py                     # the full programme (see the time budget below)
python stats_tslu.py                  # tables (and per-panel figures) from ../results
python make_paper_figures.py          # Figures 4-8 of the manuscript from ../results
```

`run_all.py` runs the stages in the order verify, timing, Sobolev, Eikonal, compact CNN,
ResNet-18 and writes to `../results/results_<stage>/`. Stages can be skipped
(`--skip resnet`), restricted (`--only sobolev eikonal`) and given extra arguments
(`--compact-args "--preset sweep --datasets cifar100"`). Each stage can also be run on
its own, e.g.

```
python tslu_compact_cnn.py --preset sweep --seeds 5
python tslu_sobolev.py --lams 0.1 0.3 1 3 10
python tslu_eikonal.py --shapes circle
```

Rough cost on one NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), the machine used for the
LapLU and pSigLU papers, with the default (manuscript) settings:

| stage | runs | per run | total |
|---|---|---|---|
| Sobolev (12 activations x 3 tasks x 20 seeds) | 720 | ~20 s | ~4 h |
| Eikonal (13 activations x 2 shapes x 10 seeds; the L-shape is a third job, see below) | 260 | ~50 s | ~4 h |
| compact CNN (15 activations x 2 datasets x 15 seeds, 100 epochs) | 450 | ~23-29 min | ~200 h |
| ResNet-18 (6 activations x 1 dataset x 15 seeds, 60 epochs) | 90 | ~40 min | ~60 h |

`--seeds-compact 5 --seeds-resnet 5` reduces the last two stages to about 70 h and 20 h.

### Additional runs (appended to an existing results folder)

The scripts append to the `checkpoint.jsonl` of their output folder and rebuild every
CSV from all finished runs, so extra activations, seeds and shapes can be added to a
finished programme without repeating anything. The results in this repository come from
seven jobs on the same machine with the same code: the main programme (`run_all.py`,
seeds 0-4), a second job with three additions,

```
cd scripts
python run_all.py --only timing                                               # eager and torch.compile timing of every member (~5 min)
python run_all.py --only sobolev --sobolev-args "--activations tslu_0.55 tslu_0.6"   # two members between the C^2 threshold and q = 2/3 (~20 min)
python run_all.py --only compact --seeds-compact 5 --compact-args "--activations swish"   # SiLU / Swish reference on the compact network (~5 h)
```

and a third job, `run_extra_tslu.py`, which runs five stages one after the other
(about 55 GPU-hours in total; `--plan` lists what is left, `--only` / `--skip` select stages,
`--smoke` is a 3-minute CPU check with fake data):

| stage | what | runs |
|---|---|---|
| repeat | LapLU, seed 0, on CIFAR-100 and CIFAR-10 trained again in a fresh job (run-to-run reproducibility across jobs) | 2 |
| sobolev | q = 0.45, 0.52, 0.58, 0.65, 0.7 on the three targets, 20 seeds (the sweep around the C^2 threshold q = 1/2) | 300 |
| eikonal | the L-shaped polygon (`--shapes lshape`), 13 activations x 10 seeds | 130 |
| learnwide | learnable q on the wider window 0.3 < q < 2 (`tslu_learnw`), compact network, 2 datasets x 5 seeds | 10 |
| seeds | seeds 5-9 on CIFAR-100 for every activation of the compact network (10 seeds in total there) | 80 |

The outputs go to `results/results_repeat/`, `results/results_learnq_wide/` (new folders) and are
appended to `results/results_sobolev/`, `results/results_eikonal/` and `results/results_compact/`.
`python stats_tslu.py` afterwards regenerates every table over the enlarged families
(Holm correction over all members of a table), including `table9_learnable_wide_*.csv`
and `table10_repeat.csv`, and `python make_paper_figures.py` redraws Figures 4-8.

A fourth job, `run_extra2_tslu.py`, trains the Sobolev reference LapLU (q = 1) again on the
three targets x 20 seeds in a fresh job (60 runs, about 50 minutes, written to
`results/results_sobolev_repeat/`). `stats_tslu.py` then adds `table11_sobolev_repeat.csv`
(the cross-job spread of the reference, paired by seed) and
`table11b_sobolev_vs_repeated_laplu.csv` (every member of the sweep re-tested against the
repeated reference, so that the cross-job comparisons of the Sobolev sweep can be checked).

A fifth job, `run_extra3_tslu.py`, trains the two remaining members of the fixed-curvature path
on ResNet-18, q = 5/4 and 7/4 (`tslu_5d4`, `tslu_7d4`), CIFAR-100, seeds 0-4, 60 epochs
(10 runs, about 14 hours), appended to `results/results_resnet18/`, so that the ResNet-18 path
has the five points 2/3, 1, 5/4, 3/2, 7/4; `stats_tslu.py` regenerates the ResNet-18 table over
the seven activations and `make_paper_figures.py` draws the five-point path.

A sixth job, `run_extra4_tslu.py`, trains LapLU and the two heavy-tailed members of the ResNet-18
path together, q = 1, 5/4 and 7/4 (`tslu_1`, `tslu_5d4`, `tslu_7d4`), CIFAR-100, seeds 0-4,
60 epochs (15 runs, about 20 hours), written to the separate folder `results/results_resnet18_repeat/`
(`results/results_resnet18/` is not touched), so that the comparison of q = 5/4 and 7/4 with LapLU
is available within one job and each of the three members has a seed-by-seed cross-job repeat;
`stats_tslu.py` writes `table3b_resnet18_repeat.csv` (per member: later job against earlier job,
and the within-job paired comparison against LapLU) and `table3c_resnet18_repeat_per_seed.csv`.

A seventh job, `run_extra5_tslu.py`, trains the compact-support member whose dead zone lies nearest
the origin among those studied, TsLU_{2/3} with s = 1/2 (`tslu_2d3_s0.5`: exactly zero for z <= -1.5,
origin curvature 2), together with its curvature-matched reference TsLU_{1, s=1/2} (`tslu_1_s0.5`,
LapLU with b = 1/2, already in the main job), on the compact network with the seeds of the main job
(CIFAR-10 seeds 0-4, CIFAR-100 seeds 0-9, 100 epochs; 30 runs, about 14 hours), written to the
separate folder `results/results_compact_sparse/` with the per-layer exact-sparsity statistics;
`stats_tslu.py` writes `table2b_compact_sparse.csv` (within-job paired comparison of the new member
with the reference of that job, cross-job comparisons with the main-job references, and the
seed-by-seed cross-job repeat of `tslu_1_s0.5`) and `table_deadzone_compact_sparse.csv`.

`tslu_timing.py` measures every activation twice, in eager PyTorch and after
`torch.compile` (TorchInductor; it needs the Triton back end that ships with the CUDA
builds of PyTorch 2.x; if no back end is available the compiled columns are left empty
and the eager numbers are unaffected). `python stats_tslu.py` afterwards regenerates
every table with the new rows included.

## Statistics

`stats_tslu.py` regenerates every table of the manuscript (CSV files in `results/tables/`; the full text report is `results/stats_tslu_output.txt`)
and one diagnostic figure per panel (`results/figures/`); `make_paper_figures.py` assembles the
multi-panel Figures 4-8 of the manuscript (`results/figures/paper/`, error bars = one s.d. over seeds). The tests are paired t-tests (accuracies) and Wilcoxon signed-rank
tests (error metrics) against q = 1 (LapLU), matched by seed, with Holm-Bonferroni
correction within each table; the main effects of the (q, s) grid with the seed as block;
the learnable q per layer; the exact dead-zone fractions; and the timing table.

## Related work

LapLU: IEEE Access 14 (2026) 177054-177069, doi:10.1109/ACCESS.2026.3750622.
pSigLU: Symmetry 18 (2026) 2078, doi:10.3390/sym18122078.
TsLU: this repository; the manuscript reference will be added on publication.
