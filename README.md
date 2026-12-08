# A2CFlow: Range-Aware Rectified Flow for Efficient Adverse-Weather LiDAR Restoration

Peiyang Ni, Xiaorui Sun, Lu Zhang, Heng Tao Shen, Xiaofeng Zhu, and Ping Hu

[![arXiv 2612.10841](docs/assets/badges/arxiv.svg)](https://arxiv.org/abs/2612.10841)
[![Model weights v1.0.0](docs/assets/badges/weights.svg)](https://github.com/bonjour-npy/A2CFlow/releases/tag/v1.0.0)
[![MIT license](docs/assets/badges/license.svg)](LICENSE)

Official implementation of our IEEE Robotics and Automation Letters (RA-L) paper, **"A2CFlow: Range-Aware Rectified Flow for Efficient Adverse-Weather LiDAR Restoration"**.

## Abstract

Adverse weather degrades LiDAR measurements nonuniformly, leaving distant regions and missing-return locations weakly constrained by the corrupted observation. Effective restoration must therefore suppress weather-induced clutter while reconstructing clean geometry that is poorly observed or absent. We introduce Adverse-to-Clear Flow (A2CFlow), a conditional rectified-flow framework that generates a clean range-and-reflectance scan from Gaussian noise conditioned on a single adverse-weather observation. To account for spatially varying restoration difficulty, we propose Range-Aware Flow Scheduling (RAFS), a physics-informed reparameterization derived from observed range and return validity. RAFS assigns location-dependent flow times, providing difficult regions with cleaner training states and greater early sampling progress without changing the transport endpoints or increasing network evaluations. We further compress the transport into an efficient few-step distilled model that retains the benefits of range-aware scheduling. Extensive experiments demonstrate improved restoration fidelity and downstream perception on Adverse-KITTI, as well as zero-shot transfer to real adverse-weather scans, while retaining efficient inference.

[![A2CFlow framework and Range-Aware Flow Scheduling](docs/assets/framework.png)](docs/assets/framework.pdf)

## Installation

Tested on Linux with Python 3.10 and an NVIDIA GPU. Install the CUDA 12.8 builds of PyTorch and NATTEN.

```bash
git clone https://github.com/bonjour-npy/A2CFlow.git
cd A2CFlow
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install natten==0.21.5+torch290cu128 -f https://whl.natten.org
python -m pip install -e .
```

For the additional CUDA extensions used by the benchmarks, see the [evaluation setup](docs/evaluation_setup.md). Run the CPU tests with `python -m pip install -e '.[test]'` and `python -m pytest`.

## Pretrained models and inference

Download the checkpoint and checksum file into `weights/`. [SHA256SUMS](https://github.com/bonjour-npy/A2CFlow/releases/download/v1.0.0/SHA256SUMS)

| Model | Checkpoint |
| --- | --- |
| A2CFlow | [a2cflow-student.pt](https://github.com/bonjour-npy/A2CFlow/releases/download/v1.0.0/a2cflow-student.pt) |
| A2CFlow-Teacher | [a2cflow-teacher.pt](https://github.com/bonjour-npy/A2CFlow/releases/download/v1.0.0/a2cflow-teacher.pt) |

```bash
(cd weights && sha256sum --ignore-missing -c SHA256SUMS)
python scripts/sample.py --ckpt weights/a2cflow-student.pt \
  --input /path/to/scan.bin --output-dir runs/example
```

The input is a KITTI `.bin` scan with little-endian float32 `(x, y, z, reflectance)` records. Coordinates are in meters and reflectance is in `[0, 1]`. The output is `runs/example/sample_0000000000.pth`, with `depth`, `reflectance`, and `xyz` on the spherical grid. Use a new output directory for each run.

## Adverse-KITTI

Download the fog, rain, and snow scans from [Weather-KITTI](https://github.com/Grandzxw/TripleMixer#updates) and the clean scans from [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php).

Place the adverse `.bin` files in the corresponding weather directories. Copy or symlink each clean `dataset/sequences/<sequence>/velodyne` directory to `Clear-KITTI/<sequence>`. Match the original sequence and frame names across all four directories.

```text
Adverse-KITTI/
├── Clear-KITTI/00/000000.bin
├── Fog-KITTI/00/000000.bin
├── Rain-KITTI/00/000000.bin
└── Snow-KITTI/00/000000.bin
```

Sequences `00`, `05`, `10`, and `15` are held out for testing. Training uses the other sequences from `00` through `21`.

## Training

The CLI defaults are a global batch size of 8, a peak learning rate of `1e-4`, and 320,000 optimizer updates.

```bash
DATA_ROOT=/path/to/Adverse-KITTI

# Train the RAFS teacher and generate ReFlow pairs.
python scripts/train.py teacher --data-root "$DATA_ROOT" --output runs/teacher.pt
python scripts/sample.py --ckpt runs/teacher.pt --data-root "$DATA_ROOT" \
  --split train --output-dir runs/reflow-pairs

# Train ReFlow with OT-CFM and generate distillation pairs.
python scripts/train.py reflow --init-ckpt runs/teacher.pt \
  --sample-dir runs/reflow-pairs --output runs/reflow.pt
python scripts/sample.py --ckpt runs/reflow.pt --data-root "$DATA_ROOT" \
  --split train --output-dir runs/distillation-pairs

# Distill the two-step student.
python scripts/train.py distill --init-ckpt runs/reflow.pt \
  --sample-dir runs/distillation-pairs --output runs/student.pt
```

For multi-GPU training or sampling, use `accelerate launch --multi_gpu --num_processes 2` before the script path. Training `--batch-size` is global and must be divisible by the process count. Sampling `--batch-size` is per GPU.

## Evaluation

Set `DATA_ROOT` to the Adverse-KITTI directory. Sample the test split and run the evaluator.

```bash
python scripts/sample.py --ckpt weights/a2cflow-student.pt --data-root "$DATA_ROOT" \
  --split test --num-samples 10000 --output-dir runs/student-test
python scripts/evaluate.py --data-root "$DATA_ROOT" --sample-dir runs/student-test
```

Omit `--num-samples` to restore the full test split. Evaluation downloads the metric weights on first use and writes `runs/student-test-metrics.json` with raw BEV-JSD and BEV-MMD values.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/a2cflow/data/` | Dataset splits and LiDAR projection |
| `src/a2cflow/models/` | Conditional HDiT |
| `src/a2cflow/flow/` | RAFS, calibration, and solvers |
| `src/a2cflow/training/` | Teacher training, ReFlow, and distillation |
| `src/a2cflow/evaluation/` | Restoration metrics |
| `scripts/` | Training, sampling, and evaluation entry points |
| `tests/` | Projection and solver tests |

## Citation

If you find our work useful in your research, please consider citing:

```bibtex
@article{ni2026a2cflow,
  title         = {{A2CFlow}: Range-Aware Rectified Flow for Efficient Adverse-Weather {LiDAR} Restoration},
  author        = {Ni, Peiyang and Sun, Xiaorui and Zhang, Lu and Shen, Heng Tao and Zhu, Xiaofeng and Hu, Ping},
  journal       = {IEEE Robotics and Automation Letters},
  year          = {2026},
  note          = {In press},
  eprint        = {2612.10841},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.10841}
}
```

## Acknowledgments

The HDiT implementation builds on [R2Flow](https://github.com/kazuto1011/r2flow) and [k-diffusion](https://github.com/crowsonkb/k-diffusion). The evaluation follows the R2Flow protocol.
