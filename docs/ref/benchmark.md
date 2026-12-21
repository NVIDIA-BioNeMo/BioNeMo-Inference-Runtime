---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Generated from benchmark results. Do not edit by hand.
{}
---

# Benchmarks

BioNeMo Inference Runtime (BioIR) measured against two OSS PyTorch baselines on
every GPU it is tested on. These are the numbers a run of the published
procedure reproduces; they are not tuned per GPU.

Both baselines appear where available because either one alone distorts the
picture. Against OSS PyTorch eager, BioIR leads on every GPU and folding model
measured: 2.76x–13.51x on Ampere, Hopper, and Ada; 7.17x–17.75x on Blackwell
datacenter GPUs; 8.99x–17.85x on Vera Rubin (`vrnvl72`); 4.37x–8.93x on
Blackwell workstation and server GPUs (`rtxpro6000sv`, `rtxpro6000ws`); and
1.30x–3.61x on GB10. Against OSS `torch.compile`, BioIR leads 2.50x–13.73x on
Ampere, Hopper, and Ada; 5.31x–17.84x on Blackwell datacenter GPUs;
5.65x–17.12x on Vera Rubin; 3.91x–9.11x on SM120 workstation and server GPUs;
and 1.61x–3.82x on GB10. Figures below 1.00x are printed rather than dropped.

On GB10, OSS `torch.compile` leads on the largest OpenFold2 multimer input
(1,734 residues, 0.97x, while BioIR leads eager at 1.07x), and OSS eager edges
ahead on six medium-to-long Protenix-v2 inputs (766 residues at 0.98x and
1,142–1,734 residues at 0.98x–0.99x). Margins narrow with length on GB10, so
check long inputs there before quoting a single overall geomean.
OpenFold3 and Protenix-v2 run BioIR's 0.3.0 default `frame_reuse_period="auto"`
(period 4 in the churn-free tail at 200 steps), while Boltz-2 runs exact
(`frame_reuse_period=0`); the accuracy tables below show lDDT stays matched to
the OSS baselines on matched sample sets across all models, as does DockQ
wherever baseline DockQ scores are measured. The lone exception in the raw lDDT
rows — OpenFold3 on 22 GiB `l4` (`0.576 / 0.409 / 0.421`) — reflects unequal
sample coverage rather than an accuracy divergence: BioIR completes 14 samples
up to 1,199 residues, whereas both OSS baselines OOM past the 6 short
(`<512`-residue) samples.

GB10 is a desktop part and reads like one: 128 GB of LPDDR5x at 273 GB/s shared
between CPU and GPU, an order of magnitude below HBM. It runs the same folding
specs 13–27x slower than an H100, and BioIR's lead over both baselines is
narrowest there. It is reported as a supported target rather than a comparison
against datacenter GPUs.

![BioIR vs. OSS inference latency and generational scaling across Hopper and Blackwell](../assets/latency-comparison.png)

Geomean forward latency for BioIR and both OSS PyTorch baselines across Hopper
(`H100`, `H200`) and Blackwell (`B200`, `GB200`, `GB300`) GPUs, together with
BioIR's cross-SKU scaling relative to H100 BioIR (bottom). BioIR cuts absolute
latency by `1.60x–1.89x` moving from H100 to GB300 across all six models, on
top of its speedup over OSS on each GPU.

![Speedup against input size on H100](../assets/speedup-vs-residues.png)

![Speedup against input size on Blackwell GB300](../assets/speedup-vs-residues-gb300.png)

Per-sample speedup against input size for all four folding models on H100 and
Blackwell (GB300). The dashed line marks parity, and crosses mark the largest
input measured. Speedup varies sharply with length: high on the smallest inputs
where BioIR cuts launch and dispatch overhead, lower in the few-hundred-residue
range, and rising again as input size grows and fused kernels dominate. Every
table below therefore breaks results out by residue count instead of reporting
a single geomean.

## Contents

- [Measurements](#measurements)
- [Boltz-2](#boltz-2)
- [OpenFold3](#openfold3)
- [OpenFold2 / AlphaFold2](#openfold2--alphafold2)
- [Protenix-v2](#protenix-v2)
- [RFProteína](#rfproteína)
- [Reproducing](#reproducing)

## Measurements

### Hardware

| Label          | Device                                            | SM  | Memory  | Power limit | Driver     |
| -------------- | ------------------------------------------------- | --- | ------- | ----------- | ---------- |
| `h100`         | NVIDIA H100 80GB HBM3                             | 90  | 80 GiB  | 700 W       | 595.58.03  |
| `h200`         | NVIDIA H200                                       | 90  | 140 GiB | 700 W       | 595.58.03  |
| `a100`         | NVIDIA A100-SXM4-80GB                             | 80  | 80 GiB  | 400 W       | 595.58.03  |
| `a100pcie`     | NVIDIA A100 80GB PCIe                             | 80  | 80 GiB  | 300 W       | 595.58.03  |
| `b200`         | NVIDIA B200                                       | 100 | 179 GiB | 1000 W      | 595.58.03  |
| `b300`         | NVIDIA B300 SXM6 AC                               | 103 | 269 GiB | 1100 W      | 595.58.03  |
| `gb200`        | NVIDIA GB200                                      | 100 | 185 GiB | 1200 W      | 595.58.03  |
| `gb300`        | NVIDIA GB300                                      | 103 | 278 GiB | 1400 W      | 595.58.03  |
| `vrnvl72`      | NVIDIA VR NVL72                                   | 107 | 280 GiB | 2300 W      | 620.70.10  |
| `l40s`         | NVIDIA L40S                                       | 89  | 45 GiB  | 350 W       | 595.58.03  |
| `l40`          | NVIDIA L40                                        | 89  | 45 GiB  | 300 W       | 620.70.10  |
| `l4`           | NVIDIA L4                                         | 89  | 22 GiB  | 72 W        | 595.58.03  |
| `rtx6000ada`   | NVIDIA RTX 6000 Ada Generation                    | 89  | 48 GiB  | 300 W       | 595.58.03  |
| `rtxpro6000sv` | NVIDIA RTX PRO 6000 Blackwell Server Edition      | 120 | 96 GiB  | 600 W       | 595.58.03  |
| `rtxpro6000ws` | NVIDIA RTX PRO 6000 Blackwell Workstation Edition | 120 | 96 GiB  | 600 W       | 595.58.03  |
| `gb10`         | NVIDIA GB10                                       | 121 | —       | —           | 595.112.13 |

One GPU per measurement, one process, no replicas. Absolute latencies move with
clocks, power limit, and thermal headroom, so ratios remain the comparable
metric. Below 256 residues, host-side launch and dispatch dominate OSS latency,
so short-input OSS timings and speedups also vary with CPU speed.

### What Is Compared

Three backends fold the same inputs on the same GPU in the same container
(`nvcr.io/nvidia/pytorch:26.09-py3`):

| Name              | What it is                                                                 |
| ----------------- | -------------------------------------------------------------------------- |
| BioIR             | This runtime: fused kernels, CUDA graphs, `torch.compile` where it applies |
| OSS torch.compile | The reference implementation under `torch.compile`                         |
| OSS PyTorch eager | The reference implementation, unmodified                                   |

Each OSS baseline runs its own inference script: eager always, plus
`torch.compile` when it passes a dynamic-shape probe. Protenix-v2 has no
compile path, so its compile column stays empty.

### Units

Speedup is `OSS forward / BioIR forward` per sample; above 1 favors BioIR.
Every ratio is a **geometric mean of per-sample speedups** rather than a ratio
of totals, so every sample carries equal weight regardless of runtime. `n` is
the paired sample count and differs by model and VRAM limit.

Tables break speedups out by residue count because the spread is wide:
OpenFold3 on GB300 runs 18.44x faster below 512 residues and 9.78x above 1,024
against OSS `torch.compile`, while OpenFold2 monomer on Vera Rubin climbs from
16.63x below 512 to 21.83x above 1,024. An overall geomean hides that range.

Peak memory is `torch.cuda.max_memory_allocated` over the run. Accuracy is
OpenStructure lDDT over every sample and DockQ over the subset with a supported
protein interface.

## Boltz-2

| GPU            | vs OSS torch.compile | vs OSS PyTorch eager | &lt;512 res    | 512-1024 res   | &gt;1024 res   | n  |
| -------------- | -------------------- | -------------------- | -------------- | -------------- | -------------- | -- |
| `h100`         | 4.83x                | 8.44x                | 5.67x / 9.27x  | 4.40x / 7.86x  | 4.44x / 8.21x  | 17 |
| `h200`         | 4.68x                | 7.58x                | 5.70x / 8.07x  | 4.20x / 7.17x  | 4.21x / 7.51x  | 17 |
| `a100`         | 3.53x                | 6.50x                | 4.68x / 8.51x  | 3.12x / 5.72x  | 2.92x / 5.48x  | 17 |
| `a100pcie`     | 3.37x                | 5.95x                | 4.35x / 7.23x  | 3.01x / 5.45x  | 2.83x / 5.23x  | 17 |
| `b200`         | 5.31x                | 8.60x                | 5.92x / 9.60x  | 4.99x / 7.68x  | 5.04x / 8.62x  | 17 |
| `b300`         | 6.31x                | 10.50x               | 7.65x / 13.94x | 5.67x / 8.45x  | 5.68x / 9.71x  | 17 |
| `gb200`        | 5.82x                | 10.00x               | 6.94x / 13.61x | 5.23x / 7.90x  | 5.37x / 9.17x  | 17 |
| `gb300`        | 6.62x                | 10.60x               | 7.42x / 13.11x | 6.06x / 8.71x  | 6.41x / 10.42x | 17 |
| `vrnvl72`      | 5.65x                | 10.01x               | 5.16x / 8.36x  | 5.60x / 10.05x | 6.37x / 12.37x | 17 |
| `l40s`         | 3.59x                | 5.89x                | 4.79x / 6.59x  | 3.32x / 5.27x  | 2.79x / 5.88x  | 17 |
| `l40`          | 3.35x                | 5.56x                | 4.90x / 7.57x  | 2.96x / 4.54x  | 2.46x / 4.90x  | 17 |
| `l4`           | 3.20x                | 5.12x                | 3.65x / 4.65x  | 2.97x / 5.50x  | 2.70x / 5.51x  | 14 |
| `rtx6000ada`   | 3.19x                | 5.13x                | 4.64x / 7.39x  | 2.77x / 4.06x  | 2.40x / 4.38x  | 17 |
| `rtxpro6000sv` | 3.95x                | 5.95x                | 4.31x / 5.94x  | 3.84x / 5.44x  | 3.68x / 6.62x  | 17 |
| `rtxpro6000ws` | 3.91x                | 6.12x                | 4.63x / 7.38x  | 3.70x / 5.21x  | 3.41x / 5.95x  | 17 |
| `gb10`         | 1.94x                | 3.22x                | 2.48x / 3.10x  | 1.95x / 3.90x  | 1.45x / 2.69x  | 17 |

Bucket cells are `OSS torch.compile / OSS PyTorch eager`. Below 1.00x means the
baseline was faster.

### Forward Latency

| GPU            | BioIR   | OSS torch.compile | OSS PyTorch eager |
| -------------- | ------- | ----------------- | ----------------- |
| `h100`         | 2.69 s  | 13.00 s           | 22.73 s           |
| `h200`         | 2.57 s  | 12.05 s           | 19.49 s           |
| `a100`         | 6.35 s  | 22.44 s           | 41.31 s           |
| `a100pcie`     | 6.74 s  | 22.69 s           | 40.10 s           |
| `b200`         | 1.71 s  | 9.10 s            | 14.73 s           |
| `b300`         | 1.57 s  | 9.88 s            | 16.45 s           |
| `gb200`        | 1.60 s  | 9.31 s            | 15.99 s           |
| `gb300`        | 1.46 s  | 9.67 s            | 15.50 s           |
| `vrnvl72`      | 1.03 s  | 5.85 s            | 10.35 s           |
| `l40s`         | 7.02 s  | 25.21 s           | 41.36 s           |
| `l40`          | 8.50 s  | 28.48 s           | 47.32 s           |
| `l4`           | 14.85 s | 47.57 s           | 75.97 s           |
| `rtx6000ada`   | 8.47 s  | 26.99 s           | 43.46 s           |
| `rtxpro6000sv` | 3.29 s  | 12.99 s           | 19.56 s           |
| `rtxpro6000ws` | 3.19 s  | 12.49 s           | 19.55 s           |
| `gb10`         | 36.40 s | 70.74 s           | 117.31 s          |

Geomean of per-sample forward time over the paired samples above. Quote these
alongside ratios when comparing releases so readers can see which side moved.

### Peak Allocated Memory

| GPU            | BioIR     | OSS torch.compile | OSS PyTorch eager | BioIR / compile |
| -------------- | --------- | ----------------- | ----------------- | --------------- |
| `h100`         | 15.46 GiB | 32.27 GiB         | 32.27 GiB         | 0.48x           |
| `h200`         | 15.46 GiB | 32.27 GiB         | 32.27 GiB         | 0.48x           |
| `a100`         | 15.36 GiB | 32.25 GiB         | 32.25 GiB         | 0.48x           |
| `a100pcie`     | 15.36 GiB | 32.25 GiB         | 32.25 GiB         | 0.48x           |
| `b200`         | 15.52 GiB | 32.27 GiB         | 32.27 GiB         | 0.48x           |
| `b300`         | 15.52 GiB | 32.27 GiB         | 32.27 GiB         | 0.48x           |
| `gb200`        | 15.52 GiB | 32.27 GiB         | 32.27 GiB         | 0.48x           |
| `gb300`        | 15.52 GiB | 32.27 GiB         | 32.27 GiB         | 0.48x           |
| `vrnvl72`      | 15.52 GiB | 32.27 GiB         | 32.27 GiB         | 0.48x           |
| `l40s`         | 13.70 GiB | 32.24 GiB         | 32.25 GiB         | 0.42x           |
| `l40`          | 13.70 GiB | 32.25 GiB         | 32.25 GiB         | 0.42x           |
| `l4`           | 11.52 GiB | 16.44 GiB         | 16.44 GiB         | 0.70x           |
| `rtx6000ada`   | 13.70 GiB | 32.25 GiB         | 32.25 GiB         | 0.42x           |
| `rtxpro6000sv` | 19.54 GiB | 32.27 GiB         | 32.27 GiB         | 0.61x           |
| `rtxpro6000ws` | 19.54 GiB | 32.27 GiB         | 32.27 GiB         | 0.61x           |
| `gb10`         | 19.54 GiB | 32.27 GiB         | 32.27 GiB         | 0.61x           |

Below 1.00x means BioIR allocates less memory than the baseline; above 1.00x
means it allocates more.

### Accuracy

| GPU            | lDDT                  | DockQ                 | n lDDT | n DockQ |
| -------------- | --------------------- | --------------------- | ------ | ------- |
| `h100`         | 0.668 / 0.667 / 0.664 | 0.607 / 0.612 / 0.609 | 17     | 9       |
| `h200`         | 0.668 / 0.669 / 0.667 | 0.607 / 0.613 / 0.623 | 17     | 9       |
| `a100`         | 0.670 / 0.660 / 0.665 | 0.615 / 0.618 / 0.611 | 17     | 9       |
| `a100pcie`     | 0.670 / 0.663 / 0.660 | 0.615 / 0.598 / 0.608 | 17     | 9       |
| `b200`         | 0.669 / 0.666 / 0.666 | 0.609 / 0.604 / 0.615 | 17     | 9       |
| `b300`         | 0.670 / 0.662 / 0.662 | 0.609 / 0.609 / 0.606 | 17     | 9       |
| `gb200`        | 0.668 / 0.661 / 0.666 | 0.608 / 0.613 / 0.614 | 17     | 9       |
| `gb300`        | 0.672 / 0.662 / 0.665 | 0.608 / 0.604 / 0.609 | 17     | 9       |
| `vrnvl72`      | 0.667 / 0.665 / 0.669 | 0.610 / 0.617 / 0.613 | 17     | 9       |
| `l40s`         | 0.668 / 0.662 / 0.662 | 0.608 / 0.615 / 0.602 | 17     | 9       |
| `l40`          | 0.671 / 0.666 / 0.666 | 0.610 / 0.614 / 0.600 | 17     | 9       |
| `l4`           | 0.648 / 0.639 / 0.629 | 0.614 / 0.622 / 0.616 | 15     | 9       |
| `rtx6000ada`   | 0.671 / 0.664 / 0.664 | 0.610 / 0.611 / 0.603 | 17     | 9       |
| `rtxpro6000sv` | 0.666 / 0.663 / 0.657 | 0.609 / 0.601 / 0.610 | 17     | 9       |
| `rtxpro6000ws` | 0.670 / 0.663 / 0.665 | 0.609 / 0.607 / 0.619 | 17     | 9       |
| `gb10`         | 0.665 / 0.662 / 0.666 | 0.610 / 0.606 / 0.618 | 17     | 9       |

Each cell is `BioIR / OSS torch.compile / OSS PyTorch eager`. lDDT covers every
sample, while DockQ covers the subset with a supported protein interface.

## OpenFold3

| GPU            | vs OSS torch.compile | vs OSS PyTorch eager | &lt;512 res     | 512-1024 res    | &gt;1024 res    | n  |
| -------------- | -------------------- | -------------------- | --------------- | --------------- | --------------- | -- |
| `h100`         | 7.94x                | 11.15x               | 11.76x / 15.28x | 6.17x / 9.28x   | 6.70x / 9.53x   | 17 |
| `h200`         | 7.34x                | 10.48x               | 10.52x / 13.33x | 5.81x / 9.09x   | 6.33x / 9.32x   | 17 |
| `a100`         | 5.72x                | 8.14x                | 8.62x / 12.71x  | 4.50x / 6.46x   | 4.66x / 6.28x   | 17 |
| `a100pcie`     | 5.57x                | 7.72x                | 7.83x / 11.28x  | 4.55x / 6.35x   | 4.71x / 6.19x   | 17 |
| `b200`         | 9.88x                | 13.61x               | 12.87x / 18.21x | 8.23x / 11.51x  | 8.97x / 11.75x  | 17 |
| `b300`         | 11.82x               | 15.64x               | 18.84x / 21.01x | 9.03x / 13.31x  | 9.32x / 13.33x  | 17 |
| `gb200`        | 11.80x               | 15.16x               | 18.80x / 21.88x | 9.44x / 12.32x  | 8.83x / 12.51x  | 17 |
| `gb300`        | 12.40x               | 16.81x               | 18.44x / 23.98x | 10.17x / 13.69x | 9.78x / 14.03x  | 17 |
| `vrnvl72`      | 9.65x                | 15.78x               | 9.92x / 13.82x  | 8.61x / 15.73x  | 10.69x / 18.56x | 17 |
| `l40s`         | 6.54x                | 7.90x                | 9.20x / 11.84x  | 5.66x / 6.71x   | 5.17x / 5.91x   | 17 |
| `l40`          | 5.67x                | 6.95x                | 9.30x / 12.51x  | 4.55x / 5.38x   | 4.08x / 4.67x   | 17 |
| `l4`           | 5.65x                | 7.51x                | 5.65x / 7.51x   | — / —           | — / —           | 6  |
| `rtx6000ada`   | 5.65x                | 7.05x                | 9.61x / 12.59x  | 4.46x / 5.51x   | 3.95x / 4.71x   | 17 |
| `rtxpro6000sv` | 6.52x                | 8.42x                | 6.75x / 9.39x   | 6.31x / 7.95x   | 6.50x / 7.93x   | 17 |
| `rtxpro6000ws` | 6.99x                | 8.87x                | 9.42x / 12.88x  | 5.95x / 7.39x   | 5.93x / 7.05x   | 17 |
| `gb10`         | 2.94x                | 3.61x                | 3.28x / 4.34x   | 3.26x / 3.92x   | 2.27x / 2.63x   | 17 |

Bucket cells are `OSS torch.compile / OSS PyTorch eager`. Below 1.00x means the
baseline was faster.

### Forward Latency

| GPU            | BioIR   | OSS torch.compile | OSS PyTorch eager |
| -------------- | ------- | ----------------- | ----------------- |
| `h100`         | 2.14 s  | 17.02 s           | 23.92 s           |
| `h200`         | 2.04 s  | 14.98 s           | 21.37 s           |
| `a100`         | 5.00 s  | 28.62 s           | 40.71 s           |
| `a100pcie`     | 5.19 s  | 28.94 s           | 40.09 s           |
| `b200`         | 1.36 s  | 13.40 s           | 18.46 s           |
| `b300`         | 1.23 s  | 14.49 s           | 19.19 s           |
| `gb200`        | 1.25 s  | 14.77 s           | 18.97 s           |
| `gb300`        | 1.16 s  | 14.37 s           | 19.48 s           |
| `vrnvl72`      | 0.83 s  | 8.01 s            | 13.11 s           |
| `l40s`         | 5.23 s  | 34.24 s           | 41.34 s           |
| `l40`          | 6.88 s  | 39.02 s           | 47.82 s           |
| `l4`           | 2.66 s  | 15.06 s           | 20.01 s           |
| `rtx6000ada`   | 6.17 s  | 34.81 s           | 43.44 s           |
| `rtxpro6000sv` | 2.53 s  | 16.46 s           | 21.28 s           |
| `rtxpro6000ws` | 2.49 s  | 17.38 s           | 22.04 s           |
| `gb10`         | 28.09 s | 82.54 s           | 101.51 s          |

Geomean of per-sample forward time over the paired samples above. Quote these
alongside ratios when comparing releases so readers can see which side moved.

### Peak Allocated Memory

| GPU            | BioIR     | OSS torch.compile | OSS PyTorch eager | BioIR / compile |
| -------------- | --------- | ----------------- | ----------------- | --------------- |
| `h100`         | 21.08 GiB | 29.49 GiB         | 29.49 GiB         | 0.71x           |
| `h200`         | 21.08 GiB | 29.49 GiB         | 29.49 GiB         | 0.71x           |
| `a100`         | 21.35 GiB | 29.47 GiB         | 29.47 GiB         | 0.72x           |
| `a100pcie`     | 21.35 GiB | 29.47 GiB         | 29.47 GiB         | 0.72x           |
| `b200`         | 21.14 GiB | 29.49 GiB         | 29.49 GiB         | 0.72x           |
| `b300`         | 21.14 GiB | 29.49 GiB         | 29.49 GiB         | 0.72x           |
| `gb200`        | 21.14 GiB | 29.49 GiB         | 29.49 GiB         | 0.72x           |
| `gb300`        | 21.14 GiB | 29.49 GiB         | 29.49 GiB         | 0.72x           |
| `vrnvl72`      | 21.14 GiB | 29.49 GiB         | 29.49 GiB         | 0.72x           |
| `l40s`         | 17.70 GiB | 29.47 GiB         | 29.47 GiB         | 0.60x           |
| `l40`          | 17.70 GiB | 29.47 GiB         | 29.47 GiB         | 0.60x           |
| `l4`           | 8.40 GiB  | 8.40 GiB          | 8.40 GiB          | 1.00x           |
| `rtx6000ada`   | 17.70 GiB | 29.47 GiB         | 29.47 GiB         | 0.60x           |
| `rtxpro6000sv` | 22.59 GiB | 29.49 GiB         | 29.49 GiB         | 0.77x           |
| `rtxpro6000ws` | 22.59 GiB | 29.49 GiB         | 29.49 GiB         | 0.77x           |
| `gb10`         | 22.59 GiB | 29.49 GiB         | 29.49 GiB         | 0.77x           |

Below 1.00x means BioIR allocates less memory than the baseline; above 1.00x
means it allocates more.

### Accuracy

| GPU            | lDDT                  | DockQ         | n lDDT | n DockQ |
| -------------- | --------------------- | ------------- | ------ | ------- |
| `h100`         | 0.619 / 0.615 / 0.613 | 0.555 / — / — | 17     | 9       |
| `h200`         | 0.619 / 0.615 / 0.611 | 0.555 / — / — | 17     | 9       |
| `a100`         | 0.619 / 0.613 / 0.619 | 0.558 / — / — | 17     | 9       |
| `a100pcie`     | 0.619 / 0.618 / 0.621 | 0.558 / — / — | 17     | 9       |
| `b200`         | 0.619 / 0.612 / 0.613 | 0.569 / — / — | 17     | 9       |
| `b300`         | 0.619 / 0.627 / 0.625 | 0.568 / — / — | 17     | 9       |
| `gb200`        | 0.618 / 0.612 / 0.617 | 0.558 / — / — | 17     | 9       |
| `gb300`        | 0.618 / 0.622 / 0.612 | 0.558 / — / — | 17     | 9       |
| `vrnvl72`      | 0.616 / 0.613 / 0.613 | 0.541 / — / — | 17     | 9       |
| `l40s`         | 0.614 / 0.615 / 0.619 | 0.556 / — / — | 17     | 9       |
| `l40`          | 0.619 / 0.616 / 0.620 | 0.571 / — / — | 17     | 9       |
| `l4`           | 0.576 / 0.409 / 0.421 | 0.559 / — / — | 14     | 7       |
| `rtx6000ada`   | 0.619 / 0.617 / 0.611 | 0.571 / — / — | 17     | 9       |
| `rtxpro6000sv` | 0.610 / 0.622 / 0.618 | 0.550 / — / — | 17     | 9       |
| `rtxpro6000ws` | 0.610 / 0.615 / 0.619 | 0.550 / — / — | 17     | 9       |
| `gb10`         | 0.617 / 0.622 / 0.619 | 0.538 / — / — | 17     | 9       |

Each cell is `BioIR / OSS torch.compile / OSS PyTorch eager`. lDDT covers every
completed sample (on `l4`, BioIR completes 14 samples while both OSS baselines
OOM past 6 `<512`-residue samples, which explains the difference in row means),
while DockQ covers the subset with a supported protein interface.

## OpenFold2 / AlphaFold2

### Monomer

| GPU            | vs OSS torch.compile | vs OSS PyTorch eager | &lt;512 res     | 512-1024 res    | &gt;1024 res    | n  |
| -------------- | -------------------- | -------------------- | --------------- | --------------- | --------------- | -- |
| `h100`         | 13.73x               | 13.51x               | 14.96x / 14.99x | 12.44x / 12.81x | 14.10x / 12.22x | 15 |
| `h200`         | 12.56x               | 12.80x               | 13.17x / 13.41x | 11.75x / 12.71x | 13.04x / 11.84x | 15 |
| `a100`         | 8.55x                | 8.62x                | 9.76x / 10.49x  | 7.57x / 7.63x   | 8.36x / 7.42x   | 15 |
| `a100pcie`     | 8.06x                | 8.14x                | 9.25x / 9.92x   | 7.11x / 7.22x   | 7.85x / 6.95x   | 15 |
| `b200`         | 13.10x               | 14.12x               | 12.93x / 13.39x | 12.30x / 14.63x | 15.23x / 14.63x | 15 |
| `b300`         | 15.76x               | 15.51x               | 15.28x / 13.63x | 14.92x / 16.64x | 18.70x / 17.42x | 15 |
| `gb200`        | 16.43x               | 16.51x               | 17.99x / 17.10x | 14.23x / 15.82x | 18.25x / 16.77x | 15 |
| `gb300`        | 17.84x               | 17.75x               | 18.97x / 16.99x | 15.75x / 17.74x | 20.24x / 19.40x | 15 |
| `vrnvl72`      | 17.12x               | 17.85x               | 16.63x / 14.74x | 15.60x / 19.86x | 21.83x / 21.13x | 15 |
| `l40s`         | 7.47x                | 6.47x                | 9.47x / 9.05x   | 5.68x / 5.28x   | 8.03x / 4.95x   | 15 |
| `l40`          | 6.86x                | 6.32x                | 9.92x / 10.12x  | 4.95x / 4.85x   | 6.30x / 4.18x   | 15 |
| `l4`           | 6.11x                | 6.12x                | 6.69x / 7.58x   | 5.55x / 5.16x   | 6.36x / 4.74x   | 13 |
| `rtx6000ada`   | 6.92x                | 6.50x                | 9.93x / 10.20x  | 5.03x / 5.12x   | 6.36x / 4.25x   | 15 |
| `rtxpro6000sv` | 8.39x                | 8.02x                | 8.34x / 8.44x   | 7.46x / 7.93x   | 10.73x / 7.41x  | 15 |
| `rtxpro6000ws` | 9.11x                | 8.93x                | 10.64x / 11.22x | 7.53x / 7.96x   | 9.78x / 7.13x   | 15 |
| `gb10`         | 3.82x                | 3.46x                | 4.26x / 4.71x   | 4.07x / 3.37x   | 2.69x / 1.98x   | 15 |

Bucket cells are `OSS torch.compile / OSS PyTorch eager`. Below 1.00x means the
baseline was faster.

#### Forward Latency

| GPU            | BioIR   | OSS torch.compile | OSS PyTorch eager |
| -------------- | ------- | ----------------- | ----------------- |
| `h100`         | 0.65 s  | 8.97 s            | 8.83 s            |
| `h200`         | 0.62 s  | 7.81 s            | 7.96 s            |
| `a100`         | 1.76 s  | 15.03 s           | 15.15 s           |
| `a100pcie`     | 1.82 s  | 14.68 s           | 14.83 s           |
| `b200`         | 0.48 s  | 6.30 s            | 6.79 s            |
| `b300`         | 0.44 s  | 6.91 s            | 6.80 s            |
| `gb200`        | 0.45 s  | 7.32 s            | 7.35 s            |
| `gb300`        | 0.41 s  | 7.26 s            | 7.23 s            |
| `vrnvl72`      | 0.27 s  | 4.65 s            | 4.85 s            |
| `l40s`         | 1.86 s  | 13.85 s           | 12.00 s           |
| `l40`          | 2.31 s  | 15.87 s           | 14.62 s           |
| `l4`           | 4.25 s  | 25.98 s           | 26.02 s           |
| `rtx6000ada`   | 2.08 s  | 14.36 s           | 13.49 s           |
| `rtxpro6000sv` | 0.85 s  | 7.14 s            | 6.83 s            |
| `rtxpro6000ws` | 0.83 s  | 7.53 s            | 7.38 s            |
| `gb10`         | 10.70 s | 40.84 s           | 37.06 s           |

Geomean of per-sample forward time over the paired samples above. Quote these
alongside ratios when comparing releases so readers can see which side moved.

#### Peak Allocated Memory

| GPU            | BioIR     | OSS torch.compile | OSS PyTorch eager | BioIR / compile |
| -------------- | --------- | ----------------- | ----------------- | --------------- |
| `h100`         | 12.16 GiB | 25.84 GiB         | 13.03 GiB         | 0.47x           |
| `h200`         | 12.16 GiB | 25.84 GiB         | 13.03 GiB         | 0.47x           |
| `a100`         | 12.04 GiB | 16.96 GiB         | 13.00 GiB         | 0.71x           |
| `a100pcie`     | 12.04 GiB | 25.82 GiB         | 13.00 GiB         | 0.47x           |
| `b200`         | 12.22 GiB | 16.99 GiB         | 13.03 GiB         | 0.72x           |
| `b300`         | 12.22 GiB | 16.98 GiB         | 13.03 GiB         | 0.72x           |
| `gb200`        | 12.22 GiB | 31.67 GiB         | 13.03 GiB         | 0.39x           |
| `gb300`        | 12.22 GiB | 16.99 GiB         | 13.03 GiB         | 0.72x           |
| `vrnvl72`      | 12.22 GiB | 13.03 GiB         | 13.03 GiB         | 0.94x           |
| `l40s`         | 12.04 GiB | 21.51 GiB         | 13.00 GiB         | 0.56x           |
| `l40`          | 12.04 GiB | 21.51 GiB         | 13.00 GiB         | 0.56x           |
| `l4`           | 10.21 GiB | 17.75 GiB         | 13.00 GiB         | 0.58x           |
| `rtx6000ada`   | 12.04 GiB | 21.51 GiB         | 13.00 GiB         | 0.56x           |
| `rtxpro6000sv` | 13.90 GiB | 31.67 GiB         | 13.03 GiB         | 0.44x           |
| `rtxpro6000ws` | 13.90 GiB | 21.48 GiB         | 13.03 GiB         | 0.65x           |
| `gb10`         | 13.90 GiB | 21.53 GiB         | 13.03 GiB         | 0.65x           |

Below 1.00x means BioIR allocates less memory than the baseline; above 1.00x
means it allocates more.

#### Accuracy

| GPU            | lDDT                  | DockQ     | n lDDT | n DockQ |
| -------------- | --------------------- | --------- | ------ | ------- |
| `h100`         | 0.429 / 0.428 / 0.420 | — / — / — | 15     | —       |
| `h200`         | 0.429 / 0.427 / 0.420 | — / — / — | 15     | —       |
| `a100`         | 0.435 / 0.420 / 0.429 | — / — / — | 15     | —       |
| `a100pcie`     | 0.435 / 0.416 / 0.428 | — / — / — | 15     | —       |
| `b200`         | 0.433 / 0.421 / 0.429 | — / — / — | 15     | —       |
| `b300`         | 0.433 / 0.419 / 0.426 | — / — / — | 15     | —       |
| `gb200`        | 0.434 / 0.423 / 0.430 | — / — / — | 15     | —       |
| `gb300`        | 0.434 / 0.426 / 0.424 | — / — / — | 15     | —       |
| `vrnvl72`      | 0.426 / 0.422 / 0.421 | — / — / — | 15     | —       |
| `l40s`         | 0.435 / 0.423 / 0.429 | — / — / — | 15     | —       |
| `l40`          | 0.435 / 0.422 / 0.426 | — / — / — | 15     | —       |
| `l4`           | 0.439 / 0.445 / 0.421 | — / — / — | 15     | —       |
| `rtx6000ada`   | 0.435 / 0.430 / 0.429 | — / — / — | 15     | —       |
| `rtxpro6000sv` | 0.429 / 0.427 / 0.423 | — / — / — | 15     | —       |
| `rtxpro6000ws` | 0.431 / 0.415 / 0.421 | — / — / — | 15     | —       |
| `gb10`         | 0.431 / 0.423 / 0.426 | — / — / — | 15     | —       |

Each cell is `BioIR / OSS torch.compile / OSS PyTorch eager`. lDDT covers every
sample; DockQ does not apply to monomers.

### Multimer

| GPU            | vs OSS torch.compile | vs OSS PyTorch eager | &lt;512 res | 512-1024 res   | &gt;1024 res   | n |
| -------------- | -------------------- | -------------------- | ----------- | -------------- | -------------- | - |
| `h100`         | 6.06x                | 6.99x                | — / —       | 5.88x / 6.87x  | 6.24x / 7.11x  | 4 |
| `h200`         | 5.84x                | 6.85x                | — / —       | 5.67x / 6.75x  | 6.02x / 6.94x  | 4 |
| `a100`         | 3.62x                | 4.22x                | — / —       | 3.61x / 4.27x  | 3.62x / 4.17x  | 4 |
| `a100pcie`     | 3.45x                | 4.02x                | — / —       | 3.44x / 4.07x  | 3.46x / 3.97x  | 4 |
| `b200`         | 6.52x                | 7.93x                | — / —       | 6.07x / 7.55x  | 7.01x / 8.33x  | 4 |
| `b300`         | 7.25x                | 8.73x                | — / —       | 6.83x / 8.36x  | 7.69x / 9.10x  | 4 |
| `gb200`        | 6.98x                | 8.36x                | — / —       | 6.44x / 7.80x  | 7.56x / 8.95x  | 4 |
| `gb300`        | 7.72x                | 9.25x                | — / —       | 7.10x / 8.63x  | 8.41x / 9.91x  | 4 |
| `vrnvl72`      | 7.84x                | 10.51x               | — / —       | 7.43x / 10.13x | 8.28x / 10.90x | 4 |
| `l40s`         | 3.20x                | 3.53x                | — / —       | 3.11x / 3.46x  | 3.29x / 3.61x  | 4 |
| `l40`          | 2.50x                | 2.76x                | — / —       | 2.48x / 2.77x  | 2.52x / 2.76x  | 4 |
| `l4`           | 2.91x                | 3.22x                | — / —       | 2.94x / 3.28x  | 2.88x / 3.17x  | 4 |
| `rtx6000ada`   | 2.51x                | 2.82x                | — / —       | 2.50x / 2.85x  | 2.52x / 2.78x  | 4 |
| `rtxpro6000sv` | 4.26x                | 4.75x                | — / —       | 4.01x / 4.49x  | 4.53x / 5.04x  | 4 |
| `rtxpro6000ws` | 3.92x                | 4.37x                | — / —       | 3.74x / 4.21x  | 4.10x / 4.53x  | 4 |
| `gb10`         | 1.61x                | 1.76x                | — / —       | 2.05x / 2.26x  | 1.26x / 1.38x  | 4 |

Bucket cells are `OSS torch.compile / OSS PyTorch eager`. Below 1.00x means the
baseline was faster.

#### Forward Latency

| GPU            | BioIR   | OSS torch.compile | OSS PyTorch eager |
| -------------- | ------- | ----------------- | ----------------- |
| `h100`         | 3.25 s  | 19.70 s           | 22.73 s           |
| `h200`         | 3.11 s  | 18.19 s           | 21.31 s           |
| `a100`         | 9.61 s  | 34.75 s           | 40.56 s           |
| `a100pcie`     | 10.48 s | 36.13 s           | 42.14 s           |
| `b200`         | 2.19 s  | 14.31 s           | 17.39 s           |
| `b300`         | 1.94 s  | 14.03 s           | 16.90 s           |
| `gb200`        | 1.95 s  | 13.60 s           | 16.28 s           |
| `gb300`        | 1.75 s  | 13.50 s           | 16.17 s           |
| `vrnvl72`      | 1.10 s  | 8.65 s            | 11.60 s           |
| `l40s`         | 11.90 s | 38.08 s           | 42.08 s           |
| `l40`          | 16.31 s | 40.77 s           | 45.05 s           |
| `l4`           | 43.34 s | 126.10 s          | 139.73 s          |
| `rtx6000ada`   | 15.42 s | 38.69 s           | 43.43 s           |
| `rtxpro6000sv` | 4.67 s  | 19.89 s           | 22.19 s           |
| `rtxpro6000ws` | 5.05 s  | 19.77 s           | 22.06 s           |
| `gb10`         | 78.69 s | 126.53 s          | 138.65 s          |

Geomean of per-sample forward time over the paired samples above. Quote these
alongside ratios when comparing releases so readers can see which side moved.

#### Peak Allocated Memory

| GPU            | BioIR     | OSS torch.compile | OSS PyTorch eager | BioIR / compile |
| -------------- | --------- | ----------------- | ----------------- | --------------- |
| `h100`         | 20.34 GiB | 13.69 GiB         | 11.86 GiB         | 1.49x           |
| `h200`         | 20.34 GiB | 13.69 GiB         | 11.86 GiB         | 1.49x           |
| `a100`         | 20.21 GiB | 26.98 GiB         | 11.84 GiB         | 0.75x           |
| `a100pcie`     | 20.21 GiB | 36.62 GiB         | 11.84 GiB         | 0.55x           |
| `b200`         | 20.39 GiB | 13.69 GiB         | 11.86 GiB         | 1.49x           |
| `b300`         | 20.39 GiB | 13.69 GiB         | 11.86 GiB         | 1.49x           |
| `gb200`        | 20.39 GiB | 13.69 GiB         | 11.86 GiB         | 1.49x           |
| `gb300`        | 20.39 GiB | 13.69 GiB         | 11.86 GiB         | 1.49x           |
| `vrnvl72`      | 20.39 GiB | 23.33 GiB         | 11.86 GiB         | 0.87x           |
| `l40s`         | 20.21 GiB | 13.66 GiB         | 11.84 GiB         | 1.48x           |
| `l40`          | 20.21 GiB | 26.98 GiB         | 11.84 GiB         | 0.75x           |
| `l4`           | 11.76 GiB | 14.19 GiB         | 11.84 GiB         | 0.83x           |
| `rtx6000ada`   | 20.21 GiB | 13.66 GiB         | 11.84 GiB         | 1.48x           |
| `rtxpro6000sv` | 20.06 GiB | 13.69 GiB         | 11.86 GiB         | 1.47x           |
| `rtxpro6000ws` | 20.06 GiB | 13.69 GiB         | 11.86 GiB         | 1.47x           |
| `gb10`         | 20.06 GiB | 13.69 GiB         | 11.86 GiB         | 1.47x           |

Below 1.00x means BioIR allocates less memory than the baseline; above 1.00x
means it allocates more.

#### Accuracy

| GPU            | lDDT                  | DockQ                 | n lDDT | n DockQ |
| -------------- | --------------------- | --------------------- | ------ | ------- |
| `h100`         | 0.776 / 0.760 / 0.766 | 0.599 / 0.611 / 0.604 | 4      | 4       |
| `h200`         | 0.776 / 0.767 / 0.762 | 0.599 / 0.615 / 0.602 | 4      | 4       |
| `a100`         | 0.770 / 0.757 / 0.768 | 0.602 / 0.610 / 0.627 | 4      | 4       |
| `a100pcie`     | 0.770 / 0.758 / 0.776 | 0.602 / 0.612 / 0.602 | 4      | 4       |
| `b200`         | 0.769 / 0.762 / 0.755 | 0.601 / 0.606 / 0.609 | 4      | 4       |
| `b300`         | 0.769 / 0.748 / 0.771 | 0.601 / 0.608 / 0.614 | 4      | 4       |
| `gb200`        | 0.762 / 0.768 / 0.777 | 0.605 / 0.604 / 0.616 | 4      | 4       |
| `gb300`        | 0.762 / 0.770 / 0.748 | 0.605 / 0.610 / 0.613 | 4      | 4       |
| `vrnvl72`      | 0.777 / 0.755 / 0.778 | 0.603 / 0.604 / 0.614 | 4      | 4       |
| `l40s`         | 0.750 / 0.757 / 0.784 | 0.601 / 0.609 / 0.617 | 4      | 4       |
| `l40`          | 0.727 / 0.758 / 0.753 | 0.603 / 0.622 / 0.613 | 4      | 4       |
| `l4`           | 0.772 / 0.783 / 0.761 | 0.598 / 0.617 / 0.605 | 4      | 4       |
| `rtx6000ada`   | 0.727 / 0.762 / 0.768 | 0.603 / 0.602 / 0.609 | 4      | 4       |
| `rtxpro6000sv` | 0.776 / 0.773 / 0.773 | 0.608 / 0.600 / 0.608 | 4      | 4       |
| `rtxpro6000ws` | 0.776 / 0.744 / 0.775 | 0.608 / 0.593 / 0.614 | 4      | 4       |
| `gb10`         | 0.785 / 0.760 / 0.753 | 0.600 / 0.594 / 0.598 | 4      | 4       |

Each cell is `BioIR / OSS torch.compile / OSS PyTorch eager`. lDDT covers every
sample, and DockQ covers all four multimer interfaces.

## Protenix-v2

| GPU            | vs OSS torch.compile | vs OSS PyTorch eager | &lt;512 res | 512-1024 res | &gt;1024 res | n  |
| -------------- | -------------------- | -------------------- | ----------- | ------------ | ------------ | -- |
| `h100`         | —                    | 6.62x                | — / 9.49x   | — / 5.26x    | — / 5.66x    | 17 |
| `h200`         | —                    | 6.05x                | — / 8.53x   | — / 4.91x    | — / 5.15x    | 17 |
| `a100`         | —                    | 4.50x                | — / 8.05x   | — / 3.30x    | — / 3.25x    | 17 |
| `a100pcie`     | —                    | 4.25x                | — / 7.08x   | — / 3.25x    | — / 3.18x    | 17 |
| `b200`         | —                    | 7.17x                | — / 10.16x  | — / 5.89x    | — / 5.99x    | 17 |
| `b300`         | —                    | 8.53x                | — / 13.23x  | — / 6.72x    | — / 6.71x    | 17 |
| `gb200`        | —                    | 8.57x                | — / 15.55x  | — / 6.24x    | — / 6.15x    | 17 |
| `gb300`        | —                    | 9.70x                | — / 15.95x  | — / 7.44x    | — / 7.35x    | 17 |
| `vrnvl72`      | —                    | 8.99x                | — / 9.71x   | — / 8.36x    | — / 8.94x    | 17 |
| `l40s`         | —                    | 4.00x                | — / 6.26x   | — / 3.27x    | — / 2.98x    | 17 |
| `l40`          | —                    | 3.85x                | — / 6.90x   | — / 2.88x    | — / 2.72x    | 17 |
| `l4`           | —                    | 3.64x                | — / 4.35x   | — / 2.94x    | — / —        | 11 |
| `rtx6000ada`   | —                    | 3.57x                | — / 6.95x   | — / 2.57x    | — / 2.38x    | 17 |
| `rtxpro6000sv` | —                    | 4.65x                | — / 5.84x   | — / 4.08x    | — / 4.13x    | 17 |
| `rtxpro6000ws` | —                    | 4.48x                | — / 7.15x   | — / 3.56x    | — / 3.36x    | 17 |
| `gb10`         | —                    | 1.30x                | — / 2.04x   | — / 1.03x    | — / 0.98x    | 17 |

Bucket cells are `OSS torch.compile / OSS PyTorch eager`. Protenix-v2 has no
`torch.compile` path. Below 1.00x means the baseline was faster.

### Forward Latency

| GPU            | BioIR    | OSS torch.compile | OSS PyTorch eager |
| -------------- | -------- | ----------------- | ----------------- |
| `h100`         | 3.83 s   | —                 | 25.38 s           |
| `h200`         | 3.69 s   | —                 | 22.32 s           |
| `a100`         | 9.79 s   | —                 | 44.04 s           |
| `a100pcie`     | 10.42 s  | —                 | 44.27 s           |
| `b200`         | 2.47 s   | —                 | 17.74 s           |
| `b300`         | 2.24 s   | —                 | 19.14 s           |
| `gb200`        | 2.29 s   | —                 | 19.65 s           |
| `gb300`        | 2.03 s   | —                 | 19.66 s           |
| `vrnvl72`      | 1.36 s   | —                 | 12.26 s           |
| `l40s`         | 11.26 s  | —                 | 45.03 s           |
| `l40`          | 13.70 s  | —                 | 52.79 s           |
| `l4`           | 14.25 s  | —                 | 51.89 s           |
| `rtx6000ada`   | 13.17 s  | —                 | 46.99 s           |
| `rtxpro6000sv` | 5.02 s   | —                 | 23.36 s           |
| `rtxpro6000ws` | 5.30 s   | —                 | 23.73 s           |
| `gb10`         | 104.52 s | —                 | 135.38 s          |

Geomean of per-sample forward time over the paired samples above. Quote these
alongside ratios when comparing releases so readers can see which side moved.

### Peak Allocated Memory

| GPU            | BioIR     | OSS torch.compile | OSS PyTorch eager | BioIR / compile |
| -------------- | --------- | ----------------- | ----------------- | --------------- |
| `h100`         | 35.76 GiB | —                 | 35.16 GiB         | —               |
| `h200`         | 35.76 GiB | —                 | 35.16 GiB         | —               |
| `a100`         | 35.46 GiB | —                 | 35.14 GiB         | —               |
| `a100pcie`     | 35.46 GiB | —                 | 35.14 GiB         | —               |
| `b200`         | 35.82 GiB | —                 | 35.16 GiB         | —               |
| `b300`         | 35.82 GiB | —                 | 35.16 GiB         | —               |
| `gb200`        | 35.82 GiB | —                 | 35.16 GiB         | —               |
| `gb300`        | 35.82 GiB | —                 | 35.16 GiB         | —               |
| `vrnvl72`      | 35.82 GiB | —                 | 35.16 GiB         | —               |
| `l40s`         | 28.59 GiB | —                 | 35.14 GiB         | —               |
| `l40`          | 28.59 GiB | —                 | 35.14 GiB         | —               |
| `l4`           | 16.24 GiB | —                 | 17.78 GiB         | —               |
| `rtx6000ada`   | 28.59 GiB | —                 | 35.14 GiB         | —               |
| `rtxpro6000sv` | 39.87 GiB | —                 | 35.16 GiB         | —               |
| `rtxpro6000ws` | 39.87 GiB | —                 | 35.16 GiB         | —               |
| `gb10`         | 39.87 GiB | —                 | 35.16 GiB         | —               |

Below 1.00x means BioIR allocates less memory than the baseline; above 1.00x
means it allocates more.

### Accuracy

| GPU            | lDDT              | DockQ             | n lDDT | n DockQ |
| -------------- | ----------------- | ----------------- | ------ | ------- |
| `h100`         | 0.650 / — / 0.651 | 0.547 / — / 0.566 | 17     | 9       |
| `h200`         | 0.650 / — / 0.649 | 0.547 / — / 0.543 | 17     | 9       |
| `a100`         | 0.650 / — / 0.647 | 0.545 / — / 0.544 | 17     | 9       |
| `a100pcie`     | 0.650 / — / 0.652 | 0.545 / — / 0.551 | 17     | 9       |
| `b200`         | 0.647 / — / 0.648 | 0.544 / — / 0.545 | 17     | 9       |
| `b300`         | 0.647 / — / 0.649 | 0.544 / — / 0.560 | 17     | 9       |
| `gb200`        | 0.648 / — / 0.650 | 0.568 / — / 0.548 | 17     | 9       |
| `gb300`        | 0.649 / — / 0.650 | 0.568 / — / 0.556 | 17     | 9       |
| `vrnvl72`      | 0.650 / — / 0.650 | 0.547 / — / 0.545 | 17     | 9       |
| `l40s`         | 0.649 / — / 0.652 | 0.545 / — / 0.548 | 17     | 9       |
| `l40`          | 0.648 / — / 0.652 | 0.559 / — / 0.554 | 17     | 9       |
| `l4`           | 0.629 / — / 0.611 | 0.520 / — / 0.509 | 11     | 8       |
| `rtx6000ada`   | 0.648 / — / 0.652 | 0.559 / — / 0.544 | 17     | 9       |
| `rtxpro6000sv` | 0.652 / — / 0.650 | 0.571 / — / 0.546 | 17     | 9       |
| `rtxpro6000ws` | 0.654 / — / 0.652 | 0.571 / — / 0.568 | 17     | 9       |
| `gb10`         | 0.651 / — / 0.648 | 0.570 / — / 0.562 | 17     | 9       |

Each cell is `BioIR / OSS torch.compile / OSS PyTorch eager`. lDDT covers every
sample, while DockQ covers the subset with a supported protein interface.

## RFProteína

RFProteína is a generative design model rather than a folding model, so it runs
on its own harness measuring **complete design time** (the full denoising
rollout, not a single forward pass) using the released checkpoints
(`rfd4_proteina_flow-ema.ckpt` and `rfd4_proteina_ae-ema.ckpt`). Each sweep
covers 15 sequence lengths from 128 to 1,024 residues at batch sizes 1, 2, and
4 (`n = 45` shapes on GPUs with at least 79 GiB of memory; `n = 15` batch-1
shapes on smaller GPUs and GB10). One warmup rollout precedes two timed passes
per shape, and compilation and graph capture stay outside the timed region.

On datacenter GPUs from Ampere through Vera Rubin, BioIR beats OSS
`torch.compile` by 1.69x–3.36x and OSS PyTorch eager by 3.62x–12.39x. On SM120
workstation and server GPUs (`rtxpro6000sv`, `rtxpro6000ws`), BioIR beats OSS
`torch.compile` by 1.85x–1.88x and OSS PyTorch eager by 4.76x–5.14x. On GB10
(SM121), BioIR leads OSS eager (1.56x) while OSS `torch.compile` stays ahead
(0.89x) because SM121 does not yet ship precompiled TriMul KF, transition MLP,
or attention epilogue CUBINs.

| GPU            | vs OSS torch.compile | vs OSS PyTorch eager | &lt;512 res    | 512-1024 res   | n  |
| -------------- | -------------------- | -------------------- | -------------- | -------------- | -- |
| `h100`         | 2.59x                | 8.42x                | 3.02x / 8.09x  | 1.90x / 9.13x  | 45 |
| `h200`         | 2.31x                | 7.60x                | 2.70x / 7.35x  | 1.70x / 8.11x  | 45 |
| `a100`         | 1.80x                | 4.72x                | 1.81x / 4.41x  | 1.76x / 5.40x  | 45 |
| `a100pcie`     | 1.69x                | 4.41x                | 1.69x / 4.12x  | 1.68x / 5.05x  | 45 |
| `b200`         | 2.64x                | 8.62x                | 3.31x / 8.56x  | 1.69x / 8.75x  | 45 |
| `b300`         | 3.18x                | 9.61x                | 4.30x / 10.21x | 1.74x / 8.51x  | 45 |
| `gb200`        | 2.88x                | 9.17x                | 3.80x / 9.51x  | 1.65x / 8.51x  | 45 |
| `gb300`        | 3.21x                | 10.18x               | 4.28x / 10.46x | 1.80x / 9.64x  | 45 |
| `vrnvl72`      | 3.36x                | 12.39x               | 3.64x / 11.25x | 2.87x / 15.03x | 45 |
| `l40s`         | 2.45x                | 4.52x                | 2.29x / 4.34x  | 2.83x / 4.90x  | 15 |
| `l40`          | 2.21x                | 4.06x                | 2.17x / 4.14x  | 2.30x / 3.92x  | 15 |
| `l4`           | 2.06x                | 3.66x                | 1.81x / 3.35x  | 2.68x / 4.38x  | 15 |
| `rtx6000ada`   | 2.04x                | 3.62x                | 2.05x / 3.76x  | 2.03x / 3.34x  | 15 |
| `rtxpro6000sv` | 1.88x                | 5.14x                | 1.90x / 4.84x  | 1.84x / 5.80x  | 45 |
| `rtxpro6000ws` | 1.85x                | 4.76x                | 1.93x / 4.76x  | 1.72x / 4.76x  | 45 |
| `gb10`         | 0.89x                | 1.56x                | 0.90x / 1.69x  | 0.88x / 1.32x  | 15 |

Bucket cells are `OSS torch.compile / OSS PyTorch eager`. Below 1.00x means the
baseline was faster.

### Complete Design Latency

| GPU            | BioIR   | OSS torch.compile | OSS PyTorch eager |
| -------------- | ------- | ----------------- | ----------------- |
| `h100`         | 3.70 s  | 9.58 s            | 31.17 s           |
| `h200`         | 3.56 s  | 8.23 s            | 27.05 s           |
| `a100`         | 12.40 s | 22.28 s           | 58.51 s           |
| `a100pcie`     | 13.54 s | 22.87 s           | 59.67 s           |
| `b200`         | 2.46 s  | 6.51 s            | 21.26 s           |
| `b300`         | 2.39 s  | 7.62 s            | 23.01 s           |
| `gb200`        | 2.35 s  | 6.77 s            | 21.53 s           |
| `gb300`        | 2.13 s  | 6.83 s            | 21.66 s           |
| `vrnvl72`      | 1.38 s  | 4.64 s            | 17.09 s           |
| `l40s`         | 7.92 s  | 19.43 s           | 35.77 s           |
| `l40`          | 9.57 s  | 21.18 s           | 38.87 s           |
| `l4`           | 28.71 s | 59.25 s           | 105.19 s          |
| `rtx6000ada`   | 9.33 s  | 19.06 s           | 33.75 s           |
| `rtxpro6000sv` | 6.32 s  | 11.86 s           | 32.49 s           |
| `rtxpro6000ws` | 6.74 s  | 12.51 s           | 32.11 s           |
| `gb10`         | 69.60 s | 62.05 s           | 108.51 s          |

Geomean of complete design time over the paired shapes above.

### Peak Allocated Memory

| GPU            | BioIR     | OSS torch.compile | OSS PyTorch eager | BioIR / compile |
| -------------- | --------- | ----------------- | ----------------- | --------------- |
| `h100`         | 25.49 GiB | 28.78 GiB         | 40.82 GiB         | 0.89x           |
| `h200`         | 25.49 GiB | 28.78 GiB         | 40.82 GiB         | 0.89x           |
| `a100`         | 25.38 GiB | 31.75 GiB         | 40.80 GiB         | 0.80x           |
| `a100pcie`     | 25.38 GiB | 31.75 GiB         | 40.80 GiB         | 0.80x           |
| `b200`         | 25.46 GiB | 28.78 GiB         | 40.82 GiB         | 0.88x           |
| `b300`         | 25.46 GiB | 28.78 GiB         | 40.82 GiB         | 0.88x           |
| `gb200`        | 25.46 GiB | 28.78 GiB         | 40.82 GiB         | 0.88x           |
| `gb300`        | 25.46 GiB | 28.78 GiB         | 40.82 GiB         | 0.88x           |
| `vrnvl72`      | 25.46 GiB | 31.77 GiB         | 40.82 GiB         | 0.80x           |
| `l40s`         | 7.01 GiB  | 9.18 GiB          | 11.44 GiB         | 0.76x           |
| `l40`          | 7.01 GiB  | 9.18 GiB          | 11.44 GiB         | 0.76x           |
| `l4`           | 7.01 GiB  | 9.18 GiB          | 11.44 GiB         | 0.76x           |
| `rtx6000ada`   | 7.01 GiB  | 9.18 GiB          | 11.44 GiB         | 0.76x           |
| `rtxpro6000sv` | 34.41 GiB | 28.78 GiB         | 40.82 GiB         | 1.20x           |
| `rtxpro6000ws` | 34.41 GiB | 28.78 GiB         | 40.82 GiB         | 1.20x           |
| `gb10`         | 9.28 GiB  | 9.20 GiB          | 11.46 GiB         | 1.01x           |

Below 1.00x means BioIR allocates less memory than the baseline; above 1.00x
means it allocates more.

Design quality is reported separately in
[RFProteína architecture](rfproteina.md), because the comparison is
distributional rather than a per-sample score.

## Reproducing

These numbers come from BioIR `0.3.0` on one GPU with public inputs and
upstream baselines at pinned tags.

- **Folding models (Boltz-2, OpenFold3, OpenFold2 / AlphaFold2, Protenix-v2).**
  The procedure lives in the
  [`bench-perf-oss`](../../skills/bench-perf-oss/SKILL.md) agent skill — point
  an agent at it rather than following steps by hand. It installs BioIR and
  each pinned folding baseline in isolation, runs one warmup and one timed
  forward per sample, scores the output with OpenStructure lDDT and DockQ, and
  aggregates the geomeans above.
- **RFProteína (design).** `bench-perf-oss` covers folding models only;
  RFProteína runs on a separate design harness using BioIR's
  [RFProteína numerical engine](../advanced/design-with-rfproteina.md) against
  upstream RFD4-Proteina (eager and `torch.compile`) with the released
  checkpoints (`rfd4_proteina_flow-ema.ckpt` and `rfd4_proteina_ae-ema.ckpt`).
  Sweep the 15 sequence lengths from 128 to 1,024 residues at batch sizes 1, 2,
  and 4 on GPUs with at least 79 GiB of memory (batch size 1 on smaller GPUs
  and GB10), run one warmup rollout followed by two timed complete-design
  passes per shape with compilation and CUDA-graph capture outside the timed
  region, and aggregate the geometric mean over paired shapes.

For the folding benchmarks, have these ready first (`bench-perf-oss` cannot
supply them):

- **One NVIDIA GPU on driver 580 or newer (R615 on Vera Rubin).** The container
  ships a CUDA 13.4 build of PyTorch. On a 535 driver it runs only through the
  forward-compatibility shim, which caused silent hangs and `SIGFPE` crashes
  part-way through sweeps. Check that ECC counters are zero before measuring.
- **`NGC_API_KEY` exported**, for the MSA Search NIM. `rebuild_dataset.py`
  builds the `dataset-0.3.0` inputs from RCSB and that endpoint rather than
  downloading a release; the structures need no credential at all
  (`--structures-only`). Free key at
  [build.nvidia.com](https://build.nvidia.com/). Every structure is checked
  against the coordinates that were measured. When RCSB has since revised an
  entry's coordinates (7PV5 in September 2026), the script takes the measured
  version from the wwPDB versioned archive instead.
- **`HF_TOKEN` exported.** OpenFold3's checkpoint is gated and an anonymous
  fetch returns `401`. Registering is free. Checkpoint staging generally is in
  [Model Weights](model-weights.md).
- **A built extension**, per [Development Workflow](../dev.md).

When a ratio does not match, suspect the baseline environment before the code.
The most common cause is an upstream package resolved against a different
`torch` build than BioIR's, which compares two PyTorch builds rather than two
implementations.

---

Container `nvcr.io/nvidia/pytorch:26.09-py3` · driver 595.58.03–620.70.10 ·
measured 2026-12-16
