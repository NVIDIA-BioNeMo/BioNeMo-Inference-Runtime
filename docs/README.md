---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
{}
---

# BioNeMo Inference Runtime Documentation

Public Markdown for BioNeMo Inference Runtime (BioIR). The published site is
at [docs.nvidia.com/bionemo/inference-runtime][site].

- [`overview.mdx`](overview.mdx) — what BioIR is and how to start
- [`install.md`](install.md) — requirements and release-wheel installation
- [`quickstart.md`](quickstart.md) — serial Boltz-2 prediction
- [`troubleshooting.md`](troubleshooting.md) — fixes for common install,
  authentication, OOM, and runtime errors
- [`ray.md`](ray.md) — multi-GPU Ray inference, offline batching, and tuning
- [`advanced/`](advanced/) — accelerate a custom model, port a model or data
  pipeline, validate a ported pipeline, fill MSAs and templates with
  collectors, and use the RFProteína numerical engine
- [`dev.md`](dev.md) — build, test, and contribute
- [`coding.md`](coding.md) — style, naming, and tooling
- [`CONTRIBUTING.md`](CONTRIBUTING.md),
  [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), and [`SECURITY.md`](SECURITY.md) —
  community policies
- [`ref/`](ref/) — API, architecture, sampling, RFProteína, config, images,
  support matrix, model weights, token padding, custom structure oracles,
  system information, GPU stack, and benchmarks
- [`release-notes/`](release-notes/) — release notes landing page populated
  from `CHANGELOG.md`
- [`assets/`](assets/) — images and other media referenced by these pages

The linked Markdown files and `ref/` are the public sources. `fern/` at the
repository root holds the site configuration.

[site]: https://docs.nvidia.com/bionemo/inference-runtime
