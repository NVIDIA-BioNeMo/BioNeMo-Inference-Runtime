# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Names of the row columns that pipeline stages, engines and featurizers share."""

RANDOM_SEED_COLUMN = "random_seed"
# The legacy NumPy stream a design reader leaves positioned where the upstream code does (``numpy.random.RandomState``).
NUMPY_STREAM_COLUMN = "numpy_stream"
# How the run of a candidate drew: ``keyed`` or ``compat`` (a flat writer keeps it next to the seed).
RNG_MODE_COLUMN = "rng_mode"
SAMPLING_SEED_ARG = "sampling_seed"
SAMPLING_SEED_COLUMN = "__sampling_seed"
# Per-request settings that ``Workflow.run(..., overrides=...)`` puts on the row, each a JSON string so that Arrow types
# the column the same for every row: arguments for the model's forward (merged over the engine's ``runtime_args``) and
# the output format(s) of the folding writer.
RUNTIME_ARGS_COLUMN = "__runtime_args__"
WRITER_FORMAT_COLUMN = "__writer_format__"
OVERRIDE_COLUMNS = (RUNTIME_ARGS_COLUMN, WRITER_FORMAT_COLUMN)
# Per-stage wall times (seconds) that every stage adds to its output row.
STAGE_TIMING_COLUMN = "stage_timing_s"
# Per-row failure slot: {"error_msg", "traceback"}, both None when the row succeeded.
INFERENCE_ERROR_COLUMN = "__inference_error__"
# What a program's result carries through a processor: the kept candidates (several at once), how many were
# considered, the conditioning they share, and the run-level facts the program reports (``CandidateSet.info``).
CANDIDATES_COLUMN = "__candidates__"
CONSIDERED_COLUMN = "__considered__"
CONDITIONING_COLUMN = "__conditioning__"
INFO_COLUMN = "__info__"
RESULT_COLUMNS = (CANDIDATES_COLUMN, CONSIDERED_COLUMN, CONDITIONING_COLUMN, INFO_COLUMN)
