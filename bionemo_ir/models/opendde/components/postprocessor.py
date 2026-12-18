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

"""Select OpenDDE's highest-ranked candidate and preserve its shape-complementarity outputs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from bionemo_ir._torch.utils.ranking import rank_af3
from bionemo_ir.data.features.atom import to_numpy
from bionemo_ir.data.schemas import FoldingOutput
from bionemo_ir.models.protenix.components.postprocessor import (
    INPUT_FEATURES as INPUT_FEATURES,
)
from bionemo_ir.models.protenix.components.postprocessor import (
    PostProcessor as ProtenixPostProcessor,
)

# Per-sample scalar shape-complementarity keys returned by ``OpenDDE.shape_complementarity``.
_SHAPE_COMP_SCALAR_KEYS = (
    "shape_comp_global_pred",
    "shape_comp_pair_mean_pred",
    "shape_comp_pair_topk_mean_pred",
    "shape_comp_valid_pair_frac_pred",
)
# Per-sample residue-token shape-complementarity array keys.
_SHAPE_COMP_TOKEN_KEYS = (
    "shape_comp_token_pred",
    "shape_comp_token_mask",
)


def _rank_summaries_nan_safe(summaries: Sequence[dict[str, Any]]) -> list[int]:
    """Order sample indices by descending ``ranking_score``, placing NaNs last with stable ties.

    Matches :meth:`bionemo_ir._torch.modules.opendde.OpenDDEConfidenceSummary.ranking` without
    requiring ``torch`` in the CPU postprocessor stage.
    """
    scores = [float(summary["ranking_score"]) for summary in summaries]
    finite = [i for i, score in enumerate(scores) if not math.isnan(score)]
    nans = [i for i, score in enumerate(scores) if math.isnan(score)]
    # Python's Timsort is stable: equal scores keep their original sample order.
    finite.sort(key=lambda i: scores[i], reverse=True)
    return finite + nans


class PostProcessor(ProtenixPostProcessor):
    """Convert raw OpenDDE output into :class:`FoldingOutput` with shape-complementarity extras.

    Uses NaN-safe sample ranking matching :meth:`OpenDDEConfidenceSummary.ranking` and attaches
    OpenDDE's ``shape_comp_*`` outputs to each decoded :class:`FoldingOutput` so callers and
    ``FoldingEngineSpec(keep_extras=True)`` workflows can inspect and rank on them.
    """

    def __call__(self, batch: dict, output: dict) -> FoldingOutput:
        if self.config.ranking == "af3":
            return super().__call__(batch, output)
        order = _rank_summaries_nan_safe(output["summary_confidence"])
        return self._record(batch, output, order[0])

    def samples(self, batch: dict, output: dict) -> list[FoldingOutput]:
        """Return every sample best first, placing NaN scores last and preserving order on ties."""
        if self.config.ranking == "af3":
            return rank_af3(self._af3_records(batch, output))
        order = _rank_summaries_nan_safe(output["summary_confidence"])
        return [self._record(batch, output, index) for index in order]

    def _record(self, batch: dict, output: dict, best: int) -> FoldingOutput:
        result = super()._record(batch, output, best)
        n = int(to_numpy(batch["token_mask"]).sum())
        for key in _SHAPE_COMP_SCALAR_KEYS:
            if key in output:
                arr = to_numpy(output[key]).reshape(-1)
                if best < arr.shape[0]:
                    result[key] = float(arr[best])
        for key in _SHAPE_COMP_TOKEN_KEYS:
            if key in output:
                arr = to_numpy(output[key])
                sample_arr = arr[best] if arr.ndim >= 2 else arr
                result[key] = sample_arr[:n]
        if "shape_comp_uses_structural_tokens" in output:
            flag = to_numpy(output["shape_comp_uses_structural_tokens"]).reshape(-1)
            if flag.size > 0:
                result["shape_comp_uses_structural_tokens"] = bool(int(flag[0]))
        return result
