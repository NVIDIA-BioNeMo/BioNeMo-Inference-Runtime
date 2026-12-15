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
"""``ln_pair_bias`` must not index its scalar batch id.

In ``_ln_pair_bias_kernel`` the batch id ``b`` comes from the tile loop, so it is a scalar. Triton 3.8
accepted ``b[:, None]`` on it; Triton 3.9 rejects it ("too many indices for tensor of rank 0"), which broke
every call. A scalar already broadcasts against the row vectors, so it is used without indexing. This
check reads the source, so it fails on any Triton version and needs no GPU: a CI image on Triton 3.8 would
otherwise miss the regression that ``test_ln_pair_bias.py`` catches only on 3.9.
"""

import ast
import inspect

from bionemo_ir.dsl_kernels.triton import ln_pair_bias


def test_the_scalar_batch_id_is_not_subscripted() -> None:
    tree = ast.parse(inspect.getsource(ln_pair_bias))
    kernel = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_ln_pair_bias_kernel")
    subscripted = [
        ast.unparse(n) for n in ast.walk(kernel) if isinstance(n, ast.Subscript) and ast.unparse(n.value) == "b"
    ]
    assert not subscripted, f"b is a scalar in the tile loop; do not index it: {subscripted}"
