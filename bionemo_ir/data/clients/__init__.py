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

"""Standalone hardened HTTP clients for external bioinformatics services."""

from .colabfold import (
    ENV_FILE,
    HOSTED_COLABFOLD_URL,
    PAIR_FILE,
    TEMPLATE_FILE,
    UNIREF_FILE,
    ArchiveStore,
    ColabFoldClient,
    ColabFoldConfig,
    parse_m8,
    split_blocks,
)
from .msa_nim import (
    HOSTED_MSA_NIM_URL,
    HOSTED_STATUS_URL,
    MsaNimClient,
    MsaNimConfig,
    database_alignments,
    single_alignment,
)
from .rcsb import (
    RCSB_MMCIF_URL,
    StructureSource,
    StructureSourceConfig,
    polymer_label_chain_ids,
    release_date,
)
from .transport import (
    DEFAULT_MAX_RESPONSE_BYTES,
    MAX_RETRY_WAIT_S,
    STANDARD_AMINO_ACIDS,
    BoundedReader,
    Clock,
    ConfigurationError,
    HttpError,
    HttpResponse,
    HttpTransport,
    MsaBackend,
    Sleep,
    TemplateHit,
    TemplateSearchBackend,
    UrlOpen,
    check_searchable,
    clean_a3m,
    drop_first_record,
    is_searchable,
    is_setup_error,
    query_of,
    query_only_a3m,
)

__all__ = [
    "DEFAULT_MAX_RESPONSE_BYTES",
    "ENV_FILE",
    "HOSTED_COLABFOLD_URL",
    "HOSTED_MSA_NIM_URL",
    "HOSTED_STATUS_URL",
    "MAX_RETRY_WAIT_S",
    "PAIR_FILE",
    "RCSB_MMCIF_URL",
    "STANDARD_AMINO_ACIDS",
    "TEMPLATE_FILE",
    "UNIREF_FILE",
    "ArchiveStore",
    "BoundedReader",
    "Clock",
    "ColabFoldClient",
    "ColabFoldConfig",
    "ConfigurationError",
    "HttpError",
    "HttpResponse",
    "HttpTransport",
    "MsaBackend",
    "MsaNimClient",
    "MsaNimConfig",
    "Sleep",
    "StructureSource",
    "StructureSourceConfig",
    "TemplateHit",
    "TemplateSearchBackend",
    "UrlOpen",
    "check_searchable",
    "clean_a3m",
    "database_alignments",
    "drop_first_record",
    "is_searchable",
    "is_setup_error",
    "parse_m8",
    "polymer_label_chain_ids",
    "query_of",
    "query_only_a3m",
    "release_date",
    "single_alignment",
    "split_blocks",
]
