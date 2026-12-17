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
"""Crash-safe JSONL checkpoint journal for interruptible offline batch campaigns."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class CheckpointEntry:
    """One terminal request record persisted to the campaign journal."""

    record_id: str
    status: Literal["completed", "failed"]
    output_path: str | None = None
    error: str | None = None
    timestamp: str = ""


class CampaignCheckpointStore:
    """Append-only JSONL journal tracking completed and failed campaign requests.

    A journal flush commits one batch. An abrupt stop may replay the unflushed batch on resume.
    Partial trailing lines are ignored on reload.
    """

    JOURNAL_NAME = "campaign_journal.jsonl"

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.journal_path = self.checkpoint_dir / self.JOURNAL_NAME
        self._entries: dict[str, CheckpointEntry] = {}
        self._load()

    def _load(self) -> None:
        if not self.journal_path.is_file():
            return
        needs_newline = False
        with self.journal_path.open("rb") as raw_handle:
            data = raw_handle.read()
            if data and not data.endswith(b"\n"):
                needs_newline = True
        for raw_line in data.decode("utf-8", errors="replace").splitlines():
            text = raw_line.strip()
            if not text:
                continue
            try:
                raw = json.loads(text)
            except json.JSONDecodeError:
                # Ignore an incomplete trailing line left by an abrupt process kill.
                continue
            record_id = raw.get("record_id")
            status = raw.get("status")
            if isinstance(record_id, str) and status in ("completed", "failed"):
                self._entries[record_id] = CheckpointEntry(
                    record_id=record_id,
                    status=status,
                    output_path=raw.get("output_path"),
                    error=raw.get("error"),
                    timestamp=str(raw.get("timestamp") or ""),
                )
        if needs_newline:
            # Ensure future appends never concatenate onto a crash-truncated trailing line.
            with self.journal_path.open("a", encoding="utf-8") as handle:
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())

    def completed_ids(self) -> set[str]:
        """Return record IDs that completed successfully in this or an earlier run."""
        return {rid for rid, entry in self._entries.items() if entry.status == "completed"}

    def failed_ids(self) -> set[str]:
        """Return record IDs whose latest recorded status is ``failed``."""
        return {rid for rid, entry in self._entries.items() if entry.status == "failed"}

    def get(self, record_id: str) -> CheckpointEntry | None:
        return self._entries.get(record_id)

    def record_batch(
        self,
        entries: Sequence[tuple[str, Literal["completed", "failed"], str | None, str | None]],
    ) -> list[CheckpointEntry]:
        """Persist a batch of completed/failed outcomes with a single append and ``os.fsync``."""
        if not entries:
            return []
        ts = datetime.now(UTC).isoformat()
        created = [CheckpointEntry(*entry, timestamp=ts) for entry in entries]
        lines = [json.dumps(vars(entry), separators=(",", ":")) + "\n" for entry in created]
        with self.journal_path.open("a", encoding="utf-8") as handle:
            handle.writelines(lines)
            handle.flush()
            os.fsync(handle.fileno())
        for entry in created:
            self._entries[entry.record_id] = entry
        return created

    def record(
        self,
        record_id: str,
        *,
        status: Literal["completed", "failed"],
        output_path: str | None = None,
        error: str | None = None,
    ) -> CheckpointEntry:
        """Persist one completed or failed request outcome and flush it to disk."""
        return self.record_batch([(record_id, status, output_path, error)])[0]


__all__ = ["CampaignCheckpointStore", "CheckpointEntry"]
