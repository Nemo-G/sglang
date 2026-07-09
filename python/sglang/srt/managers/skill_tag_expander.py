# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Skill tag expander — CPU-side replacement of [CODELY-SKILL-<id>] tags."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class SkillTagExpander:
    """Expand ``[CODELY-SKILL-<id>]`` tags via a JSON lookup table.

    Designed for 1M-token contexts:
    - Fast-path: ``str.find()`` short-circuit (C-level memchr, ~0.5µs for 4MB)
    - Slow-path: iterative ``str.find()`` with O(1) dict lookup per match
    - Zero external dependencies

    The lookup file is a JSON object mapping skill IDs to replacement text::

        {"skill-a": "expanded content...", "skill-b": "other content..."}

    Supports hot-reload: the lookup file is re-read when its mtime changes,
    so skill mappings can be updated without restarting the server.
    """

    TAG_PREFIX = "[CODELY-SKILL-"
    _PREFIX_LEN = len(TAG_PREFIX)
    TAG_SUFFIX = "]"

    def __init__(self, lookup_file: Optional[str] = None):
        self._lookup: dict[str, str] = {}
        self._lookup_file: Optional[str] = None
        self._file_mtime: float = 0.0

        if lookup_file:
            self._lookup_file = lookup_file
            self._load()

    def _load(self) -> None:
        """Load (or reload) the lookup table from the JSON file."""
        if not self._lookup_file:
            return
        p = Path(self._lookup_file)
        if not p.exists():
            logger.warning("Skill tag lookup file not found: %s", self._lookup_file)
            return
        try:
            self._file_mtime = p.stat().st_mtime
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                logger.error(
                    "Skill tag lookup file must contain a JSON object, got %s",
                    type(data).__name__,
                )
                return
            self._lookup = {str(k): str(v) for k, v in data.items()}
            logger.info(
                "Loaded %d skill tags from %s", len(self._lookup), self._lookup_file
            )
        except Exception:
            logger.exception("Failed to load skill tag lookup file: %s", self._lookup_file)

    def maybe_reload(self) -> None:
        """Re-read the lookup file if it has been modified on disk."""
        if not self._lookup_file:
            return
        try:
            mtime = os.stat(self._lookup_file).st_mtime
        except OSError:
            return
        if mtime != self._file_mtime:
            logger.info("Skill tag lookup file changed, reloading: %s", self._lookup_file)
            self._load()

    def expand(self, text: str) -> str:
        """Replace all ``[CODELY-SKILL-<id>]`` tags with looked-up content.

        Returns ``text`` unchanged if no tags are present or the skill ID
        is not found in the lookup table.
        """
        # Fast path: C-level memchr scan, ~0.5µs even for 4MB text.
        # 99%+ of requests have no skill tags and take this path.
        pos = text.find(self.TAG_PREFIX)
        if pos == -1:
            return text

        # Slow path: iterate only actual matches.
        parts: list[str] = []
        prev = 0
        prefix_len = self._PREFIX_LEN
        lookup = self._lookup
        tag_prefix = self.TAG_PREFIX
        tag_suffix = self.TAG_SUFFIX

        while pos != -1:
            parts.append(text[prev:pos])
            end = text.find(tag_suffix, pos + prefix_len)
            if end == -1:
                # Malformed tag (no closing bracket) — keep rest as-is.
                parts.append(text[pos:])
                return "".join(parts)

            skill_id = text[pos + prefix_len : end]
            replacement = lookup.get(skill_id)
            if replacement is not None:
                parts.append(replacement)
            else:
                # Unknown skill ID — keep the original tag.
                parts.append(text[pos : end + 1])

            prev = end + 1
            pos = text.find(tag_prefix, prev)

        parts.append(text[prev:])
        return "".join(parts)
