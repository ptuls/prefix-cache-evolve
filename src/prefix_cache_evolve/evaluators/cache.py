"""Prefix tree structure, online access history, and residency transitions."""

from __future__ import annotations

from dataclasses import dataclass, field

from prefix_cache_evolve.evaluators.utilities import prefix_role as _prefix_role
from prefix_cache_evolve.evaluators.utilities import request_prefix_hashes as _request_prefix_hashes
from prefix_cache_evolve.evaluators.workloads import WorkloadRequest

_ACCESS_GAP_EW_ALPHA = 0.25


@dataclass
class _BlockState:
    prefix_hash: int
    parent_hash: int | None
    depth: int
    start_token: int
    end_token: int
    token_count: int
    prefix_role: str
    tenant_id: int
    created_at: int
    last_accessed_at: int
    prev_last_accessed_at: int | None = None
    last_access_gap: int | None = None
    observed_accessed_at: int | None = None
    access_gap_mean: float | None = None
    access_gap_mean_square: float | None = None
    access_gap_sample_count: int = 0
    hit_count: int = 0
    active_ref_count: int = 0
    resident: bool = False
    admission_tracked: bool = False
    resident_hit_count: int = 0
    resident_children: set[int] = field(default_factory=set)
    known_children: set[int] = field(default_factory=set)

    @property
    def block_id(self) -> int:
        return self.prefix_hash


class PrefixTree:
    """Maintain the prefix tree, resident leaves, and active request pins."""

    def __init__(self, block_size_tokens: int) -> None:
        self.block_size_tokens = block_size_tokens
        self.blocks: dict[int, _BlockState] = {}
        self._release_events: dict[int, list[int]] = {}
        self.resident_hashes: set[int] = set()
        self.leaf_hashes: set[int] = set()
        self.descendant_counts: dict[int, int] = {}
        self.subtree_access_counts: dict[int, int] = {}
        self.subtree_hit_counts: dict[int, int] = {}
        self.subtree_active_ref_counts: dict[int, int] = {}

    def evictable_blocks(self) -> list[_BlockState]:
        """Return inactive resident leaves in their original iteration order."""
        return [
            self.blocks[prefix_hash]
            for prefix_hash in self.leaf_hashes
            if self.blocks[prefix_hash].active_ref_count == 0
        ]

    def materialize_chain(
        self,
        request: WorkloadRequest,
        now: int,
    ) -> list[_BlockState]:
        """Resolve the prompt path and record accesses before policy callbacks."""
        blocks: list[_BlockState] = []
        tokens = request.prompt_tokens or request.info.prompt_tokens
        hashes = _request_prefix_hashes(request, self.block_size_tokens)
        known_depth = len(hashes)
        for depth, prefix_hash in enumerate(hashes, start=1):
            start = (depth - 1) * self.block_size_tokens
            chunk = tokens[start : start + self.block_size_tokens]
            parent_hash = blocks[-1].prefix_hash if blocks else None
            if prefix_hash not in self.blocks:
                known_depth = min(known_depth, depth - 1)
                self.blocks[prefix_hash] = _BlockState(
                    prefix_hash=prefix_hash,
                    parent_hash=parent_hash,
                    depth=depth,
                    start_token=start,
                    end_token=start + len(chunk),
                    token_count=len(chunk),
                    prefix_role=_prefix_role(
                        request.prompt_token_roles[start : start + len(chunk)]
                    ),
                    tenant_id=request.info.tenant_id,
                    created_at=now,
                    last_accessed_at=now,
                )
                if parent_hash is not None:
                    self.blocks[parent_hash].known_children.add(prefix_hash)
            block = self.blocks[prefix_hash]
            # A chain contributes one access per suffix block to each ancestor.
            self.subtree_access_counts[prefix_hash] = (
                self.subtree_access_counts.get(prefix_hash, 0) + len(hashes) - depth + 1
            )
            self._observe_gap(block, now)
            blocks.append(block)
        if known_depth < len(hashes):
            # All new blocks form a contiguous suffix of this path.
            for block in blocks[:-1]:
                added = len(hashes) - max(known_depth, block.depth)
                key = block.prefix_hash
                self.descendant_counts[key] = self.descendant_counts.get(key, 0) + added
        return blocks

    def record_access(self, block: _BlockState, now: int) -> None:
        """Record online recurrence timing before candidate callbacks fire."""
        self._adjust_subtree_counter(self.subtree_access_counts, block, 1)
        self._observe_gap(block, now)

    @staticmethod
    def _observe_gap(block: _BlockState, now: int) -> None:
        previous = block.observed_accessed_at
        block.prev_last_accessed_at = previous
        block.last_access_gap = None if previous is None else max(0, now - previous)
        block.observed_accessed_at = now
        if block.last_access_gap is None:
            return
        gap = float(block.last_access_gap)
        if block.access_gap_mean is None or block.access_gap_mean_square is None:
            block.access_gap_mean = gap
            block.access_gap_mean_square = gap * gap
        else:
            alpha = _ACCESS_GAP_EW_ALPHA
            block.access_gap_mean += alpha * (gap - block.access_gap_mean)
            block.access_gap_mean_square += alpha * (gap * gap - block.access_gap_mean_square)
        block.access_gap_sample_count = min(2, block.access_gap_sample_count + 1)

    def record_hit(self, block: _BlockState) -> None:
        """Record one hit in the online subtree aggregate."""
        self._adjust_subtree_counter(self.subtree_hit_counts, block, 1)

    def _adjust_subtree_counter(
        self,
        counts: dict[int, int],
        block: _BlockState,
        delta: int,
    ) -> None:
        """Apply a block contribution to itself and each known ancestor."""
        prefix_hash: int | None = block.prefix_hash
        while prefix_hash is not None:
            counts[prefix_hash] = max(0, counts.get(prefix_hash, 0) + delta)
            prefix_hash = self.blocks[prefix_hash].parent_hash

    def make_resident(self, block: _BlockState) -> None:
        """Link a new resident and update the leaf set."""
        if block.resident:
            return
        block.resident = True
        block.admission_tracked = False
        block.resident_hit_count = 0
        self.resident_hashes.add(block.prefix_hash)
        self.leaf_hashes.add(block.prefix_hash)
        if block.parent_hash is not None and block.parent_hash in self.blocks:
            parent = self.blocks[block.parent_hash]
            if parent.resident:
                parent.resident_children.add(block.prefix_hash)
                self.leaf_hashes.discard(parent.prefix_hash)

    def remove_resident(self, block: _BlockState) -> None:
        """Unlink a resident and restore its parent leaf when appropriate."""
        if not block.resident:
            return
        if block.parent_hash is not None and block.parent_hash in self.blocks:
            parent = self.blocks[block.parent_hash]
            parent.resident_children.discard(block.prefix_hash)
            if parent.resident and not parent.resident_children:
                self.leaf_hashes.add(parent.prefix_hash)
        block.resident = False
        block.admission_tracked = False
        block.resident_hit_count = 0
        self.resident_hashes.discard(block.prefix_hash)
        self.leaf_hashes.discard(block.prefix_hash)
        block.resident_children.clear()

    def pin(self, block: _BlockState, release_at: int) -> None:
        """Hold a block until the request finishes."""
        block.active_ref_count += 1
        self._adjust_subtree_counter(self.subtree_active_ref_counts, block, 1)
        self._release_events.setdefault(release_at, []).append(block.prefix_hash)

    def unpin(self, block: _BlockState) -> None:
        """Release one active reference."""
        if block.active_ref_count <= 0:
            return
        block.active_ref_count -= 1
        self._adjust_subtree_counter(self.subtree_active_ref_counts, block, -1)

    def cancel_release(self, block: _BlockState, release_at: int) -> None:
        """Cancel a scheduled release when rolling back an admission."""
        events = self._release_events.get(release_at)
        if not events:
            return
        try:
            events.remove(block.prefix_hash)
        except ValueError:
            return
        if not events:
            self._release_events.pop(release_at, None)

    def release_expired(self, now: int) -> None:
        """Release all pins due by this step."""
        for release_at in sorted([key for key in self._release_events if key <= now]):
            for prefix_hash in self._release_events.pop(release_at):
                block = self.blocks.get(prefix_hash)
                if block is not None:
                    self.unpin(block)
