"""A small, deterministic paged KV-cache model.

The simulator stores token ids only to make ownership and sharing observable.
One token stands in for the K/V state belonging to that position.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


class OutOfBlocks(RuntimeError):
    """Raised when a request cannot reserve another physical cache block."""


@dataclass
class _Block:
    block_id: int
    tokens: list[int]
    ref_count: int = 1


@dataclass
class _Sequence:
    tokens: list[int]
    block_ids: list[int]


@dataclass(frozen=True)
class CacheStats:
    total_blocks: int
    used_blocks: int
    free_blocks: int
    block_size: int
    sequences: int
    logical_tokens: int
    stored_tokens: int
    sharing_saved_tokens: int
    shared_blocks: int
    internal_fragmentation_tokens: int
    block_utilization: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class PagedKVCache:
    """Reference-counted fixed-block cache with block-aligned prefix sharing."""

    def __init__(self, total_blocks: int, block_size: int) -> None:
        if total_blocks <= 0 or block_size <= 0:
            raise ValueError("total_blocks and block_size must be positive")
        self.total_blocks = total_blocks
        self.block_size = block_size
        self._free = set(range(total_blocks))
        self._blocks: dict[int, _Block] = {}
        self._sequences: dict[str, _Sequence] = {}

    def _allocate_block(self) -> int:
        if not self._free:
            raise OutOfBlocks("KV cache has no free physical blocks")
        block_id = min(self._free)
        self._free.remove(block_id)
        self._blocks[block_id] = _Block(block_id=block_id, tokens=[])
        return block_id

    def _incref(self, block_id: int) -> None:
        self._blocks[block_id].ref_count += 1

    def _decref(self, block_id: int) -> None:
        block = self._blocks[block_id]
        block.ref_count -= 1
        if block.ref_count == 0:
            del self._blocks[block_id]
            self._free.add(block_id)

    def add_sequence(
        self,
        sequence_id: str,
        tokens: Iterable[int],
        *,
        share_prefix_with: str | None = None,
        auto_share_prefix: bool = False,
    ) -> None:
        """Add a prompt, optionally sharing complete prefix blocks with a peer."""
        if sequence_id in self._sequences:
            raise ValueError(f"sequence already exists: {sequence_id}")
        prompt = list(tokens)
        if share_prefix_with is not None and auto_share_prefix:
            raise ValueError("choose explicit or automatic prefix sharing, not both")
        if auto_share_prefix:
            share_prefix_with, _ = self.find_prefix(prompt)
        shared_block_ids: list[int] = []
        shared_tokens = 0

        if share_prefix_with is not None:
            if share_prefix_with not in self._sequences:
                raise KeyError(f"unknown prefix source: {share_prefix_with}")
            source = self._sequences[share_prefix_with]
            common = 0
            for left, right in zip(prompt, source.tokens):
                if left != right:
                    break
                common += 1
            full_blocks = common // self.block_size
            shared_block_ids = source.block_ids[:full_blocks]
            shared_tokens = full_blocks * self.block_size
            for block_id in shared_block_ids:
                self._incref(block_id)

        self._sequences[sequence_id] = _Sequence(
            tokens=prompt[:shared_tokens], block_ids=list(shared_block_ids)
        )
        try:
            self.append_tokens(sequence_id, prompt[shared_tokens:])
        except Exception:
            self.remove_sequence(sequence_id)
            raise
        self.validate()

    def find_prefix(self, tokens: Iterable[int]) -> tuple[str | None, int]:
        """Find the deterministic longest block-aligned prefix already resident."""
        prompt = list(tokens)
        best_source: str | None = None
        best_tokens = 0
        for sequence_id in sorted(self._sequences):
            source = self._sequences[sequence_id]
            common = 0
            for left, right in zip(prompt, source.tokens):
                if left != right:
                    break
                common += 1
            shared_tokens = (common // self.block_size) * self.block_size
            if shared_tokens > best_tokens:
                best_source = sequence_id
                best_tokens = shared_tokens
        return best_source, best_tokens

    def append_tokens(self, sequence_id: str, tokens: Iterable[int]) -> None:
        """Append decoded tokens, allocating a new block when the tail is full."""
        if sequence_id not in self._sequences:
            raise KeyError(f"unknown sequence: {sequence_id}")
        sequence = self._sequences[sequence_id]
        for token in tokens:
            needs_block = not sequence.block_ids
            if sequence.block_ids:
                tail = self._blocks[sequence.block_ids[-1]]
                needs_block = len(tail.tokens) == self.block_size
                if tail.ref_count > 1 and len(tail.tokens) < self.block_size:
                    # Defensive copy-on-write for a partially shared tail.
                    new_id = self._allocate_block()
                    self._blocks[new_id].tokens.extend(tail.tokens)
                    self._decref(tail.block_id)
                    sequence.block_ids[-1] = new_id
                    needs_block = False
            if needs_block:
                sequence.block_ids.append(self._allocate_block())
            self._blocks[sequence.block_ids[-1]].tokens.append(int(token))
            sequence.tokens.append(int(token))
        self.validate()

    def remove_sequence(self, sequence_id: str) -> None:
        """Drop a sequence and recycle blocks whose reference count reaches zero."""
        if sequence_id not in self._sequences:
            raise KeyError(f"unknown sequence: {sequence_id}")
        sequence = self._sequences.pop(sequence_id)
        for block_id in sequence.block_ids:
            self._decref(block_id)
        self.validate()

    def sequence_layout(self, sequence_id: str) -> list[dict[str, object]]:
        """Return the physical layout of one logical sequence."""
        if sequence_id not in self._sequences:
            raise KeyError(f"unknown sequence: {sequence_id}")
        return [
            {
                "block_id": block_id,
                "tokens": list(self._blocks[block_id].tokens),
                "ref_count": self._blocks[block_id].ref_count,
            }
            for block_id in self._sequences[sequence_id].block_ids
        ]

    def stats(self) -> CacheStats:
        logical_tokens = sum(len(seq.tokens) for seq in self._sequences.values())
        stored_tokens = sum(len(block.tokens) for block in self._blocks.values())
        used_blocks = len(self._blocks)
        allocated_slots = used_blocks * self.block_size
        return CacheStats(
            total_blocks=self.total_blocks,
            used_blocks=used_blocks,
            free_blocks=len(self._free),
            block_size=self.block_size,
            sequences=len(self._sequences),
            logical_tokens=logical_tokens,
            stored_tokens=stored_tokens,
            sharing_saved_tokens=logical_tokens - stored_tokens,
            shared_blocks=sum(block.ref_count > 1 for block in self._blocks.values()),
            internal_fragmentation_tokens=allocated_slots - stored_tokens,
            block_utilization=(stored_tokens / allocated_slots if allocated_slots else 1.0),
        )

    def validate(self) -> None:
        """Check allocator invariants; useful after every simulated transition."""
        if set(self._blocks) & self._free:
            raise AssertionError("a block cannot be both allocated and free")
        if len(self._blocks) + len(self._free) != self.total_blocks:
            raise AssertionError("physical block accounting mismatch")
        expected_refs = {block_id: 0 for block_id in self._blocks}
        for sequence in self._sequences.values():
            flattened: list[int] = []
            for block_id in sequence.block_ids:
                if block_id not in self._blocks:
                    raise AssertionError("sequence points to a free block")
                expected_refs[block_id] += 1
                flattened.extend(self._blocks[block_id].tokens)
            if flattened[: len(sequence.tokens)] != sequence.tokens:
                raise AssertionError("logical tokens do not match physical blocks")
        for block_id, expected in expected_refs.items():
            block = self._blocks[block_id]
            if expected != block.ref_count:
                raise AssertionError("block reference count mismatch")
            if not 0 < len(block.tokens) <= self.block_size:
                raise AssertionError("allocated block has invalid occupancy")
