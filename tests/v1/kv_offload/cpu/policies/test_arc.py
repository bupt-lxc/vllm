# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ARCCachePolicy lazy running-owner release and suffix compaction."""

from collections import Counter
from collections.abc import Iterable, Sequence
from functools import partialmethod

import pytest

from vllm.v1.kv_offload.base import OffloadKey, ReqContext, make_offload_key
from vllm.v1.kv_offload.cpu.policies.arc import ARCCachePolicy
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus


class _CountingEntries(list[tuple[int, OffloadKey]]):
    def __init__(self, entries: Iterable[tuple[int, OffloadKey]]) -> None:
        super().__init__(entries)
        self.reads = self.mutations = 0
        self.key_reads: Counter[OffloadKey] = Counter()

    def __getitem__(self, index):
        self.reads += 1
        entry = super().__getitem__(index)
        if not isinstance(index, slice):
            self.key_reads[entry[1]] += 1
        return entry

    def __iter__(self):
        self.reads += 1
        return super().__iter__()

    def _mutate(self, method, *args):
        self.mutations += 1
        return method(self, *args)

    __setitem__ = partialmethod(_mutate, list.__setitem__)
    __delitem__ = partialmethod(_mutate, list.__delitem__)
    remove = partialmethod(_mutate, list.remove)
    pop = partialmethod(_mutate, list.pop)


def _key(i: int) -> OffloadKey:
    return make_offload_key(i.to_bytes(8, "big"), i % 3)


def _context(req_id: str, keys: Sequence[OffloadKey]) -> ReqContext:
    ctx = ReqContext(req_id=req_id)
    for position, key in enumerate(keys, 1):
        ctx.set_offload_key_position(key, position * 16)
    return ctx


def _chunk(chunk_id: int, ref_cnt: int = 0) -> ChunkStatus:
    chunk = ChunkStatus(chunk_id)
    chunk.ref_cnt = ref_cnt
    return chunk


def _track_entry_reads(policy: ARCCachePolicy, ctx: ReqContext) -> _CountingEntries:
    state = policy._running_by_request[ctx.req_id]
    state.entries = entries = _CountingEntries(state.entries)
    return entries


def _promote(policy: ARCCachePolicy, req_id: str, keys: Sequence[OffloadKey]) -> None:
    ctx = _context(req_id, keys)
    policy.on_request_access(keys, ctx)
    policy.on_request_finished((keys,), set(), set(keys), ctx)


def _evict_keys(
    policy: ARCCachePolicy, n: int, protected: set[OffloadKey] | None = None
) -> list[OffloadKey]:
    result = policy.evict(n, set() if protected is None else protected)
    assert result is not None
    return [key for key, _ in result]


def _state(policy: ARCCachePolicy):
    t1, t2 = (
        tuple((key, bytes(chunk)) for key, chunk in cache.items())
        for cache in (policy.t1, policy.t2)
    )
    running = {key: owners.copy() for key, owners in policy._running.items()}
    return t1, t2, tuple(policy.b1), tuple(policy.b2), policy.target_t1_size, running


@pytest.fixture
def shared_prefix():
    prefix, tails = list(map(_key, range(2))), list(map(_key, range(2, 4)))
    policy = ARCCachePolicy(4)
    first, second = [_context(f"r{i}", [*prefix, tail]) for i, tail in enumerate(tails)]
    for i, key in enumerate(prefix):
        policy.insert(key, _chunk(i), first)
    policy.on_request_access(prefix, second)
    owners = []
    for i, (ctx, tail) in enumerate(zip((first, second), tails), 2):
        policy.insert(tail, _chunk(i), ctx)
        owners.append((ctx.req_id, _track_entry_reads(policy, ctx)))
    return policy, prefix, owners, tails


def test_arc_shared_prefix_promotion_does_not_touch_surviving_owners(shared_prefix):
    policy, prefix, owners, evict_order = shared_prefix
    _promote(policy, "short", prefix)
    assert list(policy.t2) == prefix[::-1]
    for req_id, entries in owners:
        assert policy._running_by_request[req_id].entries is entries
        assert entries.reads == entries.mutations == 0
    assert _evict_keys(policy, len(evict_order)) == evict_order


def test_arc_staggered_shared_prefix_promotions_do_not_touch_surviving_owners(
    shared_prefix,
):
    policy, prefix, owners, evict_order = shared_prefix
    for i, key in enumerate(prefix):
        _promote(policy, f"short-{i}", [key])
        for req_id, entries in owners:
            assert policy._running_by_request[req_id].entries is entries
            assert entries.reads == entries.mutations == 0
    assert list(policy.t2) == prefix
    assert _evict_keys(policy, len(evict_order)) == evict_order


def test_arc_evict_compacts_stale_entries_without_rescanning():
    head, middle, stale_a, stale_b, tail = keys = list(map(_key, range(5)))
    policy = ARCCachePolicy(len(keys))
    writer = _context("writer", keys)
    for i, key in enumerate(keys):
        policy.insert(key, _chunk(i), writer)
    entries = _track_entry_reads(policy, writer)
    policy.t1[tail].ref_cnt = 1
    _promote(policy, "short", [stale_a, stale_b])
    # Protect promoted T2 keys so evict(3) cannot fall back to T2 and returns None.
    protected = {stale_a, stale_b}
    before = _state(policy)
    for _ in range(3):
        assert policy.evict(3, protected) is None
        assert _state(policy) == before
        assert entries.key_reads[stale_a] == entries.key_reads[stale_b] == 1
        assert list(entries) == [(16, head), (32, middle), (80, tail)]

    for key in (middle, head, tail):
        if key == tail:
            policy.t1[tail].ref_cnt = 0
        assert _evict_keys(policy, 1, protected) == [key]
        assert policy._running_by_request[writer.req_id].entries is entries
        assert entries.key_reads[stale_a] == entries.key_reads[stale_b] == 1
    assert not entries


@pytest.mark.parametrize("scenario", ["cross-request", "same-request"])
def test_arc_failed_evict_compacts_stale_entry_shadowed_by_selected_key(scenario):
    moved, head, pin = map(_key, range(3))
    policy = ARCCachePolicy(3)
    cross_request = scenario == "cross-request"
    writer = _context("r1" if cross_request else "rw", [head, moved, pin])
    writer.set_offload_key_position(moved, 32 if cross_request else 8)
    policy.insert(moved, _chunk(0), writer)
    policy.remove(moved)
    if cross_request:
        policy.insert(moved, _chunk(1), _context("r2", [moved]))
    policy.insert(head, _chunk(2), writer)
    writer.set_offload_key_position(moved, 32)
    position, key = (48, pin) if cross_request else (32, moved)
    policy.insert(key, _chunk(3, ref_cnt=int(cross_request)), writer)

    entries = _track_entry_reads(policy, writer)
    for _ in range(3):
        assert policy.evict(3, set()) is None
        assert list(entries) == [(16, head), (position, key)]
    assert entries.key_reads[moved] == (1 if cross_request else 4)


def test_arc_shared_prefix_eviction_ahead_of_pinned_tails(shared_prefix):
    policy, prefix, owners, tails = shared_prefix
    retained, pinned = tails
    policy.t1[pinned].ref_cnt = 1
    policy.t1[retained].lease_cnt = 1
    assert _evict_keys(policy, 2) == prefix[::-1]
    assert list(policy.t1) == tails
    for (req_id, entries), tail in zip(owners, tails):
        assert policy._running[tail] == {req_id: 48}
        entries.key_reads.clear()

    policy.t1[pinned].ref_cnt = 0
    assert _evict_keys(policy, 2) == [pinned, retained]
    assert not policy.t1 and not policy._running
    for _, entries in owners:
        assert not entries
        assert all(entries.key_reads[key] <= 1 for key in prefix)


def test_arc_retracking_same_position_does_not_duplicate_entry():
    head, tail = keys = list(map(_key, range(2)))
    policy = ARCCachePolicy(2)
    writer = _context("writer", keys)
    for i, key in enumerate(keys):
        policy.insert(key, _chunk(i), writer)
    expected = [(16, head), (32, tail)]
    for i, key in enumerate(keys):
        policy.remove(key)
        policy.insert(key, _chunk(i), writer)
        assert policy._running_by_request[writer.req_id].entries == expected


def test_arc_finish_with_stale_entry_does_not_corrupt_new_owner():
    head, tail = map(_key, range(2))
    policy = ARCCachePolicy(1)
    old_owner = _context("old", [head, tail])
    policy.insert(tail, _chunk(0), _context("writer", [head, tail]))
    policy.on_request_access([tail], old_owner)
    assert _evict_keys(policy, 1) == [tail]
    assert policy._running_by_request["old"].entries == [(32, tail)]
    policy.insert(tail, _chunk(2), _context("new", [tail]))
    policy.on_request_finished(([tail],), set(), set(), old_owner)
    assert policy._running[tail] == {"new": 16}


@pytest.mark.parametrize("operation", ["evict", "finish"])
def test_arc_stale_old_position_entry_skipped_on_evict_and_finish(operation):
    head, tail = keys = list(map(_key, range(2)))
    policy = ARCCachePolicy(2)
    writer = _context("writer" if operation == "evict" else "writer2", keys)
    policy.insert(tail, _chunk(0), writer)
    policy.remove(tail)
    writer.set_offload_key_position(tail, 8)
    policy.insert(tail, _chunk(1), writer)
    entries = policy._running_by_request[writer.req_id].entries
    if operation == "evict":
        policy.insert(head, _chunk(2), writer)
        assert entries == [(8, tail), (16, head), (32, tail)]
        assert _evict_keys(policy, 1) == [head]
        assert entries == [(8, tail)]
    else:
        policy.on_request_access([tail], _context("other", [tail]))
        assert entries == [(8, tail), (32, tail)]
        assert policy._running[tail] == {"writer2": 8, "other": 16}
        policy.on_request_finished(([tail],), {tail}, set(), writer)
        assert policy._running[tail] == {"other": 16}
