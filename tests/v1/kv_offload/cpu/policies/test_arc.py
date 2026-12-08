# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ARCCachePolicy running-owner tracking and lazy entry release.

The randomized differential test replays identical operation streams on
ARCCachePolicy and on an eager-deletion reference implementation, requiring
identical eviction results and policy state after every operation.
"""

import bisect
import random
from collections import Counter, OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field

import pytest
from typing_extensions import override

from vllm.v1.kv_offload.base import (
    OffloadKey,
    ReqContext,
    get_offload_group_idx,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.policies.arc import ARCCachePolicy
from vllm.v1.kv_offload.cpu.policies.base import (
    CachePolicy,
    ChunkStatus,
    order_request_keys,
)


@dataclass(slots=True)
class _EagerRunningT1Keys:
    entries: list[tuple[int, OffloadKey]] = field(default_factory=list)


class _EagerARCCachePolicyReference(CachePolicy):
    """Reference ARC policy that eagerly deletes released keys from all owners."""

    def __init__(self, cache_capacity: int):
        super().__init__(cache_capacity)
        self.target_t1_size: float = 0.0
        self.t1: OrderedDict[OffloadKey, ChunkStatus] = OrderedDict()
        self.t2: OrderedDict[OffloadKey, ChunkStatus] = OrderedDict()
        self.b1: OrderedDict[OffloadKey, None] = OrderedDict()
        self.b2: OrderedDict[OffloadKey, None] = OrderedDict()
        self._running: dict[OffloadKey, dict[str, int]] = {}
        self._running_by_request: dict[str, _EagerRunningT1Keys] = {}

    def _release_running(self, key: OffloadKey) -> None:
        owners = self._running.pop(key, None)
        if owners is None:
            return
        for req_id, position in owners.items():
            state = self._running_by_request[req_id]
            del state.entries[bisect.bisect_left(state.entries, (position, key))]

    def _get_running_keys(self, req_context: ReqContext) -> _EagerRunningT1Keys:
        state = self._running_by_request.get(req_context.req_id)
        if state is None:
            state = _EagerRunningT1Keys()
            self._running_by_request[req_context.req_id] = state
        return state

    def _track_running(self, key: OffloadKey, req_context: ReqContext) -> None:
        position = req_context.get_offload_key_position(key)
        if position is None:
            return
        owners = self._running.get(key)
        if owners is not None and req_context.req_id in owners:
            return
        state = self._get_running_keys(req_context)
        entry = (position, key)
        if state.entries and entry < state.entries[-1]:
            bisect.insort(state.entries, entry)
        else:
            state.entries.append(entry)
        if owners is None:
            self._running[key] = {req_context.req_id: position}
        else:
            owners[req_context.req_id] = position

    @override
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.t1.get(key) or self.t2.get(key)

    @override
    def insert(
        self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext
    ) -> None:
        self.t1[key] = chunk
        self.b1.pop(key, None)
        self.b2.pop(key, None)
        self._track_running(key, req_context)

    @override
    def on_request_access(
        self, keys: Iterable[OffloadKey], req_context: ReqContext
    ) -> None:
        for key in keys:
            if key not in self.t1:
                continue

            self._track_running(key, req_context)

    @override
    def remove(self, key: OffloadKey) -> None:
        self._release_running(key)
        if self.t1.pop(key, None) is None:
            self.t2.pop(key, None)

    def _adapt_to_ghost_hit(self, key: OffloadKey) -> bool:
        if key in self.b1:
            delta = max(1, len(self.b2) / len(self.b1))
            self.target_t1_size = min(self.target_t1_size + delta, self.cache_capacity)
            self.b1.move_to_end(key)
            return True
        if key in self.b2:
            delta = max(1, len(self.b1) / len(self.b2))
            self.target_t1_size = max(self.target_t1_size - delta, 0)
            self.b2.move_to_end(key)
            return True
        return False

    @override
    def on_store_miss(
        self, keys: Iterable[OffloadKey], req_context: ReqContext
    ) -> None:
        for key in reversed(list(keys)):
            self._adapt_to_ghost_hit(key)

    @override
    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        state = self._running_by_request.pop(req_context.req_id, None)
        if state is not None:
            for _, key in state.entries:
                owners = self._running[key]
                del owners[req_context.req_id]
                if not owners:
                    del self._running[key]

        for key in reversed(order_request_keys(key_groups, req_context)):
            if key in insertion_only_keys:
                if key in self.t1:
                    self.t1.move_to_end(key)
                elif key in self.t2:
                    self.t2.move_to_end(key)
                continue

            if key in reused_keys and key in self.t1:
                self._release_running(key)
                chunk = self.t1.pop(key)
                self.t2[key] = chunk
            elif key in reused_keys and key in self.t2:
                self.t2.move_to_end(key)

    @override
    def clear(self) -> None:
        self.t1.clear()
        self.t2.clear()
        self.b1.clear()
        self.b2.clear()
        self.target_t1_size = 0.0
        self._running.clear()
        self._running_by_request.clear()

    @override
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n == 0:
            return []

        candidates: list[tuple[OffloadKey, ChunkStatus, bool]] = []
        virtual_t1_size = len(self.t1)
        target_t1_size = int(self.target_t1_size)

        t1_iter = iter(self.t1.items())
        t2_iter = iter(self.t2.items())
        selected: set[OffloadKey] = set()

        draining: list[tuple[_EagerRunningT1Keys, int | None]] = []
        active_states: set[int] = set()
        cursors: dict[int, int] = {}
        owner_iters: dict[tuple[int, int], Iterator[tuple[str, int]]] = {}

        def next_candidate(
            entries: Iterator[tuple[OffloadKey, ChunkStatus]], retained: bool
        ) -> tuple[OffloadKey, ChunkStatus] | None:
            for key, chunk in entries:
                if (
                    chunk.ref_cnt == 0
                    and key not in protected
                    and key not in selected
                    and chunk.retained == retained
                ):
                    return key, chunk
            return None

        def push_draining(state: _EagerRunningT1Keys, stop_pos: int | None) -> bool:
            state_id = id(state)
            if state_id in active_states:
                return False
            idx = cursors.get(state_id, len(state.entries))
            if idx == 0 or (
                stop_pos is not None and state.entries[idx - 1][0] <= stop_pos
            ):
                return False
            draining.append((state, stop_pos))
            active_states.add(state_id)
            return True

        def take_tail(retained: bool) -> tuple[OffloadKey, ChunkStatus] | None:
            while draining:
                state, stop_pos = draining[-1]
                state_id = id(state)
                idx = cursors.get(state_id, len(state.entries))
                pushed = False
                while idx > 0:
                    next_idx = idx - 1
                    entry_pos, key = state.entries[next_idx]
                    if stop_pos is not None and entry_pos <= stop_pos:
                        break
                    if key in selected:
                        idx = next_idx
                        continue
                    chunk = self.t1[key]
                    if (
                        chunk.ref_cnt == 0
                        and key not in protected
                        and chunk.retained == retained
                    ):
                        owners = self._running.get(key)
                        if owners is not None and len(owners) > 1:
                            entry_key = (state_id, next_idx)
                            owner_iter = owner_iters.get(entry_key)
                            if owner_iter is None:
                                owner_iter = iter(owners.items())
                            for req_id, owner_pos in owner_iter:
                                owner_state = self._running_by_request[req_id]
                                if owner_state is not state and push_draining(
                                    owner_state, owner_pos
                                ):
                                    owner_iters[entry_key] = owner_iter
                                    pushed = True
                                    break
                            if pushed:
                                cursors[state_id] = idx
                                break
                            owner_iters.pop(entry_key, None)
                        cursors[state_id] = next_idx
                        selected.add(key)
                        return key, chunk
                    idx = next_idx
                if not pushed:
                    cursors[state_id] = idx
                    draining.pop()
                    active_states.remove(state_id)
            return None

        def next_t1_candidate(retained: bool) -> tuple[OffloadKey, ChunkStatus] | None:
            if draining:
                entry = take_tail(retained)
                if entry is not None:
                    return entry
            entry = next_candidate(t1_iter, retained)
            if entry is None:
                return None
            owners = self._running.get(entry[0])
            if owners is None:
                return entry
            first_state = self._running_by_request[next(iter(owners))]

            pushed = push_draining(first_state, None)
            assert pushed
            entry = take_tail(retained)
            assert entry is not None
            return entry

        for retained in (False, True):
            if retained:
                t1_iter = iter(self.t1.items())
                t2_iter = iter(self.t2.items())
                draining.clear()
                active_states.clear()
                cursors.clear()
                owner_iters.clear()

            while len(candidates) < n:
                entry = None
                from_t1 = virtual_t1_size >= target_t1_size
                if from_t1:
                    entry = next_t1_candidate(retained)
                if entry is None:
                    entry = next_candidate(t2_iter, retained)
                    from_t1 = False
                if entry is None:
                    entry = next_t1_candidate(retained)
                    from_t1 = True
                if entry is None:
                    break

                key, chunk = entry
                candidates.append((key, chunk, from_t1))
                if from_t1:
                    virtual_t1_size -= 1

            if len(candidates) == n:
                break

        if len(candidates) < n:
            return None

        result: list[tuple[OffloadKey, ChunkStatus]] = []
        for key, chunk, from_t1 in candidates:
            if from_t1:
                self._release_running(key)
                del self.t1[key]
                self.b1[key] = None
            else:
                del self.t2[key]
                self.b2[key] = None
            result.append((key, chunk))

        for ghost in (self.b1, self.b2):
            for _ in range(len(ghost) - self.cache_capacity):
                ghost.popitem(last=False)

        return result


def _key(i: int) -> OffloadKey:
    return make_offload_key(i.to_bytes(8, "big"), i % 3)


def _context(req_id: str, keys: Sequence[OffloadKey]) -> ReqContext:
    ctx = ReqContext(req_id=req_id)
    for position, key in enumerate(keys, 1):
        ctx.set_offload_key_position(key, position * 16)
    return ctx


def _chunk(chunk_id: int, ready: bool = True, leases: int = 0) -> ChunkStatus:
    chunk = ChunkStatus(chunk_id)
    if ready:
        chunk.ref_cnt = 0
        chunk.ready_time = chunk.last_demand_time = float(chunk_id + 1)
    chunk.lease_cnt = leases
    return chunk


def _chunk_fields(chunk: ChunkStatus) -> tuple[int, int, int, float, float, bool]:
    return (
        chunk.chunk_id,
        chunk.ref_cnt,
        chunk.lease_cnt,
        chunk.ready_time,
        chunk.last_demand_time,
        chunk.ever_used,
    )


def _evicted(result: list[tuple[OffloadKey, ChunkStatus]] | None):
    if result is None:
        return None
    return [(key, _chunk_fields(chunk)) for key, chunk in result]


def _state(policy: _EagerARCCachePolicyReference | ARCCachePolicy):
    return (
        _evicted(list(policy.t1.items())),
        _evicted(list(policy.t2.items())),
        list(policy.b1),
        list(policy.b2),
        policy.target_t1_size,
        {key: list(owners.items()) for key, owners in policy._running.items()},
    )


@pytest.mark.parametrize("seed", range(24))
def test_arc_eviction_matches_eager_reference(seed: int):
    rng = random.Random(seed)
    capacity = rng.choice((8, 16, 24))
    reference = _EagerARCCachePolicyReference(capacity)
    policy = ARCCachePolicy(capacity)
    policies = (reference, policy)
    keyspace = [_key(i) for i in range(24)]

    def new_request(slot: int) -> tuple[ReqContext, list[OffloadKey]]:
        keys = keyspace[: rng.randrange(2, 7)] + keyspace[6 + 3 * slot : 9 + 3 * slot]
        positioned = [key for key in keys if rng.random() < 0.85]
        return _context(f"req-{slot}", positioned), keys

    requests = [new_request(slot) for slot in range(4)]
    inserted: list[set[OffloadKey]] = [set() for _ in requests]
    reused: list[set[OffloadKey]] = [set() for _ in requests]

    for op in range(600):
        slot = rng.randrange(len(requests))
        ctx, keys = requests[slot]
        resident = reference.t1 | reference.t2
        kind = rng.random()
        if kind < 0.26:
            choices = keys if rng.random() < 0.8 else keyspace
            missing = [key for key in choices if key not in resident]
            if missing:
                key = rng.choice(missing)
                ready = rng.random() < 0.6
                leases = rng.choice((0, 0, 0, 1, 2))
                for p in policies:
                    p.insert(key, _chunk(op, ready, leases), ctx)
                inserted[slot].add(key)
                reused[slot].discard(key)
        elif kind < 0.40:
            access = rng.sample(keys, rng.randrange(1, len(keys) + 1))
            for p in policies:
                p.on_request_access(access, ctx)
            reused[slot].update(
                key
                for key in access
                if (
                    key not in inserted[slot]
                    and key in resident
                    and resident[key].is_ready
                )
            )
        elif kind < 0.50:
            if resident:
                key = rng.choice(list(resident))
                for p in policies:
                    chunk = p.get(key)
                    assert chunk is not None
                    if chunk.ref_cnt == 0:
                        p.mark_non_evictable(key)
                        chunk.ref_cnt = 1
                        chunk.last_demand_time = float(op + 1)
                        chunk.ever_used = True
                    else:
                        if not chunk.is_ready:
                            chunk.ready_time = chunk.last_demand_time = float(op + 1)
                        chunk.ref_cnt = 0
                        p.mark_evictable(key)
        elif kind < 0.58:
            if resident:
                key = rng.choice(list(resident))
                leases = rng.randrange(3)
                for p in policies:
                    chunk = p.get(key)
                    assert chunk is not None
                    was_retained = chunk.retained
                    chunk.lease_cnt = leases
                    if was_retained != chunk.retained:
                        p.on_retention_changed(key, chunk.retained)
        elif kind < 0.67:
            finish_keys = dict.fromkeys([*keys, *sorted(inserted[slot])])
            groups = tuple(
                tuple(key for key in finish_keys if get_offload_group_idx(key) == group)
                for group in range(3)
            )
            for p in policies:
                p.on_request_finished(groups, inserted[slot], reused[slot], ctx)
            requests[slot] = new_request(slot)
            inserted[slot].clear()
            reused[slot].clear()
        elif kind < 0.72:
            misses = [key for key in keys if key not in resident]
            for p in policies:
                p.on_store_miss(misses, ctx)
        elif kind < 0.94:
            n = rng.randrange(8) if rng.random() < 0.9 else len(resident) + 1
            protected = set(rng.sample(keyspace, rng.randrange(10)))
            assert _evicted(reference.evict(n, protected)) == _evicted(
                policy.evict(n, protected)
            ), (seed, op)
        elif kind < 0.99:
            pending = [key for key, chunk in resident.items() if not chunk.is_ready]
            if pending:
                key = rng.choice(pending)
                for p in policies:
                    p.remove(key)
        else:
            for p in policies:
                p.clear()

        assert _state(reference) == _state(policy), (seed, op)

    n = len(reference.t1) + len(reference.t2)
    for p in policies:
        for key, chunk in [*p.t1.items(), *p.t2.items()]:
            if chunk.ref_cnt != 0:
                chunk.ref_cnt = 0
                p.mark_evictable(key)
    expected = reference.evict(n, set())
    assert expected is not None and len(expected) == n
    assert _evicted(policy.evict(n, set())) == _evicted(expected)
    assert _state(reference) == _state(policy)
    assert not policy.t1 and not policy.t2 and not policy._running


class _CountingEntries(list[tuple[int, OffloadKey]]):
    def __init__(self, entries: Iterable[tuple[int, OffloadKey]]) -> None:
        super().__init__(entries)
        self.reads = 0
        self.deletions = 0
        self.key_reads: Counter[OffloadKey] = Counter()

    def __getitem__(self, index):
        self.reads += 1
        entry = super().__getitem__(index)
        if not isinstance(index, slice):
            self.key_reads[entry[1]] += 1
        return entry

    def __delitem__(self, index):
        self.deletions += 1
        super().__delitem__(index)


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


@pytest.fixture
def shared_prefix():
    prefix = [_key(i) for i in range(4)]
    suffixes = [[_key(4 + 2 * i), _key(5 + 2 * i)] for i in range(3)]
    policy = ARCCachePolicy(10)
    first = _context("survivor-0", prefix + suffixes[0])
    for i, key in enumerate(prefix):
        policy.insert(key, _chunk(i), first)

    surviving_entries = []
    for i, suffix in enumerate(suffixes):
        ctx = first if i == 0 else _context(f"survivor-{i}", prefix + suffix)
        policy.on_request_access(prefix, ctx)
        for j, key in enumerate(suffix):
            policy.insert(key, _chunk(4 + 2 * i + j), ctx)
        surviving_entries.append(_track_entry_reads(policy, ctx))

    evict_order = [key for suffix in suffixes for key in reversed(suffix)]
    return policy, prefix, surviving_entries, evict_order


def test_arc_shared_prefix_promotion_does_not_touch_surviving_owners(shared_prefix):
    policy, prefix, surviving_entries, evict_order = shared_prefix

    _promote(policy, "short", prefix)

    assert list(policy.t2) == prefix[::-1]
    assert all(entries.reads == entries.deletions == 0 for entries in surviving_entries)
    assert _evict_keys(policy, len(evict_order)) == evict_order


def test_arc_staggered_shared_prefix_promotions_do_not_touch_surviving_owners(
    shared_prefix,
):
    policy, prefix, surviving_entries, evict_order = shared_prefix

    for i, key in enumerate(prefix):
        _promote(policy, f"short-{i}", [key])
        assert all(
            entries.reads == entries.deletions == 0 for entries in surviving_entries
        )

    assert list(policy.t2) == prefix
    assert _evict_keys(policy, len(evict_order)) == evict_order


def test_arc_evict_compacts_stale_entries_without_rescanning():
    head, middle, stale_a, stale_b, tail = keys = [_key(i) for i in range(5)]
    policy = ARCCachePolicy(len(keys))
    writer = _context("writer", keys)
    for i, key in enumerate(keys):
        policy.insert(key, _chunk(i), writer)
    entries = _track_entry_reads(policy, writer)
    policy.mark_non_evictable(tail)
    policy.t1[tail].ref_cnt = 1
    _promote(policy, "short", [stale_a, stale_b])
    entries.key_reads.clear()

    protected = {stale_a, stale_b}
    before = _state(policy)
    for _ in range(3):
        assert policy.evict(3, protected) is None
        assert _state(policy) == before
        assert entries.key_reads[stale_a] == entries.key_reads[stale_b] == 1
        assert list(entries) == [(16, head), (32, middle), (80, tail)]

    assert _evict_keys(policy, 1, protected) == [middle]
    assert policy._running_by_request[writer.req_id].entries is entries
    assert list(entries) == [(16, head), (80, tail)]
    assert _evict_keys(policy, 1, protected) == [head]
    assert list(entries) == [(80, tail)]
    assert entries.key_reads[stale_a] == entries.key_reads[stale_b] == 1
    assert policy.evict(1, protected) is None
    policy.t1[tail].ref_cnt = 0
    policy.mark_evictable(tail)
    assert _evict_keys(policy, 1, protected) == [tail]
    assert not entries


def test_arc_retracking_released_key_avoids_duplicate_and_stale_position_collision():
    head, tail = _key(0), _key(1)
    policy = ARCCachePolicy(2)
    writer = _context("writer", [head, tail])
    policy.insert(head, _chunk(0, ready=False), writer)
    policy.insert(tail, _chunk(1, ready=False), writer)
    writer_entries = policy._running_by_request[writer.req_id].entries

    policy.remove(head)
    assert writer_entries == [(16, head), (32, tail)]
    policy.insert(head, _chunk(2), writer)
    policy.remove(tail)
    retry = _chunk(3, ready=False)
    policy.insert(tail, retry, writer)
    assert writer_entries == [(16, head), (32, tail)]

    old_owner = _context("old", [head, tail])
    policy.on_request_access([tail], old_owner)
    retry.ref_cnt = 0
    policy.mark_evictable(tail)
    assert _evict_keys(policy, 1) == [tail]
    assert policy._running_by_request[old_owner.req_id].entries == [(32, tail)]
    new_owner = _context("new", [tail])
    policy.insert(tail, _chunk(4), new_owner)
    policy.on_request_finished(([tail],), set(), set(), old_owner)
    assert policy._running[tail] == {"new": 16}

    policy.on_request_access([tail], writer)
    assert _evict_keys(policy, 1, {head}) == [tail]
    writer.set_offload_key_position(tail, 8)
    policy.insert(tail, _chunk(5), writer)
    assert writer_entries == [(8, tail), (16, head), (32, tail)]
    assert _evict_keys(policy, 1) == [head]
    assert writer_entries == [(8, tail)]
    assert policy._running == {tail: {"writer": 8}}
    policy.on_request_finished(([tail],), {tail}, set(), writer)
    assert not policy._running
