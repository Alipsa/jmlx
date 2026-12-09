#!/usr/bin/env python3
"""Opt-in KVCache fork-independence check for the Python capture worker.

The capture worker forks the post-prefill cache with::

    KVCache.from_state((keys.astype(keys.dtype), values.astype(values.dtype), offset))

``KVCache.update_and_fetch`` writes its slot buffer in place, so the fork is
only independent because the same-dtype ``astype`` copies the arrays (the
pinned mlx 0.32.4 bit-preserving copy). Without the copies, the 32 fixed
steps would corrupt the greedy sequence's cache. This script pins that
contract under the frozen reference venv — no model, no checkpoint, no Gradle
invocation, opt-in like the other venv tools::

    tools/decode-baseline/.venv/bin/python -I \
        tools/decode-performance/fork_check.py

It checks, for float32 and bfloat16:

1. bit preservation — the fork's keys, values and offset equal the original's;
2. independence — advancing the fork in place (two single-token steps, which
   land in place because the slot buffer has capacity) leaves the original's
   bytes untouched;
3. the worker-order direction — advancing the ORIGINAL in place afterwards
   (the worker's fixed-step pass runs on the original) leaves the fork's bytes
   untouched, so the fork is independent in both directions;
4. a negative control — an aliasing ``from_state`` without the copies DOES
   corrupt the original, proving check 2 detects the bug it guards against.

Exits 0 after printing ``FORK OK``, 1 on any violation.
"""

import sys


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    for dtype in (mx.float32, mx.bfloat16):
        name = str(dtype)
        # A small populated cache: batch 1, 2 heads, 4 positions, dim 8. The
        # first update allocates the step=256 slot buffer, so every later
        # single-token update writes in place — the aliasing danger zone.
        cache = KVCache()
        keys = mx.random.uniform(shape=(1, 2, 4, 8)).astype(dtype)
        values = mx.random.uniform(shape=(1, 2, 4, 8)).astype(dtype)
        cache.update_and_fetch(keys, values)
        mx.eval(cache.keys, cache.values)
        snapshot = (cache.keys.tolist(), cache.values.tolist(), cache.offset)

        # The worker's exact fork expression.
        forked = KVCache.from_state(
            (
                cache.keys.astype(cache.keys.dtype),
                cache.values.astype(cache.values.dtype),
                cache.offset,
            )
        )
        mx.eval(forked.keys, forked.values)

        # 1. Bit preservation, offset included.
        check(forked.offset == cache.offset, f'{name}: fork lost the offset')
        check(forked.keys.tolist() == snapshot[0], f'{name}: fork keys differ from the original')
        check(forked.values.tolist() == snapshot[1], f'{name}: fork values differ')

        # 2. Independence: advance the fork in place.
        for step in range(2):
            forked.update_and_fetch(
                mx.full((1, 2, 1, 8), float(step + 1), dtype=dtype),
                mx.full((1, 2, 1, 8), float(-step - 1), dtype=dtype),
            )
        mx.eval(forked.keys, forked.values)
        check(forked.offset == snapshot[2] + 2, f'{name}: fork offset did not advance')
        check(
            (cache.keys.tolist(), cache.values.tolist(), cache.offset) == snapshot,
            f'{name}: the original cache was mutated through the fork',
        )
        forked_advanced = (forked.keys.tolist(), forked.values.tolist(), forked.offset)

        # 3. The worker-order direction: the worker's fixed-step pass advances
        #    the ORIGINAL after the fork exists; the fork (the greedy reader)
        #    must be untouched by it. Compared against the fork's own state
        #    after check 2 — the fork has legitimately advanced by then.
        for step in range(2):
            cache.update_and_fetch(
                mx.full((1, 2, 1, 8), float(step + 1), dtype=dtype),
                mx.full((1, 2, 1, 8), float(-step - 1), dtype=dtype),
            )
        mx.eval(cache.keys, cache.values)
        check(cache.offset == snapshot[2] + 2, f'{name}: original offset did not advance')
        check(
            (forked.keys.tolist(), forked.values.tolist(), forked.offset) == forked_advanced,
            f'{name}: the fork was mutated through the original',
        )

        # 4. Negative control: the same advance on an aliasing fork (no
        #    copies) must corrupt the original — otherwise check 2 is vacuous.
        #    Compared against the original's state just before this update:
        #    check 3 already advanced it legitimately.
        before_alias = (cache.keys.tolist(), cache.values.tolist())
        aliased = KVCache.from_state((cache.keys, cache.values, cache.offset))
        aliased.update_and_fetch(
            mx.full((1, 2, 1, 8), 99.0, dtype=dtype),
            mx.full((1, 2, 1, 8), -99.0, dtype=dtype),
        )
        mx.eval(cache.keys, cache.values)
        check(
            (cache.keys.tolist(), cache.values.tolist()) != before_alias,
            f'{name}: the aliasing control was not detected — the check is vacuous',
        )


if __name__ == '__main__':
    try:
        main()
        print('FORK OK')
    except Exception as exc:  # the check must never present a failure as success
        print(f'FORK CHECK FAILED: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
