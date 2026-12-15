"""Verify one drained dot-product wave from its ordered issue records.

The verifier derives intervals by contracting adjacent spans in levels.
Bucket reductions by their last leaf to recover the left-first postorder
without recursing through the emitter's expression tree.
"""

from collections import deque
from functools import lru_cache
from struct import Struct


_RECORD = Struct("<IBBHHH")
_M, _A, _S = map(ord, "MAS")


@lru_cache(maxsize=16)
def _program(length, balanced):
    reductions = [[] for _ in range(length)]

    def join(left, right):
        lo, split = left
        start, hi = right
        if split != start:
            raise ArithmeticError("nonadjacent siblings")
        reductions[hi - 1].append((_A, lo, hi, split))
        return lo, hi

    def contract(spans):
        if not balanced:
            work = deque(spans)
            while len(work) > 1:
                work.appendleft(join(work.popleft(), work.popleft()))
            return work[0]
        while len(spans) > 1:
            level = [join(a, b) for a, b in zip(spans[::2], spans[1::2])]
            if len(spans) % 2:
                level.append(spans[-1])
            spans = level
        return spans[0]

    blocks = []
    for start in range(0, length, 256):
        stop = min(start + 256, length)
        blocks.append(contract([(i, i + 1) for i in range(start, stop)]))
    if contract(blocks) != (0, length):
        raise ArithmeticError("incomplete coverage")
    pending = []
    peak = 0
    result = []
    for i, merges in enumerate(reductions):
        result.append((_M, i, i + 1, 0))
        pending.append((i, i + 1))
        peak = max(peak, len(pending))
        for event in merges:
            _, lo, hi, split = event
            if pending.pop() != (split, hi) or pending.pop() != (lo, split):
                raise ArithmeticError("postorder mismatch")
            pending.append((lo, hi))
            result.append(event)
    if pending != [(0, length)]:
        raise ArithmeticError("incomplete stack")
    result.append((_S, 0, length, 0))
    return tuple(result), peak


def verify(
    payload: bytes,
    length: int,
    balanced: bool,
    contexts: int,
    words: int,
    issue: int,
    mul: int,
    add: int,
) -> dict:
    """Require the exact greedy schedule, including omissions and grant order.

    Words are divided equally before execution. Peak words refer to a single
    context. Tiny one-block synthetic programs may have fewer than 256 leaves.
    """
    if (
        any(
            type(x) is not int or x <= 0
            for x in (length, contexts, words, issue, mul, add)
        )
        or type(balanced) is not bool
        or length > 65535
        or (length > 256 and length % 256)
        or contexts > 256
        or issue > 2
    ):
        raise ValueError("invalid wave configuration")
    program, peak = _program(length, balanced)
    if peak > words // contexts:
        raise ValueError("insufficient per-context stack")
    count = len(program) * contexts
    if not isinstance(payload, bytes) or len(payload) != count * _RECORD.size:
        raise ValueError("invalid issue record count")

    # Each live stack word holds its writeback cycle, including pending
    # destinations. A completed word may be read in its writeback cycle.
    ready = [[] for _ in range(contexts)]
    pc = [0] * contexts
    writebacks = set()
    cursor = cycle = offset = 0
    while offset < len(payload):
        writebacks.discard(cycle)
        granted = 0
        product_used = read_used = False
        first = cursor
        for turn in range(contexts):
            context = (first + turn) % contexts
            if pc[context] == len(program):
                continue
            op, lo, hi, split = program[pc[context]]
            stack = ready[context]
            if op == _M:
                if product_used or cycle + mul in writebacks:
                    continue
                product_used = True
                stack.append(cycle + mul)
                writebacks.add(cycle + mul)
            else:
                # With one store unit, the two shared reads permit at
                # most one add or one store, even with two issue slots.
                if read_used or stack[-1] > cycle:
                    continue
                if op == _A:
                    if stack[-2] > cycle or cycle + add in writebacks:
                        continue
                    stack.pop()
                    stack[-1] = cycle + add
                    writebacks.add(cycle + add)
                else:
                    stack.pop()
                read_used = True
            want = (cycle, context, op, lo, hi, split)
            got = _RECORD.unpack_from(payload, offset)
            if got != want:
                raise ValueError(
                    f"record {offset // _RECORD.size}: expected {want}, received {got}"
                )
            offset += _RECORD.size
            pc[context] += 1
            cursor = (context + 1) % contexts
            granted += 1
            if granted == issue:
                break
        if not granted and _RECORD.unpack_from(payload, offset)[0] <= cycle:
            raise ValueError(f"issue during a blocked cycle at {cycle}")
        cycle += 1
    if any(ready) or writebacks:
        raise ValueError("incomplete drain")
    return dict(cycles=cycle, peak_words=peak)
