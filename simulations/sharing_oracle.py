"""An offline, priority-constrained lower bound on simultaneous makespan."""

from functools import lru_cache
from itertools import combinations


def optimal(duration, solo, limit=3, lanes=4):
    if not 1 <= lanes <= 4 or not 1 <= limit <= 3 or len(solo) != limit:
        raise ValueError("state space")

    @lru_cache(None)
    def visit(state):
        active = [i for i, p in enumerate(state) if p < limit]
        if not active:
            return 0, ()
        best = None
        for n in range(1, len(active) + 1):
            for batch in combinations(active, n):
                if 0 in active and 0 not in batch:
                    continue
                cost = duration(tuple(state[i] for i in batch))
                if cost <= 0:
                    raise ValueError("nonpositive duration")
                if 0 in batch and 100 * cost > 105 * solo[state[0]]:
                    continue
                after = tuple(p + int(i in batch) for i, p in enumerate(state))
                tail, path = visit(after)
                candidate = (cost + tail, ((batch, cost),) + path)
                if best is None or candidate < best:
                    best = candidate
        if best is None:
            raise ValueError("no feasible continuation")
        return best

    total, witness = visit((0,) * lanes)
    return dict(
        cycles=total,
        visited=visit.cache_info().currsize,
        passes=[dict(lanes=list(batch), cycles=n) for batch, n in witness],
    )
