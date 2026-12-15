"""Replay admission receipts from arrivals and private completion events.

The checker shares only the supplied service table with the online scheduler.
All control costs are in integer cycles, with scale in nominal half units.
"""

from heapq import heapify, heappop, heappush


def _integer(x, name):
    if type(x) is not int or x <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return x


def _matches(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _matches(x, y) for x, y in zip(actual, expected)
        )
    return actual == expected


def _require(row, label, **fields):
    if not isinstance(row, dict):
        raise ValueError(f"malformed {label}")
    for key, expected in fields.items():
        if not _matches(row.get(key), expected):
            raise ValueError(f"{label}.{key} expected {expected}, got {row.get(key)}")


def check(schedule, policy, pattern, scale, service):
    """Validate an online receipt in full. Return None or raise ValueError.

    Service accepts an ordered tuple of prior token counts and excludes
    controller time. A guard exception records an infeasible decision. It
    does not waive the separate end-to-end latency gates in late scenarios.
    """
    if policy not in ("serial", "greedy", "guard"):
        raise ValueError("unrecognized policy")
    if type(scale) is not int or scale not in (1, 2, 8):
        raise ValueError("unregistered control scale")
    offsets = {
        "together": (0, 0, 0, 0),
        "stagger": (0, 0, 2, 6),
        "late": (1, 0, 0, 0),
        "later": (5, 0, 0, 0),
    }
    if type(pattern) is not str or pattern not in offsets:
        raise ValueError("unrecognized arrivals")
    solo = [_integer(service((i,)), "solo service") + scale * 40 for i in range(3)]
    initial = [q * solo[0] // 4 for q in offsets[pattern]]
    _require(schedule, "schedule", arrivals=initial)
    passes = schedule.get("passes")
    if not isinstance(passes, list) or not 3 <= len(passes) <= 12:
        raise ValueError("invalid number of passes")

    # Each lane has exactly one outstanding event or one queue entry.
    future = [(tick, i) for i, tick in enumerate(initial)]
    heapify(future)
    waiting = []
    completed = [[] for _ in initial]
    clock = 0
    for index, record in enumerate(passes):
        if not waiting:
            if not future:
                raise ValueError("extra pass after drain")
            clock = max(clock, future[0][0])
        # Snapshot before charging control. Simultaneous events come off
        # the heap in lane order, after previously waiting backgrounds.
        while future and future[0][0] <= clock:
            _, lane = heappop(future)
            if lane == 0:
                waiting.insert(0, lane)
            else:
                waiting.append(lane)
        count = len(waiting)
        ages = tuple(len(completed[i]) for i in waiting)
        take = 1 if policy == "serial" else count
        checks = 0
        exception = False
        if policy == "guard":
            checks = count if waiting[0] == 0 else 1
            if waiting[0] == 0:
                exception = True
                take = 1
                limit = 21 * solo[ages[0]] // 20
                for size in range(1, count + 1):
                    work = _integer(service(ages[:size]), "prefix service")
                    cost = scale * (32 + 8 * size + 16 * checks)
                    if work + cost <= limit:
                        take = size
                        exception = False
        selected = waiting[:take]
        del waiting[:take]
        control = scale * (32 + 8 * take + 16 * checks)
        end = clock + control + _integer(service(ages[:take]), "pass service")
        _require(
            record,
            f"pass {index}",
            start=clock,
            ready=count,
            lanes=selected,
            positions=list(ages[:take]),
            checks=checks,
            exception=exception,
            control=control,
            end=end,
        )
        for lane in selected:
            completed[lane].append(end)
            if len(completed[lane]) < 3:
                heappush(future, (end, lane))
        clock = end
    if waiting or future or any(len(times) != 3 for times in completed):
        raise ValueError("incomplete schedule")
    intervals = [
        [t - prior for t, prior in zip(times, [start, *times[:-1]])]
        for start, times in zip(initial, completed)
    ]
    _require(
        schedule,
        "schedule",
        completion=completed,
        intervals=intervals,
        response=[times[-1] - start for start, times in zip(initial, completed)],
        makespan=clock,
    )


def check_witness(witness, duration, solo, limit=3, lanes=4):
    """Check a simultaneous offline path for feasibility, not optimality.

    Both duration and solo already include base dispatch. The offline bound
    has no FIFO requirement and pays no online assessment overhead.
    """
    if not 1 <= _integer(lanes, "lanes") <= 4 or not 1 <= _integer(limit, "limit") <= 3:
        raise ValueError("unregistered oracle shape")
    if len(solo) != limit:
        raise ValueError("invalid solo depth")
    for value in solo:
        _integer(value, "solo duration")
    if not isinstance(witness, dict) or not isinstance(witness.get("passes"), list):
        raise ValueError("invalid oracle witness")
    state = [0] * lanes
    total = 0
    for index, record in enumerate(witness["passes"]):
        batch = record.get("lanes") if isinstance(record, dict) else None
        if (
            not isinstance(batch, list)
            or not batch
            or any(
                type(i) is not int or not 0 <= i < lanes or state[i] >= limit
                for i in batch
            )
            or sorted(set(batch)) != batch
        ):
            raise ValueError("invalid oracle batch")
        if state[0] < limit and 0 not in batch:
            raise ValueError("missing interactive lane")
        cost = _integer(duration(tuple(state[i] for i in batch)), "oracle duration")
        if 0 in batch and 20 * cost > 21 * solo[state[0]]:
            raise ValueError("oracle interval exceeds limit")
        _require(record, f"oracle pass {index}", cycles=cost)
        total += cost
        for i in batch:
            state[i] += 1
    if state != [limit] * lanes:
        raise ValueError("incomplete oracle path")
    _require(witness, "oracle", cycles=total)
