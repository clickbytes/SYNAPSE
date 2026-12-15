"""P1 causal dispatch of homogeneous, independent position-one requests."""

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "experiments/phase2/contexts"
COST = json.loads((ROOT / "summary.json").read_text())
S = COST["serial_cycles_per_request"]
B = COST["lockstep_cycles_per_pair"]
W = (3 * S - 2 * B) // 2
POLICIES = {"serial": None, "ready": 0, "bounded": W}


@dataclass(frozen=True)
class Event:
    ids: tuple[int, ...]
    start: int
    end: int


def service(size, overhead):
    return (S if size == 1 else B) + overhead


class Scheduler:
    """Only submitted requests are visible. Advance at arrivals and wakeups."""

    def __init__(self, wait, overhead=0):
        for v in [overhead] + ([] if wait is None else [wait]):
            if type(v) is not int or v < 0:
                raise ValueError("invalid cost")
        self.wait = wait
        self.overhead = overhead
        self.pending = deque()
        self.free = 0
        self.last = -1
        self.count = 0

    def step(self, now, arrivals=0):
        if (
            type(now) is not int
            or now <= self.last
            or type(arrivals) is not int
            or arrivals < 0
        ):
            raise ValueError("invalid event")
        self.last = now
        for _ in range(arrivals):
            self.pending.append((self.count, now))
            self.count += 1
        if not self.pending:
            return None, None
        if now < self.free:
            return None, self.free
        size = 1
        if self.wait is not None:
            deadline = self.pending[0][1] + self.wait
            if len(self.pending) >= 2:
                size = 2
            elif now < deadline:
                return None, deadline
        ids = tuple(self.pending.popleft()[0] for _ in range(size))
        self.free = now + service(size, self.overhead)
        return Event(ids, now, self.free), self.free if self.pending else None


def schedule(times, wait, overhead=0):
    if (
        not times
        or any(type(t) is not int or t < 0 for t in times)
        or list(times) != sorted(times)
    ):
        raise ValueError("expected ordered nonnegative arrivals")
    engine = Scheduler(wait, overhead)
    events = []
    i = 0
    wake = None
    while i < len(times) or wake is not None:
        now = min(
            t for t in [times[i] if i < len(times) else None, wake] if t is not None
        )
        first = i
        while i < len(times) and times[i] == now:
            i += 1
        event, wake = engine.step(now, i - first)
        if event:
            events.append(event)
    return events


def metrics(times, events):
    latency = []
    waiting = payload = 0
    for e in events:
        payload += (
            COST["lockstep_feedback_bytes"]
            if len(e.ids) == 2
            else COST["serial_feedback_bytes"] // 2
        )
        for i in e.ids:
            latency.append(e.end - times[i])
            waiting += e.start - times[i]
    return dict(
        response_sum=sum(latency),
        maximum=max(latency),
        first=events[0].end,
        last=events[-1].end,
        waiting=waiting,
        model_bytes=payload,
    )


def partitions(times, overhead, i=0, free=0):
    # For a fixed FIFO partition any extra idle time weakly increases both objectives.
    if i == len(times):
        yield []
        return
    for size in (1, 2):
        j = i + size
        if j > len(times):
            break
        start = max(free, times[j - 1])
        event = Event(tuple(range(i, j)), start, start + service(size, overhead))
        for tail in partitions(times, overhead, j, event.end):
            yield [event, *tail]


def fixtures():
    boundary = 2 * S - B
    for t in (0, 1, W - 1, W, W + 1, boundary - 1, boundary, boundary + 1, S, 2 * S):
        yield f"gap-{t}", [0, t]
    for name, offsets in [
        ("burst", [0, 0, 1, 1, 2, 2, 3, 3]),
        ("staggered", [0, 2, 8, 10, 16, 18, 24, 26]),
        ("sparse", range(0, 128, 16)),
    ]:
        yield name, [x * S // 8 for x in offsets]


def study():
    for overhead in (0, S // 16):
        for name, times in fixtures():
            oracle = [metrics(times, p) for p in partitions(times, overhead)]
            bounds = {k: min(r[k] for r in oracle) for k in ("response_sum", "last")}
            runs = {}
            for policy, wait in POLICIES.items():
                events = schedule(times, wait, overhead)
                runs[policy] = dict(
                    **metrics(times, events),
                    events=[[list(e.ids), e.start, e.end] for e in events],
                )
            yield dict(
                name=name, overhead=overhead, arrivals=times, bounds=bounds, runs=runs
            )


if __name__ == "__main__":
    print(json.dumps(list(study()), indent=2))
