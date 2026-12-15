"""Online admission with a finite set of precomputed service costs."""

SCALES = (1, 2, 8)  # in half-cycles per nominal control cycle
PATTERNS = ("together", "stagger", "late", "later")


def dispatch(n, checks=0, scale=2):
    if not 1 <= n <= 4 or not 0 <= checks <= 4 or scale not in SCALES:
        raise ValueError("controller")
    return (64 + 16 * n + 32 * checks) * scale // 2


def arrivals(pattern, first):
    if pattern == "together":
        return (0, 0, 0, 0)
    if pattern == "stagger":
        return (0, 0, first // 2, 3 * first // 2)
    if pattern == "late":
        return (first // 4, 0, 0, 0)
    if pattern == "later":
        return (5 * first // 4, 0, 0, 0)
    raise ValueError("arrival pattern")


def select(policy, ready, positions, service, scale):
    def elapsed(n, checks):
        group = tuple(positions[i] for i in ready[:n])
        return dispatch(n, checks, scale) + service(group)

    n = len(ready)
    if not n:
        raise ValueError("empty queue")
    if policy == "serial":
        return 1, 0, False
    if policy == "greedy":
        return n, 0, False
    if policy != "guard":
        raise ValueError("policy")
    if ready[0] != 0:
        return n, 1, False
    feasible = [
        k for k in range(1, n + 1) if elapsed(k, n) * 100 <= 105 * elapsed(1, 0)
    ]
    return max(feasible, default=1), n, not feasible


def simulate(service, policy, pattern, scale=2):
    initial = arrivals(pattern, dispatch(1, 0, scale) + service((0,)))
    pending = list(initial)
    done = [[] for _ in pending]
    runs = []
    t = 0
    while sum(map(len, done)) < 12:
        jobs = [i for i in range(4) if len(done[i]) < 3]
        t = max(t, min(pending[i] for i in jobs))
        ready = sorted(
            (i for i in jobs if pending[i] <= t), key=lambda i: (i != 0, pending[i], i)
        )
        positions = [len(r) for r in done]
        count, checks, miss = select(policy, ready, positions, service, scale)
        lanes = ready[:count]
        group = tuple(positions[i] for i in lanes)
        cost = dispatch(count, checks, scale)
        end = t + cost + service(group)
        runs.append(
            dict(
                start=t,
                end=end,
                control=cost,
                lanes=lanes,
                positions=list(group),
                ready=len(ready),
                checks=checks,
                exception=miss,
            )
        )
        for i in lanes:
            pending[i] = end
            done[i].append(end)
        t = end
    spans = [
        [a - start, b - a, c - b]
        for start, (a, b, c) in zip(initial, done, strict=True)
    ]
    return dict(
        arrivals=list(initial),
        passes=runs,
        completion=done,
        intervals=spans,
        response=[sum(x) for x in spans],
        makespan=t,
    )
