"""Offline timing arithmetic for observed output chunks on one clock."""


def summarize_token_timing(start_ns, observed, *, complete):
    """Summarize qualifying delivery events, without inferring intra-chunk times.

    Times are integer nanoseconds on the same declared clock and
    at the same declared observation boundary. Equal timestamps are allowed:
    a zero gap can reflect timer representability, not simultaneous emission.
    """
    if type(start_ns) is not int or type(complete) is not bool:
        raise ValueError("start must be integer nanoseconds and complete must be boolean")
    if not isinstance(observed, (list, tuple)):
        raise ValueError("observed events must be a sequence")
    previous = start_ns
    first = None
    gaps = []
    total = 0
    single = True
    for row in observed:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("each event must contain a timestamp and delivered token count")
        timestamp, count = row
        if (type(timestamp) is not int or timestamp < previous
                or type(count) is not int or count < 1):
            raise ValueError("timestamps must be ordered integers and counts positive integers")
        if first is None:
            first = timestamp - start_ns
        else:
            gaps.append(timestamp - previous)
        previous = timestamp
        total += count
        single = single and count == 1
    return {
        "status": "complete" if complete else "partial",
        "first_token_ns": first,
        "chunk_gaps_ns": gaps,
        "individual_token_intervals_ns": list(gaps) if single else None,
        "observed_tokens": total,
        "observed_chunks": len(observed),
        "scope": "declared clock and delivery boundary; no intra-chunk timing inferred",
    }
