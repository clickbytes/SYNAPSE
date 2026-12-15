"""Beat-by-beat transfer checks for a shared bus and a rooted binary tree.

Each call starts idle with zero on every physical data link. Idle periods and
bus grant changes retain the last driven value. Toggles count data wires only.
Packet and beat tags are verification metadata, not charged header bits.

Tree forwarders have three beats of storage per incoming link. Credits return
on the same cycle as a dequeue, but a newly arrived beat cannot leave until
the next cycle. Each multicast forwarder replicates a beat onto all children
at once. Gather forwarders prioritize their own source, then the lowest
numbered ready child. Root ports are independent. Sources are always ready
and final sinks drain immediately. Peak buffer is the maximum total queued
bytes at a cycle boundary, excluding sources, final sinks and data in flight.
"""

from collections import deque


DEPTH = 3
STARTUP = 2


def replay(top, n, width, group, broadcast, packets):
    """Return cycles, byte_hops, toggles and peak_buffer for a single transfer.

    A broadcast has one bytes object. A gather has one per owner in node order.
    All payloads must have equal, positive, beat-aligned length. Group controls
    the number of simultaneous bus sinks and has no effect on a tree or gather.
    """
    if (
        top not in ("bus", "tree")
        or type(n) is not int
        or n not in (4, 8)
        or type(width) is not int
        or width < 1
        or type(group) is not int
        or not 1 <= group <= n
        or type(broadcast) is not bool
        or not isinstance(packets, (list, tuple))
        or len(packets) != (1 if broadcast else n)
        or any(not isinstance(p, bytes) for p in packets)
        or not packets[0]
        or any(len(p) != len(packets[0]) or len(p) % width for p in packets)
    ):
        raise ValueError("invalid topology, dimensions or packet layout")

    received = [bytearray() for _ in range(n)]
    last = [0] * (n + 1)
    cycles = byte_hops = toggles = peak_buffer = 0

    def drive(link, beat):
        nonlocal byte_hops, toggles
        value = int.from_bytes(beat, "little")
        toggles += (value ^ last[link]).bit_count()
        last[link] = value
        byte_hops += width

    if top == "bus":
        stride = group if broadcast else 1
        for first in range(0, n, stride):
            cycles += STARTUP
            packet = packets[0 if broadcast else first]
            for offset in range(0, len(packet), width):
                beat = packet[offset : offset + width]
                drive(0, beat)
                cycles += 1
                for sink in range(first, min(first + stride, n)):
                    received[sink].extend(beat)
    else:
        # Link i joins node i to its parent. Queue i is at the receiving end.
        owners = range(1, n + 1)
        children = [[] for _ in range(n + 1)]
        for child in owners:
            children[(child - 1) // 2].append(child)
        fifo = [deque() for _ in range(n + 1)]
        length = len(packets[0])
        sent = [0] * (n + 1)
        ready = [None] * (n + 1)
        ready[0] = STARTUP
        if not broadcast:
            for i in owners:
                ready[i] = STARTUP
        delivered = 0
        # Visit consumers before producers to implement synchronous credits.
        order = range(n, -1, -1) if broadcast else owners
        while delivered < n * length:
            if cycles > (STARTUP + 1) * n * n * (length // width):
                raise ArithmeticError("stalled tree replay")
            for i in order:
                if ready[i] is None or cycles < ready[i]:
                    continue
                if broadcast:
                    if not children[i]:
                        continue
                    if any(len(fifo[j]) == DEPTH for j in children[i]):
                        continue
                    if i == 0:
                        if sent[i] == length:
                            continue
                        beat = packets[0][sent[i] : sent[i] + width]
                        sent[i] += width
                    elif fifo[i]:
                        beat = fifo[i].popleft()
                    else:
                        continue
                    for j in children[i]:
                        drive(j, beat)
                        received[j - 1].extend(beat)
                        delivered += width
                        if children[j]:
                            fifo[j].append(beat)
                            if ready[j] is None:
                                ready[j] = cycles + 1 + STARTUP
                else:
                    if len(fifo[i]) == DEPTH:
                        continue
                    if sent[i] < length:
                        source = i - 1
                        beat = packets[source][sent[i] : sent[i] + width]
                        sent[i] += width
                    else:
                        child = next((j for j in children[i] if fifo[j]), None)
                        if child is None:
                            continue
                        source, beat = fifo[child].popleft()
                    drive(i, beat)
                    if i in children[0]:
                        received[source].extend(beat)
                        delivered += width
                    else:
                        fifo[i].append((source, beat))
            cycles += 1
            peak_buffer = max(peak_buffer, width * sum(map(len, fifo)))
        if any(fifo):
            raise ArithmeticError("undelivered queued beats")

    for i, result in enumerate(received):
        if result != packets[0 if broadcast else i]:
            raise ArithmeticError(f"incorrect payload at destination {i}")
    return dict(
        cycles=cycles, byte_hops=byte_hops, toggles=toggles, peak_buffer=peak_buffer
    )
