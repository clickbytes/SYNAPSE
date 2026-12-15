"""Reconstruct the specified cycle order for offline terminal checks."""

from array import array


_UINT64_MASK = (1 << 64) - 1
MAX_PAYLOAD_BYTES = 1 << 30
MAX_TOTAL_HOPS = 1_000_000_000
MAX_SAMPLES = 10_000
MAX_NODES = MAX_PAYLOAD_BYTES // 16
CYCLE_ALGORITHM = "splitmix64-fisher-yates/1"


def expected_terminal(nodes, seed, start, hops):
    """Use shuffled positions to predict the terminal without following pointers."""
    if (type(nodes) is not int or not 1 <= nodes <= MAX_NODES
            or type(seed) is not int or not 0 <= seed <= _UINT64_MASK
            or type(start) is not int or not 0 <= start < nodes
            or type(hops) is not int or not 0 <= hops <= _UINT64_MASK):
        raise ValueError("cycle arguments out of range")

    order = array("Q", range(nodes))
    state = seed
    for bound in range(nodes, 1, -1):
        threshold = (1 << 64) % bound
        while True:
            state = (state + 0x9E3779B97F4A7C15) & _UINT64_MASK
            value = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
            value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
            value ^= value >> 31
            if value >= threshold:
                break
        offset = value % bound
        order[bound - 1], order[offset] = order[offset], order[bound - 1]

    return order[(order.index(start) + hops) % nodes]
