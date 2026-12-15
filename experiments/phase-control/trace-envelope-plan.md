# Q-0032 retrospective trace analysis

Use the eight warmed Q-0020 and eight Q-0026 retained kernel projections. Exclude rows flagged warmup. Pair common and serial within capture, measured round and launch order. Derive each compute span and memory span from endpoint timestamps. Define intersection and separation gap as nonnegative values. The enclosing interval equals the sum of spans minus their intersection plus their gap.

For every pair, verify the identity independently using the enclosing endpoints. Compute common minus serial for all terms before aggregating. Report exact per-pair integers and per-group summaries. Q-0020 groups use the previously identified block order 1 and the other block orders. Q-0026 groups use the requested connection setting and equality of primer worker and later compute worker from the fixed capture names.

Use a separate count of positive common-minus-serial envelopes for which the compute span increment is positive and exceeds the absolute memory span increment. Report that count by group including empty denominators. Retain the median signed gap and overlap changes. These are exploratory descriptions of existing profiles after the unprofiled Q-0030 result. Kernel span includes scheduling and any hardware wait visible to the trace timestamps. No counters for instruction issue, stalls or resource occupancy are included.
