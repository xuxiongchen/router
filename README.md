# Prefill history on real vLLM workers: 2P1D

[Router PR #573](https://github.com/vllm-project/router/pull/573) · [Tested code: 1839c06d](https://github.com/xuxiongchen/router/commit/1839c06d11fa7ea2737bd6bbb3f3e628d27e19d0) · [Detailed results and method](RESULTS.md)

**The shared-prefix AgentX replay had lower time to first token (TTFT) with history on in both runs, but history never changed the selected Prefill worker in those runs.** The worker hit rate was identical. I would not attribute the latency difference to history or enable it by default based on this comparison.

I compared `--kv-aware-prefill-history` off and on with the same release binary, prompts and offered rate. Two real `kv_aware` Prefill workers and one round-robin Decode worker ran on three RTX 4080 SUPER GPUs with Qwen3-0.6B, vLLM 0.34.0, native KV events, automatic prefix caching (16-token blocks) and NIXL pull. Each HTTP Completion used a single token-ID prompt and streamed 32 output tokens. All **3,136 measured requests** in the completed pairs finished, including the unique-prefix controls.

## Shared prefixes

Values are **OFF → ON**. Percentiles pool all requests from two runs per setting. The second run reversed the switch order.

| Workload | Requests per setting | Prefill cache hit rate | TTFT p50 (ms) | TTFT p99 (ms) | Completed req/s | Changed P / zero-credit ties (ON) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Multi-turn, 4 req/s | 320 | 79.203% → 79.203% | 118.02 → 116.91 | 177.98 → 177.53 | 4.004 → 4.005 | 0 / 40 |
| AgentX-shaped, 0.2 req/s | 144 | 72.467% → 72.467% | 384.61 → 350.21 | 7,436.12 → 7,104.05 | 0.202 → 0.202 | 0 / 88 |
| Multi-turn, small P caches, 4 req/s | 320 | 42.865% → 40.215% | 115.41 → 116.94 | 169.24 → 184.01 | 4.005 → 4.004 | 25 / 96 |

- **Normal caches.** AgentX p50 was 8.95% lower and p99 was 4.47% lower. Each run contained only 72 requests per setting, so its p99 is the maximum. Short multi-turn p50 and p99 were less than 1% lower when pooled and changed direction between runs. On the short workload, 280/320 requests already had positive event credit; on the AgentX replay, 56/144 did. None of the remaining zero-credit ties had a matching history prefix.
- **Small caches.** Limiting each P to 2,336 cached tokens changed the picture. History changed 25/320 selections (7.81%), or 25/96 verified zero-credit ties (26.04%). Each change retained the full input charge, 41,879 tokens in total. Prefill reuse rose in one pair and fell in the other. TTFT p99 increased in both. A recent successful handoff does not establish that the blocks are still resident.

## Unique prefixes

All unique-prefix controls had zero Prefill cache hits and zero history overrides. These are whole-process CPU and memory measurements, not allocations attributable to the feature.

| Workload | Selection p50 (µs) | Selection p99 (µs) | Router CPU (ms/request) | End RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Multi-turn, 4 req/s | 17 → 21 | 23 → 28 | 9.125 → 9.250 | 35.27 → 36.49 |
| AgentX-shaped, 0.2 req/s | 17 → 20 | 37 → 28 | 68.958 → 69.167 | 62.70 → 60.20 |
| Multi-turn, small P caches, 4 req/s | 16 → 19 | 22 → 27 | 8.844 → 8.875 | 34.73 → 35.53 |

Selection covers the Prefill decision span, not the full HTTP path. KV preparation, including history attachment when enabled, is measured separately. RSS is the mean of end-of-run snapshots, not peak usage.

## Where to test next

A good candidate is a multi-step workflow that keeps a long document or conversation prefix unchanged and appends a question at each step. A hint can matter when all eligible P workers have verified zero KV credit, the best choices tie on cost and occupancy, and history points to a different eligible P with more matching whole blocks. For that change to save prefill work, the blocks must still be there. Measure actual changes, worker reuse and TTFT together.

This replay preserves prefix structure from two public AgentX subsets, not original text or timing. Throughput is measured at the offered rate, not at saturation. An earlier 2 req/s AgentX attempt reached the 64-outstanding limit with 55/144 OFF requests complete and no ON run. It is excluded from every paired comparison.

[Per-run and pooled results](RESULTS.md) · Aggregate CSVs: [multi-turn](analysis/base01-capacity.csv), [AgentX](analysis/agent02.csv), [small caches](analysis/pressure01.csv).
