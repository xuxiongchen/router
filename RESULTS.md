# Paired 2P1D measurements and method

[Summary](README.md) · [Router PR #573](https://github.com/vllm-project/router/pull/573)

**Source.** [1839c06d](https://github.com/xuxiongchen/router/commit/1839c06d11fa7ea2737bd6bbb3f3e628d27e19d0), tree `dc8294f56ecdc4b7894194564a22c898052f39c6`, release ELF SHA-256 `eb4c16d1595163c888170cd0e8dac57f2f86b5e370699396319e6bffba04e161`. Linux x86-64, Rust 1.95.0, locked default-feature release with thin LTO. The two treatments differ only in --kv-aware-prefill-history.

**Host.** One host; three GPUs reported as GeForce RTX 4080 SUPER (32,760 MiB each) with driver 595.71.05. Linux 5.15 / Ubuntu 22.04; cgroup CPU quota 48 cores. One worker per GPU, TP=DP=PP=1. Python 3.12.3, vLLM 0.34.0 (Python HTTP), torch 2.14.0+cu130, Qwen/Qwen3-0.6B (model.safetensors SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`). GPU memory utilization 0.65 unless explicitly capped. 32 sequences max. Native ZMQ live/replay, APC with 16-token blocks and sha256_cbor; no artificial delays, skipped subscriptions, or deliberate packet loss. Two independently addressable kv_aware P Workers, one round-robin D, NixlConnector with NIXL 1.5.2 using pull with transfer failure set to fail. UCX_TLS=tcp,sm,self,cuda_copy and UCX_NET_DEVICES=lo; no claim about NVLink, RDMA or the exact backend of each transfer.

**Requests.** Single token-ID prompt, POST /v1/completions, streamed with usage, 32 generated tokens, ignore_eos, generation and router temperature 0, Router retries off. Full local OTLP selection spans. No Chat, gRPC, adapters, textual prompt rendering or production traffic. Each matrix has 8 fresh-process arms: two matched seeds, shared and unique requests, history OFF and ON. The second seed reverses both workload and switch order. Exclude 4 prime and 16 warm-up requests per arm; check the requested prompt length, first generated text, terminal choice, output count and [DONE]. Fixed offered rate, max 64 client requests outstanding. Identical ordered inputs per pair, not identical random tie outcomes.

| Profile | CSV prefix | Seeds | n/arm | Total | Actual KV capacity (tokens) | Unpriced receipts¹ | Overrides |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic 4/s | base01 | 573010/573011 | 160 | 1280 | p0:178688; p1:178688; d:178688 | 0 | 0 |
| AgentX 0.2/s | agent02 | 573210/573211 | 72 | 576 | p0:178688; p1:178688; d:178688 | 0 | 0 |
| Small P cache 4/s | pressure01 | 573010/573011 | 160 | 1280 | p0:2336; p1:2336; d:178688 | 0 | 25 |

¹ Unavailable placement evidence: no credited tokens; charge the known full input. This is distinct from a verified zero-credit tie. Counts in the table exclude all incomplete matrices.

**Replaying shapes.** The short workload interleaves four independent sessions, eight turns each, then starts another cohort. A prompt grows from 527 to 1,983 tokens in steps of 208. Shared retains the prior prompt; unique is independent at the same lengths. No previous model output is fed back. Long-context data is derived from [two public AgentX trace subsets](https://github.com/vllm-project/router/tree/1839c06d11fa7ea2737bd6bbb3f3e628d27e19d0/tests/python/e2e/perf/router_policy/data). One replica contains 72 calls in 24 session records, including nested calls; file-local 64-token block hashes become deterministic session-local sequences of 32 token IDs. Reuse structure within each session is preserved; mapped lengths are 128–32,704 tokens (998,848 total per replica). There are 48 later calls but only 28 with complete-block overlap. Unique is namespaced by turn. This is a fixed-rate shape replay, not the original text, tools, arrival timestamps, dependencies, output lengths or the full AgentInfer benchmark.

| Workload | Max context: P0 / P1 / D | KV memory cap per P | Session TTL |
| --- | --- | --- | --- |
| Synthetic | 4,096 / 4,096 / 4,096 | Default | Off |
| AgentX-shaped | 32,768 / 32,768 / 32,768 | Default | Off |
| Small P cache | 2,048 / 2,048 / 4,096 | 256 MiB | Off |

For each run, both settings used the same ordered prompt sequence and launch schedule. Client TTFT starts at request launch. For each percentile p, use the one-based rank ceil(p × n) in the sorted samples. Selection spans and client requests are aggregated within the same measurement windows; they are not joined by row position.

All unique runs had zero APC hits and zero overrides. Mean KV preparation (including history attachment), separate from selection, was 175.6 / 176.9 µs, 1,038 / 1,009 µs and 158.0 / 163.7 µs in table order (OFF / ON).

For the pressure check I capped the KV cache on each P at 256 MiB (2,336 tokens; max context 2,048). The inputs and D were unchanged from the short workload. P reuse went 40.33% → 42.80% in the first pair and 45.39% → 37.63% in the second. All 25 overrides got zero KV credit and reserved their full inputs (41,879 tokens total). Both pairs had higher p99 TTFT with history.

The long workload preserves the two public AgentX subsets’ prefix patterns (64-token hashes mapped to 32 token IDs, all 72 calls per arm), not their original text or timing. The earlier 2 req/s PD trace attempt hit the 64-outstanding limit during OFF (55/144 completed). There was no ON pair; it is excluded, and the lower rate is not a capacity claim.

## Main observations

| Workload | Prefixes | History | n | APC % | TTFT p50 ms | p90 | p99 | req/s | out tok/s | hints |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic 4/s | shared | OFF | 320 | 79.20 | 118.02 | 160.47 | 177.98 | 4.004 | 128.14 | 0 |
| Synthetic 4/s | shared | ON | 320 | 79.20 | 116.91 | 158.86 | 177.53 | 4.005 | 128.15 | 0 |
| Synthetic 4/s | unique | OFF | 320 | 0.00 | 326.77 | 765.19 | 1743.52 | 3.929 | 125.73 | 0 |
| Synthetic 4/s | unique | ON | 320 | 0.00 | 321.71 | 753.21 | 1053.08 | 3.938 | 126.03 | 0 |
| AgentX 0.2/s | shared | OFF | 144 | 72.47 | 384.61 | 4476.05 | 7436.12 | 0.202 | 6.48 | 0 |
| AgentX 0.2/s | shared | ON | 144 | 72.47 | 350.21 | 4034.24 | 7104.05 | 0.202 | 6.48 | 0 |
| AgentX 0.2/s | unique | OFF | 144 | 0.00 | 1697.45 | 12158.96 | 14122.89 | 0.198 | 6.33 | 0 |
| AgentX 0.2/s | unique | ON | 144 | 0.00 | 2024.22 | 8156.39 | 14313.42 | 0.198 | 6.33 | 0 |
| Small P cache 4/s | shared | OFF | 320 | 42.86 | 115.41 | 160.51 | 169.24 | 4.005 | 128.15 | 0 |
| Small P cache 4/s | shared | ON | 320 | 40.22 | 116.94 | 159.07 | 184.01 | 4.004 | 128.13 | 25 |
| Small P cache 4/s | unique | OFF | 320 | 0.00 | 323.87 | 596.52 | 804.50 | 3.943 | 126.19 | 0 |
| Small P cache 4/s | unique | ON | 320 | 0.00 | 328.21 | 553.58 | 725.84 | 3.953 | 126.50 | 0 |

APC is the sum of measured P prefix hit-token counter deltas divided by query-token deltas. The other fields are client TTFT in ms (first non-empty text), completed requests/s, generated tokens/s and actual history overrides. Throughput includes final drain and is not maximum capacity.

| Load | Prefixes | Seed order | hits % OFF/ON | p50 ms OFF/ON | p99 ms OFF/ON | req/s OFF/ON | ON overrides |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic 4/s | shared | OFF→ON | 79.20 / 79.20 | 118.70 / 119.51 | 180.94 / 179.77 | 4.004 / 4.005 | 0 |
| Synthetic 4/s | shared | ON→OFF | 79.20 / 79.20 | 117.14 / 115.15 | 169.10 / 172.72 | 4.004 / 4.005 | 0 |
| Synthetic 4/s | unique | OFF→ON | 0.00 / 0.00 | 324.89 / 321.34 | 2243.02 / 1026.42 | 3.916 / 3.941 | 0 |
| Synthetic 4/s | unique | ON→OFF | 0.00 / 0.00 | 328.90 / 321.71 | 1250.79 / 1053.83 | 3.942 / 3.936 | 0 |
| AgentX 0.2/s | shared | OFF→ON | 72.47 / 72.47 | 372.31 / 331.62 | 7393.15 / 7104.05 | 0.202 / 0.202 | 0 |
| AgentX 0.2/s | shared | ON→OFF | 72.47 / 72.47 | 384.61 / 361.21 | 8039.57 / 7493.50 | 0.202 / 0.202 | 0 |
| AgentX 0.2/s | unique | OFF→ON | 0.00 / 0.00 | 1146.52 / 1106.69 | 14605.08 / 14421.21 | 0.198 / 0.197 | 0 |
| AgentX 0.2/s | unique | ON→OFF | 0.00 / 0.00 | 1697.45 / 2664.49 | 14122.89 / 12923.23 | 0.198 / 0.198 | 0 |
| Small P cache 4/s | shared | OFF→ON | 40.33 / 42.80 | 115.47 / 115.04 | 170.66 / 173.27 | 4.005 / 4.004 | 7 |
| Small P cache 4/s | shared | ON→OFF | 45.39 / 37.63 | 115.25 / 118.97 | 169.24 / 187.53 | 4.004 / 4.004 | 18 |
| Small P cache 4/s | unique | OFF→ON | 0.00 / 0.00 | 323.62 / 325.06 | 813.21 / 767.89 | 3.952 / 3.956 | 0 |
| Small P cache 4/s | unique | ON→OFF | 0.00 / 0.00 | 326.54 / 328.21 | 776.40 / 706.81 | 3.934 / 3.951 | 0 |

Each cell is OFF / ON regardless of execution order. Percentiles use raw nearest ranks, not averages across arm percentiles. With just 72 calls, single-arm p99 equals the maximum. These two order-balanced pairs are descriptive and correlated, not a statistical significance test.

## Decision and process overhead

| Workload | Prefixes | History | n | selection p50 µs | p90 | p99 | CPU ms/req | CPU %·core | RSS start MiB | RSS end MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic 4/s | shared | OFF | 320 | 16 | 19 | 35 | 8.906 | 3.57 | 32.28 | 34.32 |
| Synthetic 4/s | shared | ON | 320 | 18 | 19 | 22 | 8.781 | 3.52 | 31.90 | 33.62 |
| Synthetic 4/s | unique | OFF | 320 | 17 | 18 | 23 | 9.125 | 3.59 | 31.68 | 35.27 |
| Synthetic 4/s | unique | ON | 320 | 21 | 23 | 28 | 9.250 | 3.64 | 31.84 | 36.49 |
| AgentX 0.2/s | shared | OFF | 144 | 17 | 19 | 25 | 60.764 | 1.23 | 32.19 | 50.90 |
| AgentX 0.2/s | shared | ON | 144 | 19 | 21 | 29 | 60.972 | 1.23 | 32.08 | 49.61 |
| AgentX 0.2/s | unique | OFF | 144 | 17 | 19 | 37 | 68.958 | 1.36 | 32.49 | 62.70 |
| AgentX 0.2/s | unique | ON | 144 | 20 | 23 | 28 | 69.167 | 1.37 | 32.55 | 60.20 |
| Small P cache 4/s | shared | OFF | 320 | 14 | 15 | 20 | 8.219 | 3.29 | 32.18 | 34.42 |
| Small P cache 4/s | shared | ON | 320 | 16 | 18 | 21 | 8.281 | 3.32 | 32.92 | 35.03 |
| Small P cache 4/s | unique | OFF | 320 | 16 | 17 | 22 | 8.844 | 3.49 | 31.77 | 34.73 |
| Small P cache 4/s | unique | ON | 320 | 19 | 21 | 27 | 8.875 | 3.51 | 31.68 | 35.53 |

Selection uses the instrumented [Prefill stage](https://github.com/vllm-project/router/blob/1839c06d11fa7ea2737bd6bbb3f3e628d27e19d0/src/policies/pd/stage.rs#L81) timer. [KV preparation](https://github.com/vllm-project/router/blob/1839c06d11fa7ea2737bd6bbb3f3e628d27e19d0/src/routers/http/pd_kv_state.rs#L516) includes history attachment before the P selection; its measured mean appears below. It does not measure full HTTP ingress-to-backend latency. CPU is whole Router process user+system time divided by completed requests, and CPU percent on a one-core basis. RSS is the mean of the two before/after snapshots, not a peak or a direct measure of allocations.

| Load | Prefixes | n ON | positive credit | missing evidence | session | not tied | zero-credit tie | no overlap | ordinary held | changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic 4/s | shared | 320 | 280 | 0 | 0 | 0 | 40 | 40 | 0 | 0 |
| Synthetic 4/s | unique | 320 | 0 | 0 | 0 | 0 | 320 | 320 | 0 | 0 |
| AgentX 0.2/s | shared | 144 | 56 | 0 | 0 | 0 | 88 | 88 | 0 | 0 |
| AgentX 0.2/s | unique | 144 | 0 | 0 | 0 | 0 | 144 | 144 | 0 | 0 |
| Small P cache 4/s | shared | 320 | 224 | 0 | 0 | 0 | 96 | 40 | 31 | 25 |
| Small P cache 4/s | unique | 320 | 0 | 0 | 0 | 15 | 305 | 305 | 0 | 0 |

ON only. Zero-credit ties split into no overlap, ordinary choice already preferred, and selection changed. A changed choice must have zero KV credit and be matched by a history_hint outcome. Neither event credit nor a history observation is an override.

## Short requests: selected-worker credits and charges

| Shared synthetic | Pair | History | First | Full | Part | Zero | Unavailable | Changed | Charged on changes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic 4/s | 0 | OFF | 20 | 140 | 0 | 0 | 0 | 0 | 0 |
| Synthetic 4/s | 0 | ON | 20 | 140 | 0 | 0 | 0 | 0 | 0 |
| Synthetic 4/s | 1 | ON | 20 | 140 | 0 | 0 | 0 | 0 | 0 |
| Synthetic 4/s | 1 | OFF | 20 | 140 | 0 | 0 | 0 | 0 | 0 |
| Small P cache 4/s | 0 | OFF | 20 | 44 | 88 | 8 | 0 | 0 | 0 |
| Small P cache 4/s | 0 | ON | 20 | 64 | 54 | 22 | 0 | 7 | 12425 |
| Small P cache 4/s | 1 | ON | 20 | 55 | 51 | 34 | 0 | 18 | 29454 |
| Small P cache 4/s | 1 | OFF | 20 | 53 | 83 | 4 | 0 | 0 | 0 |

First turns are separate. Full / Part / Zero / Unavailable partition the repeat turns using the selected worker’s credit. In this trace, each prompt size uniquely identifies its turn; the prior complete-block ceiling is 16 × floor((input length − 208) / 16) from turn 2 onward. Input length is reconstructed from charged tokens plus credit (0 if unavailable). Every change must have verified zero credit and retain the full input charge. This is neither a join to per-request APC nor an all-candidate reason count.

## Client and Worker evidence

| Workload | Prefixes | History | n | mean TTFT ms | p95 TTFT | max TTFT | p50 E2E | p95 E2E | p99 E2E | ITL mean ms | prompt tok/s | p99 launch lag ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic 4/s | shared | OFF | 320 | 123.36 | 163.02 | 183.58 | 200.71 | 241.46 | 258.15 | 2.72 | 5025.4 | 0.93 |
| Synthetic 4/s | shared | ON | 320 | 121.90 | 163.95 | 186.57 | 199.41 | 243.15 | 257.99 | 2.72 | 5026.1 | 0.92 |
| Synthetic 4/s | unique | OFF | 320 | 433.49 | 955.85 | 2302.37 | 413.41 | 1264.70 | 1966.10 | 3.34 | 4931.0 | 1.04 |
| Synthetic 4/s | unique | ON | 320 | 391.12 | 920.52 | 1266.15 | 408.92 | 1036.19 | 1195.98 | 3.13 | 4942.6 | 1.09 |
| AgentX 0.2/s | shared | OFF | 144 | 1115.74 | 6652.91 | 8039.57 | 504.53 | 6832.59 | 7617.44 | 4.91 | 2808.6 | 7.64 |
| AgentX 0.2/s | shared | ON | 144 | 1052.65 | 6432.72 | 7493.50 | 479.60 | 6607.10 | 7300.11 | 4.88 | 2808.9 | 8.48 |
| AgentX 0.2/s | unique | OFF | 144 | 4241.93 | 13355.92 | 14605.08 | 1895.95 | 13534.72 | 14483.89 | 5.48 | 2744.8 | 7.50 |
| AgentX 0.2/s | unique | ON | 144 | 3931.89 | 11753.93 | 14421.21 | 2228.22 | 11976.81 | 14674.42 | 5.53 | 2743.9 | 7.35 |
| Small P cache 4/s | shared | OFF | 320 | 121.24 | 163.76 | 185.70 | 197.85 | 243.38 | 250.23 | 2.72 | 5025.9 | 0.90 |
| Small P cache 4/s | shared | ON | 320 | 122.84 | 163.31 | 188.06 | 199.40 | 243.04 | 263.89 | 2.71 | 5024.9 | 0.87 |
| Small P cache 4/s | unique | OFF | 320 | 358.11 | 645.33 | 833.32 | 412.82 | 746.57 | 901.06 | 2.94 | 4948.8 | 0.97 |
| Small P cache 4/s | unique | ON | 320 | 350.21 | 643.04 | 823.88 | 413.16 | 742.60 | 841.88 | 2.93 | 4961.2 | 0.95 |

| Workload | Prefixes | History | n | prompt tokens | APC tokens | estimated credit | charged | unavailable (#) | preempt (#) | pool queue ms | pool prefill ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic 4/s | shared | OFF | 320 | 401600 | 318080 | 318080 | 83520 | 0 | 0 | 0.05 | 33.20 |
| Synthetic 4/s | shared | ON | 320 | 401600 | 318080 | 318080 | 83520 | 0 | 0 | 0.05 | 32.13 |
| Synthetic 4/s | unique | OFF | 320 | 401600 | 0 | 0 | 401600 | 0 | 0 | 0.04 | 35.94 |
| Synthetic 4/s | unique | ON | 320 | 401600 | 0 | 0 | 401600 | 0 | 0 | 0.04 | 35.53 |
| AgentX 0.2/s | shared | OFF | 144 | 1997696 | 1447680 | 1447680 | 550016 | 0 | 0 | 0.07 | 199.32 |
| AgentX 0.2/s | shared | ON | 144 | 1997696 | 1447680 | 1447680 | 550016 | 0 | 0 | 0.08 | 200.31 |
| AgentX 0.2/s | unique | OFF | 144 | 1997696 | 0 | 0 | 1997696 | 0 | 0 | 0.07 | 676.79 |
| AgentX 0.2/s | unique | ON | 144 | 1997696 | 0 | 0 | 1997696 | 0 | 0 | 0.06 | 677.99 |
| Small P cache 4/s | shared | OFF | 320 | 401600 | 172144 | 172144 | 229456 | 0 | 0 | 0.05 | 32.96 |
| Small P cache 4/s | shared | ON | 320 | 401600 | 161504 | 161504 | 240096 | 0 | 0 | 0.05 | 33.21 |
| Small P cache 4/s | unique | OFF | 320 | 401600 | 0 | 0 | 401600 | 0 | 0 | 45.60 | 34.51 |
| Small P cache 4/s | unique | ON | 320 | 401600 | 0 | 0 | 401600 | 0 | 0 | 38.35 | 34.38 |

Queue and prefill are mean Worker timings. Estimated credit plus charge is checked against input tokens at selection time. Do not substitute this prediction for the actual Worker APC counters. ITL is a Worker-side mean; end-to-end includes the stream through [DONE]. Worker and client clocks overlap.

| Workload | Prefixes | History | n | NIXL samples | D GiB | transfer mean ms | D queue mean ms | D local hit tokens | D remote tokens | P prepare ms | validated handoff |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic 4/s | shared | OFF | 320 | 320 | 8.955 | 48.28 | 53.18 | 318080 | 83520 | 0.197 | — |
| Synthetic 4/s | shared | ON | 320 | 320 | 8.955 | 48.74 | 53.64 | 318080 | 83520 | 0.199 | 320 |
| Synthetic 4/s | unique | OFF | 320 | 320 | 42.930 | 347.70 | 355.81 | 0 | 401600 | 0.176 | — |
| Synthetic 4/s | unique | ON | 320 | 320 | 42.930 | 305.72 | 314.36 | 0 | 401600 | 0.177 | 320 |
| AgentX 0.2/s | shared | OFF | 144 | 144 | 58.748 | 796.03 | 804.41 | 1447680 | 550016 | 1.127 | — |
| AgentX 0.2/s | shared | ON | 144 | 144 | 58.748 | 733.96 | 742.29 | 1447680 | 550016 | 1.139 | 144 |
| AgentX 0.2/s | unique | OFF | 144 | 144 | 213.377 | 3435.20 | 3443.57 | 0 | 1997696 | 1.038 | — |
| AgentX 0.2/s | unique | ON | 144 | 144 | 213.377 | 3127.75 | 3136.44 | 0 | 1997696 | 1.009 | 144 |
| Small P cache 4/s | shared | OFF | 320 | 320 | 8.955 | 49.22 | 53.94 | 318080 | 83520 | 0.171 | — |
| Small P cache 4/s | shared | ON | 320 | 320 | 8.955 | 50.47 | 55.17 | 318080 | 83520 | 0.176 | 320 |
| Small P cache 4/s | unique | OFF | 320 | 320 | 42.930 | 236.40 | 241.44 | 0 | 401600 | 0.158 | — |
| Small P cache 4/s | unique | ON | 320 | 320 | 42.930 | 236.22 | 241.14 | 0 | 401600 | 0.164 | 320 |

D local hits and external transfers are separate from P-side reuse. NIXL bytes are binary GiB. Handoffs are ON-only history commit counters. A missing OFF commit counter does not indicate missing physical transfers. Do not add timing components as if they were independent.

| Workload | Client cohort | n/side | OFF p50 | ON p50 | OFF p99 | ON p99 | paired median Δ ms | ON faster (#) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic 4/s | first | 40 | 162.35 | 162.43 | 183.58 | 186.57 | -0.42 | 22 |
| Synthetic 4/s | repeat | 280 | 116.89 | 116.12 | 134.41 | 127.30 | -1.65 | 176 |
| AgentX 0.2/s | first | 48 | 335.40 | 299.45 | 8039.57 | 7493.50 | -34.88 | 37 |
| AgentX 0.2/s | repeat | 56 | 424.20 | 394.78 | 4476.05 | 4034.24 | -16.08 | 45 |
| AgentX 0.2/s | later_no_block | 40 | 412.47 | 352.05 | 7436.12 | 6740.57 | -36.06 | 31 |
| Small P cache 4/s | first | 40 | 163.31 | 162.73 | 185.70 | 188.06 | -0.64 | 22 |
| Small P cache 4/s | repeat | 280 | 114.58 | 115.72 | 126.12 | 132.61 | 0.88 | 116 |

Shared workload only, time in ms. First turn vs. later inputs with a complete shared block vs. later inputs without one. Paired median is the median of per-position ON minus OFF TTFT, not the difference of the two medians. Earlier inputs might not be resident by the time of a repeated request.

| Prompt length | Prefixes | n/side | ttft p50 OFF / ON ms | p90 | p99 | E2E p50 OFF / ON ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1-4096 | shared | 74 | 332.31 / 291.00 | 597.72 / 648.44 | 1608.49 / 2500.32 | 414.58 / 372.55 |
| 4097-32768 | shared | 70 | 561.90 / 551.86 | 6652.91 / 6432.72 | 8039.57 / 7493.50 | 763.89 / 737.76 |
| 1-4096 | unique | 74 | 288.60 / 305.22 | 656.92 / 804.16 | 2669.26 / 3386.89 | 370.62 / 388.43 |
| 4097-32768 | unique | 70 | 6911.27 / 6565.52 | 13355.92 / 11753.93 | 14605.08 / 14421.21 | 7104.26 / 6748.23 |

AgentX-only length split: 37 of 72 calls have 128–3,456 input IDs, 35 have 20,864–32,704. The latter contain 95.5% of input tokens and all 28 overlapping calls in the shared variant. The length and repeat tables are alternative groupings of the same samples. The table above reports this split.

## Aggregate CSVs

[Multi-turn](analysis/base01-capacity.csv) · [AgentX-shaped replay](analysis/agent02.csv) · [Small P caches](analysis/pressure01.csv)

Each file contains the two individual OFF/ON pairs and pooled rows for shared and unique prefixes. Pair 0 ran OFF then ON; pair 1 ran ON then OFF. The pooled rows describe the same samples, not additional requests. `enabled` refers to Prefill history. Empty ON-only counters in OFF rows are not measured zeros. The files contain aggregate measurements, not raw prompts or worker logs.

- **Prefix reuse:** sum P-side worker prefix hit tokens (`apc_hits`) divided by all corresponding queried tokens (`inputs`). Exclude D-side hits and NIXL transfers.
- **Throughput:** completions or output tokens divided by total measurement time, including final drain. Rates are not peak capacity.
- **Policy:** compare `hints` with the full number of ON requests and with `ties`. Only verified zero-credit ties qualify; a missing event source is not a verified zero.
- **Cost:** `predicted_credit` and `charged` are selection-time totals. `cpu_ms_req` is Router CPU time per completed request. `rss_before` and `rss_after` are process snapshots in MiB.
