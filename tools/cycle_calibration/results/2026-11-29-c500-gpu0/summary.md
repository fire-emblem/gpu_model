# C500 clock64 calibration - 2026-11-29

Environment: MetaX C500 (xcore1000), physical GPU 0; driver 3.8.23;
MACA 3.0.1465.20261104; mxcc 20261104; 64-thread waves; 104 blocks
(one per AP) unless noted. `clock64()` granularity is 4 ticks.

> **Later recalibration (same day, section "Inline-asm / live-trace
> recalibration" below):** the 36/48-cycle "latencies" in the first tables are
> loop-control costs. The per-class issue cadences are 4 (vector ALU), 16
> (SFU), 8/16/16/32/32 (MMA i8/f16/tf32/f32/f64); see the new section.

Raw data: `dep.csv`, `ind.csv`, `waves.csv`, `scalar.csv`, `mix.csv`,
`lds.csv`, `gvm.csv`, `barrier.csv`, `launch.csv` in this directory.
Values below are derived from the minimum/median of those runs.

## Issue and ALU latency

| quantity | measured | derivation |
|---|---|---|
| vector ALU dependent latency | **36 cycles/instruction** | `dep` 8..256 iters: slopes 36.0, 36.25, 35.88, 36.0, 36.03 |
| vector ALU issue cadence | **8 cycles/instruction** | `ind`: 2304/2832/3856/5904/10000 for 1/2/4/8/16 chains at 64 iters; marginal 8.0 per accumulator per iteration |
| scalar ALU dependent latency | **~20 cycles/instruction (estimated)** | `scalar`: 40 cycles/iteration for `smul`+`sadd` dependent pair |
| scalar issue cost in a vector-bound loop | **~4 cycles/instruction** | `mix`: ns1 4400, ns2 5040, ns4 5936, ns8 7984 at 64 iters; +2 scalar chains ≈ +640 ticks (≈4/op) |
| vector integer mad chain | **40 cycles/iteration** | `alu.csv`: mad1 2788 -> 10468 for 64 -> 256 iters |
| vector xorshift chain | **56 cycles/iteration (6 ops, ~9.3/op)** | `alu.csv`: xor1 3816 -> 14568 |
| 8-way mad throughput | **92 cycles/iteration (11.5/op)** | `alu.csv`: mad8 5904 -> 23568 |
| loop-control note | — | 8-FMKA loop with rematerialized addends (`mov r9`) costs 92 rather than ~69 ticks/iteration; WAR/read-completion stalls are not modeled |

## Memory

| quantity | measured | derivation |
|---|---|---|
| BSM/LDS dependent load latency | **72.6 cycles/load** | `ldsb`: 4648 for 64 rounds, len 16..4096 |
| BSM/LDS issue cadence | **27.5 cycles/load** | `ldstp`: marginal 220 ticks per 8 independent loads |
| LDS bank conflicts | base 27.7/load; **+2.5 / +10.5 / +26.5 / +58.5** for 8 / 16 / 32 / 64 distinct words per bank | `bank.csv`: strides 4/8/16/32; broadcast and stride-1/2 patterns free |
| GVM dependent load latency | **~390 cycles/load** | `gvmd`: 404/395/384 ticks per load at 1MB/4MB/256MB working sets |
| GVM independent-load throughput | ~90-125 cycles/load | `gvmtp` with 8 outstanding loads; address math included, pattern-dependent |
| GVM coalescing throughput (1 block) | **44 / 50 / 166** cycles/load for lane stride 1/2/32 | `coalesce.csv`: 512 loads, 8 outstanding, 64 lanes; 128B-line fit 41 + 2*lines |
| GVM coalescing vs occupancy | 1-8 blocks identical; 32 blocks ~+13%; 104 blocks **158 / 198 / 261** | shared memory-system contention at full occupancy (104 APs) |
| GVM store cost (1 block) | **22.6 / 22.6 / 124.4** cycles/store for lane stride 1/2/32 | `store.csv`; fit 20 + 1.65*lines |
| GVM store cost (104 blocks) | **331 / 383 / 291** | aggregate store bandwidth ~84 B/cycle; scattered stores spread across partitions |

## Barriers and multi-wave

| quantity | measured | derivation |
|---|---|---|
| barrier per rendezvous, 1 wave | **144 cycles** | `barrier` 64 reps: (9248-32)/64 = 144 |
| barrier cost vs waves | **144 + 4*(waves-1)** | reps=64: 2 waves 148, 4 waves 156, 8 waves 172 |
| scalar sharing, 1 vs 2 waves/PEU | **2724-2788 vs 2740-2780** | `share.csv`: scalar units are per wave, no slowdown |
| LDS sharing, 1 vs 2 waves/PEU | **14.3k vs 21.4k (~1.5x)** | `share.csv`: second memory wave is slower |
| FMKA per-iteration decomposition | 92.25 -> 153.9 -> 210.6 ticks (rank 0/1/2); overhead ~28 | vector cadence x1.96 / x2.85, not the 1.6x wave-duration ratio |
| wave residency vs register pressure | low regs: 4 waves/PEU; 8 acc: 3 then the 4th waits; 32 acc: erratic | `wavesreg.csv`: limit is resource/run dependent, so the model cap is opt-in |
| intra-wave scalar/vector mix | ns1 68.75, ns8 124.75 ticks/iteration (near-additive) | `mix_stream` fixture; per-class overlap rejected, single in-order stream kept |
| 1-4 waves, one per PEU | **no slowdown** | `waves`: waves 0-3 all 5904 ticks at 64 iters, block 64..1024 |
| 2nd wave/PEU (5th-8th wave) | **1.55-1.67x** | block 0: 9860-9868 vs 5904; min over blocks 9024-9068 |
| 3rd wave/PEU (9th-12th wave) | **~2.28x** | block 0: 13460-13500; min over blocks 10460-11212; start offset ~400-800 when the die is quiet |
| 4th wave/PEU (13th-16th wave) | starts when an earlier wave exits | short-loop run (`waves 8`): first waves exit ~750, 4th group starts ~1330; 64-iter run: starts ~4.3-6.4k as the first waves exit (~5.9k) |
| wave dispatch | 3rd group delayed ~0.4-0.8k | 2nd group starts ~40-100; whole-group start offsets vary by ~2.5-3.7k run to run, so only durations are used for calibration |

The launch mode confirms per-AP clock domains: empty-kernel durations are 4
ticks, but block entry clocks differ by ~1.8M ticks across APs, so absolute
entry times are not comparable across APs. The `waves` mode covers 1..16 waves
(steps of 64 threads) and takes an optional iteration count (`waves 8`) to
separate dispatch delay from wave-slot residency. Wave *durations* are stable;
start offsets are noisy (a whole 1024-thread block can start 2.5-3.7k late in
some runs), so the model only encodes the duration penalty.

## Model mapping (first pass, superseded by the inline-asm section below)

`xcore::CycleTiming` defaults / `configs/gpu_arch/xcore1000.json`:

| parameter | value | source |
|---|---|---|
| vector ALU issue / result latency | 8 / 36 | measured |
| scalar ALU issue / result latency | 4 / 20 | issue measured; latency estimated |
| BSM issue / latency | 28 / 72 | measured |
| GVM result latency | 390 | measured (flat load-to-use) |
| LDU latency | 30 | estimated |
| barrier release | 140 (+ special issue 4 = 144) | measured |
| branch / special issue | 4 / 4 | estimated from the same issue stream |

Model vs measurement on the committed fixtures:

| workload | model cycles | measured ticks | delta |
|---|---|---|---|
| `dependent_chain` 64 threads, 64 iters | 2882 (slope 36.0/iter) | ~2490 min (loop-only) | +~390 launch/prologue offset; slope exact |
| `independent_chains` 256 threads, 32 iters | 2930 | 2960 | -1.0% |
| `independent_chains` 512 threads, 32 iters | 4138 | 4512-4930 | -8%..-16% |
| `gvm_coalesce` 1 block, stride 1 / 32 | 39,239 / 97,831 | 23,256 / 85,192 | +69% / +15% |
| `gvm_store` 1 block, stride 1 / 32 | 17,104 / 67,216 | 11,568 / 63,684 | +48% / +6% |

Wave residency is modeled (3 active waves per PEU; the 4th starts when an
earlier wave exits, with barrier promotion). Not modeled yet: the fixed wave
dispatch delay (group 2 ~0.4-0.8k with noisy run-to-run offsets), 2 resident
blocks per AP, WAR/read-completion stalls, L1/L2 separation, request queues and
per-transaction service (the bandwidth cap underestimates the fully scattered
104-block load case: 169 vs 261 cycles/load; stores also show partition-level
effects where scattered is faster than coalesced at 104 blocks), LDS store
write-masking and atomic conflicts, warp switching. The bank-conflict model charges loads and stores the same replay
cost and only covers the single/double-element BSM paths that the interpreter
executes through `TryExecuteMemory`/`LDS_B32`/`STS_B32`.

Model-side checks:
`CycleTimingTest.SharedBankConflictsAddIssueCycles` runs
`shared_bank_conflict.device.elf` with stride 1 (2 words/bank) and stride 32
(64 words/bank); the shared-memory stream adds 8 x 64 x 58 = 29,696 cycles,
and the wall-clock delta is ~26.9k because scalar/vector streams overlap. `CycleTimingTest.GvmCoalescingScalesWithLines` runs
`gvm_coalesce.device.elf` (512 loads): model delta ~58.6k cycles vs the C500
single-block delta 61.9k (-5.4%).
`CycleTimingTest.GvmContentionScalesWithActiveBlocks` checks that a 104-block
grid pays the aggregate-bandwidth cost while still running AP-parallel.
`CycleTimingTest.GvmStoreCostScalesWithLines` checks the store fit: 512 stores
with stride 1 -> 32 add ~52.2k model cycles vs the measured 52.1k.

## Inline-asm / live-trace recalibration (2026-11-29 night)

`issue_cadence_bench.cu` (volatile inline asm, K accumulators for issue cadence
and K serial operators for the dependent interval) gives T(K) = issue*K +
loop_control. C500 values:

| class | issue interval | dependent-chain slash | evidence |
|---|---|---|---|
| vector ALU: fma/fmka/fmac/mul/add/iadd/and/xor | **4** | 4/op | `valu.csv` (K=1..8), live trace MTE median 4 |
| SFU: exp/log/sqrt/rcp/sin | **16** | 16/op | `sfu.csv`, `Transcendental Function` median 16 |
| MMA i8 | **8** | 8 | `mma.csv` |
| MMA f16 / tf32 | **16** | 16 | `mma.csv`, `MTE3 MMA` median 16 |
| MMA f32 / f64 | **32** | 32 | `mma.csv` |
| loop control (2 scalar + S_NOP + branch) | **36/iteration** | — | branch redirect ~18 after the branch |

Direct drivers (104 blocks, one launch, 64-thread waves, clock64):

| driver | shape | 16 iters | 64 iters | slope |
|---|---|---|---|---|
| `k_ser8` | 8 dependent `fmka` per iteration | 1056 | 4128 | **64/8 ops = 8/source iteration** |
| `k_ser1` | 1 dependent `fmka` per iteration | 592 | 2320 | 36/iteration (control-dominated) |
| `k_ind8` | 8 independent `fmka` per iteration | 1060 | 4132 | 64/8 ops |

Live cycle-trace drivers (104 blocks, explicit token mask):

- fma: 439 MTE events, median 4 cycles (401 exactly 4), 36-cycle gap after each
  8-event body.
- exp: 256 `Transcendental Function` events, median 16 (224/255 exactly 16);
  7*16 + 68 = 180 per iteration.
- f16 MMA: 256 `MTE3 MMA` events, median 16 (224/224 exactly 16);
  7*16 + 100 = 212 per iteration.
- Iteration boundary (all three): last class op -> +4 STE -> +8 STE -> +12
  S_NOP -> +18 Branch -> +36 next class op. The +18 is the taken-branch
  redirect bubble; the MTE events between the branch and the next class op are
  compiler rematerialization moves.

mcTracer / mcProfiler (mxc500-20261104-1465 restricted ACL tests):

- mcTracer 20261104.1465 works when copied next to its matching
  `libmcToolsExt_lite.so` (`$ORIGIN` RPATH) and launched with
  `LD_PRELOAD=$MACA_PATH/lib/libmcruntime.so`; ACL elementwise/contraction
  kernels are grid=1 x 256 threads, registers 20-80, occupancy 15%.
- mcProfiler's ISU `Compute Instructions Cycles Rate` has exactly
  `MTE_4CYCLES`, `MTE_16CYCLES`, `MMA_16CYCLES`, `MMA_32CYCLES` buckets,
  matching the 4/16/32 class structure (the mctensor tests do not use MMA).
- Cycle-trace-ng on those 1-block tests yields only wave/metadata events; the
  >=104-block driver is required for instruction tokens.

Model mapping: `CycleTiming` now uses vector/scalar issue+latency 4/4, branch
4 + taken 18, SFU 16/16, MMA issue 8/16/16/32/32 with latency = issue. The
`MatchesC500Calibration` test compares the 8x-unrolled fixture against the
same-shape direct driver (8.0 ticks/source iteration), not the un-unrolled
36/iteration microbench.

## Memory-class recalibration (same day)

`mem_class_bench.cu` (inline-asm LDS, volatile GVM) and `trace_mem_driver.cu`
(one 104-block launch under cycle-trace-ng) replace the loop-control-heavy
LDS/GVM figures:

| quantity | measured | derivation |
|---|---|---|
| LDS/BSM issue interval | **4 cycles** | live trace BSM median 4 (224/273 exactly 4); `ind16-ind8` clock64 marginal adds an MTE result add per load |
| LDS/BSM dependent interval | **4 cycles** | live trace dependent self-chain BSM median 4; clock64 dep8 = 64/iteration = 8×4 + ~32 control |
| GVM Load independent, 104 blocks, hot address | **152 cycles/load** | model bandwidth cap `256B × 104 / 168 ≈ 158`, within 4% |
| GVM Load dependent, hot self-loop | **176 cycles/load** | live trace median 176 |
| GVM Load dependent, cold microbench | ~390 cycles/load | original `gvmd` (1MB/4MB/256MB); flat 390 is the conservative cold value |
| LDU dependent constant-memory chain | **44 cycles/load** | live trace LDU median 44 (223/259 exactly 44); clock64 dep8 slope 45.5; independent LDU tokens 4 cycles apart |

Model mapping now: `shared_memory_latency=4`, `shared_memory_issue_cycles=4`
(was 72/28). GVM keeps the coalescing/bandwidth issue model and the flat
390-cycle result latency; L1/L2/DRAM separation remains the main GVM gap.

## Per-class wave sharing (same day)

`class_share_bench.cu` (block 256 = 1 wave/PEU, block 512 = 2 waves/PEU;
per-wave clock64 duration, 32 iterations):

| class | 1 wave/PEU | 2 waves/PEU (wave 4) | ratio |
|---|---|---|---|
| fma (8 chains) | 3124 | 4772–4776 | 1.53x |
| exp (8 chains) | 6180 | 11152 | 1.80x |
| f16 MMA (8 chains) | 6912 | 10664 | 1.45–1.54x |
| LDS (8 broadcasts) | 4170 | 6136 | 1.47x |

3 waves/PEU: fma ~2.19x, exp ~1.63x (starts after the first wave exits),
MMA ~1.90x, LDS ~1.74x; the 4th wave starts when an earlier wave exits, so its
duration depends on residency. Model: vector/SFU/MMA +100% issue cadence per
older wave, memory +50%; scalar/branch/special unchanged.

## vecadd data-volume / block-count comparison (2026-11-29)

Same timed device ELF on C500 and in the model (block=256; per-size grids keep
all blocks busy). Hardware metric is the maximum per-AP span (same clock
domain); the model metric is `total_cycles`. Full data:
`vecadd_volume_{hw,model,compare}.csv`.

| n | grid | HW AP span | HW block median | model | Δ span | Δ block |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 1 | 6132 | 6132 | 8532 | +39.1% | +39.1% |
| 4096 | 2 | 3548 | 3548 | 4428 | +24.8% | +24.8% |
| 4096 | 4 | 2144 | 2096 | 2376 | +10.8% | +13.4% |
| 4096 | 8 | 1524 | 1448 | 1350 | -11.4% | -6.8% |
| 4096 | 16 | 836 | 800 | 861 | +3.0% | +7.6% |
| 16384 | 1 | 22316 | 22316 | 33156 | +48.6% | +48.6% |
| 16384 | 8 | 2984 | 2868 | 4428 | +48.4% | +54.4% |
| 16384 | 16 | 1604 | 1500 | 2472 | +54.1% | +64.8% |
| 16384 | 32 | 896 | 828 | 1500 | +67.4% | +81.2% |
| 16384 | 64 | 612 | 508 | 1059 | +73.0% | +108.5% |
| 65536 | 1 | 85576 | 85576 | 131652 | +53.8% | +53.8% |
| 65536 | 8 | 11164 | 10708 | 16740 | +49.9% | +56.3% |
| 65536 | 52 | 2004 | 1840 | 3724 | +85.8% | +102.4% |
| 65536 | 104 | 2116 | 1104 | 3075 | +45.3% | +178.5% |
| 65536 | 208 | 1796 | 608 | 3399 | +89.3% | +459.0% |
| 262144 | 1 | 350760 | 350760 | 525636 | +49.9% | +49.9% |
| 262144 | 8 | 44344 | 42976 | 65988 | +48.8% | +53.5% |
| 262144 | 52 | 7804 | 7404 | 13924 | +78.4% | +88.1% |
| 262144 | 104 | 5336 | 3992 | 9494 | +77.9% | +137.8% |
| 262144 | 208 | 4100 | 2504 | 9818 | +139.5% | +292.1% |

Single-block slope: hardware 1.336 vs model 2.004 cycles/element (+50.0%);
grid=8 slope +51.0%. The model overestimates the simple streaming loop because
the GVM coalescing base (41 + 2/line) was fitted to an 8-outstanding synthetic
pattern; grid=208 adds the multi-block/AP serialization gap (+89..+140%).

## vecadd root-cause ablation (2026-11-29)

`run_vecadd_ablation.sh` runs the model on the vecadd device ELF with
flat-latency and GVM-model overrides (n=262144; hardware AP span: grid=1
350760, grid=104 5336, grid=208 4100):

| variant | grid=1 | grid=104 | grid=208 |
|---|---:|---:|---:|
| base (L390 + coalescing/bandwidth) | 525640 (+49.9%) | 9498 (+78.0%) | 9826 (+139.5%) |
| flat latency 220 | 351560 (+0.2%) | 7798 (+46.2%) | 8126 (+98.2%) |
| flat latency 0 | 200008 (-43.0%) | 7438 (+39.4%) | 7766 (+89.4%) |
| GVM model off, L390 | 468282 (+33.5%) | 4884 (-8.5%) | 5198 (+26.8%) |
| GVM model off, L0 | 102714 (-70.7%) | 1314 (-75.4%) | 1628 (-60.3%) |
| bandwidth caps removed, L390 | 525640 (+49.9%) | 6578 (+23.3%) | 6906 (+68.4%) |

Root causes are occupancy-dependent: low occupancy (grid=1) is the flat 390
LDG latency (220 matches hardware); high occupancy (grid=104) is the
coalescing/bandwidth issue model over-penalizing a 2-load+1-store streaming
loop (off gives -8.5%); grid=208 adds multi-block/AP serialization (still
+26.8% with the GVM model off).

## GVM outstanding/queue-aware token bucket (2026-11-29)

Replaced the per-access `bytes * active_blocks / bandwidth` cap with a
per-block MSHR-style token bucket (2048 B burst, refill = shared bandwidth /
active_blocks; saturated streams degenerate to the old cap). Model cycles at
n=262144: grid=52 13924->12119, grid=104 9498->8453, grid=208 9826->7752
(grid=8 unchanged because its cap was below the coalescing base).

Latest hardware AP spans (compare CSV): grid=1 357172, grid=8 55088,
grid=52 9880, grid=104 6912, grid=208 5384; new deltas +47.2%, +19.8%,
+22.7%, +22.3%, +44.0%. Remaining causes: flat 390 LDG latency for low
occupancy, and multi-block/AP serialization at grid=208. Hardware AP spans
vary by ~20-30% between process runs for small per-block work; compare
percentages within one run.

## GVM outstanding knee (2026-11-29)

`gvm_outstanding_bench.cu`, one 64-thread wave, cold broadcast 128B lines,
N loads issued before the `arrive gvmcnt(N-1..0)` consumption chain:

| N | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| per-iteration cycles | 414 | 431 | 469 | 527 | 664 | 931 |
| per-load cycles | 414 | 216 | 117 | 66 | 41.5 | 29.1 |

The knee is ~8 outstanding requests; beyond it each load adds ~16.7 cycles.
This calibrates the token bucket's 2048 B = 8 x 256 B burst. The capacity is
not derived from /data/cjxu (the profiler exposes VL1 miss-FIFO-full and L2C
DNOC inflight counters, not a depth); multi-wave sharing and store depth remain
unmeasured.
