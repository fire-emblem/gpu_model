# C500 cycle-model calibration harness

`clock64()` microbenchmarks used to calibrate the xcore cycle model
(`docs/cycle-model.md`). The harness answers, for one wave on one PEU:

- dependent vector/scalar ALU latency,
- per-wave issue cadence (vector/scalar/BSM),
- shared-memory and global-memory dependent load latency,
- barrier rendezvous cost and multi-wave behaviour.

## Requirements

- MetaX C500 (xcore1000) and the MACA toolchain (`mxcc`, `MACA_PATH`,
  `CUDA_PATH`), same environment as the examples.
- An **idle** GPU. `MACA_VISIBLE_DEVICES` selects the card; the script passes it
  through.

## Run

```bash
source scripts/setup_env.sh            # optional ccache/mold, reports MACA_PATH
export PATH="$MACA_PATH/mxgpu_llvm/bin:$PATH"
MACA_VISIBLE_DEVICES=0 ./tools/cycle_calibration/run_calibration.sh 2026-11-29-c500-gpu0
```

Output: `results/<label>/{dep,ind,waves,scalar,mix,lds,gvm,barrier,launch}.csv`
plus `{valu,sfu,mma}.csv` from the inline-asm issue-cadence bench.
The checked-in `results/2026-11-29-c500-gpu0/` run was collected on GPU 0 with
driver 3.8.23 / MACA 3.0.1465.20261104; `summary.md` derives the calibrated
values from those CSVs.

## Modes

| mode | kernels | measures |
|---|---|---|
| `dep` | `k_dep` | one-accumulator FMKA chain, 8..256 iterations |
| `ind` | `k_ind<1..16>` | 1..16 independent FMKA chains (issue cadence) |
| `waves` | `k_wavestart<8>` | per-wave start offset + duration for 64..1024-thread blocks |
| `wavesreg` | `k_wavestart<1,8,32>` | 16-wave block with different register pressure (active-wave limit probe) |
| `share` | `k_share_scalar`, `k_share_lds` | per-wave duration for 1 vs 2 waves/PEU, scalar vs LDS |
| `scalar` | `k_scalar` | uniform scalar `s = s*3 + 1` chain |
| `mix` | `k_mixn<0..8>` | 8 FMKAs + 0/1/2/4/8 scalar chains per iteration |
| `alu` | `k_alu_mad`, `k_alu_xor`, `k_alu_mad8` | vector integer mad/xorshift chains and 8-way mad throughput |
| `lds` | `k_lds_bcast`, `k_lds_tp` | broadcast dependent chase; 8 independent loads |
| `bank` | `k_lds_bank` | 8 independent LDS loads per round for stride 0/1/2/4/8/16/32 (bank-conflict curve) |
| `gvm` | `k_gvm_bcast`, `k_gvm_tp` | dependent global chase (1MB/4MB/256MB); 8 independent loads |
| `coalesce` | `k_gvm_pattern` | 8 independent GVM loads per round; lane stride 1/2/32 at 1/8/32/104 blocks |
| `store` | `k_gvm_store` | 8 independent GVM stores per round; lane stride 1/2/32 at 1/104 blocks |
| `barrier` | `k_barrier` | `__syncthreads()` loop, 1..8 waves |
| `launch` | `k_empty` | per-block entry clock + duration (see clock-domain caveat) |

## Issue cadence bench (inline asm)

`issue_cadence_bench.cu` pins the instruction stream with volatile inline asm so
the compiler cannot rematerialize operands or reorder the measured stream. It
sweeps K independent accumulators (issue cadence) and K serial operators
(dependent interval) for each class:

    T(K) = issue_cycles * K + loop_control

| mode | kernels | measures |
|---|---|---|
| `valu` | `fma`, `fmka`, `fmac`, `mul`, `add`, `exp_fma` | vector ALU 4-cycle cadence; SFU→VALU dependency |
| `sfu` | `exp`, `log`, `sqrt`, `rcp`, `sin` | SFU/transcendental cadence (16) and dependent interval |
| `mma` | `f16`, `tf32`, `f32`, `i8`, `f64` | MTE3 issue cadence by input type (8/16/16/32/32) |

Output columns: `group,kind,chain,K,iters,rep,min,median,max`. The K sweep also
exposes the fixed loop-control cost (two scalar ops, `S_NOP`, branch + ~18-cycle
redirect); a one-operator loop therefore reports ~36 cycles even though the
operator itself issues on the 4-cycle grid.

## Issue-cadence fixtures

`fixture_issue_chain.cu` is the source for the three device-ELF fixtures used
by `CycleTimingTest.SfuAndMmaIssueCadenceMatchesC500`: the same eight-operator
body, selected with `-DKIND=0` (VALU), `1` (SFU exp) or `2` (f16 MMA).
Regenerate with:

```bash
mxcc -O2 -offload-arch=xcore1000 -DKIND=0 \
  -I examples/common -I"$CUDA_PATH/include" -I"$MACA_PATH/include/common" \
  -L"$MACA_PATH/lib" -lruntime_cu fixture_issue_chain.cu -o /tmp/valu_host
$MACA_PATH/mxgpu_llvm/bin/mxobjdump-open --extract-elf /tmp/valu_host
cp /tmp/valu_host.0.out tests/fixtures/xcore1000/valu_chain.device.elf
```

Use `-DKIND=1/2` and the `sfu_chain`/`mma_chain` names for the other two.
The model test compares class-to-class slope differences, so the shared loop
control cancels; the SFU fixture adds exactly `8 * (16 - 4) = 96` cycles per
iteration over the VALU fixture.

## Memory-class bench

`mem_class_bench.cu` removes the loop-control bias from the original LDS/GVM
modes. LDS uses an inline-asm block of eight back-to-back `lds_b32`
instructions with distinct destinations and immediate offsets; the dependent
variant is an eight-deep self-addressed chain. GVM uses volatile global loads
with 8/16 loads per iteration.

| mode | measures |
|---|---|
| `ldsmem` | LDS/BSM independent (8 vs 16 loads) and dependent (1 vs 8) intervals |
| `gvmmem` | GVM independent (8 vs 16 loads) and dependent (1 vs 8) intervals |
| `ldumem` | LDU dependent constant-memory chain (8 self-addressed loads) |

Results: `results/<label>/{ldsmem,gvmmem}.csv`. C500: **LDS issue/dependent
interval 4 cycles**; the clock64 `ind8` slope of 92/iteration is 8×(LDS 4 +
result add 4) + ~28 control. At 104 blocks, GVM loads are bandwidth-bound:
independent 152 cycles/load (the model's 158-cycle bandwidth cap matches),
dependent hot-address 176; cold-address microbench remains ~390.

`trace_mem_driver.cu` launches one 104-block wave per AP for `ldsind`,
`ldsdep`, `gvmind`, `gvmdep` or `ldudep` so cycle-trace-ng can capture
BSM/GVM Load/LDU tokens. C500 BSM tokens are 4 cycles apart for both the
independent and the dependent chain; GVM Load tokens are 152/176 cycles
apart; LDU dependent tokens are 44 cycles apart. Use the wrapper and
explicit token mask from `run_cycle_trace.sh`.

## Class-sharing bench

`class_share_bench.cu` launches 104 blocks with 256/512/768/1024 threads and
records per-wave clock64 durations for fma, exp, f16 MMA and LDS (8 independent
operators per iteration). Waves are placed round-robin over the 4 PEUs, so a
512-thread block has 2 waves/PEU. C500 per-wave cost at 2 waves/PEU: fma 1.53x,
exp 1.80x, f16 MMA 1.45-1.54x, LDS 1.47x. The model uses a +100% issue-cadence
step for vector/SFU/MMA and +50% for memory on the second wave.
Output: `results/<label>/classshare_{fma,exp,mma,lds}.csv`.

## vecadd volume calibration

`run_vecadd_volume_calibration.sh [label]` compiles `vecadd_volume_bench.cu`,
extracts its timed device ELF, runs the C500 matrix (4K..256K elements; per-size
grids 1..208), then runs the identical ELF in the cycle model
(`vecadd_volume_model.cpp`) and prints percentage differences via
`compare_vecadd_volume.py`. Artifacts:
`results/<label>/{vecadd_volume_hw.csv,vecadd_volume_model.csv,vecadd_volume_compare.csv,vecadd_volume.device.elf}`.

C500 vs model: single-block streaming slope 1.336 vs 2.004 cycles/element
(+50%, the GVM coalescing fit is conservative for a simple 2-load+store loop);
grid=208 is +89%..+140% because the model serializes two blocks per AP while
the hardware overlaps them. See `docs/cycle-model.md` section 7.7.

## vecadd root-cause ablation

`run_vecadd_ablation.sh [label]` runs `vecadd_volume_model` with flat-latency
and GVM coalescing/bandwidth overrides at grid=1/104/208 (n=262144) and writes
`results/<label>/vecadd_ablation.csv`. The ExecEngine exposes
`SetGlobalAccessModel()` for this. C500 vs model root causes: grid=1 is the
flat 390-cycle LDG latency (220 matches hardware within 0.2%); grid=104 is the
coalescing/bandwidth issue model (off gives -8.5%); grid=208 is multi-block/AP
serialization. See `docs/cycle-model.md` 7.8.

## GVM queue model

The GVM coalescing model uses a per-block MSHR-style token bucket:
`global_queue_depth_bytes` (2048 B burst) with refill = shared bandwidth /
active_blocks. Low-outstanding streaming pays only the coalescing base; a
saturated stream degenerates to the old `bytes * active / bandwidth` cap, so
the coalesce/store microbenchmarks are unchanged. The vecadd comparison shows
the high-occupancy deltas drop from +78% to +22% (grid=104).

## GVM outstanding knee

`gvm_outstanding_bench.cu` issues N independent cold broadcast loads per
iteration (all loads first, then `arrive gvmcnt(N-1..0)` consumption). C500 with
one 64-thread wave: per-iteration 414/431/469/527/664/931 cycles for N =
1/2/4/8/16/32, i.e. the outstanding knee is ~8 requests and each extra load
beyond it costs ~16.7 cycles. This matches the model's 2048 B = 8 x 256 B token
bucket burst. Multi-wave sharing and store-queue depth are not yet measured.

## Method and caveats

- Every timed region is bracketed by `clock64()`. The read pair itself measures
  4 ticks, which is the timer granularity; all values are multiples of 4.
- Kernels launch 104 blocks (one per AP on C500) with 64-thread waves unless
  stated otherwise. CSV `min/median/max` are over blocks for one launch; each
  mode repeats the launch and `summary.md` uses the minimum of the medians.
- **Clock domains are per AP.** Entries in `launch.csv` are only comparable
  within one AP; cross-block absolute entry clocks differ by ~1.8M ticks on
  C500. Wave start/duration comparisons in `waves.csv` use block 0 only, whose
  waves share one AP clock.
- The dependent-chain slopes include the loop's scalar control where it is on
  the critical path. `summary.md` separates marginal cadence (slope between
  accumulator counts) from dependent latency (one-accumulator slope).
- `mix` codegen matters: the compiler folds the four `s = s*3+1` steps into
  `s*81 + 40`, and rematerializes vector addends inside the loop for some
  variants. Check `mxcc -aop -S --device-obj` output before interpreting a
  single data point.
- Global-memory dependent latency is flat across 1MB/4MB/256MB (≈390 ticks);
  the current benchmark cannot distinguish L1/L2/DRAM hits. Treat the value as
  a flat C500 load-to-use latency, not as a cache hierarchy calibration.

## Trace note

The installed `cycle-trace-ng` 3.7.0 *can* capture instruction tokens on the
3.8.23 driver once the traced application runs in cycle-trace mode
(`MACA_EXT_FORCE_COMP_PERF_ENABLE=1`, `MACA_EXT_CYCLE_TRACE_MODE=1`,
`CYCLE_TRACE_MODE=1`). `run_cycle_trace.sh` injects those through a wrapper.
The tracer options must follow the target command, and an explicit
`--token-msk inst_type,inst_pc,arrival,wave_start,wave_end,time,timestamp` is
required (the default mask gave wave-only captures). The application must
launch enough blocks (>= 104) so the target AP has waves; `--target-peu` is a
wave-slot bitmap (1 = slot 0, 15 = all four).

Live captures of the fma/exp/MMA drivers show per-class event medians of
4 / 16 / 16 cycles with a 36-cycle loop-control gap every eight events
(`Transcendental Function` and `MTE3 MMA` are separate event classes). The
mcProfiler kit's ISU counters use the same split (`MTE_4CYCLES`,
`MTE_16CYCLES`, `MMA_16CYCLES`, `MMA_32CYCLES`). See
`docs/cycle-trace-investigation.md` for the recipe, the mcTracer workaround
and the evidence (no same-cycle multi-unit co-issue; 4-cycle token width).
