# Cycle Design Report

This report compares one mixed-memory kernel under multiple hardware configurations.

## Workload

- grid_dim_x: 320
- block_dim_x: 256
- shared_memory_bytes per block: 49152
- kernel includes global load, waitcnt, shared store/load, barrier, and global store

## Summary Table

| variant | AP | SMEM/MP | DRAM | resident blocks | total cycles | delta vs baseline | speedup | IPC | active util | dominant stall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 104 | 65536 | 40 | 1 | 792 | 0 | 1.000 | 35.556 | 0.909 | waitcnt |
| dram_fast | 104 | 65536 | 12 | 1 | 624 | -168 | 1.269 | 42.105 | 0.974 | waitcnt |
| ap_128 | 128 | 65536 | 40 | 1 | 612 | -180 | 1.294 | 47.407 | 0.882 | waitcnt |
| smem_128 | 104 | 131072 | 40 | 2 | 630 | -162 | 1.257 | 45.878 | 0.886 | waitcnt |
| smem_192 | 104 | 196608 | 40 | 4 | 508 | -284 | 1.559 | 55.054 | 0.915 | resource |

## Stall Breakdown

| variant | waitcnt | barrier | resource | dependency | switch-away | dominant stall |
|---|---:|---:|---:|---:|---:|---|
| baseline | 144 | 0 | 0 | 0 | 0 | waitcnt |
| dram_fast | 32 | 0 | 0 | 0 | 0 | waitcnt |
| ap_128 | 108 | 0 | 0 | 0 | 0 | waitcnt |
| smem_128 | 74 | 0 | 66 | 0 | 4 | waitcnt |
| smem_192 | 17 | 0 | 77 | 0 | 2 | resource |

## Takeaways

- baseline: 792 cycles
- best config: smem_192 (508 cycles)
- AP increase from 104 to 128 lowers cycle count by 180 cycles.
- 64K -> 128K shared memory doubles expected resident blocks from 1 to 2; 192K reaches 4 with the current per-AP limit.
- DRAM latency reduction helps, but the mixed kernel still shows waitcnt pressure until higher residency exposes resource pressure.
- When dominant stall flips to resource, adding more APs stops being the first lever; inspect issue/front-end/resource pressure next.

## Design Guidance

- baseline: 0 cycles vs baseline, speedup 1.000x, dominant stall waitcnt.
- dram_fast: 168 cycles vs baseline, speedup 1.269x, dominant stall waitcnt.
- ap_128: 180 cycles vs baseline, speedup 1.294x, dominant stall waitcnt.
- smem_128: 162 cycles vs baseline, speedup 1.257x, dominant stall waitcnt.
- smem_192: 284 cycles vs baseline, speedup 1.559x, dominant stall resource.

## Timeline Artifacts

- baseline: /home/compiler_gfx/gpu_model/baseline/trace.txt
  - /home/compiler_gfx/gpu_model/baseline/trace.jsonl
  - /home/compiler_gfx/gpu_model/baseline/timeline.perfetto.json
  - /home/compiler_gfx/gpu_model/baseline/launch_summary.txt
- dram_fast: /home/compiler_gfx/gpu_model/dram_fast/trace.txt
  - /home/compiler_gfx/gpu_model/dram_fast/trace.jsonl
  - /home/compiler_gfx/gpu_model/dram_fast/timeline.perfetto.json
  - /home/compiler_gfx/gpu_model/dram_fast/launch_summary.txt
- ap_128: /home/compiler_gfx/gpu_model/ap_128/trace.txt
  - /home/compiler_gfx/gpu_model/ap_128/trace.jsonl
  - /home/compiler_gfx/gpu_model/ap_128/timeline.perfetto.json
  - /home/compiler_gfx/gpu_model/ap_128/launch_summary.txt
- smem_128: /home/compiler_gfx/gpu_model/smem_128/trace.txt
  - /home/compiler_gfx/gpu_model/smem_128/trace.jsonl
  - /home/compiler_gfx/gpu_model/smem_128/timeline.perfetto.json
  - /home/compiler_gfx/gpu_model/smem_128/launch_summary.txt
- smem_192: /home/compiler_gfx/gpu_model/smem_192/trace.txt
  - /home/compiler_gfx/gpu_model/smem_192/trace.jsonl
  - /home/compiler_gfx/gpu_model/smem_192/timeline.perfetto.json
  - /home/compiler_gfx/gpu_model/smem_192/launch_summary.txt
