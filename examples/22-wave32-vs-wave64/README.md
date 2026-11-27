# 22-wave32-vs-wave64

Wave32 vs Wave64 occupancy comparison framework.

## Purpose

Runs the same kernel profiles against wave32 (RDNA) and wave64 (GCN/CDNA and MetaX C500) architecture configs to evaluate how wave size affects occupancy, resource utilization, and scheduling behavior.

## Kernel Profiles

| Profile | VGPR | SGPR | SMEM | Block | Description |
|---|---|---|---|---|---|
| light_compute |16 |16 |0 |256 | Low register pressure |
| medium_compute |48 |24 |4K |256 | Moderate registers + small SMEM |
| heavy_vgpr |128 |32 |0 |256 | High VGPR pressure |
| heavy_sgpr |16 |128 |0 |256 | High SGPR pressure |
| shared_heavy |32 |16 |32K |256 | Large shared memory |
| matmul_mma |64+64 |32 |16K |256 | Matrix multiply with AGPR |
| small_block |32 |16 |0 |64 | Small block size |
| large_block |32 |16 |8K |1024 | Large block size |
| divergent_branch |24 |16 |0 |256 | High divergence |
| latency_bound |16 |16 |0 |256 | Memory latency bound |

## Architecture Configs

| Label | Wave | Config | Description |
|---|---|---|---|
| wave64:xcore1000 |64 | xcore1000 | MetaX C500 (104 APs,8 waves/PEU) |
| wave64:gfx90a |64 | gfx90a | CDNA2 MI250X (112 APs,10 waves/PEU) |
| wave32:gfx1100 |32 | gfx1100 | RDNA3 RX7900 (96 APs,16 waves/PEU) |
| wave32:gfx1201 |32 | gfx1201 | RDNA4 RX9070 (64 APs,16 waves/PEU) |

## Usage

```bash
# Build
cmake --build --preset dev-fast --target gpu_model_wave32_vs_wave64_demo

# Run (text table)
./build-ninja/gpu_model_wave32_vs_wave64_demo

# Run (JSON for programmatic analysis)
./build-ninja/gpu_model_wave32_vs_wave64_demo --json

# Or use the run script
./examples/22-wave32-vs-wave64/run.sh
```

## Key Findings

1. **Wave32 doubles waves/block**: Block=256 →4 waves (w64) vs8 waves (w32)
2. **Small blocks benefit most**: Occupancy25%→50% for block=64
3. **SGPR limits can interact badly**: When SGPR limits waves to6, wave32's8 waves/block means0 blocks fit (6/8=0)
4. **Private memory twice as constraining**: Same per-thread budget, twice the waves competing
5. **VGPR pressure scales linearly**: Occupancy same when VGPR pool scales proportionally
