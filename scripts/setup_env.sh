#!/usr/bin/env bash
# =============================================================================
# setup_env.sh - 设置 gpu_model 项目本地工具环境变量
#
# 使用方式:
#   source scripts/setup_env.sh
# =============================================================================

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS_DIR="${PROJECT_DIR}/tools"

# cmake via pip
export PATH="${HOME}/.local/bin:${PATH}"

# 项目本地工具: ccache, mold
export PATH="${TOOLS_DIR}/conda/bin:${TOOLS_DIR}/mold-2.31.0-x86_64-linux/bin:${PATH}"

# ccache 依赖库
if [[ -d "${TOOLS_DIR}/conda/lib" ]]; then
    export LD_LIBRARY_PATH="${TOOLS_DIR}/conda/lib:${LD_LIBRARY_PATH:-}"
fi

# MACA/MetaX 工具链（mxcc、mc_runtime.h）由外部环境提供
if [[ -n "${MACA_PATH:-}" ]]; then
    echo "[setup_env] MACA_PATH: ${MACA_PATH}"
else
    echo "[setup_env] MACA_PATH 未设置；examples 的 mxcc 管线需要 MACA_PATH/CUDA_PATH"
fi

echo "[setup_env] 环境变量已更新"
echo "  tools: ${TOOLS_DIR}"
