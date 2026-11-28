#!/usr/bin/env bash
# =============================================================================
# install_deps.sh - 一键安装 gpu_model 项目本地依赖工具
#
# 依赖内容：
#   - cmake          : pip install -> ~/.local/bin/
#   - ccache        : conda-forge -> tools/conda/
#   - mold          : GitHub releases 预编译 (可选) -> tools/mold/
#
# 所有工具安装到项目 tools/ 目录下。
#
# 使用方式：
#   ./scripts/install_deps.sh
#   source scripts/setup_env.sh
# =============================================================================

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS_DIR="${PROJECT_DIR}/tools"
CONDA_CCACHE="${TOOLS_DIR}/conda"

# -----------------------------------------------------------------------------
# 辅助函数
# -----------------------------------------------------------------------------
log_info()  { echo "[install_deps] INFO: $*"; }
log_warn()  { echo "[install_deps] WARN: $*" >&2; }
log_error() { echo "[install_deps] ERROR: $*" >&2; }

check_command() { command -v "$1" &>/dev/null; }

# -----------------------------------------------------------------------------
# 1. cmake (pip package -> ~/.local/bin/)
# -----------------------------------------------------------------------------
install_cmake() {
    log_info "检查 cmake ..."
    local cmake_bin="${HOME}/.local/bin/cmake"
    if [[ -x "${cmake_bin}" ]]; then
        log_info "cmake 已安装: ${cmake_bin} ($("${cmake_bin}" --version | head -1))"
        return 0
    fi
    log_info "安装 cmake (pip install --user cmake) ..."
    pip install --user cmake
    if [[ -x "${cmake_bin}" ]]; then
        log_info "cmake 安装成功"
    else
        log_error "cmake 安装失败"; return 1
    fi
}

# -----------------------------------------------------------------------------
# 2. ccache (conda-forge -> tools/conda/)
# -----------------------------------------------------------------------------
install_ccache() {
    log_info "检查 ccache ..."
    local bin="${CONDA_CCACHE}/bin/ccache"
    if [[ -x "${bin}" ]] && LD_LIBRARY_PATH="${CONDA_CCACHE}/lib:${LD_LIBRARY_PATH:-}" "${bin}" --version &>/dev/null; then
        log_info "ccache 已安装: ${bin}"
        return 0
    fi
    if ! check_command conda; then
        log_error "conda 未找到，请先安装 miniconda3"; return 1
    fi
    log_info "安装 ccache -> ${CONDA_CCACHE} ..."
    conda create -y -p "${CONDA_CCACHE}" ccache
    [[ -x "${bin}" ]] && log_info "ccache 安装成功" || { log_error "ccache 安装失败"; return 1; }
}

# -----------------------------------------------------------------------------
# 5. mold (可选, GitHub releases -> tools/mold/)
# -----------------------------------------------------------------------------
install_mold() {
    log_info "检查 mold ..."
    if [[ -x "${TOOLS_DIR}/mold/bin/mold" ]]; then
        log_info "mold 已安装"; return 0
    fi
    local version="2.31.0"
    local url="https://github.com/rui314/mold/releases/download/v${version}/mold-${version}-x86_64-linux.tar.gz"
    local archive="${TOOLS_DIR}/mold.tar.gz"
    log_info "下载 mold ${version} ..."
    if curl -fSL --connect-timeout 30 --max-time 300 "${url}" -o "${archive}" 2>/dev/null; then
        tar -xzf "${archive}" -C "${TOOLS_DIR}"
        rm -f "${archive}"
        log_info "mold 安装成功"
    else
        log_warn "mold 下载失败 (网络问题)，cmake 会回退到系统 ld"
        rm -f "${archive}"
    fi
}

# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# 主流程
# -----------------------------------------------------------------------------
main() {
    log_info "========================================"
    log_info "gpu_model 本地依赖安装脚本"
    log_info "项目目录: ${PROJECT_DIR}"
    log_info "工具目录: ${TOOLS_DIR}"
    log_info "========================================"

    mkdir -p "${TOOLS_DIR}"

    install_cmake
    install_ccache
    install_mold

    log_info ""
    log_info "========================================"
    log_info "安装完成！"
    log_info "========================================"
    log_info ""
    log_info "  source scripts/setup_env.sh"
    log_info ""
    log_info "工具目录:"
    log_info "  tools/conda/    ccache"
    log_info "  tools/mold/     mold linker (可选)"
    log_info ""
}

main "$@"
