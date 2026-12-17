#!/usr/bin/env bash
set -euo pipefail

# Installs (or uninstalls) the XDG desktop entry, icon, and ~/.local/bin launcher
# for llm-bench-dashboard on Linux. Contains zero hardcoded user/machine paths.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_ID="llm-bench-dashboard"
BIN_DIR="${HOME}/.local/bin"
APPS_DIR="${HOME}/.local/share/applications"
ICON_BASE="${HOME}/.local/share/icons/hicolor"
SVG_SRC="${REPO_ROOT}/assets/icons/${APP_ID}.svg"
PNG_SRC="${REPO_ROOT}/assets/icons/${APP_ID}.png"
RELEASE_BIN="${REPO_ROOT}/target/release/${APP_ID}"
CLI_BIN="${REPO_ROOT}/target/release/llm-bench"
DESKTOP_FILE="${APPS_DIR}/${APP_ID}.desktop"
WRAPPER_BIN="${BIN_DIR}/${APP_ID}"
CLI_LINK="${BIN_DIR}/llm-bench"

DO_BUILD=0
DO_UNINSTALL=0
for arg in "$@"; do
    case "$arg" in
        --build) DO_BUILD=1 ;;
        --uninstall) DO_UNINSTALL=1 ;;
        -h|--help)
            echo "Usage: $0 [--build] [--uninstall]"
            echo "  --build      Run 'cargo build --release --bin llm-bench-dashboard --bin llm-bench' first"
            echo "  --uninstall  Remove the installed desktop entry, icons, and ~/.local/bin wrapper"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

refresh_caches() {
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database "${APPS_DIR}" >/dev/null 2>&1 || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
        gtk-update-icon-cache -f -t "${ICON_BASE}" >/dev/null 2>&1 || true
    fi
}

if [[ "${DO_UNINSTALL}" -eq 1 ]]; then
    rm -f "${DESKTOP_FILE}" \
          "${WRAPPER_BIN}" \
          "${ICON_BASE}/scalable/apps/${APP_ID}.svg" \
          "${ICON_BASE}/256x256/apps/${APP_ID}.png"
    if [[ -L "${CLI_LINK}" ]]; then
        rm -f "${CLI_LINK}"
    fi
    refresh_caches
    echo "Uninstalled ${APP_ID} desktop entry and icons."
    exit 0
fi

if [[ "${DO_BUILD}" -eq 1 ]] || [[ ! -x "${RELEASE_BIN}" ]]; then
    echo "Building release binaries..."
    (cd "${REPO_ROOT}" && cargo build --release --bin "${APP_ID}" --bin llm-bench)
fi

if [[ ! -f "${SVG_SRC}" ]] || [[ ! -f "${PNG_SRC}" ]]; then
    echo "Error: Icon assets missing under ${REPO_ROOT}/assets/icons/" >&2
    exit 1
fi

mkdir -p "${BIN_DIR}" "${APPS_DIR}" "${ICON_BASE}/scalable/apps" "${ICON_BASE}/256x256/apps"

install -m 0644 "${SVG_SRC}" "${ICON_BASE}/scalable/apps/${APP_ID}.svg"
install -m 0644 "${PNG_SRC}" "${ICON_BASE}/256x256/apps/${APP_ID}.png"

cat > "${WRAPPER_BIN}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="${REPO_ROOT}"
BIN="\${REPO_ROOT}/target/release/${APP_ID}"
if [[ ! -x "\${BIN}" ]]; then
    echo "llm-bench-dashboard binary not found at \${BIN}. Build it with: cargo build --release --bin ${APP_ID}" >&2
    exit 1
fi
has_data_dir=0
for a in "\$@"; do
    if [[ "\$a" == "--data-dir" ]] || [[ "\$a" == --data-dir=* ]]; then
        has_data_dir=1
        break
    fi
done
if [[ "\${has_data_dir}" -eq 0 ]] && [[ -z "\${LLM_BENCH_DATA_DIR:-}" ]]; then
    exec "\${BIN}" --data-dir "\${REPO_ROOT}/benchmark-outputs" "\$@"
else
    exec "\${BIN}" "\$@"
fi
EOF
chmod 0755 "${WRAPPER_BIN}"

if [[ -x "${CLI_BIN}" ]] && [[ ! -e "${CLI_LINK}" || -L "${CLI_LINK}" ]]; then
    ln -sf "${CLI_BIN}" "${CLI_LINK}"
fi

cat > "${DESKTOP_FILE}" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=LLM Bench Dashboard
GenericName=Local LLM Benchmark Suite
Comment=Configure, run, and monitor local LLM & coding-agent benchmarks (Ollama, llama.cpp, GPU telemetry)
Exec=${WRAPPER_BIN}
Path=${REPO_ROOT}
Icon=${ICON_BASE}/256x256/apps/${APP_ID}.png
Terminal=false
Categories=System;Monitor;
Keywords=llm;benchmark;ollama;llama;llamacpp;gpu;ai;
StartupNotify=true
StartupWMClass=${APP_ID}
EOF
chmod 0644 "${DESKTOP_FILE}"

refresh_caches

echo "Installed desktop entry: ${DESKTOP_FILE}"
echo "Installed launcher:      ${WRAPPER_BIN}"
echo "Installed icons:         ${ICON_BASE}/{scalable,256x256}/apps/${APP_ID}.{svg,png}"
if command -v desktop-file-validate >/dev/null 2>&1; then
    desktop-file-validate "${DESKTOP_FILE}" && echo "desktop-file-validate: OK"
fi
