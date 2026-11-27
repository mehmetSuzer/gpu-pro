#!/usr/bin/env bash
#
# Downloads test scenes from the Khronos glTF-Sample-Assets repository.
# The scenes are too large to keep in git, so every team member downloads them with this script.
#
# Usage:
#   scripts/download_assets.sh                 # downloads the default scenes (Sponza)
#   scripts/download_assets.sh Sponza Box ...  # downloads the given models (names as in glTF-Sample-Assets/Models)
#   scripts/download_assets.sh --list          # lists the default scenes
#   scripts/download_assets.sh --force ...     # downloads again even if the files already exist
#
# Files are stored in <repo>/models/<Model>/ (ignored by git). Set GPU_PRO_MODELS_DIR to use another directory.
# Run the engine with:  build/gpu-pro models/Sponza/Sponza.gltf

set -euo pipefail

# Pinned revision of glTF-Sample-Assets, so that everyone benchmarks exactly the same data.
REVISION="e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea"
BASE_URL="https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/${REVISION}/Models"

DEFAULT_MODELS=(Sponza)

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${GPU_PRO_MODELS_DIR:-${REPO_DIR}/models}"

force=0
models=()
for argument in "$@"; do
    case "${argument}" in
        --force) force=1 ;;
        --list)  printf '%s\n' "${DEFAULT_MODELS[@]}"; exit 0 ;;
        -h|--help) sed -n '3,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "unknown option: ${argument}" >&2; exit 1 ;;
        *) models+=("${argument}") ;;
    esac
done
if [ ${#models[@]} -eq 0 ]; then
    models=("${DEFAULT_MODELS[@]}")
fi

for tool in curl python3; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "error: ${tool} is required" >&2
        exit 1
    fi
done

# Downloads one file unless it already exists. Writes to a temporary file first so an interrupted
# download never leaves a truncated file behind.
download() {
    local url="$1"
    local destination="$2"

    if [ "${force}" -eq 0 ] && [ -s "${destination}" ]; then
        return 0
    fi

    mkdir -p "$(dirname "${destination}")"
    if ! curl --fail --silent --show-error --location --retry 3 --output "${destination}.part" "${url}"; then
        rm -f "${destination}.part"
        echo "error: failed to download ${url}" >&2
        return 1
    fi
    mv "${destination}.part" "${destination}"
}

# Prints the external files (buffers and images) a .gltf file refers to, one per line, percent-decoded.
list_dependencies() {
    python3 -I - "$1" <<'PYTHON'
import json, sys, urllib.parse
with open(sys.argv[1], encoding="utf-8") as file:
    gltf = json.load(file)
for entry in gltf.get("buffers", []) + gltf.get("images", []):
    uri = entry.get("uri")
    if uri and not uri.startswith("data:"):
        print(urllib.parse.unquote(uri))
PYTHON
}

failed=0
for model in "${models[@]}"; do
    model_dir="${MODELS_DIR}/${model}"
    model_url="${BASE_URL}/${model}/glTF"
    gltf_file="${model_dir}/${model}.gltf"

    echo "==> ${model}"
    if ! download "${model_url}/${model}.gltf" "${gltf_file}"; then
        echo "    ${model} not found (model names are case-sensitive, see https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models)" >&2
        failed=1
        continue
    fi

    mapfile -t dependencies < <(list_dependencies "${gltf_file}")
    count=0
    for dependency in "${dependencies[@]}"; do
        # Refuse paths that would escape the model directory.
        case "${dependency}" in
            /*|*..*) echo "    skipping suspicious path ${dependency}" >&2; failed=1; continue ;;
        esac
        encoded="$(python3 -I -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1]))' "${dependency}")"
        if download "${model_url}/${encoded}" "${model_dir}/${dependency}"; then
            count=$((count + 1))
            if [ -t 1 ]; then
                printf '\r    %d/%d files' "${count}" "${#dependencies[@]}"
            fi
        else
            failed=1
        fi
    done
    [ -t 1 ] && printf '\r'
    printf '    %d/%d files, %s in %s\n' "${count}" "${#dependencies[@]}" "$(du -sh "${model_dir}" | cut -f1)" "${model_dir}"
done

if [ "${failed}" -ne 0 ]; then
    echo "some files could not be downloaded" >&2
    exit 1
fi
echo "done"
