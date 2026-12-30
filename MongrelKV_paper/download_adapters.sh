#!/usr/bin/env bash
# Download and verify Mindfall / MongrelKV paper release archives
# (13 LoRA adapters + mindfall_p2_retriever) from GitHub Release
# `paper-artifacts-v1` of `visorcraft/visorcraft-papers`.
#
# Usage:
#   ./download_adapters.sh [DEST_DIR] [ARCHIVE_NAME ...]
#
# Examples:
#   ./download_adapters.sh ./adapters                 # download all 14 archives (13 adapters + p2 retriever)
#   ./download_adapters.sh ./adapters bolt_v8_180 bolt_student_80 mindfall_p2_retriever
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUMS_FILE="${SCRIPT_DIR}/adapters_SHA256SUMS"
REPO="${VISORCRAFT_PAPERS_REPO:-visorcraft/visorcraft-papers}"
TAG="${PAPER_RELEASE_TAG:-paper-artifacts-v1}"
BASE_URL="${PAPER_RELEASE_BASE_URL:-https://github.com/${REPO}/releases/download/${TAG}}"

DEST_DIR="${1:-${SCRIPT_DIR}/adapters}"
shift || true

if [[ ! -f "${SUMS_FILE}" ]]; then
  echo "error: missing ${SUMS_FILE}" >&2
  exit 1
fi

mkdir -p "${DEST_DIR}/archives"

declare -a REQUESTED=("$@")
declare -a SELECTED=()

while IFS= read -r line; do
  [[ -z "${line}" ]] && continue
  sha="${line%% *}"
  archive="${line##* }"
  name="${archive%.tar.gz}"
  if [[ ${#REQUESTED[@]} -eq 0 ]]; then
    SELECTED+=("${sha}  ${archive}")
  else
    for req in "${REQUESTED[@]}"; do
      if [[ "${req}" == "${name}" || "${req}" == "${archive}" ]]; then
        SELECTED+=("${sha}  ${archive}")
        break
      fi
    done
  fi
done < "${SUMS_FILE}"

if [[ ${#SELECTED[@]} -eq 0 ]]; then
  echo "error: no matching adapter names in ${SUMS_FILE}" >&2
  exit 1
fi

TMP_SUMS="$(mktemp)"
trap 'rm -f "${TMP_SUMS}"' EXIT
printf '%s\n' "${SELECTED[@]}" > "${TMP_SUMS}"

for entry in "${SELECTED[@]}"; do
  archive="${entry##* }"
  out="${DEST_DIR}/archives/${archive}"
  url="${BASE_URL}/${archive}"
  if [[ -f "${out}" ]]; then
    echo "exists: ${out}"
  else
    echo "downloading: ${url}"
    curl -fL --retry 3 --retry-delay 2 -o "${out}" "${url}"
  fi
done

echo "verifying SHA-256 checksums..."
(cd "${DEST_DIR}/archives" && sha256sum -c "${TMP_SUMS}")

for entry in "${SELECTED[@]}"; do
  archive="${entry##* }"
  name="${archive%.tar.gz}"
  echo "extracting: ${archive} -> ${DEST_DIR}/${name}/"
  tar -xzf "${DEST_DIR}/archives/${archive}" -C "${DEST_DIR}"
done

echo "DONE: verified and extracted ${#SELECTED[@]} adapter(s) into ${DEST_DIR}"
