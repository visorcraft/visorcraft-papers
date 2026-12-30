#!/usr/bin/env bash
# Download and verify the MongrelDB paper per-query raw results & summaries dataset
# (`mongreldb_paper_results_v1.tar.gz`, CC BY 4.0) from GitHub Release `paper-artifacts-v1`
# of `visorcraft/visorcraft-papers`.
#
# Usage:
#   ./download_results.sh [DEST_DIR]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUMS_FILE="${SCRIPT_DIR}/results_SHA256SUMS"
REPO="${VISORCRAFT_PAPERS_REPO:-visorcraft/visorcraft-papers}"
TAG="${PAPER_RELEASE_TAG:-paper-artifacts-v1}"
BASE_URL="${PAPER_RELEASE_BASE_URL:-https://github.com/${REPO}/releases/download/${TAG}}"
ARCHIVE="mongreldb_paper_results_v1.tar.gz"
DEST_DIR="${1:-${SCRIPT_DIR}/downloaded_results}"

if [[ ! -f "${SUMS_FILE}" ]]; then
  echo "error: missing ${SUMS_FILE}" >&2
  exit 1
fi

mkdir -p "${DEST_DIR}"
OUT_ARCHIVE="${DEST_DIR}/${ARCHIVE}"
if [[ -f "${OUT_ARCHIVE}" ]]; then
  echo "exists: ${OUT_ARCHIVE}"
else
  echo "downloading: ${BASE_URL}/${ARCHIVE}"
  curl -fL --retry 3 --retry-delay 2 -o "${OUT_ARCHIVE}" "${BASE_URL}/${ARCHIVE}"
fi

echo "verifying SHA-256 checksum..."
(cd "${DEST_DIR}" && sha256sum -c "${SUMS_FILE}")

echo "extracting: ${OUT_ARCHIVE} -> ${DEST_DIR}/mongreldb_paper_results_v1/"
tar -xzf "${OUT_ARCHIVE}" -C "${DEST_DIR}"
echo "DONE: verified and extracted MongrelDB paper results into ${DEST_DIR}/mongreldb_paper_results_v1"
