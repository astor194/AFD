#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "[xmesh build] Host: $(hostname) Arch: $(uname -m) OS: $(uname -s)"
if ! command -v g++ >/dev/null 2>&1; then
  echo "ERROR: g++ not found in PATH" >&2
  exit 1
fi
if [ ! -f /usr/include/infiniband/verbs.h ]; then
  echo "ERROR: /usr/include/infiniband/verbs.h not found (install libibverbs-dev / rdma-core-devel)" >&2
  exit 1
fi

CXX="${CXX:-g++}"
CXXFLAGS="${CXXFLAGS:--O3 -fPIC -std=c++17 -Wall -Wextra -Wno-missing-field-initializers}"

echo "[xmesh build] Compiling libxmesh_ibverbs.so ..."
${CXX} ${CXXFLAGS} -shared -o libxmesh_ibverbs.so xmesh_ibverbs.cpp -libverbs -lpthread

echo "[xmesh build] Compiling xmesh_probe ..."
${CXX} ${CXXFLAGS} -o xmesh_probe xmesh_probe.cpp -L. -lxmesh_ibverbs -Wl,-rpath,'$ORIGIN' -libverbs -lpthread

echo "[xmesh build] Built successfully:"
ls -lh "${SCRIPT_DIR}/libxmesh_ibverbs.so" "${SCRIPT_DIR}/xmesh_probe"
"${SCRIPT_DIR}/xmesh_probe" || true
