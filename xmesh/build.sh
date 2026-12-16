#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

OS_NAME="$(uname -s)"
echo "[xmesh_v2 build] Host: $(hostname) Arch: $(uname -m) OS: ${OS_NAME}"
if ! command -v g++ >/dev/null 2>&1; then
  echo "ERROR: g++ not found in PATH" >&2
  exit 1
fi

if [ "${OS_NAME}" = "Linux" ] && [ ! -f /usr/include/infiniband/verbs.h ]; then
  echo "ERROR: /usr/include/infiniband/verbs.h not found (install libibverbs-dev / rdma-core-devel)" >&2
  exit 1
fi

make -j4 all
echo "[xmesh_v2 build] Running C++ graph proxy unit tests..."
make test_graph_proxy
echo "[xmesh_v2 build] Running xmesh_probe..."
"${SCRIPT_DIR}/xmesh_probe" || true
