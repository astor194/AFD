# SPDX-License-Identifier: Apache-2.0
"""Runtime patch for dfkv_vllm 2.52.1 on vLLM 0.34.0 when dcp_size == 1.

In vLLM 0.34.0, get_dcp_group().ranks returns a single-rank tuple (tp_rank,)
when dcp_size == 1 instead of None or all TP ranks. dfkv_vllm.worker passes
that 1-tuple to _dcp_group_rank() while iterating all candidate TP ranks,
raising `RuntimeError: global rank 1 is absent from DCP group (0,)`.
"""
from __future__ import annotations

import dfkv_vllm.worker as _dfkv_worker

_ORIG_DCP_GROUP_RANK = _dfkv_worker._dcp_group_rank


def _patched_dcp_group_rank(global_rank: int, dcp_size: int, group_ranks):
    if dcp_size <= 1:
        return 0
    return _ORIG_DCP_GROUP_RANK(global_rank, dcp_size, group_ranks)


_dfkv_worker._dcp_group_rank = _patched_dcp_group_rank

from dfkv_vllm.connector import DfkvStoreConnector  # noqa: E402, F401

__all__ = ["DfkvStoreConnector"]
