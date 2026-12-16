#!/usr/bin/env python3
"""
Lightweight TCP Control-Plane Coordinator & Handshake Client for xmesh_ibverbs.
Supports arbitrary M x A <-> N x F topologies (e.g., 1A<->1F, 4A<->4F, 16A<->7F).
Exchanges per-(peer, rail) RDMA QP metadata (LID, GID, QPN, PSN, rkey, recv_addr, mr_mode)
and provides synchronized barriers across all M + N ranks.
"""

import argparse
import json
import os
import selectors
import socket
import struct
import threading
import time
from typing import Any, Dict, List, Optional, Tuple


def get_coord_timeout_s(explicit: Optional[float] = None) -> float:
    if explicit is not None:
        return float(explicit)
    raw = os.environ.get("XMESH_COORD_TIMEOUT_S", "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return 600.0


def _send_msg(sock: socket.socket, obj: Dict[str, Any]) -> None:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    hdr = struct.pack("!I", len(raw))
    sock.sendall(hdr + raw)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed TCP connection during recv")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(sock: socket.socket) -> Dict[str, Any]:
    hdr = _recv_exact(sock, 4)
    (length,) = struct.unpack("!I", hdr)
    if length > 64 * 1024 * 1024:
        raise ValueError(f"message too large: {length}")
    raw = _recv_exact(sock, length)
    return json.loads(raw.decode("utf-8"))


class XMeshCoordinatorServer:
    """
    Threaded TCP coordinator supporting:
      1) REGISTER: wait for all M A-ranks + N F-ranks, then pair each (A[a], F[f]) rail endpoints.
      2) BARRIER: generic named barrier across all M + N ranks.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 29555,
        num_a: int = 1,
        num_f: int = 1,
    ) -> None:
        self.host = host
        self.port = port
        self.num_a = num_a
        self.num_f = num_f
        self.total_ranks = num_a + num_f

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._registered: Dict[Tuple[str, int], Dict[str, Any]] = {}
        self._barriers: Dict[str, Dict[str, Any]] = {}
        self._stop_event = threading.Event()
        self._server_sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._bound_port: int = port

    @property
    def bound_port(self) -> int:
        return self._bound_port

    def start(self, daemon: bool = True) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((self.host, self.port))
            srv.listen(max(64, self.total_ranks * 4))
            srv.settimeout(0.5)
        except Exception:
            srv.close()
            raise
        self._server_sock = srv
        self._bound_port = srv.getsockname()[1]

        t = threading.Thread(target=self._serve_loop, name="xmesh-coord", daemon=daemon)
        self._thread = t
        t.start()
        return self._bound_port

    def stop(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._server_sock is not None:
            # Wake up accept() immediately across macOS & Linux without leaking socket FD
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as wake:
                    wake.settimeout(0.2)
                    wake.connect(("127.0.0.1", self._bound_port))
            except OSError:
                pass
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _serve_loop(self) -> None:
        assert self._server_sock is not None
        while not self._stop_event.is_set():
            try:
                conn, addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            if self._stop_event.is_set():
                try:
                    conn.close()
                except OSError:
                    pass
                break
            t = threading.Thread(
                target=self._handle_client,
                args=(conn, addr),
                daemon=True,
            )
            t.start()

    def _handle_client(self, conn: socket.socket, addr: Tuple[str, int]) -> None:
        try:
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        except OSError:
            pass
        conn.settimeout(get_coord_timeout_s())
        try:
            while not self._stop_event.is_set():
                try:
                    msg = _recv_msg(conn)
                except (ConnectionError, socket.timeout):
                    break
                cmd = msg.get("cmd")
                if cmd == "REGISTER":
                    resp = self._handle_register(msg)
                    _send_msg(conn, resp)
                elif cmd == "BARRIER":
                    resp = self._handle_barrier(msg)
                    _send_msg(conn, resp)
                elif cmd == "PING":
                    _send_msg(conn, {"status": "OK", "num_a": self.num_a, "num_f": self.num_f})
                else:
                    _send_msg(conn, {"status": "ERR", "error": f"unknown cmd {cmd}"})
                    break
        except Exception as exc:
            try:
                _send_msg(conn, {"status": "ERR", "error": str(exc)})
            except Exception:
                pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _handle_register(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        role = msg["role"]
        role_rank = int(msg["role_rank"])
        if role not in ("A", "F"):
            raise ValueError(f"invalid role: {role}")
        max_rank = self.num_a if role == "A" else self.num_f
        if role_rank < 0 or role_rank >= max_rank:
            raise ValueError(f"role_rank {role_rank} out of bounds for role {role} (max {max_rank})")

        with self._cond:
            self._registered[(role, role_rank)] = msg
            self._cond.notify_all()
            while len(self._registered) < self.total_ranks and not self._stop_event.is_set():
                self._cond.wait(timeout=0.5)
            if self._stop_event.is_set():
                return {"status": "ERR", "error": "coordinator stopped"}

            # Pair endpoints for this rank
            if role == "A":
                # A[a] connects to F[0..num_f-1]; F[f] put A[a]'s slice at index a
                num_rails = int(msg["num_rails"])
                remote_eps: List[Dict[str, Any]] = []
                peer_mr_modes: List[int] = []
                for f in range(self.num_f):
                    f_msg = self._registered[("F", f)]
                    f_eps = f_msg["endpoints"]
                    f_rails = int(f_msg["num_rails"])
                    if f_rails != num_rails:
                        raise ValueError(f"rail count mismatch A={num_rails} vs F={f_rails}")
                    start = role_rank * num_rails
                    remote_eps.extend(f_eps[start : start + num_rails])
                    peer_mr_modes.append(int(f_msg["mr_mode"]))
            else:
                # F[f] connects to A[0..num_a-1]; A[a] put F[f]'s slice at index f
                num_rails = int(msg["num_rails"])
                remote_eps = []
                peer_mr_modes = []
                for a in range(self.num_a):
                    a_msg = self._registered[("A", a)]
                    a_eps = a_msg["endpoints"]
                    a_rails = int(a_msg["num_rails"])
                    if a_rails != num_rails:
                        raise ValueError(f"rail count mismatch F={num_rails} vs A={a_rails}")
                    start = role_rank * num_rails
                    remote_eps.extend(a_eps[start : start + num_rails])
                    peer_mr_modes.append(int(a_msg["mr_mode"]))

            return {
                "status": "OK",
                "num_a": self.num_a,
                "num_f": self.num_f,
                "remote_endpoints": remote_eps,
                "peer_mr_modes": peer_mr_modes,
            }

    def _handle_barrier(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        tag = str(msg.get("tag", "default"))
        key = (str(msg["role"]), int(msg["role_rank"]))
        with self._cond:
            state = self._barriers.setdefault(tag, {"gen": 0, "arrived": set()})
            my_gen = state["gen"]
            state["arrived"].add(key)
            if len(state["arrived"]) >= self.total_ranks:
                state["arrived"].clear()
                state["gen"] = my_gen + 1
                self._cond.notify_all()
                return {"status": "OK", "tag": tag, "gen": my_gen}
            while state["gen"] == my_gen and not self._stop_event.is_set():
                self._cond.wait(timeout=0.5)
            if self._stop_event.is_set():
                return {"status": "ERR", "error": "coordinator stopped"}
            return {"status": "OK", "tag": tag, "gen": my_gen}


class XMeshCoordClient:
    """Persistent or retry-capable TCP client to XMeshCoordinatorServer."""

    def __init__(self, host: str, port: int, role: str, role_rank: int, timeout_s: Optional[float] = None) -> None:
        self.host = host
        self.port = port
        self.role = role
        self.role_rank = role_rank
        self.timeout_s = get_coord_timeout_s(timeout_s)
        self._sock: Optional[socket.socket] = None

    def connect(self) -> None:
        if self._sock is not None:
            return
        deadline = time.monotonic() + self.timeout_s
        last_err: Optional[Exception] = None
        while time.monotonic() < deadline:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(min(5.0, max(0.5, deadline - time.monotonic())))
            try:
                s.connect((self.host, self.port))
                try:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                except OSError:
                    pass
                s.settimeout(self.timeout_s)
                self._sock = s
                return
            except OSError as exc:
                last_err = exc
                s.close()
                time.sleep(0.1)
        raise TimeoutError(f"failed to connect to coordinator {self.host}:{self.port}: {last_err}")

    def register_and_exchange(
        self,
        num_a: int,
        num_f: int,
        num_rails: int,
        mr_mode: int,
        local_endpoints: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        self.connect()
        assert self._sock is not None
        _send_msg(
            self._sock,
            {
                "cmd": "REGISTER",
                "role": self.role,
                "role_rank": self.role_rank,
                "num_a": num_a,
                "num_f": num_f,
                "num_rails": num_rails,
                "mr_mode": mr_mode,
                "endpoints": local_endpoints,
            },
        )
        resp = _recv_msg(self._sock)
        if resp.get("status") != "OK":
            raise RuntimeError(f"coordinator REGISTER error: {resp}")
        return resp

    def barrier(self, tag: str = "rts_ready") -> None:
        self.connect()
        assert self._sock is not None
        _send_msg(
            self._sock,
            {
                "cmd": "BARRIER",
                "role": self.role,
                "role_rank": self.role_rank,
                "tag": tag,
            },
        )
        resp = _recv_msg(self._sock)
        if resp.get("status") != "OK":
            raise RuntimeError(f"coordinator BARRIER({tag}) error: {resp}")

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


def main() -> None:
    parser = argparse.ArgumentParser(description="xmesh_ibverbs standalone TCP coordinator")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=29555)
    parser.add_argument("--num-a", type=int, required=True)
    parser.add_argument("--num-f", type=int, required=True)
    args = parser.parse_args()

    srv = XMeshCoordinatorServer(host=args.host, port=args.port, num_a=args.num_a, num_f=args.num_f)
    port = srv.start(daemon=False)
    print(f"[xmesh_coord] listening on {args.host}:{port} for {args.num_a}A <-> {args.num_f}F", flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        srv.stop()


if __name__ == "__main__":
    main()
