"""
tracker.py
==========
Central TCP Tracker Server for the P2P File Sharing System.

Maintains an in-memory dictionary of file swarms and active peers.
Responds to ANNOUNCE and GET_PEERS JSON messages over TCP binary frames.
Runs a background sweeper thread to evict stale peers based on a TTL window.

Protocol
────────
Framing: Uses protocol.py framing ([4-byte len][1-byte type][JSON payload])
Message Types:
  - ANNOUNCE (0x10) -> ANNOUNCE_RESP (0x11)
  - GET_PEERS (0x12) -> GET_PEERS_RESP (0x13)

Registry Structure (Thread-safe)
────────────────────────────────
{
    "<info_hash>": {
        "<peer_id>": {
            "peer_id":   "127.0.0.1:6000",
            "ip":        "127.0.0.1",
            "port":      6000,
            "bitfield":  "ff80...",       # hex string (optional/empty)
            "last_seen": 1700000000.0     # time.time()
        }
    }
}
"""

import argparse
import logging
import socket
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import protocol

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Default Constants
# ---------------------------------------------------------------------------

DEFAULT_TRACKER_HOST    = "0.0.0.0"
DEFAULT_TRACKER_PORT    = 6881
DEFAULT_PEER_TTL_SECS   = 30.0    # Evict peers inactive for > 30s
DEFAULT_SWEEP_INTERVAL  = 5.0     # Sweeper checks every 5s
DEFAULT_ANNOUNCE_INTERVAL = 15    # Suggest peers re-announce every 15s


# ---------------------------------------------------------------------------
# TrackerServer
# ---------------------------------------------------------------------------


class TrackerServer:
    """
    Central TCP server tracking peer swarms.

    Parameters
    ----------
    host : str
        IP address to bind the tracker to (e.g. "0.0.0.0" or "127.0.0.1").
    port : int
        TCP port to listen on.
    ttl_seconds : float
        Max seconds since last announce before a peer is evicted as stale.
    sweep_interval : float
        Interval in seconds between background stale-peer sweeps.
    announce_interval : int
        Announce interval (in seconds) returned to peers in ANNOUNCE_RESP.
    """

    def __init__(
        self,
        host: str = DEFAULT_TRACKER_HOST,
        port: int = DEFAULT_TRACKER_PORT,
        ttl_seconds: float = DEFAULT_PEER_TTL_SECS,
        sweep_interval: float = DEFAULT_SWEEP_INTERVAL,
        announce_interval: int = DEFAULT_ANNOUNCE_INTERVAL,
    ) -> None:
        self.host = host
        self.port = port
        self.ttl_seconds = ttl_seconds
        self.sweep_interval = sweep_interval
        self.announce_interval = announce_interval

        # In-memory registry: info_hash -> { peer_id: peer_dict }
        self._registry: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._lock = threading.Lock()

        self._stop_event = threading.Event()
        self._server_sock: Optional[socket.socket] = None
        self._sweep_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Server Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """
        Bind, listen, start background sweeper, and accept client connections.
        Blocking call; exits when stop() is called.
        """
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((self.host, self.port))
        self._server_sock.listen(50)
        self._server_sock.settimeout(1.0)

        # Update port if bound to ephemeral port (port 0)
        self.port = self._server_sock.getsockname()[1]

        logger.info(
            "[tracker] Server listening on %s:%d (TTL=%.1fs, sweep=%.1fs)",
            self.host, self.port, self.ttl_seconds, self.sweep_interval,
        )

        # Start background sweeper
        self._sweep_thread = threading.Thread(
            target=self._sweeper_loop,
            name="TrackerSweeper",
            daemon=True,
        )
        self._sweep_thread.start()

        # Accept loop
        while not self._stop_event.is_set():
            try:
                conn, addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            client_thread = threading.Thread(
                target=self._handle_client,
                args=(conn, addr),
                name=f"TrackerClient-{addr[0]}:{addr[1]}",
                daemon=True,
            )
            client_thread.start()

        self._cleanup()

    def start_in_thread(self) -> threading.Thread:
        """Start tracker server in a background daemon thread."""
        t = threading.Thread(target=self.start, name="TrackerServerThread", daemon=True)
        t.start()
        return t

    def stop(self) -> None:
        """Signal server and sweeper to shut down."""
        self._stop_event.set()
        if self._server_sock:
            try:
                self._server_sock.close()
            except OSError:
                pass

    def _cleanup(self) -> None:
        """Close socket and log shutdown."""
        if self._server_sock:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        logger.info("[tracker] Server stopped.")

    # ------------------------------------------------------------------
    # Client Request Handling
    # ------------------------------------------------------------------

    def _handle_client(self, conn: socket.socket, addr: Tuple[str, int]) -> None:
        """
        Serve requests on an incoming TCP connection.
        Handles one or multiple requests on the same connection.
        """
        conn_label = f"{addr[0]}:{addr[1]}"
        try:
            while not self._stop_event.is_set():
                try:
                    msg_type, payload = protocol.recv_message(conn)
                except ConnectionError:
                    break  # Peer disconnected normally or closed connection
                except OSError:
                    break

                response_type, response_data = self._dispatch_message(
                    msg_type, payload, addr
                )
                protocol.send_json_message(conn, response_type, response_data)

        except Exception as exc:
            logger.warning("[tracker] Error handling client %s: %s", conn_label, exc)
        finally:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass

    def _dispatch_message(
        self, msg_type: int, payload: bytes, addr: Tuple[str, int]
    ) -> Tuple[int, dict]:
        """Dispatch message to appropriate handler based on msg_type or action."""
        try:
            data = protocol.decode_json_payload(payload)
        except ValueError as exc:
            return protocol.MSG_ANNOUNCE_RESP, {
                "status": "error",
                "error": f"Invalid JSON payload: {exc}",
            }

        action = data.get("action", "").upper()

        if msg_type == protocol.MSG_ANNOUNCE or action == "ANNOUNCE":
            return self._handle_announce(data, addr)
        elif msg_type == protocol.MSG_GET_PEERS or action == "GET_PEERS":
            return self._handle_get_peers(data)
        else:
            return protocol.MSG_ANNOUNCE_RESP, {
                "status": "error",
                "error": f"Unknown message type 0x{msg_type:02X} / action {action!r}",
            }

    # ------------------------------------------------------------------
    # Message Handlers
    # ------------------------------------------------------------------

    def _handle_announce(self, data: dict, addr: Tuple[str, int]) -> Tuple[int, dict]:
        """
        Handle ANNOUNCE request.
        Updates or registers peer in the registry with current timestamp.
        """
        info_hash = data.get("info_hash")
        peer_id = data.get("peer_id")

        if not info_hash or not peer_id:
            return protocol.MSG_ANNOUNCE_RESP, {
                "status": "error",
                "error": "Missing required fields: info_hash and peer_id",
            }

        # Parse IP and port
        ip = addr[0]
        port = data.get("port")
        if port is None:
            if ":" in peer_id:
                try:
                    port = int(peer_id.rsplit(":", 1)[1])
                except ValueError:
                    port = addr[1]
            else:
                port = addr[1]

        bitfield = data.get("bitfield", "")
        now = time.time()

        with self._lock:
            if info_hash not in self._registry:
                self._registry[info_hash] = {}

            self._registry[info_hash][peer_id] = {
                "peer_id": peer_id,
                "ip": ip,
                "port": int(port),
                "bitfield": bitfield,
                "last_seen": now,
            }

        logger.debug(
            "[tracker] Announce from %s for %s (peers in swarm: %d)",
            peer_id, info_hash[:12], len(self._registry[info_hash])
        )

        return protocol.MSG_ANNOUNCE_RESP, {
            "status": "ok",
            "interval": self.announce_interval,
        }

    def _handle_get_peers(self, data: dict) -> Tuple[int, dict]:
        """
        Handle GET_PEERS request.
        Returns list of active peers registered for the requested info_hash.
        """
        info_hash = data.get("info_hash")
        if not info_hash:
            return protocol.MSG_GET_PEERS_RESP, {
                "status": "error",
                "error": "Missing required field: info_hash",
            }

        # Evict stale peers first for up-to-date response
        self.sweep_stale_peers()

        with self._lock:
            peers_dict = self._registry.get(info_hash, {})
            peer_list: List[dict] = []
            for pid, pinfo in peers_dict.items():
                peer_list.append({
                    "peer_id": pinfo["peer_id"],
                    "ip": pinfo["ip"],
                    "port": pinfo["port"],
                    "bitfield": pinfo.get("bitfield", ""),
                    "last_seen": pinfo["last_seen"],
                })

        logger.debug(
            "[tracker] GET_PEERS for %s -> %d active peers",
            info_hash[:12], len(peer_list)
        )

        return protocol.MSG_GET_PEERS_RESP, {
            "status": "ok",
            "peers": peer_list,
        }

    # ------------------------------------------------------------------
    # Stale Peer Eviction / Liveness Sweeper
    # ------------------------------------------------------------------

    def sweep_stale_peers(self, max_age_secs: Optional[float] = None) -> int:
        """
        Purge peers whose last_seen timestamp is older than max_age_secs.

        Parameters
        ----------
        max_age_secs : float, optional
            TTL cutoff. Defaults to self.ttl_seconds.

        Returns
        -------
        int
            Number of evicted peers.
        """
        if max_age_secs is None:
            max_age_secs = self.ttl_seconds

        cutoff = time.time() - max_age_secs
        evicted_count = 0

        with self._lock:
            empty_swarms: List[str] = []
            for info_hash, peers in self._registry.items():
                stale_pids = [
                    pid for pid, pinfo in peers.items()
                    if pinfo["last_seen"] < cutoff
                ]
                for pid in stale_pids:
                    del peers[pid]
                    evicted_count += 1
                    logger.info("[tracker] Evicted stale peer %s from %s", pid, info_hash[:12])

                if not peers:
                    empty_swarms.append(info_hash)

            # Clean up empty info_hash entries
            for info_hash in empty_swarms:
                del self._registry[info_hash]

        return evicted_count

    def _sweeper_loop(self) -> None:
        """Background thread executing periodic sweeps."""
        while not self._stop_event.is_set():
            if self._stop_event.wait(timeout=self.sweep_interval):
                break
            try:
                self.sweep_stale_peers()
            except Exception as exc:  # pragma: no cover
                logger.error("[tracker] Error in sweeper: %s", exc)

    # ------------------------------------------------------------------
    # Query / Debug helpers
    # ------------------------------------------------------------------

    def get_swarm_peers(self, info_hash: str) -> List[dict]:
        """Return a snapshot list of active peers for info_hash."""
        with self._lock:
            peers = self._registry.get(info_hash, {})
            return list(peers.values())

    def total_active_peers(self) -> int:
        """Return the total count of active peers across all swarms."""
        with self._lock:
            return sum(len(p) for p in self._registry.values())


# ===========================================================================
# CLI Entry Point
# ===========================================================================


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="P2P Central Tracker Server")
    parser.add_argument("--host", default=DEFAULT_TRACKER_HOST, help="Host/IP to bind to")
    parser.add_argument("--port", type=int, default=DEFAULT_TRACKER_PORT, help="Port to listen on")
    parser.add_argument("--ttl", type=float, default=DEFAULT_PEER_TTL_SECS, help="Peer TTL in seconds")
    parser.add_argument("--sweep", type=float, default=DEFAULT_SWEEP_INTERVAL, help="Sweep interval in seconds")
    parser.add_argument("--interval", type=int, default=DEFAULT_ANNOUNCE_INTERVAL, help="Announce interval in seconds")

    args = parser.parse_args()

    server = TrackerServer(
        host=args.host,
        port=args.port,
        ttl_seconds=args.ttl,
        sweep_interval=args.sweep,
        announce_interval=args.interval,
    )

    try:
        print(f"Starting Tracker on {args.host}:{args.port} (Ctrl+C to stop)...")
        server.start()
    except KeyboardInterrupt:
        print("\nShutting down Tracker...")
        server.stop()


if __name__ == "__main__":
    main()
