"""
tracker_client.py
=================
Client helper for communicating with the central TCP TrackerServer.

Provides:
  - announce(): Registers peer or sends heartbeat with current bitfield
  - get_peers(): Discovers active swarm members for a torrent
  - start_heartbeat() / stop_heartbeat(): Background loop keeping peer alive
"""

import logging
import socket
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import protocol

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# TrackerClient
# ---------------------------------------------------------------------------


class TrackerClient:
    """
    Client for interacting with a TrackerServer.

    Parameters
    ----------
    tracker_host : str
        Hostname or IP of the tracker server.
    tracker_port : int
        TCP port of the tracker server.
    peer_id : str
        Human-readable local peer ID (e.g. "127.0.0.1:6000").
    info_hash : str
        SHA-1 info_hash of the torrent.
    bitfield_provider : Callable[[], str], optional
        Callable returning the current bitfield hex string.
    listen_port : int, optional
        Port this peer listens on for incoming upload connections.
    interval : float
        Heartbeat announce interval in seconds (default 15.0s).
    timeout : float
        Socket connection and read timeout in seconds.
    """

    def __init__(
        self,
        tracker_host: str,
        tracker_port: int,
        peer_id: str,
        info_hash: str,
        bitfield_provider: Optional[Callable[[], str]] = None,
        listen_port: Optional[int] = None,
        interval: float = 15.0,
        timeout: float = 5.0,
    ) -> None:
        self.tracker_host = tracker_host
        self.tracker_port = tracker_port
        self.peer_id = peer_id
        self.info_hash = info_hash
        self.bitfield_provider = bitfield_provider
        self.interval = interval
        self.timeout = timeout

        if listen_port is None and ":" in peer_id:
            try:
                self.listen_port = int(peer_id.rsplit(":", 1)[1])
            except ValueError:
                self.listen_port = None
        else:
            self.listen_port = listen_port

        self._stop_event = threading.Event()
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._last_response: Optional[dict] = None

    # ------------------------------------------------------------------
    # Network Operations
    # ------------------------------------------------------------------

    def announce(self, bitfield: Optional[str] = None) -> dict:
        """
        Send an ANNOUNCE message to the tracker and return the response.

        Parameters
        ----------
        bitfield : str, optional
            Hex bitfield string. If omitted, calls bitfield_provider if set.

        Returns
        -------
        dict
            Decoded JSON response from tracker (e.g. {"status": "ok", "interval": 15}).

        Raises
        ------
        ConnectionError, OSError, ValueError
            If communication fails or response is malformed.
        """
        if bitfield is None and self.bitfield_provider:
            try:
                bitfield = self.bitfield_provider()
            except Exception as exc:
                logger.warning("[tracker_client] Error obtaining bitfield: %s", exc)
                bitfield = ""

        payload = {
            "action": "ANNOUNCE",
            "info_hash": self.info_hash,
            "peer_id": self.peer_id,
            "bitfield": bitfield or "",
        }
        if self.listen_port is not None:
            payload["port"] = self.listen_port

        resp = self._send_request(protocol.MSG_ANNOUNCE, payload)
        self._last_response = resp

        # Update heartbeat interval if suggested by tracker
        if isinstance(resp, dict) and "interval" in resp:
            try:
                self.interval = float(resp["interval"])
            except (ValueError, TypeError):
                pass

        return resp

    def get_peers(self) -> List[dict]:
        """
        Send a GET_PEERS message to the tracker and return active peers list.

        Returns
        -------
        list[dict]
            List of peer dicts: [{"peer_id": "...", "ip": "...", "port": ..., "bitfield": "..."}, ...]

        Raises
        ------
        ConnectionError, OSError, ValueError
            If communication fails.
        """
        payload = {
            "action": "GET_PEERS",
            "info_hash": self.info_hash,
        }

        resp = self._send_request(protocol.MSG_GET_PEERS, payload)
        if isinstance(resp, dict) and resp.get("status") == "ok":
            return resp.get("peers", [])
        elif isinstance(resp, dict) and "error" in resp:
            logger.error("[tracker_client] Tracker returned error on GET_PEERS: %s", resp["error"])
            return []
        return []

    def _send_request(self, msg_type: int, data: dict) -> dict:
        """Helper to open a TCP connection, send a JSON message, and read response."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect((self.tracker_host, self.tracker_port))
            protocol.send_json_message(sock, msg_type, data)
            resp_type, resp_data = protocol.recv_json_message(sock)
            return resp_data
        finally:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Background Heartbeat
    # ------------------------------------------------------------------

    def start_heartbeat(self) -> threading.Thread:
        """Start a background daemon thread that periodically calls announce()."""
        self._stop_event.clear()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            name=f"TrackerHeartbeat-{self.peer_id}",
            daemon=True,
        )
        self._heartbeat_thread.start()
        return self._heartbeat_thread

    def stop_heartbeat(self, timeout: float = 2.0) -> None:
        """Stop the background heartbeat thread."""
        self._stop_event.set()
        if self._heartbeat_thread and self._heartbeat_thread.is_alive():
            self._heartbeat_thread.join(timeout=timeout)
            self._heartbeat_thread = None

    def _heartbeat_loop(self) -> None:
        """Loop calling announce() every self.interval seconds until stopped."""
        logger.debug("[tracker_client] Heartbeat thread started for %s", self.peer_id)
        while not self._stop_event.is_set():
            try:
                self.announce()
            except Exception as exc:
                logger.warning("[tracker_client] Heartbeat announce failed: %s", exc)

            # Wait for next interval or stop event
            if self._stop_event.wait(timeout=self.interval):
                break

        logger.debug("[tracker_client] Heartbeat thread stopped for %s", self.peer_id)
