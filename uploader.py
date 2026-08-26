"""
uploader.py
===========
Upload-side of the P2P protocol: accepts incoming peer connections,
performs the handshake, then serves piece requests indefinitely.

Architecture
────────────
                  ┌─────────────────────────────┐
                  │       UploadServer           │
                  │  (one per running peer)      │
                  │                              │
                  │  accept() loop               │
                  │  Semaphore(max_uploaders=5)  │
                  │         │                    │
                  │    per connection            │
                  │         ▼                    │
                  │   UploadSession thread       │
                  │   ├─ _do_handshake()         │
                  │   ├─ _send_bitfield()        │
                  │   ├─ _send_unchoke()         │
                  │   └─ _serve_loop()           │
                  │        ├─ REQUEST → PIECE    │
                  │        ├─ HAVE (ignored)     │
                  │        └─ NOT_INTERESTED/EOF │
                  └─────────────────────────────┘

Thread model
────────────
* ``UploadServer.start()`` is a *blocking* method meant to run in its own
  daemon thread (call ``start_in_thread()`` for the easy path).
* Each accepted connection spawns a *daemon* thread running
  ``UploadSession.run()``.
* The ``threading.Semaphore`` is the concurrency gate: if all upload slots
  are in use, the incoming socket is immediately closed with no data sent.
  This is the P2P equivalent of a "choked" connection at the accept level.

Connection teardown
────────────────────
* Normal: leecher sends NOT_INTERESTED → serve loop exits cleanly.
* Remote drop: ``recvall`` raises ``ConnectionError`` → caught, socket closed.
* Server shutdown: ``stop()`` sets ``_stop_event``; accept loop exits on the
  next 1-second timeout and closes the server socket.
"""

import logging
import socket
import threading
from typing import Optional

import protocol
from piece_manager import PieceManager

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# UploadSession
# ---------------------------------------------------------------------------


class UploadSession:
    """
    Handles the complete lifecycle of one uploading connection.

    This object is created by ``UploadServer`` for every accepted TCP
    connection.  It runs entirely on its own thread (handed to it by the
    server's ``_spawn_session`` helper).

    Parameters
    ----------
    conn : socket.socket
        The accepted (already-connected) client socket.
    addr : tuple
        ``(ip, port)`` of the remote peer.
    piece_manager : PieceManager
        Shared piece state — provides ``have_piece``, ``read_piece``, and
        ``bitfield_bytes``.  Thread-safe by design (Phase 1).
    local_peer_id : str
        Human-readable identifier for *this* peer (``"host:port"``).
    """

    def __init__(
        self,
        conn: socket.socket,
        addr: tuple,
        piece_manager: PieceManager,
        local_peer_id: str,
    ) -> None:
        self._conn          = conn
        self._addr          = addr
        self._pm            = piece_manager
        self._local_peer_id = local_peer_id
        self._remote_peer_id: Optional[str] = None

    # ------------------------------------------------------------------
    # Public entry-point (called on the session thread)
    # ------------------------------------------------------------------

    def run(self) -> None:
        """
        Main session driver.  Runs on a dedicated thread; never raises —
        all exceptions are caught and logged so the server thread is not
        affected.
        """
        peer_label = f"{self._addr[0]}:{self._addr[1]}"
        try:
            self._do_handshake()
            self._send_bitfield()
            self._send_unchoke()
            logger.info("[upload] Session open with %s (%s)",
                        self._remote_peer_id or "?", peer_label)
            self._serve_loop()
        except ConnectionError as exc:
            logger.debug("[upload] %s disconnected: %s", peer_label, exc)
        except OSError as exc:
            logger.warning("[upload] Socket error with %s: %s", peer_label, exc)
        except Exception as exc:  # pragma: no cover
            logger.exception("[upload] Unexpected error with %s: %s", peer_label, exc)
        finally:
            self._close()
            logger.info("[upload] Session closed with %s", peer_label)

    # ------------------------------------------------------------------
    # Handshake
    # ------------------------------------------------------------------

    def _do_handshake(self) -> None:
        """
        Exchange HANDSHAKE messages with the connecting peer.

        Protocol order (avoids deadlock on full-duplex TCP):
          1. Send our HANDSHAKE (non-blocking from peer's perspective since
             TCP buffers it).
          2. Read their HANDSHAKE.
          3. Validate ``info_hash`` — abort if they are asking for a
             different torrent.
        """
        # 1. Send ours first so both sides can write before blocking on read.
        protocol.send_handshake(
            self._conn,
            self._pm.meta.info_hash,
            self._local_peer_id,
        )

        # 2. Receive theirs.
        msg_type, payload = protocol.recv_message(self._conn)
        if msg_type != protocol.MSG_HANDSHAKE:
            raise ConnectionError(
                f"Expected HANDSHAKE (0x08), got {protocol.msg_name(msg_type)} "
                f"(0x{msg_type:02X})"
            )

        # 3. Validate info_hash.
        remote_info_hash, self._remote_peer_id = protocol.decode_handshake(payload)
        if remote_info_hash != self._pm.meta.info_hash:
            raise ConnectionError(
                f"info_hash mismatch: expected {self._pm.meta.info_hash!r}, "
                f"got {remote_info_hash!r}"
            )

    # ------------------------------------------------------------------
    # Post-handshake setup messages
    # ------------------------------------------------------------------

    def _send_bitfield(self) -> None:
        """
        Advertise our current piece availability to the remote peer.

        Sent immediately after the handshake so the leecher can build its
        rarity map before issuing the first REQUEST.
        """
        protocol.send_bitfield(self._conn, self._pm.bitfield_bytes())

    def _send_unchoke(self) -> None:
        """Signal to the leecher that we are willing to serve requests."""
        protocol.send_unchoke(self._conn)

    # ------------------------------------------------------------------
    # Request-serving loop
    # ------------------------------------------------------------------

    def _serve_loop(self) -> None:
        """
        Receive messages from the peer and serve piece requests until the
        connection is closed or the peer sends NOT_INTERESTED.

        Recognised messages
        ───────────────────
        REQUEST         → read piece from disk, send PIECE back
        HAVE            → update our knowledge of peer's state (logged only
                          for now; no action required on upload side)
        NOT_INTERESTED  → peer has everything it needs, exit cleanly
        CHOKE           → peer is asking us to stop; honour it and exit

        Any other message type is silently skipped (forward-compatible).
        """
        while True:
            msg_type, payload = protocol.recv_message(self._conn)

            if msg_type == protocol.MSG_REQUEST:
                self._handle_request(payload)

            elif msg_type == protocol.MSG_HAVE:
                # Leecher just completed a piece — note it (useful for Phase 4
                # rarity tracking; ignored on the pure upload path).
                try:
                    idx = protocol.decode_have(payload)
                    logger.debug("[upload] Peer %s now has piece %d",
                                 self._remote_peer_id, idx)
                except ValueError:
                    pass  # Malformed HAVE — skip silently

            elif msg_type in (protocol.MSG_NOT_INTERESTED, protocol.MSG_CHOKE):
                logger.debug("[upload] Peer %s sent %s — closing session",
                             self._remote_peer_id, protocol.msg_name(msg_type))
                break  # Clean exit

            else:
                # Unknown or future message type — skip gracefully.
                logger.debug("[upload] Unknown msg_type 0x%02X from %s — skipping",
                             msg_type, self._remote_peer_id)

    def _handle_request(self, payload: bytes) -> None:
        """
        Decode a REQUEST, read the piece from disk, and send a PIECE reply.

        Guards
        ──────
        * Piece index out of range → log and skip (do not crash the session).
        * Piece not yet available locally → log and skip (the leecher
          should not request pieces we don't have; BITFIELD prevents this in
          normal operation).
        * Read error → log and skip.
        """
        try:
            piece_index = protocol.decode_request(payload)
        except ValueError as exc:
            logger.warning("[upload] Malformed REQUEST from %s: %s",
                           self._remote_peer_id, exc)
            return

        # Bounds check
        if not (0 <= piece_index < self._pm.meta.num_pieces):
            logger.warning("[upload] Peer %s requested out-of-range piece %d",
                           self._remote_peer_id, piece_index)
            return

        # Availability check
        if not self._pm.have_piece(piece_index):
            logger.warning("[upload] Peer %s requested piece %d which we don't have",
                           self._remote_peer_id, piece_index)
            return

        # Read from disk (thread-safe via PieceManager._lock)
        try:
            data = self._pm.read_piece(piece_index)
        except IOError as exc:
            logger.error("[upload] Failed to read piece %d for %s: %s",
                         piece_index, self._remote_peer_id, exc)
            return

        # Send the piece
        protocol.send_piece(self._conn, piece_index, data)
        logger.debug("[upload] Sent piece %d (%d bytes) to %s",
                     piece_index, len(data), self._remote_peer_id)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _close(self) -> None:
        """Close the connection socket, ignoring any errors."""
        try:
            self._conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._conn.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# UploadServer
# ---------------------------------------------------------------------------


class UploadServer:
    """
    TCP server that accepts incoming peer connections and spawns an
    ``UploadSession`` thread for each one, subject to a concurrency cap.

    Parameters
    ----------
    host : str
        IP address to bind to (``"0.0.0.0"`` for all interfaces).
    port : int
        TCP port to listen on.
    piece_manager : PieceManager
        Shared piece state passed down to every ``UploadSession``.
    peer_id : str
        This peer's human-readable ID (``"host:port"``), included in the
        HANDSHAKE message.
    max_uploaders : int
        Maximum number of simultaneous upload sessions.  Extra connections
        are rejected immediately (socket closed).  Default: 5.
    """

    def __init__(
        self,
        host: str,
        port: int,
        piece_manager: PieceManager,
        peer_id: str,
        max_uploaders: int = 5,
    ) -> None:
        self._host          = host
        self._port          = port
        self._pm            = piece_manager
        self._peer_id       = peer_id
        self._max_uploaders = max_uploaders

        # Semaphore enforces the upload cap.  acquire(blocking=False) returns
        # False immediately if all slots are taken — no waiting.
        self._semaphore   = threading.Semaphore(max_uploaders)
        self._stop_event  = threading.Event()
        self._server_sock: Optional[socket.socket] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """
        Bind, listen, and accept connections in a loop (blocking).

        Intended to run on a dedicated daemon thread.  Call
        ``start_in_thread()`` for the typical usage pattern.

        The accept loop uses a 1-second timeout so that ``stop()`` is
        noticed promptly without busy-spinning.
        """
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((self._host, self._port))
        self._server_sock.listen(10)
        self._server_sock.settimeout(1.0)   # wake up every second to check stop_event

        logger.info("[server] Upload server listening on %s:%d (max %d uploaders)",
                    self._host, self._port, self._max_uploaders)

        while not self._stop_event.is_set():
            try:
                conn, addr = self._server_sock.accept()
            except socket.timeout:
                continue    # Check stop_event and go back to accept
            except OSError:
                break       # Server socket was closed externally

            self._spawn_session(conn, addr)

        self._cleanup()

    def start_in_thread(self) -> threading.Thread:
        """
        Start the server in a background daemon thread and return the thread.

        The thread is daemonised so it does not prevent the process from
        exiting when the main thread finishes.
        """
        t = threading.Thread(
            target=self.start,
            name="UploadServer",
            daemon=True,
        )
        t.start()
        return t

    def stop(self) -> None:
        """
        Signal the server loop to exit.

        After calling this, ``start()`` will return on the next timeout
        tick (within ~1 second).
        """
        self._stop_event.set()
        # Interrupt the blocking accept() immediately by closing the socket.
        if self._server_sock:
            try:
                self._server_sock.close()
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _spawn_session(self, conn: socket.socket, addr: tuple) -> None:
        """
        Attempt to acquire an upload slot and, if successful, start an
        ``UploadSession`` on a new daemon thread.

        If all slots are taken, the incoming connection is closed
        immediately with no data exchanged.
        """
        if not self._semaphore.acquire(blocking=False):
            logger.info("[server] Upload cap reached (%d/%d) — rejecting %s:%d",
                        self._max_uploaders, self._max_uploaders, *addr)
            try:
                conn.close()
            except OSError:
                pass
            return

        session = UploadSession(conn, addr, self._pm, self._peer_id)

        def _run_and_release():
            try:
                session.run()
            finally:
                self._semaphore.release()

        t = threading.Thread(
            target=_run_and_release,
            name=f"UploadSession-{addr[0]}:{addr[1]}",
            daemon=True,
        )
        t.start()

    def _cleanup(self) -> None:
        """Close the server socket if still open."""
        if self._server_sock:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        logger.info("[server] Upload server stopped.")

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def address(self) -> tuple:
        """Return ``(host, port)`` this server is bound to."""
        return (self._host, self._port)
