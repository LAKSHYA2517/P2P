"""
downloader.py
=============
Download orchestrator implementing rarest-first piece selection with
concurrent worker threads.

Architecture
────────────
                    ┌───────────────────────────────────┐
                    │      RarestFirstDownloader         │
                    │                                    │
                    │  ┌─────────────┐  ┌────────────┐  │
                    │  │ _avail_lock │  │ _peers_lock│  │
                    │  └──────┬──────┘  └──────┬─────┘  │
                    │         │                │        │
                    │   _availability      _peers      │
                    │   dict[int,int]     list[dict]    │
                    │         │                │        │
                    │  ┌──────┴────────────────┴─────┐  │
                    │  │   _select_next_piece()      │  │
                    │  │   rarest-first + random tie  │  │
                    │  └──────────────────────────────┘  │
                    │                                    │
                    │  Worker-0  Worker-1  ...  Worker-N │
                    │     │         │              │     │
                    │     └─────────┼──────────────┘     │
                    │         PieceManager               │
                    │         (claim / write / release)   │
                    └───────────────────────────────────┘

Lock ordering (to prevent deadlocks)
─────────────────────────────────────
 1.  PieceManager._lock   (lowest level — acquired and released quickly)
 2.  _avail_lock           (protects _availability map)
 3.  _peers_lock           (protects _peers list)

No function acquires a higher-numbered lock while already holding a
lower-numbered one.  Each lock is acquired, used, and released within a
single short critical section.

Churn handling
──────────────
* If a peer disconnects or errors during piece download, the worker calls
  ``PieceManager.release_piece()`` so another worker can retry the piece
  with a different peer.
* Workers sleep briefly and retry when no suitable peer is available for
  a given piece, avoiding busy-spin.
"""

import logging
import random
import socket
import threading
import time
from typing import Dict, List, Optional, Tuple

import protocol
from piece_manager import PieceManager
from torrent_meta import TorrentMeta
from tracker_client import TrackerClient

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# RarestFirstDownloader
# ---------------------------------------------------------------------------


class RarestFirstDownloader:
    """
    Download orchestrator that coordinates N worker threads to fetch
    missing pieces from the swarm using the rarest-first strategy.

    Parameters
    ----------
    meta : TorrentMeta
        Torrent descriptor.
    piece_manager : PieceManager
        Shared, thread-safe piece state (Phase 1).
    tracker_client : TrackerClient
        For querying peer list from the central tracker (Phase 3).
    peer_id : str
        Human-readable ID for this peer (e.g. "127.0.0.1:6000").
    num_workers : int
        Number of concurrent download worker threads (default 4).
    peer_refresh_interval : float
        How often (seconds) to re-query tracker for fresh peer list.
    connect_timeout : float
        TCP connect + handshake timeout per peer connection.
    """

    def __init__(
        self,
        meta: TorrentMeta,
        piece_manager: PieceManager,
        tracker_client: TrackerClient,
        peer_id: str,
        num_workers: int = 4,
        peer_refresh_interval: float = 10.0,
        connect_timeout: float = 5.0,
    ) -> None:
        self.meta = meta
        self.pm = piece_manager
        self.tc = tracker_client
        self.peer_id = peer_id
        self.num_workers = num_workers
        self.peer_refresh_interval = peer_refresh_interval
        self.connect_timeout = connect_timeout

        # --- Shared state ---
        # Availability map: piece_index -> count of peers that have it
        self._availability: Dict[int, int] = {}
        self._avail_lock = threading.Lock()

        # Live peer list from tracker (refreshed periodically)
        self._peers: List[dict] = []
        self._peer_bitfields: Dict[str, bytearray] = {}  # peer_id -> bitfield
        self._peers_lock = threading.Lock()

        # Shutdown coordination
        self._stop_event = threading.Event()
        self._worker_threads: List[threading.Thread] = []
        self._refresh_thread: Optional[threading.Thread] = None

        # Download stats
        self._pieces_downloaded = 0
        self._download_start: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """
        Start the download orchestrator (blocking until complete or stopped).

        1. Initial peer discovery from tracker.
        2. Launch peer-refresh background thread.
        3. Launch N download worker threads.
        4. Block until all pieces downloaded or _stop_event is set.
        """
        if self.pm.is_complete():
            logger.info("[downloader] Already have all pieces — nothing to do.")
            return

        self._download_start = time.time()
        logger.info(
            "[downloader] Starting download: %d pieces, %d workers, file=%s",
            self.meta.num_pieces, self.num_workers, self.meta.file_name,
        )

        # Initial peer fetch
        self._refresh_peers()

        # Start peer-refresh thread
        self._refresh_thread = threading.Thread(
            target=self._peer_refresh_loop,
            name="PeerRefresh",
            daemon=True,
        )
        self._refresh_thread.start()

        # Launch download workers
        for i in range(self.num_workers):
            t = threading.Thread(
                target=self._download_worker,
                args=(i,),
                name=f"DownloadWorker-{i}",
                daemon=True,
            )
            self._worker_threads.append(t)
            t.start()

        # Wait for completion
        for t in self._worker_threads:
            t.join()

        elapsed = time.time() - self._download_start
        if self.pm.is_complete():
            logger.info(
                "[downloader] ✅ Download complete! %d pieces in %.1fs (%.1f KB/s)",
                self.meta.num_pieces,
                elapsed,
                (self.meta.file_size / 1024) / max(elapsed, 0.001),
            )
        else:
            logger.warning("[downloader] Download stopped — %.1f%% complete",
                           self.pm.completion_percent())

    def stop(self) -> None:
        """Signal all worker and refresh threads to terminate."""
        self._stop_event.set()

    # ------------------------------------------------------------------
    # Rarest-First Piece Selection
    # ------------------------------------------------------------------

    def _compute_availability(self) -> None:
        """
        Rebuild the availability map from all known peer bitfields.

        For each piece index, count how many peers have it.  Pieces not
        held by any peer get availability 0 (important — they are
        effectively unavailable and should be skipped when selecting).
        """
        avail: Dict[int, int] = {}
        with self._peers_lock:
            bitfields = list(self._peer_bitfields.values())

        for idx in range(self.meta.num_pieces):
            count = 0
            for bf in bitfields:
                if PieceManager.has_piece_in_bitfield(bf, idx):
                    count += 1
            avail[idx] = count

        with self._avail_lock:
            self._availability = avail

    def _select_next_piece(self) -> Optional[int]:
        """
        Select the next piece to download using rarest-first strategy.

        Algorithm:
        1. Get missing pieces (not downloaded AND not in-flight).
        2. Filter to pieces that at least one peer has (availability > 0).
        3. Sort by ascending availability (rarest = fewest peers have it).
        4. Among equally-rare pieces, pick one at random (to spread load
           across the swarm and avoid all workers converging on the same
           rare piece).
        5. Attempt to claim the piece atomically via PieceManager.
        6. If claim fails (race with another worker), try the next piece.

        Returns
        -------
        int or None
            The claimed piece index, or None if no claimable piece exists.
        """
        missing = self.pm.missing_pieces()  # thread-safe snapshot
        if not missing:
            return None

        # Build (index, availability) pairs for pieces that exist in swarm
        with self._avail_lock:
            scored = [
                (idx, self._availability.get(idx, 0))
                for idx in missing
            ]

        # Filter out pieces no peer has (availability == 0)
        available = [(idx, count) for idx, count in scored if count > 0]
        if not available:
            return None

        # Sort by rarity (ascending count)
        available.sort(key=lambda x: x[1])

        # Group by the same rarity level and pick randomly within the
        # rarest tier, then fall through to progressively less-rare tiers
        rarest_count = available[0][1]
        rarest_tier = [idx for idx, count in available if count == rarest_count]
        random.shuffle(rarest_tier)

        # Also prepare the rest in case rarest pieces can't be claimed
        rest = [idx for idx, count in available if count > rarest_count]

        for idx in rarest_tier + rest:
            if self.pm.claim_piece(idx):
                return idx

        return None

    def _select_peer_for_piece(self, piece_index: int) -> Optional[dict]:
        """
        Find a peer that has *piece_index* and return its info dict.

        Picks randomly among qualifying peers so that load is balanced
        across the swarm.

        Returns None if no peer currently has the piece.
        """
        with self._peers_lock:
            candidates = []
            for peer in self._peers:
                pid = peer["peer_id"]
                if pid == self.peer_id:
                    continue  # Don't download from ourselves
                bf = self._peer_bitfields.get(pid)
                if bf and PieceManager.has_piece_in_bitfield(bf, piece_index):
                    candidates.append(peer)

        if not candidates:
            return None
        return random.choice(candidates)

    # ------------------------------------------------------------------
    # Download Worker
    # ------------------------------------------------------------------

    def _download_worker(self, worker_id: int) -> None:
        """
        Main loop for a single download worker thread.

        Each iteration:
        1. Select the rarest unclaimed piece.
        2. Find a peer that has it.
        3. Connect, handshake, request the piece.
        4. Receive the piece, SHA-1 verify, write to disk.
        5. On failure: release the piece claim and retry.
        """
        tag = f"[worker-{worker_id}]"
        logger.debug("%s Started.", tag)

        while not self._stop_event.is_set() and not self.pm.is_complete():
            # 1. Pick a piece
            piece_index = self._select_next_piece()
            if piece_index is None:
                # No claimable piece right now — wait and retry
                if self.pm.is_complete():
                    break
                self._stop_event.wait(timeout=0.5)
                continue

            # 2. Find a peer
            peer = self._select_peer_for_piece(piece_index)
            if peer is None:
                self.pm.release_piece(piece_index)
                self._stop_event.wait(timeout=0.5)
                continue

            # 3. Download the piece
            success = self._download_piece_from_peer(piece_index, peer, tag)
            if not success:
                self.pm.release_piece(piece_index)
                self._stop_event.wait(timeout=0.2)
                continue

            # 4. Success — log progress
            self._pieces_downloaded += 1
            pct = self.pm.completion_percent()
            logger.info(
                "%s Piece %d downloaded from %s (%.1f%% complete)",
                tag, piece_index, peer["peer_id"], pct,
            )

        logger.debug("%s Stopped.", tag)

    def _download_piece_from_peer(
        self, piece_index: int, peer: dict, tag: str
    ) -> bool:
        """
        Connect to *peer*, perform handshake, request *piece_index*, receive
        the piece data, verify SHA-1, and write to disk.

        Returns True on success, False on any failure.
        The caller is responsible for calling release_piece() on failure.
        """
        sock = None
        try:
            # --- Connect ---
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(self.connect_timeout)
            sock.connect((peer["ip"], int(peer["port"])))

            # --- Handshake ---
            # Send ours first (matches uploader's send-before-read pattern)
            protocol.send_handshake(sock, self.meta.info_hash, self.peer_id)

            # Read peer's handshake
            msg_type, payload = protocol.recv_message(sock)
            if msg_type != protocol.MSG_HANDSHAKE:
                logger.debug("%s Expected HANDSHAKE, got %s from %s",
                             tag, protocol.msg_name(msg_type), peer["peer_id"])
                return False

            remote_hash, remote_pid = protocol.decode_handshake(payload)
            if remote_hash != self.meta.info_hash:
                logger.debug("%s info_hash mismatch from %s", tag, peer["peer_id"])
                return False

            # --- Receive BITFIELD ---
            msg_type, payload = protocol.recv_message(sock)
            if msg_type == protocol.MSG_BITFIELD:
                remote_bf = bytearray(protocol.decode_bitfield(payload))
                # Update our knowledge of this peer's pieces
                with self._peers_lock:
                    self._peer_bitfields[peer["peer_id"]] = remote_bf
                # Read next message (should be UNCHOKE)
                msg_type, payload = protocol.recv_message(sock)

            # --- Wait for UNCHOKE ---
            if msg_type != protocol.MSG_UNCHOKE:
                logger.debug("%s Expected UNCHOKE, got %s from %s",
                             tag, protocol.msg_name(msg_type), peer["peer_id"])
                return False

            # --- Request piece ---
            protocol.send_request(sock, piece_index)

            # --- Receive piece ---
            msg_type, payload = protocol.recv_message(sock)
            if msg_type != protocol.MSG_PIECE:
                logger.debug("%s Expected PIECE, got %s from %s",
                             tag, protocol.msg_name(msg_type), peer["peer_id"])
                return False

            got_index, piece_data = protocol.decode_piece(payload)
            if got_index != piece_index:
                logger.debug("%s Received piece %d but requested %d from %s",
                             tag, got_index, piece_index, peer["peer_id"])
                return False

            # --- SHA-1 verify & write ---
            if not self.pm.write_piece(piece_index, piece_data):
                logger.warning("%s SHA-1 mismatch for piece %d from %s",
                               tag, piece_index, peer["peer_id"])
                return False

            # --- Notify peer we have this piece, then disconnect ---
            try:
                protocol.send_have(sock, piece_index)
                protocol.send_not_interested(sock)
            except OSError:
                pass  # Peer may have already closed — that's fine

            return True

        except (ConnectionError, OSError, ValueError) as exc:
            logger.debug("%s Error downloading piece %d from %s: %s",
                         tag, piece_index, peer["peer_id"], exc)
            return False
        finally:
            if sock:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass

    # ------------------------------------------------------------------
    # Peer Refresh
    # ------------------------------------------------------------------

    def _refresh_peers(self) -> None:
        """Query tracker for fresh peer list and rebuild availability map."""
        try:
            raw_peers = self.tc.get_peers()
        except Exception as exc:
            logger.warning("[downloader] Failed to refresh peers: %s", exc)
            return

        with self._peers_lock:
            self._peers = [p for p in raw_peers if p["peer_id"] != self.peer_id]
            # Parse hex bitfields from tracker into bytearrays
            for p in self._peers:
                bf_hex = p.get("bitfield", "")
                if bf_hex:
                    try:
                        self._peer_bitfields[p["peer_id"]] = bytearray(
                            bytes.fromhex(bf_hex)
                        )
                    except ValueError:
                        pass

        self._compute_availability()

        with self._peers_lock:
            n = len(self._peers)
        logger.debug("[downloader] Peer refresh: %d peers in swarm", n)

    def _peer_refresh_loop(self) -> None:
        """Background thread: periodically refresh peer list from tracker."""
        while not self._stop_event.is_set():
            if self._stop_event.wait(timeout=self.peer_refresh_interval):
                break
            if self.pm.is_complete():
                break
            self._refresh_peers()
