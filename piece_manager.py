"""
piece_manager.py
================
Thread-safe state machine that owns the downloaded-piece bitmap, validates
incoming piece data via SHA-1, and handles all file I/O for both reading
(upload path) and writing (download path).

Design notes
------------
* The bitmap is stored as a ``bytearray`` — one *bit* per piece — so it
  stays compact even for large torrents (4096 pieces = 512 bytes).
* A separate ``_in_flight`` set prevents two download threads from racing to
  fetch the same piece.  ``claim_piece()`` is the single atomic gate.
* The output file is pre-allocated to its full size using ``truncate()`` so
  that random-access writes don't create holes or require re-sizing later.
* All public methods that mutate shared state acquire ``_lock`` — callers
  do not need to synchronise externally.
"""

import hashlib
import os
import threading
from typing import List, Optional

from torrent_meta import TorrentMeta


# ---------------------------------------------------------------------------
# PieceManager
# ---------------------------------------------------------------------------


class PieceManager:
    """
    Manages the download / upload state for a single torrent.

    Parameters
    ----------
    meta : TorrentMeta
        The torrent descriptor — provides piece count, hashes, and offsets.
    output_path : str
        Path to the file that will be written (leecher) or read (seeder).
        * Seeder: the file must already exist and be complete.
        * Leecher: the file is created and pre-allocated if it doesn't exist.
    seeder : bool
        When ``True``, the bitmap is pre-populated with all 1s — the peer
        already has every piece and can only upload.
    """

    def __init__(
        self,
        meta: TorrentMeta,
        output_path: str,
        seeder: bool = False,
    ) -> None:
        self.meta = meta
        self.output_path = os.path.abspath(output_path)
        self._lock = threading.Lock()

        # --- Bitmap (1 bit per piece) ---
        # Byte count = ceil(num_pieces / 8)
        num_bytes = (meta.num_pieces + 7) // 8
        self._bitmap = bytearray(num_bytes)
        self._in_flight: set = set()   # piece indices being downloaded

        # --- File handle (kept open for the session lifetime) ---
        if seeder:
            if not os.path.isfile(self.output_path):
                raise FileNotFoundError(
                    f"Seeder mode requires an existing file: {self.output_path!r}"
                )
            self._file = open(self.output_path, "rb")
            # Mark all pieces as available
            self._mark_all_complete()
        else:
            # Create or open existing download file
            if not os.path.isfile(self.output_path):
                # Pre-allocate to full size so random-access writes work
                with open(self.output_path, "wb") as fh:
                    if meta.file_size > 0:
                        fh.seek(meta.file_size - 1)
                        fh.write(b"\x00")
            self._file = open(self.output_path, "r+b")

    # ------------------------------------------------------------------
    # Context manager support (ensures the file handle is closed)
    # ------------------------------------------------------------------

    def __enter__(self) -> "PieceManager":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying file handle."""
        try:
            self._file.close()
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Bitmap accessors (thread-safe)
    # ------------------------------------------------------------------

    def have_piece(self, index: int) -> bool:
        """Return ``True`` if piece *index* has been downloaded and verified."""
        self._check_index(index)
        with self._lock:
            return self._bit_get(index)

    def set_piece(self, index: int) -> None:
        """Mark piece *index* as complete.  Does NOT write any data."""
        self._check_index(index)
        with self._lock:
            self._bit_set(index)
            self._in_flight.discard(index)

    def is_complete(self) -> bool:
        """Return ``True`` if every piece has been downloaded."""
        with self._lock:
            for i in range(self.meta.num_pieces):
                if not self._bit_get(i):
                    return False
            return True

    def missing_pieces(self) -> List[int]:
        """
        Return a snapshot of piece indices that are neither downloaded nor
        currently in-flight.  Safe to call from any thread.
        """
        with self._lock:
            return [
                i for i in range(self.meta.num_pieces)
                if not self._bit_get(i) and i not in self._in_flight
            ]

    def have_pieces(self) -> List[int]:
        """Return a snapshot of all piece indices the peer currently has."""
        with self._lock:
            return [
                i for i in range(self.meta.num_pieces)
                if self._bit_get(i)
            ]

    def completion_percent(self) -> float:
        """Return download progress as a float in [0.0, 100.0]."""
        with self._lock:
            done = sum(1 for i in range(self.meta.num_pieces) if self._bit_get(i))
        return (done / self.meta.num_pieces) * 100.0

    # ------------------------------------------------------------------
    # Claim / release (download-thread coordination)
    # ------------------------------------------------------------------

    def claim_piece(self, index: int) -> bool:
        """
        Atomically attempt to claim piece *index* for downloading.

        A claim succeeds only when the piece is:
        * not yet in the bitmap (not downloaded), AND
        * not already in ``_in_flight`` (not being downloaded by another thread).

        Returns
        -------
        bool
            ``True`` if the claim succeeded and the caller should download
            this piece; ``False`` otherwise (another thread beat us to it).
        """
        self._check_index(index)
        with self._lock:
            if self._bit_get(index) or index in self._in_flight:
                return False
            self._in_flight.add(index)
            return True

    def release_piece(self, index: int) -> None:
        """
        Release the in-flight claim on *index* without marking it as
        complete.  Call this on download failure so another thread can retry.
        """
        self._check_index(index)
        with self._lock:
            self._in_flight.discard(index)

    # ------------------------------------------------------------------
    # I/O operations
    # ------------------------------------------------------------------

    def write_piece(self, index: int, data: bytes) -> bool:
        """
        Validate *data* against the expected SHA-1 hash, then write it to
        the correct file offset.

        On success:
            * Marks the bit in the bitmap.
            * Removes from ``_in_flight``.
            * Returns ``True``.

        On SHA-1 mismatch:
            * Does NOT write anything.
            * Does NOT touch the bitmap.
            * Returns ``False``; the caller should call :meth:`release_piece`
              and retry with another peer.
        """
        self._check_index(index)
        expected_hash = self.meta.piece_hashes[index]
        actual_hash = hashlib.sha1(data).hexdigest()

        if actual_hash != expected_hash:
            return False

        offset = self.meta.piece_offset(index)
        with self._lock:
            self._file.seek(offset)
            self._file.write(data)
            self._file.flush()
            self._bit_set(index)
            self._in_flight.discard(index)

        return True

    def read_piece(self, index: int) -> bytes:
        """
        Read and return the raw bytes for piece *index* from the file.

        This is called by the upload path (UploadSession) to serve a piece
        to a downloading peer.

        Raises
        ------
        IndexError
            If *index* is out of range.
        IOError
            If the piece data cannot be read (file corrupt or missing).
        """
        self._check_index(index)
        offset = self.meta.piece_offset(index)
        length = self.meta.piece_length(index)

        with self._lock:
            self._file.seek(offset)
            data = self._file.read(length)

        if len(data) != length:
            raise IOError(
                f"Read {len(data)} bytes for piece {index}, expected {length}"
            )
        return data

    # ------------------------------------------------------------------
    # Bitfield serialisation (for BITFIELD / ANNOUNCE messages)
    # ------------------------------------------------------------------

    def bitfield_bytes(self) -> bytes:
        """
        Return the bitmap as raw bytes (copy).

        The wire format matches the internal bytearray layout:
        MSB of byte 0 = piece 0, next bit = piece 1, etc.
        """
        with self._lock:
            return bytes(self._bitmap)

    def bitfield_hex(self) -> str:
        """Return the bitmap as a hex string (used in tracker ANNOUNCE)."""
        return self.bitfield_bytes().hex()

    @classmethod
    def bitfield_from_hex(cls, hex_str: str, num_pieces: int) -> "bytearray":
        """
        Deserialise a hex bitfield string back to a bytearray.
        Validates that the byte count is consistent with *num_pieces*.
        """
        expected_bytes = (num_pieces + 7) // 8
        raw = bytes.fromhex(hex_str)
        if len(raw) != expected_bytes:
            raise ValueError(
                f"Bitfield length mismatch: got {len(raw)} bytes, "
                f"expected {expected_bytes} for {num_pieces} pieces"
            )
        return bytearray(raw)

    @staticmethod
    def has_piece_in_bitfield(bitfield: bytearray, index: int) -> bool:
        """
        Inspect a *remote* peer's bitfield (a bytearray) to check whether
        that peer has piece *index*.  Used by the downloader when computing
        rarity and selecting which peer to request from.
        """
        byte_index = index // 8
        bit_offset = 7 - (index % 8)
        if byte_index >= len(bitfield):
            return False
        return bool((bitfield[byte_index] >> bit_offset) & 1)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_index(self, index: int) -> None:
        if not (0 <= index < self.meta.num_pieces):
            raise IndexError(
                f"Piece index {index} out of range [0, {self.meta.num_pieces})"
            )

    def _bit_get(self, index: int) -> bool:
        """Read bit *index* from ``_bitmap``. Caller must hold ``_lock``."""
        byte_index = index // 8
        bit_offset = 7 - (index % 8)
        return bool((self._bitmap[byte_index] >> bit_offset) & 1)

    def _bit_set(self, index: int) -> None:
        """Set bit *index* in ``_bitmap`` to 1. Caller must hold ``_lock``."""
        byte_index = index // 8
        bit_offset = 7 - (index % 8)
        self._bitmap[byte_index] |= (1 << bit_offset)

    def _mark_all_complete(self) -> None:
        """Set every bit to 1 (seeder initialisation). Caller must hold no lock."""
        # Fill all bytes with 0xFF
        for i in range(len(self._bitmap)):
            self._bitmap[i] = 0xFF
        # If num_pieces is not a multiple of 8, the trailing bits in the last
        # byte must stay 0 (they don't represent real pieces).
        leftover = self.meta.num_pieces % 8
        if leftover != 0:
            # Build a mask that keeps only the top `leftover` bits
            mask = 0xFF & (0xFF << (8 - leftover))
            self._bitmap[-1] = mask

    def __repr__(self) -> str:  # pragma: no cover
        pct = self.completion_percent()
        return (
            f"PieceManager("
            f"file={os.path.basename(self.output_path)!r}, "
            f"pieces={self.meta.num_pieces}, "
            f"complete={pct:.1f}%)"
        )
