"""
torrent_meta.py
===============
Generates and persists a .meta descriptor for a file being shared via the
P2P network. This is the equivalent of a BitTorrent .torrent file.

The descriptor is a plain JSON file containing:
  - Per-piece SHA-1 hashes used by PieceManager to verify downloads.
  - A top-level SHA-1 of the entire info dict (info_hash) used as the
    globally unique identifier for the file in the tracker registry.

Usage (seeder side):
    meta = TorrentMeta.create("ubuntu.iso", piece_size=262144)
    meta.save("ubuntu.iso.meta")

Usage (leecher side):
    meta = TorrentMeta.load("ubuntu.iso.meta")
"""

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from typing import List

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_PIECE_SIZE: int = 262_144  # 256 KiB


# ---------------------------------------------------------------------------
# TorrentMeta
# ---------------------------------------------------------------------------


@dataclass
class TorrentMeta:
    """
    Immutable descriptor for a shared file.

    Attributes
    ----------
    file_name : str
        Original base name of the file (no directory component).
    file_size : int
        Total size of the file in bytes.
    piece_size : int
        Size of every piece in bytes except (possibly) the last one.
    num_pieces : int
        Total number of pieces — ceil(file_size / piece_size).
    piece_hashes : list[str]
        SHA-1 hex digest for each piece, indexed by piece number.
    info_hash : str
        SHA-1 hex digest of the canonical JSON representation of the
        *info* dictionary (file_name, file_size, piece_size, num_pieces,
        piece_hashes). Used as the unique file identifier in the tracker.
    """

    file_name: str
    file_size: int
    piece_size: int
    num_pieces: int
    piece_hashes: List[str]
    info_hash: str = field(default="", repr=False)

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @staticmethod
    def create(file_path: str, piece_size: int = DEFAULT_PIECE_SIZE) -> "TorrentMeta":
        """
        Read *file_path* from disk, split it into fixed-size pieces, SHA-1
        hash each piece, and return a fully populated TorrentMeta.

        Parameters
        ----------
        file_path : str
            Absolute or relative path to the source file.
        piece_size : int
            Desired piece size in bytes. Defaults to 256 KiB.

        Returns
        -------
        TorrentMeta

        Raises
        ------
        FileNotFoundError
            If *file_path* does not exist.
        ValueError
            If *piece_size* is not a positive integer.
        """
        if piece_size <= 0:
            raise ValueError(f"piece_size must be positive, got {piece_size}")

        file_path = os.path.abspath(file_path)
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"No such file: {file_path!r}")

        file_size = os.path.getsize(file_path)
        num_pieces = math.ceil(file_size / piece_size) if file_size > 0 else 1
        piece_hashes: List[str] = []

        with open(file_path, "rb") as fh:
            for _ in range(num_pieces):
                chunk = fh.read(piece_size)
                piece_hashes.append(hashlib.sha1(chunk).hexdigest())

        info_hash = TorrentMeta._compute_info_hash(
            file_name=os.path.basename(file_path),
            file_size=file_size,
            piece_size=piece_size,
            num_pieces=num_pieces,
            piece_hashes=piece_hashes,
        )

        return TorrentMeta(
            file_name=os.path.basename(file_path),
            file_size=file_size,
            piece_size=piece_size,
            num_pieces=num_pieces,
            piece_hashes=piece_hashes,
            info_hash=info_hash,
        )

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """
        Serialise this descriptor to a JSON file at *path*.

        The file is human-readable and can be shared out-of-band (e.g. over
        email, USB, a web server) to bootstrap a new leecher.
        """
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self._to_dict(), fh, indent=2)

    @staticmethod
    def load(path: str) -> "TorrentMeta":
        """
        Deserialise a TorrentMeta from a JSON file previously written by
        :meth:`save`.

        Parameters
        ----------
        path : str
            Path to the *.meta* file.

        Raises
        ------
        FileNotFoundError
            If *path* does not exist.
        KeyError / ValueError
            If the file is malformed.
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"No such meta file: {path!r}")

        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        # Validate top-level keys
        required = {"file_name", "file_size", "piece_size",
                    "num_pieces", "piece_hashes", "info_hash"}
        missing = required - data.keys()
        if missing:
            raise ValueError(f"Meta file is missing keys: {missing}")

        meta = TorrentMeta(
            file_name=data["file_name"],
            file_size=data["file_size"],
            piece_size=data["piece_size"],
            num_pieces=data["num_pieces"],
            piece_hashes=data["piece_hashes"],
            info_hash=data["info_hash"],
        )

        # Integrity check: recompute info_hash and compare
        expected = TorrentMeta._compute_info_hash(
            file_name=meta.file_name,
            file_size=meta.file_size,
            piece_size=meta.piece_size,
            num_pieces=meta.num_pieces,
            piece_hashes=meta.piece_hashes,
        )
        if expected != meta.info_hash:
            raise ValueError(
                "Meta file is corrupt: info_hash mismatch.\n"
                f"  stored:   {meta.info_hash}\n"
                f"  computed: {expected}"
            )

        return meta

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    def piece_length(self, index: int) -> int:
        """
        Return the actual byte length of piece *index*.
        All pieces are *piece_size* bytes long except the last one, which
        may be shorter if the file size is not a multiple of *piece_size*.
        """
        if index < 0 or index >= self.num_pieces:
            raise IndexError(
                f"Piece index {index} out of range [0, {self.num_pieces})"
            )
        if index == self.num_pieces - 1:
            # Last piece: remainder (or full piece_size if evenly divisible)
            remainder = self.file_size % self.piece_size
            return remainder if remainder != 0 else self.piece_size
        return self.piece_size

    def piece_offset(self, index: int) -> int:
        """Return the byte offset into the file where piece *index* starts."""
        return index * self.piece_size

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _to_dict(self) -> dict:
        return {
            "file_name": self.file_name,
            "file_size": self.file_size,
            "piece_size": self.piece_size,
            "num_pieces": self.num_pieces,
            "piece_hashes": self.piece_hashes,
            "info_hash": self.info_hash,
        }

    @staticmethod
    def _compute_info_hash(
        *,
        file_name: str,
        file_size: int,
        piece_size: int,
        num_pieces: int,
        piece_hashes: List[str],
    ) -> str:
        """
        SHA-1 of the *canonical* JSON representation of the info dictionary.

        The dictionary keys are sorted alphabetically before serialisation so
        that the hash is deterministic regardless of insertion order.
        """
        info = {
            "file_name": file_name,
            "file_size": file_size,
            "num_pieces": num_pieces,
            "piece_hashes": piece_hashes,
            "piece_size": piece_size,
        }
        canonical = json.dumps(info, sort_keys=True, separators=(",", ":"))
        return hashlib.sha1(canonical.encode("utf-8")).hexdigest()

    def __str__(self) -> str:  # pragma: no cover
        return (
            f"TorrentMeta("
            f"file={self.file_name!r}, "
            f"size={self.file_size:,} B, "
            f"pieces={self.num_pieces} × {self.piece_size:,} B, "
            f"info_hash={self.info_hash[:12]}…)"
        )
