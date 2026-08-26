"""
tests/test_phase1.py
====================
Unit tests for TorrentMeta and PieceManager (Phase 1).

Run with:
    python -m pytest tests/test_phase1.py -v
or:
    python tests/test_phase1.py
"""

import hashlib
import math
import os
import sys
import tempfile
import threading
import time
import unittest

# Make the project root importable regardless of where pytest is invoked from
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from torrent_meta import TorrentMeta, DEFAULT_PIECE_SIZE
from piece_manager import PieceManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_temp_file(size_bytes: int, fill: bytes = b"\xAB") -> str:
    """Write a deterministic temp file of exactly *size_bytes* and return its path."""
    fd, path = tempfile.mkstemp(prefix="p2p_test_")
    with os.fdopen(fd, "wb") as fh:
        written = 0
        chunk = fill * 4096
        while written < size_bytes:
            to_write = min(len(chunk), size_bytes - written)
            fh.write(chunk[:to_write])
            written += to_write
    return path


def sha1_of_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ===========================================================================
# TorrentMeta tests
# ===========================================================================


class TestTorrentMetaCreate(unittest.TestCase):

    def setUp(self):
        self.tmp_files = []

    def tearDown(self):
        for p in self.tmp_files:
            try:
                os.remove(p)
            except OSError:
                pass

    def _tmp(self, size: int, fill: bytes = b"\xAB") -> str:
        p = make_temp_file(size, fill)
        self.tmp_files.append(p)
        return p

    # --- Basic structure ---

    def test_num_pieces_exact_multiple(self):
        """File size exactly divisible by piece_size → no partial last piece."""
        piece_size = 1024
        path = self._tmp(piece_size * 4)
        meta = TorrentMeta.create(path, piece_size=piece_size)
        self.assertEqual(meta.num_pieces, 4)
        self.assertEqual(len(meta.piece_hashes), 4)

    def test_num_pieces_with_remainder(self):
        """ceil division: 5 pieces for 4.5 piece-sizes worth of data."""
        piece_size = 1024
        path = self._tmp(piece_size * 4 + 512)
        meta = TorrentMeta.create(path, piece_size=piece_size)
        self.assertEqual(meta.num_pieces, 5)

    def test_piece_length_last_partial(self):
        piece_size = 1024
        tail = 300
        path = self._tmp(piece_size * 3 + tail)
        meta = TorrentMeta.create(path, piece_size=piece_size)
        self.assertEqual(meta.piece_length(meta.num_pieces - 1), tail)

    def test_piece_length_last_exact(self):
        piece_size = 1024
        path = self._tmp(piece_size * 3)
        meta = TorrentMeta.create(path, piece_size=piece_size)
        # Last piece is a full piece_size
        self.assertEqual(meta.piece_length(meta.num_pieces - 1), piece_size)

    def test_file_size_recorded(self):
        size = 98_765
        path = self._tmp(size)
        meta = TorrentMeta.create(path, piece_size=DEFAULT_PIECE_SIZE)
        self.assertEqual(meta.file_size, size)

    def test_file_name_is_basename(self):
        path = self._tmp(1024)
        meta = TorrentMeta.create(path)
        self.assertEqual(meta.file_name, os.path.basename(path))

    # --- Hashing ---

    def test_info_hash_is_stable(self):
        """Same file → same info_hash every time."""
        path = self._tmp(DEFAULT_PIECE_SIZE * 2)
        h1 = TorrentMeta.create(path).info_hash
        h2 = TorrentMeta.create(path).info_hash
        self.assertEqual(h1, h2)

    def test_info_hash_changes_with_content(self):
        """Different content → different info_hash."""
        p1 = self._tmp(1024, fill=b"\xAA")
        p2 = self._tmp(1024, fill=b"\xBB")
        self.assertNotEqual(
            TorrentMeta.create(p1).info_hash,
            TorrentMeta.create(p2).info_hash,
        )

    def test_piece_hashes_match_content(self):
        """Re-hash the raw file bytes and compare against stored piece_hashes."""
        piece_size = 1024
        path = self._tmp(piece_size * 3 + 100)
        meta = TorrentMeta.create(path, piece_size=piece_size)
        with open(path, "rb") as fh:
            for i, expected_hash in enumerate(meta.piece_hashes):
                chunk = fh.read(piece_size)
                self.assertEqual(
                    hashlib.sha1(chunk).hexdigest(),
                    expected_hash,
                    msg=f"Hash mismatch at piece {i}",
                )

    def test_info_hash_format(self):
        """info_hash must be a 40-char lowercase hex string."""
        path = self._tmp(1024)
        meta = TorrentMeta.create(path)
        self.assertRegex(meta.info_hash, r"^[0-9a-f]{40}$")

    # --- Edge cases ---

    def test_empty_file(self):
        """Zero-byte file → 1 piece with hash of empty bytes."""
        path = self._tmp(0)
        meta = TorrentMeta.create(path)
        self.assertEqual(meta.num_pieces, 1)
        self.assertEqual(meta.file_size, 0)
        self.assertEqual(meta.piece_hashes[0], hashlib.sha1(b"").hexdigest())

    def test_invalid_piece_size_raises(self):
        path = self._tmp(1024)
        with self.assertRaises(ValueError):
            TorrentMeta.create(path, piece_size=0)
        with self.assertRaises(ValueError):
            TorrentMeta.create(path, piece_size=-512)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            TorrentMeta.create("/nonexistent/path/file.dat")

    def test_piece_offset(self):
        piece_size = 512
        path = self._tmp(piece_size * 5)
        meta = TorrentMeta.create(path, piece_size=piece_size)
        for i in range(meta.num_pieces):
            self.assertEqual(meta.piece_offset(i), i * piece_size)

    def test_piece_index_out_of_range(self):
        path = self._tmp(1024)
        meta = TorrentMeta.create(path)
        with self.assertRaises(IndexError):
            meta.piece_length(-1)
        with self.assertRaises(IndexError):
            meta.piece_length(meta.num_pieces)


class TestTorrentMetaSaveLoad(unittest.TestCase):

    def setUp(self):
        self.tmp_files = []

    def tearDown(self):
        for p in self.tmp_files:
            try:
                os.remove(p)
            except OSError:
                pass

    def _tmp(self, size: int) -> str:
        p = make_temp_file(size)
        self.tmp_files.append(p)
        return p

    def _tmp_meta(self) -> str:
        fd, path = tempfile.mkstemp(suffix=".meta")
        os.close(fd)
        self.tmp_files.append(path)
        return path

    def test_round_trip(self):
        """save() then load() produces an identical TorrentMeta."""
        piece_size = 512
        file_path = self._tmp(piece_size * 7 + 200)
        original = TorrentMeta.create(file_path, piece_size=piece_size)
        meta_path = self._tmp_meta()
        original.save(meta_path)
        loaded = TorrentMeta.load(meta_path)

        self.assertEqual(original.file_name, loaded.file_name)
        self.assertEqual(original.file_size, loaded.file_size)
        self.assertEqual(original.piece_size, loaded.piece_size)
        self.assertEqual(original.num_pieces, loaded.num_pieces)
        self.assertEqual(original.piece_hashes, loaded.piece_hashes)
        self.assertEqual(original.info_hash, loaded.info_hash)

    def test_load_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            TorrentMeta.load("/nonexistent/file.meta")

    def test_load_corrupt_info_hash_raises(self):
        """Tamper with info_hash in the JSON → load() raises ValueError."""
        import json
        file_path = self._tmp(1024)
        original = TorrentMeta.create(file_path)
        meta_path = self._tmp_meta()
        original.save(meta_path)

        # Tamper
        with open(meta_path, "r") as fh:
            data = json.load(fh)
        data["info_hash"] = "0" * 40
        with open(meta_path, "w") as fh:
            json.dump(data, fh)

        with self.assertRaises(ValueError):
            TorrentMeta.load(meta_path)

    def test_load_missing_key_raises(self):
        """A meta file with a missing key should raise ValueError."""
        import json
        file_path = self._tmp(1024)
        original = TorrentMeta.create(file_path)
        meta_path = self._tmp_meta()
        original.save(meta_path)

        with open(meta_path, "r") as fh:
            data = json.load(fh)
        del data["piece_hashes"]
        with open(meta_path, "w") as fh:
            json.dump(data, fh)

        with self.assertRaises((ValueError, KeyError)):
            TorrentMeta.load(meta_path)


# ===========================================================================
# PieceManager tests
# ===========================================================================


class TestPieceManagerSeeder(unittest.TestCase):

    def setUp(self):
        self.tmp_files = []
        self.managers = []

    def tearDown(self):
        for m in self.managers:
            m.close()
        for p in self.tmp_files:
            try:
                os.remove(p)
            except OSError:
                pass

    def _make_seeder(self, size: int, piece_size: int = 512):
        path = make_temp_file(size)
        self.tmp_files.append(path)
        meta = TorrentMeta.create(path, piece_size=piece_size)
        pm = PieceManager(meta, path, seeder=True)
        self.managers.append(pm)
        return pm, meta, path

    def test_seeder_has_all_pieces(self):
        pm, meta, _ = self._make_seeder(512 * 5)
        for i in range(meta.num_pieces):
            self.assertTrue(pm.have_piece(i), msg=f"Missing piece {i}")

    def test_seeder_is_complete(self):
        pm, _, _ = self._make_seeder(512 * 3)
        self.assertTrue(pm.is_complete())

    def test_seeder_missing_pieces_empty(self):
        pm, _, _ = self._make_seeder(512 * 3)
        self.assertEqual(pm.missing_pieces(), [])

    def test_seeder_completion_100(self):
        pm, _, _ = self._make_seeder(512 * 4)
        self.assertAlmostEqual(pm.completion_percent(), 100.0)

    def test_read_piece_round_trip(self):
        """read_piece() returns the exact bytes from the original file."""
        size = 512 * 3 + 100
        piece_size = 512
        pm, meta, path = self._make_seeder(size, piece_size=piece_size)
        with open(path, "rb") as fh:
            for i in range(meta.num_pieces):
                fh.seek(i * piece_size)
                expected = fh.read(meta.piece_length(i))
                self.assertEqual(pm.read_piece(i), expected, msg=f"Piece {i} mismatch")

    def test_seeder_trailing_bits_zero(self):
        """Trailing unused bits in the last bitmap byte must be 0."""
        # 9 pieces → 2 bytes; bit 8 is MSB of byte 1, bits 1-6 of byte 1 unused
        pm, meta, _ = self._make_seeder(512 * 9, piece_size=512)
        self.assertEqual(meta.num_pieces, 9)
        # Byte 1 should have only the top 1 bit set (piece 8) = 0x80
        self.assertEqual(pm._bitmap[1], 0x80)


class TestPieceManagerLeecher(unittest.TestCase):

    def setUp(self):
        self.tmp_files = []
        self.managers = []

    def tearDown(self):
        for m in self.managers:
            m.close()
        for p in self.tmp_files:
            try:
                os.remove(p)
            except OSError:
                pass

    def _make_leecher(self, source_path: str, meta: TorrentMeta):
        fd, out_path = tempfile.mkstemp(prefix="p2p_dl_")
        os.close(fd)
        os.remove(out_path)          # let PieceManager create & pre-allocate it
        self.tmp_files.append(out_path)
        pm = PieceManager(meta, out_path, seeder=False)
        self.managers.append(pm)
        return pm, out_path

    def _source(self, size: int, piece_size: int = 512):
        path = make_temp_file(size)
        self.tmp_files.append(path)
        meta = TorrentMeta.create(path, piece_size=piece_size)
        return path, meta

    # --- Bitmap starts empty ---

    def test_leecher_no_pieces_initially(self):
        src, meta = self._source(512 * 4)
        pm, _ = self._make_leecher(src, meta)
        for i in range(meta.num_pieces):
            self.assertFalse(pm.have_piece(i))

    def test_leecher_not_complete_initially(self):
        src, meta = self._source(512 * 4)
        pm, _ = self._make_leecher(src, meta)
        self.assertFalse(pm.is_complete())

    def test_missing_pieces_all_at_start(self):
        src, meta = self._source(512 * 4)
        pm, _ = self._make_leecher(src, meta)
        self.assertEqual(pm.missing_pieces(), list(range(meta.num_pieces)))

    # --- write_piece ---

    def test_write_piece_valid_hash(self):
        src, meta = self._source(512 * 3)
        pm_seed = PieceManager(meta, src, seeder=True)
        self.managers.append(pm_seed)
        pm_leech, out_path = self._make_leecher(src, meta)

        piece_data = pm_seed.read_piece(0)
        result = pm_leech.write_piece(0, piece_data)
        self.assertTrue(result)
        self.assertTrue(pm_leech.have_piece(0))
        pm_seed.close()

    def test_write_piece_invalid_hash_returns_false(self):
        src, meta = self._source(512 * 3)
        pm_leech, _ = self._make_leecher(src, meta)
        corrupted = b"\xFF" * meta.piece_length(0)
        result = pm_leech.write_piece(0, corrupted)
        self.assertFalse(result)
        self.assertFalse(pm_leech.have_piece(0))  # bit stays 0

    def test_write_piece_updates_bitmap(self):
        src, meta = self._source(512 * 3)
        pm_seed = PieceManager(meta, src, seeder=True)
        self.managers.append(pm_seed)
        pm_leech, _ = self._make_leecher(src, meta)

        for i in range(meta.num_pieces):
            data = pm_seed.read_piece(i)
            pm_leech.write_piece(i, data)

        self.assertTrue(pm_leech.is_complete())
        pm_seed.close()

    def test_write_produces_identical_file(self):
        """After writing all pieces, the output file must be byte-for-byte identical."""
        size = 512 * 5 + 77
        src, meta = self._source(size, piece_size=512)
        pm_seed = PieceManager(meta, src, seeder=True)
        self.managers.append(pm_seed)
        pm_leech, out_path = self._make_leecher(src, meta)

        for i in range(meta.num_pieces):
            data = pm_seed.read_piece(i)
            pm_leech.write_piece(i, data)

        pm_seed.close()
        pm_leech.close()
        self.managers.clear()   # already closed

        self.assertEqual(sha1_of_file(src), sha1_of_file(out_path))

    # --- claim / release ---

    def test_claim_piece_success(self):
        src, meta = self._source(512 * 4)
        pm, _ = self._make_leecher(src, meta)
        self.assertTrue(pm.claim_piece(0))

    def test_claim_piece_already_in_flight_returns_false(self):
        src, meta = self._source(512 * 4)
        pm, _ = self._make_leecher(src, meta)
        pm.claim_piece(1)
        self.assertFalse(pm.claim_piece(1))  # already claimed

    def test_release_piece_allows_reclaim(self):
        src, meta = self._source(512 * 4)
        pm, _ = self._make_leecher(src, meta)
        pm.claim_piece(2)
        pm.release_piece(2)
        self.assertTrue(pm.claim_piece(2))

    def test_claim_already_downloaded_returns_false(self):
        src, meta = self._source(512 * 3)
        pm_seed = PieceManager(meta, src, seeder=True)
        self.managers.append(pm_seed)
        pm_leech, _ = self._make_leecher(src, meta)

        data = pm_seed.read_piece(0)
        pm_leech.write_piece(0, data)    # marks bitmap bit 0
        self.assertFalse(pm_leech.claim_piece(0))
        pm_seed.close()

    def test_missing_pieces_excludes_in_flight(self):
        src, meta = self._source(512 * 5)
        pm, _ = self._make_leecher(src, meta)
        pm.claim_piece(2)
        pm.claim_piece(4)
        missing = pm.missing_pieces()
        self.assertNotIn(2, missing)
        self.assertNotIn(4, missing)

    # --- Thread-safety ---

    def test_concurrent_claim_only_one_succeeds(self):
        """
        100 threads all race to claim the same piece — exactly 1 should win.
        """
        src, meta = self._source(512 * 2)
        pm, _ = self._make_leecher(src, meta)

        results = []
        lock = threading.Lock()

        def try_claim():
            ok = pm.claim_piece(0)
            with lock:
                results.append(ok)

        threads = [threading.Thread(target=try_claim) for _ in range(100)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        successful = results.count(True)
        self.assertEqual(successful, 1, msg=f"Expected 1 winner, got {successful}")

    def test_concurrent_write_different_pieces(self):
        """
        N threads each write a different piece — all should succeed without
        corrupting the bitmap or the file.
        """
        n = 8
        size = 512 * n
        src, meta = self._source(size, piece_size=512)
        pm_seed = PieceManager(meta, src, seeder=True)
        self.managers.append(pm_seed)
        pm_leech, _ = self._make_leecher(src, meta)

        errors = []

        def write_piece(i):
            try:
                data = pm_seed.read_piece(i)
                ok = pm_leech.write_piece(i, data)
                if not ok:
                    errors.append(f"Piece {i}: write returned False")
            except Exception as exc:
                errors.append(f"Piece {i}: {exc}")

        threads = [threading.Thread(target=write_piece, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        pm_seed.close()
        self.assertEqual(errors, [], msg="\n".join(errors))
        self.assertTrue(pm_leech.is_complete())

    # --- Bitfield serialisation ---

    def test_bitfield_round_trip(self):
        src, meta = self._source(512 * 8)
        pm_seed = PieceManager(meta, src, seeder=True)
        self.managers.append(pm_seed)
        hex_str = pm_seed.bitfield_hex()
        raw = PieceManager.bitfield_from_hex(hex_str, meta.num_pieces)
        # All pieces should show as "have" in the reconstructed bitfield
        for i in range(meta.num_pieces):
            self.assertTrue(
                PieceManager.has_piece_in_bitfield(raw, i),
                msg=f"Piece {i} missing from round-tripped bitfield",
            )

    def test_has_piece_in_bitfield_empty(self):
        src, meta = self._source(512 * 4)
        pm_leech, _ = self._make_leecher(src, meta)
        raw = pm_leech.bitfield_bytes()
        for i in range(meta.num_pieces):
            self.assertFalse(PieceManager.has_piece_in_bitfield(bytearray(raw), i))

    # --- Edge cases ---

    def test_out_of_range_index_raises(self):
        src, meta = self._source(512 * 2)
        pm, _ = self._make_leecher(src, meta)
        with self.assertRaises(IndexError):
            pm.have_piece(meta.num_pieces)
        with self.assertRaises(IndexError):
            pm.have_piece(-1)
        with self.assertRaises(IndexError):
            pm.claim_piece(meta.num_pieces)

    def test_context_manager(self):
        src, meta = self._source(512)
        fd, out_path = tempfile.mkstemp()
        os.close(fd)
        os.remove(out_path)
        self.tmp_files.append(out_path)
        with PieceManager(meta, out_path, seeder=False) as pm:
            self.assertFalse(pm.is_complete())
        # File handle should be closed — a second close should be a no-op
        pm.close()


# ===========================================================================
# Runner
# ===========================================================================


if __name__ == "__main__":
    unittest.main(verbosity=2)
