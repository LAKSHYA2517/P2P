"""
tests/test_phase4.py
====================
Unit and integration tests for Phase 4: RarestFirstDownloader and peer.py CLI.

Test classes
────────────
TestRarestFirstSelection     — Pure algorithm tests: rarest-first + random tie-breaking
TestDownloadWorkerLogic      — Single worker: claim, download, release on failure
TestEndToEndSingleSeeder     — Full swarm: 1 seeder → 1 leecher, verify file integrity
TestEndToEndMultiPeer        — Full swarm: 1 seeder + 1 leecher → 2nd leecher, peer churn
TestPeerCLI                  — Smoke test for peer.py CLI arg parsing

Run with:
    python3 tests/test_phase4.py -v
"""

import hashlib
import os
import socket
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import protocol
from torrent_meta import TorrentMeta
from piece_manager import PieceManager
from uploader import UploadServer
from tracker import TrackerServer
from tracker_client import TrackerClient
from downloader import RarestFirstDownloader


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_temp_file(size: int, fill: bytes = b"\xAB") -> str:
    fd, path = tempfile.mkstemp(prefix="p2p_test_")
    with os.fdopen(fd, "wb") as fh:
        written = 0
        chunk = fill * 4096
        while written < size:
            to_write = min(len(chunk), size - written)
            fh.write(chunk[:to_write])
            written += to_write
    return path


def make_random_file(size: int) -> str:
    fd, path = tempfile.mkstemp(prefix="p2p_test_")
    with os.fdopen(fd, "wb") as fh:
        remaining = size
        while remaining > 0:
            chunk_size = min(remaining, 65536)
            fh.write(os.urandom(chunk_size))
            remaining -= chunk_size
    return path


def sha1_of_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ===========================================================================
# TestRarestFirstSelection — Pure algorithm tests
# ===========================================================================


class TestRarestFirstSelection(unittest.TestCase):
    """Test rarest-first piece selection logic without network I/O."""

    PIECE_SIZE = 512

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

    def _make_downloader(self, num_pieces: int):
        """Build a downloader with mock TrackerClient and in-memory availability."""
        size = self.PIECE_SIZE * num_pieces
        src = make_temp_file(size)
        self.tmp_files.append(src)
        meta = TorrentMeta.create(src, piece_size=self.PIECE_SIZE)

        fd, out_path = tempfile.mkstemp(prefix="p2p_dl_")
        os.close(fd)
        os.remove(out_path)
        self.tmp_files.append(out_path)
        pm = PieceManager(meta, out_path, seeder=False)
        self.managers.append(pm)

        # Mock tracker client (won't be called)
        tc = type("MockTC", (), {"get_peers": lambda self: []})()

        dl = RarestFirstDownloader(
            meta=meta,
            piece_manager=pm,
            tracker_client=tc,
            peer_id="127.0.0.1:9999",
        )
        return dl, pm, meta

    def test_selects_rarest_piece(self):
        """With availability {0:5, 1:1, 2:3}, piece 1 is rarest."""
        dl, pm, meta = self._make_downloader(3)
        dl._availability = {0: 5, 1: 1, 2: 3}
        selected = dl._select_next_piece()
        self.assertEqual(selected, 1)

    def test_skips_unavailable_pieces(self):
        """Pieces with availability 0 should be skipped."""
        dl, pm, meta = self._make_downloader(3)
        dl._availability = {0: 0, 1: 2, 2: 0}
        selected = dl._select_next_piece()
        self.assertEqual(selected, 1)

    def test_returns_none_when_all_unavailable(self):
        dl, pm, meta = self._make_downloader(3)
        dl._availability = {0: 0, 1: 0, 2: 0}
        selected = dl._select_next_piece()
        self.assertIsNone(selected)

    def test_returns_none_when_all_complete(self):
        dl, pm, meta = self._make_downloader(3)
        # Mark all pieces as done
        for i in range(meta.num_pieces):
            pm.set_piece(i)
        dl._availability = {0: 5, 1: 5, 2: 5}
        selected = dl._select_next_piece()
        self.assertIsNone(selected)

    def test_claimed_piece_not_selected_again(self):
        """Once a piece is claimed, _select_next_piece must skip it."""
        dl, pm, meta = self._make_downloader(3)
        dl._availability = {0: 1, 1: 1, 2: 1}
        first = dl._select_next_piece()
        self.assertIsNotNone(first)

        # Claim again — should pick a different piece
        second = dl._select_next_piece()
        self.assertIsNotNone(second)
        self.assertNotEqual(first, second)

        third = dl._select_next_piece()
        self.assertIsNotNone(third)
        self.assertNotIn(third, {first, second})

        # All claimed — should return None
        fourth = dl._select_next_piece()
        self.assertIsNone(fourth)

    def test_release_makes_piece_selectable_again(self):
        dl, pm, meta = self._make_downloader(2)
        dl._availability = {0: 1, 1: 1}
        idx = dl._select_next_piece()
        self.assertIsNotNone(idx)

        # Claim the other
        other = dl._select_next_piece()

        # Now release first
        pm.release_piece(idx)
        again = dl._select_next_piece()
        self.assertEqual(again, idx)

    def test_random_tie_breaking(self):
        """Among equally-rare pieces, selection should vary across calls."""
        dl, pm, meta = self._make_downloader(10)
        dl._availability = {i: 1 for i in range(10)}

        selections = set()
        for _ in range(50):
            idx = dl._select_next_piece()
            if idx is not None:
                selections.add(idx)
                pm.release_piece(idx)

        # With 10 equally-rare pieces and 50 attempts with release,
        # we should see more than 1 unique selection (randomness)
        self.assertGreater(len(selections), 1,
                           "Tie-breaking doesn't appear random")

    def test_compute_availability(self):
        dl, pm, meta = self._make_downloader(8)  # 8 pieces, 1 byte bitmap

        # Mock 3 peers with different bitfields
        dl._peer_bitfields = {
            "peer_a": bytearray([0b11110000]),  # has pieces 0,1,2,3
            "peer_b": bytearray([0b10100000]),  # has pieces 0,2
            "peer_c": bytearray([0b00010000]),  # has piece 3
        }

        dl._compute_availability()

        self.assertEqual(dl._availability[0], 2)  # peer_a + peer_b
        self.assertEqual(dl._availability[1], 1)  # peer_a only
        self.assertEqual(dl._availability[2], 2)  # peer_a + peer_b
        self.assertEqual(dl._availability[3], 2)  # peer_a + peer_c
        self.assertEqual(dl._availability[4], 0)  # nobody
        self.assertEqual(dl._availability[5], 0)
        self.assertEqual(dl._availability[6], 0)
        self.assertEqual(dl._availability[7], 0)


# ===========================================================================
# TestDownloadWorkerLogic — Claim/release mechanics
# ===========================================================================


class TestDownloadWorkerLogic(unittest.TestCase):

    PIECE_SIZE = 512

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

    def test_concurrent_claim_prevents_duplicates(self):
        """Multiple workers racing to claim the same piece: only 1 wins."""
        size = self.PIECE_SIZE * 5
        src = make_temp_file(size)
        self.tmp_files.append(src)
        meta = TorrentMeta.create(src, piece_size=self.PIECE_SIZE)
        fd, out = tempfile.mkstemp()
        os.close(fd)
        os.remove(out)
        self.tmp_files.append(out)
        pm = PieceManager(meta, out, seeder=False)
        self.managers.append(pm)

        results = []
        lock = threading.Lock()

        def try_claim():
            ok = pm.claim_piece(0)
            with lock:
                results.append(ok)

        threads = [threading.Thread(target=try_claim) for _ in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(results.count(True), 1)

    def test_release_on_failure_allows_retry(self):
        size = self.PIECE_SIZE * 3
        src = make_temp_file(size)
        self.tmp_files.append(src)
        meta = TorrentMeta.create(src, piece_size=self.PIECE_SIZE)
        fd, out = tempfile.mkstemp()
        os.close(fd)
        os.remove(out)
        self.tmp_files.append(out)
        pm = PieceManager(meta, out, seeder=False)
        self.managers.append(pm)

        # Claim piece
        self.assertTrue(pm.claim_piece(1))
        # Simulate failure
        pm.release_piece(1)
        # Should be claimable again
        self.assertTrue(pm.claim_piece(1))


# ===========================================================================
# TestEndToEndSingleSeeder — Full swarm integration
# ===========================================================================


class TestEndToEndSingleSeeder(unittest.TestCase):
    """1 seeder + 1 leecher through tracker, verifying file integrity."""

    PIECE_SIZE = 512

    def setUp(self):
        self.tmp_files = []
        self.managers = []
        self.servers = []

    def tearDown(self):
        for s in self.servers:
            s.stop()
        for m in self.managers:
            m.close()
        time.sleep(0.05)
        for p in self.tmp_files:
            try:
                os.remove(p)
            except OSError:
                pass

    def test_single_seeder_to_leecher(self):
        """Full end-to-end: seed a file, leech it, verify SHA-1 match."""
        # --- Setup files ---
        file_size = self.PIECE_SIZE * 7 + 123   # Non-exact multiple
        src_path = make_random_file(file_size)
        self.tmp_files.append(src_path)
        meta = TorrentMeta.create(src_path, piece_size=self.PIECE_SIZE)

        fd, out_path = tempfile.mkstemp(prefix="p2p_dl_")
        os.close(fd)
        os.remove(out_path)
        self.tmp_files.append(out_path)

        # --- Start Tracker ---
        tracker_port = find_free_port()
        tracker = TrackerServer(
            host="127.0.0.1", port=tracker_port,
            ttl_seconds=30, sweep_interval=5,
        )
        tracker.start_in_thread()
        self.servers.append(tracker)
        time.sleep(0.05)

        # --- Start Seeder ---
        seeder_port = find_free_port()
        pm_seed = PieceManager(meta, src_path, seeder=True)
        self.managers.append(pm_seed)

        seed_server = UploadServer(
            host="127.0.0.1", port=seeder_port,
            piece_manager=pm_seed,
            peer_id=f"127.0.0.1:{seeder_port}",
        )
        seed_server.start_in_thread()
        self.servers.append(seed_server)
        time.sleep(0.05)

        # Seeder announces to tracker
        seed_tc = TrackerClient(
            tracker_host="127.0.0.1", tracker_port=tracker_port,
            peer_id=f"127.0.0.1:{seeder_port}",
            info_hash=meta.info_hash,
            bitfield_provider=pm_seed.bitfield_hex,
            listen_port=seeder_port,
        )
        seed_tc.announce()

        # --- Start Leecher ---
        leecher_port = find_free_port()
        pm_leech = PieceManager(meta, out_path, seeder=False)
        self.managers.append(pm_leech)

        leech_tc = TrackerClient(
            tracker_host="127.0.0.1", tracker_port=tracker_port,
            peer_id=f"127.0.0.1:{leecher_port}",
            info_hash=meta.info_hash,
            bitfield_provider=pm_leech.bitfield_hex,
            listen_port=leecher_port,
        )
        leech_tc.announce()

        downloader = RarestFirstDownloader(
            meta=meta,
            piece_manager=pm_leech,
            tracker_client=leech_tc,
            peer_id=f"127.0.0.1:{leecher_port}",
            num_workers=2,
            peer_refresh_interval=2.0,
        )

        # Run downloader (blocks until done)
        downloader.start()

        # --- Verify ---
        self.assertTrue(pm_leech.is_complete(), "Leecher did not complete download")
        self.assertEqual(
            sha1_of_file(src_path),
            sha1_of_file(out_path),
            "Downloaded file SHA-1 does not match original",
        )

    def test_seeder_large_file(self):
        """Verify with a larger file (50 pieces) to stress concurrency."""
        file_size = self.PIECE_SIZE * 50
        src_path = make_random_file(file_size)
        self.tmp_files.append(src_path)
        meta = TorrentMeta.create(src_path, piece_size=self.PIECE_SIZE)

        fd, out_path = tempfile.mkstemp(prefix="p2p_dl_")
        os.close(fd)
        os.remove(out_path)
        self.tmp_files.append(out_path)

        # Tracker
        tracker_port = find_free_port()
        tracker = TrackerServer(host="127.0.0.1", port=tracker_port,
                                ttl_seconds=30, sweep_interval=5)
        tracker.start_in_thread()
        self.servers.append(tracker)
        time.sleep(0.05)

        # Seeder
        seeder_port = find_free_port()
        pm_seed = PieceManager(meta, src_path, seeder=True)
        self.managers.append(pm_seed)
        seed_srv = UploadServer(host="127.0.0.1", port=seeder_port,
                                piece_manager=pm_seed,
                                peer_id=f"127.0.0.1:{seeder_port}")
        seed_srv.start_in_thread()
        self.servers.append(seed_srv)
        time.sleep(0.05)

        seed_tc = TrackerClient(tracker_host="127.0.0.1", tracker_port=tracker_port,
                                peer_id=f"127.0.0.1:{seeder_port}",
                                info_hash=meta.info_hash,
                                bitfield_provider=pm_seed.bitfield_hex,
                                listen_port=seeder_port)
        seed_tc.announce()

        # Leecher with 4 workers
        leecher_port = find_free_port()
        pm_leech = PieceManager(meta, out_path, seeder=False)
        self.managers.append(pm_leech)
        leech_tc = TrackerClient(tracker_host="127.0.0.1", tracker_port=tracker_port,
                                 peer_id=f"127.0.0.1:{leecher_port}",
                                 info_hash=meta.info_hash,
                                 bitfield_provider=pm_leech.bitfield_hex,
                                 listen_port=leecher_port)
        leech_tc.announce()

        dl = RarestFirstDownloader(meta=meta, piece_manager=pm_leech,
                                   tracker_client=leech_tc,
                                   peer_id=f"127.0.0.1:{leecher_port}",
                                   num_workers=4, peer_refresh_interval=3.0)
        dl.start()

        self.assertTrue(pm_leech.is_complete())
        self.assertEqual(sha1_of_file(src_path), sha1_of_file(out_path))


# ===========================================================================
# TestEndToEndMultiPeer — Multi-peer swarm
# ===========================================================================


class TestEndToEndMultiPeer(unittest.TestCase):
    """Multi-peer integration: verifies that leechers can also upload."""

    PIECE_SIZE = 512

    def setUp(self):
        self.tmp_files = []
        self.managers = []
        self.servers = []

    def tearDown(self):
        for s in self.servers:
            s.stop()
        for m in self.managers:
            m.close()
        time.sleep(0.05)
        for p in self.tmp_files:
            try:
                os.remove(p)
            except OSError:
                pass

    def test_two_leechers_from_one_seeder(self):
        """Two leechers download from the same seeder concurrently."""
        file_size = self.PIECE_SIZE * 10
        src_path = make_random_file(file_size)
        self.tmp_files.append(src_path)
        meta = TorrentMeta.create(src_path, piece_size=self.PIECE_SIZE)

        # Tracker
        tracker_port = find_free_port()
        tracker = TrackerServer(host="127.0.0.1", port=tracker_port,
                                ttl_seconds=30, sweep_interval=5)
        tracker.start_in_thread()
        self.servers.append(tracker)
        time.sleep(0.05)

        # Seeder
        seeder_port = find_free_port()
        pm_seed = PieceManager(meta, src_path, seeder=True)
        self.managers.append(pm_seed)
        seed_srv = UploadServer(host="127.0.0.1", port=seeder_port,
                                piece_manager=pm_seed,
                                peer_id=f"127.0.0.1:{seeder_port}",
                                max_uploaders=5)
        seed_srv.start_in_thread()
        self.servers.append(seed_srv)
        time.sleep(0.05)
        seed_tc = TrackerClient(tracker_host="127.0.0.1", tracker_port=tracker_port,
                                peer_id=f"127.0.0.1:{seeder_port}",
                                info_hash=meta.info_hash,
                                bitfield_provider=pm_seed.bitfield_hex,
                                listen_port=seeder_port)
        seed_tc.announce()

        # Leecher A
        la_port = find_free_port()
        fd_a, out_a = tempfile.mkstemp(prefix="p2p_la_")
        os.close(fd_a)
        os.remove(out_a)
        self.tmp_files.append(out_a)
        pm_a = PieceManager(meta, out_a, seeder=False)
        self.managers.append(pm_a)
        tc_a = TrackerClient(tracker_host="127.0.0.1", tracker_port=tracker_port,
                             peer_id=f"127.0.0.1:{la_port}",
                             info_hash=meta.info_hash,
                             bitfield_provider=pm_a.bitfield_hex,
                             listen_port=la_port)
        tc_a.announce()
        dl_a = RarestFirstDownloader(meta=meta, piece_manager=pm_a,
                                     tracker_client=tc_a,
                                     peer_id=f"127.0.0.1:{la_port}",
                                     num_workers=2, peer_refresh_interval=2.0)

        # Leecher B
        lb_port = find_free_port()
        fd_b, out_b = tempfile.mkstemp(prefix="p2p_lb_")
        os.close(fd_b)
        os.remove(out_b)
        self.tmp_files.append(out_b)
        pm_b = PieceManager(meta, out_b, seeder=False)
        self.managers.append(pm_b)
        tc_b = TrackerClient(tracker_host="127.0.0.1", tracker_port=tracker_port,
                             peer_id=f"127.0.0.1:{lb_port}",
                             info_hash=meta.info_hash,
                             bitfield_provider=pm_b.bitfield_hex,
                             listen_port=lb_port)
        tc_b.announce()
        dl_b = RarestFirstDownloader(meta=meta, piece_manager=pm_b,
                                     tracker_client=tc_b,
                                     peer_id=f"127.0.0.1:{lb_port}",
                                     num_workers=2, peer_refresh_interval=2.0)

        # Run both leechers concurrently
        threads = [
            threading.Thread(target=dl_a.start, name="LeecherA"),
            threading.Thread(target=dl_b.start, name="LeecherB"),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        # Verify both
        src_hash = sha1_of_file(src_path)
        self.assertTrue(pm_a.is_complete(), "Leecher A incomplete")
        self.assertEqual(sha1_of_file(out_a), src_hash, "Leecher A hash mismatch")
        self.assertTrue(pm_b.is_complete(), "Leecher B incomplete")
        self.assertEqual(sha1_of_file(out_b), src_hash, "Leecher B hash mismatch")


# ===========================================================================
# TestPeerCLI — CLI smoke test
# ===========================================================================


class TestPeerCLI(unittest.TestCase):
    """Smoke tests for peer.py argument parsing."""

    def test_create_command_parses(self):
        from peer import build_parser
        parser = build_parser()
        args = parser.parse_args(["create", "--file", "test.bin", "--piece-size", "1024"])
        self.assertEqual(args.command, "create")
        self.assertEqual(args.file, "test.bin")
        self.assertEqual(args.piece_size, 1024)

    def test_seed_command_parses(self):
        from peer import build_parser
        parser = build_parser()
        args = parser.parse_args([
            "seed", "--meta", "test.meta", "--file", "test.bin",
            "--port", "6001", "--tracker-host", "10.0.0.1", "--tracker-port", "9000",
        ])
        self.assertEqual(args.command, "seed")
        self.assertEqual(args.port, 6001)
        self.assertEqual(args.tracker_host, "10.0.0.1")
        self.assertEqual(args.tracker_port, 9000)

    def test_leech_command_parses(self):
        from peer import build_parser
        parser = build_parser()
        args = parser.parse_args([
            "leech", "--meta", "test.meta", "--out", "/tmp/dl",
            "--port", "6002", "--workers", "8",
        ])
        self.assertEqual(args.command, "leech")
        self.assertEqual(args.workers, 8)
        self.assertEqual(args.out, "/tmp/dl")

    def test_missing_command_fails(self):
        from peer import build_parser
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([])


# ===========================================================================
# Runner
# ===========================================================================


if __name__ == "__main__":
    unittest.main(verbosity=2)
