"""
tests/test_phase3.py
====================
Unit and integration tests for TrackerServer (tracker.py) and
TrackerClient (tracker_client.py) in Phase 3.

Test classes
────────────
TestTrackerLogic        — In-memory registry, announce, get_peers, TTL eviction
TestTrackerNetwork      — Live TCP socket interaction between TrackerServer and TrackerClient
TestTrackerConcurrency  — Concurrent multi-threaded announces and peer discoveries
TestTrackerHeartbeat    — Background periodic announce / liveness validation

Run with:
    python3 tests/test_phase3.py -v
"""

import hashlib
import os
import socket
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import protocol
from tracker import TrackerServer
from tracker_client import TrackerClient


# ---------------------------------------------------------------------------
# TestTrackerLogic (Direct unit tests on TrackerServer state & methods)
# ---------------------------------------------------------------------------


class TestTrackerLogic(unittest.TestCase):
    """Direct tests on TrackerServer internal methods and registry state."""

    def setUp(self):
        self.tracker = TrackerServer(
            host="127.0.0.1",
            port=0,
            ttl_seconds=1.0,
            sweep_interval=0.2,
            announce_interval=5,
        )
        self.info_hash1 = hashlib.sha1(b"torrent1").hexdigest()
        self.info_hash2 = hashlib.sha1(b"torrent2").hexdigest()

    def tearDown(self):
        self.tracker.stop()

    def test_announce_creates_registry_entry(self):
        data = {
            "action": "ANNOUNCE",
            "info_hash": self.info_hash1,
            "peer_id": "127.0.0.1:6881",
            "bitfield": "ff",
            "port": 6881,
        }
        msg_type, resp = self.tracker._handle_announce(data, ("127.0.0.1", 54321))
        self.assertEqual(msg_type, protocol.MSG_ANNOUNCE_RESP)
        self.assertEqual(resp["status"], "ok")
        self.assertEqual(resp["interval"], 5)

        peers = self.tracker.get_swarm_peers(self.info_hash1)
        self.assertEqual(len(peers), 1)
        p = peers[0]
        self.assertEqual(p["peer_id"], "127.0.0.1:6881")
        self.assertEqual(p["port"], 6881)
        self.assertEqual(p["bitfield"], "ff")
        self.assertAlmostEqual(p["last_seen"], time.time(), delta=1.0)

    def test_announce_updates_existing_peer(self):
        data1 = {
            "action": "ANNOUNCE",
            "info_hash": self.info_hash1,
            "peer_id": "127.0.0.1:6881",
            "bitfield": "00",
            "port": 6881,
        }
        self.tracker._handle_announce(data1, ("127.0.0.1", 54321))

        # Re-announce with updated bitfield
        data2 = {
            "action": "ANNOUNCE",
            "info_hash": self.info_hash1,
            "peer_id": "127.0.0.1:6881",
            "bitfield": "ff",
            "port": 6881,
        }
        self.tracker._handle_announce(data2, ("127.0.0.1", 54321))

        peers = self.tracker.get_swarm_peers(self.info_hash1)
        self.assertEqual(len(peers), 1)
        self.assertEqual(peers[0]["bitfield"], "ff")

    def test_announce_missing_fields_returns_error(self):
        data = {"action": "ANNOUNCE"}
        msg_type, resp = self.tracker._handle_announce(data, ("127.0.0.1", 54321))
        self.assertEqual(resp["status"], "error")
        self.assertIn("Missing required fields", resp["error"])

    def test_get_peers_returns_all_swarm_members(self):
        # Announce 3 peers to info_hash1
        for i in range(3):
            data = {
                "action": "ANNOUNCE",
                "info_hash": self.info_hash1,
                "peer_id": f"127.0.0.1:688{i}",
                "bitfield": f"0{i}",
                "port": 6880 + i,
            }
            self.tracker._handle_announce(data, ("127.0.0.1", 50000 + i))

        msg_type, resp = self.tracker._handle_get_peers({"info_hash": self.info_hash1})
        self.assertEqual(msg_type, protocol.MSG_GET_PEERS_RESP)
        self.assertEqual(resp["status"], "ok")
        self.assertEqual(len(resp["peers"]), 3)
        peer_ids = {p["peer_id"] for p in resp["peers"]}
        self.assertEqual(peer_ids, {"127.0.0.1:6880", "127.0.0.1:6881", "127.0.0.1:6882"})

    def test_swarms_are_isolated(self):
        # Peer A in swarm 1, Peer B in swarm 2
        self.tracker._handle_announce(
            {"info_hash": self.info_hash1, "peer_id": "127.0.0.1:6881"},
            ("127.0.0.1", 50001),
        )
        self.tracker._handle_announce(
            {"info_hash": self.info_hash2, "peer_id": "127.0.0.1:6882"},
            ("127.0.0.1", 50002),
        )

        _, resp1 = self.tracker._handle_get_peers({"info_hash": self.info_hash1})
        _, resp2 = self.tracker._handle_get_peers({"info_hash": self.info_hash2})

        self.assertEqual(len(resp1["peers"]), 1)
        self.assertEqual(resp1["peers"][0]["peer_id"], "127.0.0.1:6881")
        self.assertEqual(len(resp2["peers"]), 1)
        self.assertEqual(resp2["peers"][0]["peer_id"], "127.0.0.1:6882")

    def test_stale_peer_eviction(self):
        # Register a peer and fake its last_seen to 10 seconds ago
        self.tracker._handle_announce(
            {"info_hash": self.info_hash1, "peer_id": "127.0.0.1:6881"},
            ("127.0.0.1", 50001),
        )
        with self.tracker._lock:
            self.tracker._registry[self.info_hash1]["127.0.0.1:6881"]["last_seen"] = time.time() - 10.0

        # Sweep with ttl_seconds=1.0
        evicted = self.tracker.sweep_stale_peers(max_age_secs=1.0)
        self.assertEqual(evicted, 1)

        # GET_PEERS should now return empty list and clean up empty swarm
        _, resp = self.tracker._handle_get_peers({"info_hash": self.info_hash1})
        self.assertEqual(resp["peers"], [])
        self.assertEqual(self.tracker.total_active_peers(), 0)


# ---------------------------------------------------------------------------
# TestTrackerNetwork (Socket communication with TrackerServer)
# ---------------------------------------------------------------------------


class TestTrackerNetwork(unittest.TestCase):
    """End-to-end socket testing between TrackerServer and TrackerClient."""

    def setUp(self):
        # Start TrackerServer on ephemeral port
        self.tracker = TrackerServer(
            host="127.0.0.1",
            port=0,
            ttl_seconds=2.0,
            sweep_interval=0.5,
            announce_interval=2,
        )
        self.tracker_thread = self.tracker.start_in_thread()
        time.sleep(0.05)  # allow socket to bind
        self.port = self.tracker.port
        self.info_hash = hashlib.sha1(b"network_torrent").hexdigest()

    def tearDown(self):
        self.tracker.stop()
        time.sleep(0.05)

    def test_client_announce_and_get_peers(self):
        client1 = TrackerClient(
            tracker_host="127.0.0.1",
            tracker_port=self.port,
            peer_id="127.0.0.1:6001",
            info_hash=self.info_hash,
            listen_port=6001,
        )
        client2 = TrackerClient(
            tracker_host="127.0.0.1",
            tracker_port=self.port,
            peer_id="127.0.0.1:6002",
            info_hash=self.info_hash,
            listen_port=6002,
        )

        resp1 = client1.announce(bitfield="ff")
        self.assertEqual(resp1.get("status"), "ok")

        resp2 = client2.announce(bitfield="00")
        self.assertEqual(resp2.get("status"), "ok")

        peers = client1.get_peers()
        self.assertEqual(len(peers), 2)
        p_ids = {p["peer_id"] for p in peers}
        self.assertEqual(p_ids, {"127.0.0.1:6001", "127.0.0.1:6002"})

    def test_bitfield_provider_callback(self):
        current_bitfield = "0f"

        def get_bitfield():
            return current_bitfield

        client = TrackerClient(
            tracker_host="127.0.0.1",
            tracker_port=self.port,
            peer_id="127.0.0.1:6003",
            info_hash=self.info_hash,
            bitfield_provider=get_bitfield,
        )

        client.announce()
        peers = client.get_peers()
        self.assertEqual(len(peers), 1)
        self.assertEqual(peers[0]["bitfield"], "0f")

        # Update bitfield via provider
        current_bitfield = "ff"
        client.announce()
        peers = client.get_peers()
        self.assertEqual(peers[0]["bitfield"], "ff")


# ---------------------------------------------------------------------------
# TestTrackerConcurrency
# ---------------------------------------------------------------------------


class TestTrackerConcurrency(unittest.TestCase):
    """Stress test concurrent announces and get_peers from multiple threads."""

    def setUp(self):
        self.tracker = TrackerServer(
            host="127.0.0.1",
            port=0,
            ttl_seconds=10.0,
            sweep_interval=1.0,
        )
        self.tracker.start_in_thread()
        time.sleep(0.05)
        self.port = self.tracker.port
        self.info_hash = hashlib.sha1(b"concurrent_torrent").hexdigest()

    def tearDown(self):
        self.tracker.stop()
        time.sleep(0.05)

    def test_concurrent_announces(self):
        num_threads = 30
        errors = []

        def worker(thread_idx: int):
            try:
                client = TrackerClient(
                    tracker_host="127.0.0.1",
                    tracker_port=self.port,
                    peer_id=f"127.0.0.1:{7000 + thread_idx}",
                    info_hash=self.info_hash,
                    listen_port=7000 + thread_idx,
                )
                resp = client.announce(bitfield=f"{thread_idx:02x}")
                if resp.get("status") != "ok":
                    errors.append(f"Thread {thread_idx} announce error: {resp}")

                peers = client.get_peers()
                if not peers:
                    errors.append(f"Thread {thread_idx} got empty peers list")
            except Exception as exc:
                errors.append(f"Thread {thread_idx} exception: {exc}")

        threads = [
            threading.Thread(target=worker, args=(i,))
            for i in range(num_threads)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [], msg="\n".join(errors))
        self.assertEqual(self.tracker.total_active_peers(), num_threads)


# ---------------------------------------------------------------------------
# TestTrackerHeartbeat
# ---------------------------------------------------------------------------


class TestTrackerHeartbeat(unittest.TestCase):
    """Test background heartbeat keeping peer alive, and eviction on stop."""

    def setUp(self):
        self.tracker = TrackerServer(
            host="127.0.0.1",
            port=0,
            ttl_seconds=1.0,      # Peer evicted after 1.0s of inactivity
            sweep_interval=0.2,   # Sweeper runs every 200ms
            announce_interval=1,
        )
        self.tracker.start_in_thread()
        time.sleep(0.05)
        self.port = self.tracker.port
        self.info_hash = hashlib.sha1(b"heartbeat_torrent").hexdigest()

    def tearDown(self):
        self.tracker.stop()
        time.sleep(0.05)

    def test_heartbeat_keeps_peer_alive_then_evicts_after_stop(self):
        client = TrackerClient(
            tracker_host="127.0.0.1",
            tracker_port=self.port,
            peer_id="127.0.0.1:8888",
            info_hash=self.info_hash,
            interval=0.3,         # Announce every 300ms (well within 1.0s TTL)
        )

        client.start_heartbeat()

        # Let heartbeat run for ~0.8s (multiple announces)
        time.sleep(0.8)
        peers = client.get_peers()
        self.assertEqual(len(peers), 1, "Peer should be alive during heartbeat")
        self.assertEqual(peers[0]["peer_id"], "127.0.0.1:8888")

        # Stop heartbeat
        client.stop_heartbeat()

        # Wait > 1.2s for TTL eviction to occur
        time.sleep(1.3)
        self.tracker.sweep_stale_peers()

        # Query tracker again
        client_query = TrackerClient(
            tracker_host="127.0.0.1",
            tracker_port=self.port,
            peer_id="127.0.0.1:9999",
            info_hash=self.info_hash,
        )
        peers_after = client_query.get_peers()
        peer_ids = [p["peer_id"] for p in peers_after]
        self.assertNotIn("127.0.0.1:8888", peer_ids, "Peer 8888 should have been evicted")


# ===========================================================================
# Runner
# ===========================================================================


if __name__ == "__main__":
    unittest.main(verbosity=2)
