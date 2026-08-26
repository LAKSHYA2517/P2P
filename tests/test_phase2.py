"""
tests/test_phase2.py
====================
Unit and integration tests for protocol.py and uploader.py (Phase 2).

Test classes
────────────
TestRecvAll            — recvall() against a mock fragmented socket
TestProtocolCodec      — encode/decode round-trips (pure, no I/O)
TestFrameIntegrity     — send_message / recv_message over a socketpair
TestUploadSessionLoop  — full loopback: UploadSession serves a real leecher
TestUploadServerCap    — semaphore rejects connections beyond max_uploaders

Run with:
    python3 -m unittest tests/test_phase2.py -v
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
from piece_manager import PieceManager
from torrent_meta import TorrentMeta
from uploader import UploadServer, UploadSession


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_temp_file(size: int, fill: bytes = b"\xAB") -> str:
    """Write a deterministic temp file of exactly *size* bytes."""
    fd, path = tempfile.mkstemp(prefix="p2p_test_")
    with os.fdopen(fd, "wb") as fh:
        written = 0
        chunk = fill * 4096
        while written < size:
            to_write = min(len(chunk), size - written)
            fh.write(chunk[:to_write])
            written += to_write
    return path


class _FragmentedSocket:
    """
    Drop-in for ``socket.socket.recv_into`` that returns data in tiny chunks.

    Used to verify that ``recvall`` correctly handles TCP fragmentation
    without a real network.

    Parameters
    ----------
    data : bytes
        The byte stream to serve.
    fragment_size : int
        Maximum bytes returned per ``recv_into`` call.  Default 1 ensures
        the worst-case fragmentation path is exercised.
    close_after : int | None
        If set, simulate EOF (return 0) after this many bytes.
    """

    def __init__(self, data: bytes, fragment_size: int = 1, close_after=None):
        self._data         = data
        self._pos          = 0
        self._fragment_size = fragment_size
        self._close_after  = close_after

    def recv_into(self, buf, nbytes: int) -> int:
        if self._close_after is not None and self._pos >= self._close_after:
            return 0    # simulate EOF
        if self._pos >= len(self._data):
            return 0

        to_read = min(self._fragment_size, nbytes, len(self._data) - self._pos)
        chunk   = self._data[self._pos : self._pos + to_read]
        buf[:to_read] = chunk
        self._pos += to_read
        return to_read


def _socketpair():
    """Return a connected (client_sock, server_sock) pair on loopback."""
    # socket.socketpair() is available on Unix; on Windows use a manual connect.
    try:
        return socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    except AttributeError:
        # Windows fallback
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        cli.connect(("127.0.0.1", port))
        conn, _ = srv.accept()
        srv.close()
        return cli, conn


# ===========================================================================
# TestRecvAll
# ===========================================================================


class TestRecvAll(unittest.TestCase):
    """Verify recvall() handles fragmentation, exact reads, and EOF."""

    def test_single_recv_exact(self):
        """Data arrives in one chunk — trivial but must still work."""
        data = b"Hello, World!"
        sock = _FragmentedSocket(data, fragment_size=len(data))
        result = protocol.recvall(sock, len(data))
        self.assertEqual(result, data)

    def test_byte_by_byte_fragmentation(self):
        """Worst case: recv_into returns 1 byte at a time."""
        data = bytes(range(256))
        sock = _FragmentedSocket(data, fragment_size=1)
        result = protocol.recvall(sock, len(data))
        self.assertEqual(result, data)

    def test_arbitrary_fragment_size(self):
        """Random fragment sizes — still reconstructs the full payload."""
        data = os.urandom(1024)
        sock = _FragmentedSocket(data, fragment_size=37)
        result = protocol.recvall(sock, len(data))
        self.assertEqual(result, data)

    def test_zero_bytes(self):
        """recvall(sock, 0) returns empty bytes immediately."""
        sock = _FragmentedSocket(b"irrelevant", fragment_size=1)
        result = protocol.recvall(sock, 0)
        self.assertEqual(result, b"")

    def test_eof_mid_read_raises_connection_error(self):
        """Simulate the peer closing the connection before all bytes arrive."""
        data = b"partial"
        # close_after=3 means EOF after 3 bytes; we ask for 7
        sock = _FragmentedSocket(data, fragment_size=1, close_after=3)
        with self.assertRaises(ConnectionError):
            protocol.recvall(sock, len(data))

    def test_immediate_eof_raises_connection_error(self):
        """Peer closes immediately — first recv_into returns 0."""
        sock = _FragmentedSocket(b"", fragment_size=1)
        with self.assertRaises(ConnectionError):
            protocol.recvall(sock, 5)

    def test_returns_bytes_not_bytearray(self):
        """recvall must return bytes, not a mutable bytearray."""
        sock = _FragmentedSocket(b"\x01\x02\x03", fragment_size=1)
        result = protocol.recvall(sock, 3)
        self.assertIsInstance(result, bytes)


# ===========================================================================
# TestProtocolCodec
# ===========================================================================


class TestProtocolCodec(unittest.TestCase):
    """
    Pure encode/decode round-trip tests.
    No sockets involved — just bytes → bytes validation.
    """

    # --- Empty-payload messages ---

    def _check_empty(self, encode_fn, expected_type):
        frame = encode_fn()
        self.assertEqual(len(frame), protocol.HEADER_SIZE)
        # payload_len = 0, msg_type = expected_type
        import struct
        payload_len, msg_type = struct.unpack(">IB", frame)
        self.assertEqual(payload_len, 0)
        self.assertEqual(msg_type, expected_type)

    def test_encode_choke(self):
        self._check_empty(protocol.encode_choke, protocol.MSG_CHOKE)

    def test_encode_unchoke(self):
        self._check_empty(protocol.encode_unchoke, protocol.MSG_UNCHOKE)

    def test_encode_interested(self):
        self._check_empty(protocol.encode_interested, protocol.MSG_INTERESTED)

    def test_encode_not_interested(self):
        self._check_empty(protocol.encode_not_interested, protocol.MSG_NOT_INTERESTED)

    # --- HAVE ---

    def test_have_round_trip(self):
        for idx in (0, 1, 127, 255, 65535, 2**32 - 1):
            frame = protocol.encode_have(idx)
            # Skip the 5-byte header to get the payload
            payload = frame[protocol.HEADER_SIZE:]
            self.assertEqual(protocol.decode_have(payload), idx,
                             msg=f"HAVE round-trip failed for index {idx}")

    def test_have_wrong_payload_length(self):
        with self.assertRaises(ValueError):
            protocol.decode_have(b"\x00\x00\x00")   # 3 bytes instead of 4

    def test_have_empty_payload(self):
        with self.assertRaises(ValueError):
            protocol.decode_have(b"")

    # --- BITFIELD ---

    def test_bitfield_round_trip(self):
        bitmap = bytes([0b11001010, 0b00110101])
        frame   = protocol.encode_bitfield(bitmap)
        payload = frame[protocol.HEADER_SIZE:]
        self.assertEqual(protocol.decode_bitfield(payload), bitmap)

    def test_bitfield_empty(self):
        frame   = protocol.encode_bitfield(b"")
        payload = frame[protocol.HEADER_SIZE:]
        self.assertEqual(protocol.decode_bitfield(payload), b"")

    def test_bitfield_large(self):
        """1000-piece torrent bitmap (125 bytes) round-trips cleanly."""
        bitmap = os.urandom(125)
        frame   = protocol.encode_bitfield(bitmap)
        payload = frame[protocol.HEADER_SIZE:]
        self.assertEqual(protocol.decode_bitfield(payload), bitmap)

    # --- REQUEST ---

    def test_request_round_trip(self):
        for idx in (0, 42, 1023, 2**32 - 1):
            frame   = protocol.encode_request(idx)
            payload = frame[protocol.HEADER_SIZE:]
            self.assertEqual(protocol.decode_request(payload), idx)

    def test_request_wrong_length(self):
        with self.assertRaises(ValueError):
            protocol.decode_request(b"\x00\x00\x00\x00\x00")  # 5 bytes, not 4

    # --- PIECE ---

    def test_piece_round_trip_small(self):
        idx  = 7
        data = b"hello piece data"
        frame = protocol.encode_piece(idx, data)
        payload = frame[protocol.HEADER_SIZE:]
        got_idx, got_data = protocol.decode_piece(payload)
        self.assertEqual(got_idx, idx)
        self.assertEqual(got_data, data)

    def test_piece_round_trip_256kb(self):
        """Full 256 KiB piece: encode + decode preserves every byte."""
        idx  = 0
        data = os.urandom(256 * 1024)
        frame = protocol.encode_piece(idx, data)
        payload = frame[protocol.HEADER_SIZE:]
        got_idx, got_data = protocol.decode_piece(payload)
        self.assertEqual(got_idx, idx)
        self.assertEqual(got_data, data)

    def test_piece_empty_data(self):
        """Zero-length piece data is valid (edge case for zero-byte file)."""
        frame   = protocol.encode_piece(0, b"")
        payload = frame[protocol.HEADER_SIZE:]
        got_idx, got_data = protocol.decode_piece(payload)
        self.assertEqual(got_idx, 0)
        self.assertEqual(got_data, b"")

    def test_piece_payload_too_short(self):
        """Payload shorter than 4-byte index prefix → ValueError."""
        with self.assertRaises(ValueError):
            protocol.decode_piece(b"\x00\x00")

    # --- HANDSHAKE ---

    def test_handshake_round_trip(self):
        info_hash = hashlib.sha1(b"test").hexdigest()
        peer_id   = "127.0.0.1:6881"
        frame     = protocol.encode_handshake(info_hash, peer_id)
        payload   = frame[protocol.HEADER_SIZE:]
        got_hash, got_pid = protocol.decode_handshake(payload)
        self.assertEqual(got_hash, info_hash)
        self.assertEqual(got_pid, peer_id)

    def test_handshake_malformed_json(self):
        with self.assertRaises(ValueError):
            protocol.decode_handshake(b"not json")

    def test_handshake_missing_key(self):
        import json
        payload = json.dumps({"info_hash": "abc"}).encode()
        with self.assertRaises(ValueError):
            protocol.decode_handshake(payload)  # missing peer_id

    # --- Generic JSON ---

    def test_json_round_trip(self):
        original = {"action": "ANNOUNCE", "info_hash": "abc", "port": 6881}
        frame    = protocol.encode_json_message(protocol.MSG_ANNOUNCE, original)
        payload  = frame[protocol.HEADER_SIZE:]
        decoded  = protocol.decode_json_payload(payload)
        self.assertEqual(decoded, original)

    # --- msg_name ---

    def test_msg_name_known(self):
        self.assertEqual(protocol.msg_name(protocol.MSG_PIECE), "PIECE")
        self.assertEqual(protocol.msg_name(protocol.MSG_HANDSHAKE), "HANDSHAKE")

    def test_msg_name_unknown(self):
        result = protocol.msg_name(0xFF)
        self.assertIn("UNKNOWN", result)
        self.assertIn("FF", result.upper())

    # --- Frame size sanity ---

    def test_header_size_is_5(self):
        self.assertEqual(protocol.HEADER_SIZE, 5)

    def test_frame_total_length(self):
        """Frame = 5-byte header + payload."""
        payload = b"x" * 100
        frame   = protocol.encode_message(protocol.MSG_PIECE, payload)
        self.assertEqual(len(frame), protocol.HEADER_SIZE + len(payload))

    def test_payload_length_field_correct(self):
        """The 4-byte length field must encode only the payload length."""
        import struct
        payload = b"data" * 10   # 40 bytes
        frame   = protocol.encode_message(protocol.MSG_REQUEST, payload)
        payload_len, _ = struct.unpack(">IB", frame[:5])
        self.assertEqual(payload_len, len(payload))


# ===========================================================================
# TestFrameIntegrity — send/recv over a real socketpair
# ===========================================================================


class TestFrameIntegrity(unittest.TestCase):
    """
    Send a message on one end of a socketpair; receive it on the other.
    Validates that send_message + recv_message are perfectly symmetric over a
    real kernel TCP socket (including kernel-level fragmentation).
    """

    def setUp(self):
        self.sock_a, self.sock_b = _socketpair()

    def tearDown(self):
        self.sock_a.close()
        self.sock_b.close()

    def _echo_in_thread(self, send_fn):
        """Send *send_fn()* bytes on sock_b in a background thread."""
        t = threading.Thread(target=send_fn, daemon=True)
        t.start()
        return t

    # --- Individual message types ---

    def test_choke_frame(self):
        self._echo_in_thread(lambda: protocol.send_choke(self.sock_b))
        mt, payload = protocol.recv_message(self.sock_a)
        self.assertEqual(mt, protocol.MSG_CHOKE)
        self.assertEqual(payload, b"")

    def test_unchoke_frame(self):
        self._echo_in_thread(lambda: protocol.send_unchoke(self.sock_b))
        mt, payload = protocol.recv_message(self.sock_a)
        self.assertEqual(mt, protocol.MSG_UNCHOKE)
        self.assertEqual(payload, b"")

    def test_have_frame(self):
        idx = 42
        self._echo_in_thread(lambda: protocol.send_have(self.sock_b, idx))
        mt, payload = protocol.recv_message(self.sock_a)
        self.assertEqual(mt, protocol.MSG_HAVE)
        self.assertEqual(protocol.decode_have(payload), idx)

    def test_request_frame(self):
        idx = 99
        self._echo_in_thread(lambda: protocol.send_request(self.sock_b, idx))
        mt, payload = protocol.recv_message(self.sock_a)
        self.assertEqual(mt, protocol.MSG_REQUEST)
        self.assertEqual(protocol.decode_request(payload), idx)

    def test_piece_frame_small(self):
        idx  = 3
        data = b"binary piece payload"
        self._echo_in_thread(lambda: protocol.send_piece(self.sock_b, idx, data))
        mt, payload = protocol.recv_message(self.sock_a)
        self.assertEqual(mt, protocol.MSG_PIECE)
        got_idx, got_data = protocol.decode_piece(payload)
        self.assertEqual(got_idx, idx)
        self.assertEqual(got_data, data)

    def test_piece_frame_256kb(self):
        """Ensure large payloads don't hit a fragmentation bug."""
        idx  = 0
        data = os.urandom(256 * 1024)
        self._echo_in_thread(lambda: protocol.send_piece(self.sock_b, idx, data))
        mt, payload = protocol.recv_message(self.sock_a)
        self.assertEqual(mt, protocol.MSG_PIECE)
        got_idx, got_data = protocol.decode_piece(payload)
        self.assertEqual(got_idx, idx)
        self.assertEqual(got_data, data)

    def test_bitfield_frame(self):
        bitmap = bytes([0xFF, 0xA0, 0x00])
        self._echo_in_thread(lambda: protocol.send_bitfield(self.sock_b, bitmap))
        mt, payload = protocol.recv_message(self.sock_a)
        self.assertEqual(mt, protocol.MSG_BITFIELD)
        self.assertEqual(protocol.decode_bitfield(payload), bitmap)

    def test_handshake_frame(self):
        info_hash = hashlib.sha1(b"torrent").hexdigest()
        peer_id   = "127.0.0.1:6000"
        self._echo_in_thread(
            lambda: protocol.send_handshake(self.sock_b, info_hash, peer_id))
        mt, payload = protocol.recv_message(self.sock_a)
        self.assertEqual(mt, protocol.MSG_HANDSHAKE)
        got_hash, got_pid = protocol.decode_handshake(payload)
        self.assertEqual(got_hash, info_hash)
        self.assertEqual(got_pid, peer_id)

    def test_multiple_messages_in_sequence(self):
        """
        Send 5 different messages back-to-back; verify they are received in
        order without bleed-through between frames.
        """
        messages = [
            (protocol.MSG_UNCHOKE,        b""),
            (protocol.MSG_HAVE,           protocol.encode_have(7)[protocol.HEADER_SIZE:]),
            (protocol.MSG_REQUEST,        protocol.encode_request(3)[protocol.HEADER_SIZE:]),
            (protocol.MSG_PIECE,          protocol.encode_piece(3, b"data")[protocol.HEADER_SIZE:]),
            (protocol.MSG_NOT_INTERESTED, b""),
        ]

        def send_all():
            for mt, pl in messages:
                protocol.send_message(self.sock_b, mt, pl)

        self._echo_in_thread(send_all)

        for expected_mt, expected_payload in messages:
            got_mt, got_payload = protocol.recv_message(self.sock_a)
            self.assertEqual(got_mt, expected_mt)
            self.assertEqual(got_payload, expected_payload)

    def test_eof_during_header_raises(self):
        """Closing the sender mid-header → ConnectionError on recv."""
        # Close the sender without sending anything
        self.sock_b.close()
        with self.assertRaises(ConnectionError):
            protocol.recv_message(self.sock_a)

    def test_oversized_payload_raises(self):
        """
        A frame claiming a payload > _MAX_PAYLOAD must raise ValueError,
        not try to allocate hundreds of MiBs of RAM.
        """
        import struct
        # Craft a header claiming 512 MiB payload (above the 256 MiB cap)
        fake_header = struct.pack(">IB", 512 * 1024 * 1024, protocol.MSG_PIECE)
        self._echo_in_thread(lambda: self.sock_b.sendall(fake_header))
        with self.assertRaises(ValueError):
            protocol.recv_message(self.sock_a)


# ===========================================================================
# TestUploadSessionLoop — loopback integration
# ===========================================================================


class TestUploadSessionLoop(unittest.TestCase):
    """
    End-to-end loopback: an UploadSession thread on one side, a synthetic
    leecher on the other.  Validates the full handshake → bitfield →
    unchoke → request → piece → done flow.
    """

    PIECE_SIZE = 512

    def setUp(self):
        self.tmp_files = []
        self.managers  = []

    def tearDown(self):
        for m in self.managers:
            m.close()
        for p in self.tmp_files:
            try:
                os.remove(p)
            except OSError:
                pass

    def _build_seeder(self, num_pieces: int, fill: bytes = b"\xAB"):
        size = self.PIECE_SIZE * num_pieces
        path = make_temp_file(size, fill=fill)
        self.tmp_files.append(path)
        meta = TorrentMeta.create(path, piece_size=self.PIECE_SIZE)
        pm   = PieceManager(meta, path, seeder=True)
        self.managers.append(pm)
        return pm, meta, path

    def _run_session_in_thread(self, server_sock, pm, peer_id="127.0.0.1:7000"):
        """Start an UploadSession on server_sock in a daemon thread."""
        session = UploadSession(server_sock, ("127.0.0.1", 7000), pm, peer_id)
        t = threading.Thread(target=session.run, daemon=True)
        t.start()
        return t

    # --- Helpers for the leecher side ---

    def _leecher_handshake(self, sock, info_hash, peer_id="127.0.0.1:8000"):
        """Send HANDSHAKE and read back the server's HANDSHAKE."""
        protocol.send_handshake(sock, info_hash, peer_id)
        mt, payload = protocol.recv_message(sock)
        self.assertEqual(mt, protocol.MSG_HANDSHAKE,
                         f"Expected HANDSHAKE, got {protocol.msg_name(mt)}")
        return protocol.decode_handshake(payload)

    def _leecher_recv_bitfield(self, sock):
        mt, payload = protocol.recv_message(sock)
        self.assertEqual(mt, protocol.MSG_BITFIELD)
        return protocol.decode_bitfield(payload)

    def _leecher_recv_unchoke(self, sock):
        mt, _ = protocol.recv_message(sock)
        self.assertEqual(mt, protocol.MSG_UNCHOKE)

    # --- Tests ---

    def test_full_single_piece_transfer(self):
        """Request piece 0 from a seeder and verify the returned data."""
        pm, meta, src_path = self._build_seeder(3)
        client_sock, server_sock = _socketpair()

        self._run_session_in_thread(server_sock, pm)

        # Leecher handshake
        got_hash, got_pid = self._leecher_handshake(client_sock, meta.info_hash)
        self.assertEqual(got_hash, meta.info_hash)

        # Receive BITFIELD
        bitmap_bytes = self._leecher_recv_bitfield(client_sock)
        self.assertEqual(len(bitmap_bytes), (meta.num_pieces + 7) // 8)

        # Receive UNCHOKE
        self._leecher_recv_unchoke(client_sock)

        # Request piece 0
        protocol.send_request(client_sock, 0)
        mt, payload = protocol.recv_message(client_sock)
        self.assertEqual(mt, protocol.MSG_PIECE)
        got_idx, got_data = protocol.decode_piece(payload)
        self.assertEqual(got_idx, 0)

        # Verify data against the real file
        with open(src_path, "rb") as fh:
            expected = fh.read(self.PIECE_SIZE)
        self.assertEqual(got_data, expected)

        # Clean up
        protocol.send_not_interested(client_sock)
        client_sock.close()

    def test_all_pieces_transferred(self):
        """Download every piece sequentially and verify each one."""
        n_pieces = 5
        pm, meta, src_path = self._build_seeder(n_pieces)
        client_sock, server_sock = _socketpair()

        self._run_session_in_thread(server_sock, pm)

        self._leecher_handshake(client_sock, meta.info_hash)
        self._leecher_recv_bitfield(client_sock)
        self._leecher_recv_unchoke(client_sock)

        with open(src_path, "rb") as fh:
            for i in range(n_pieces):
                protocol.send_request(client_sock, i)
                mt, payload = protocol.recv_message(client_sock)
                self.assertEqual(mt, protocol.MSG_PIECE, msg=f"Piece {i}: wrong type")
                got_idx, got_data = protocol.decode_piece(payload)
                self.assertEqual(got_idx, i, msg=f"Wrong piece index returned")
                expected = fh.read(self.PIECE_SIZE)
                self.assertEqual(got_data, expected, msg=f"Piece {i} data mismatch")

        protocol.send_not_interested(client_sock)
        client_sock.close()

    def test_out_of_order_requests(self):
        """Request pieces in reverse order — server must honour any order."""
        n_pieces = 4
        pm, meta, src_path = self._build_seeder(n_pieces)
        client_sock, server_sock = _socketpair()

        self._run_session_in_thread(server_sock, pm)

        self._leecher_handshake(client_sock, meta.info_hash)
        self._leecher_recv_bitfield(client_sock)
        self._leecher_recv_unchoke(client_sock)

        for i in reversed(range(n_pieces)):
            protocol.send_request(client_sock, i)
            mt, payload = protocol.recv_message(client_sock)
            self.assertEqual(mt, protocol.MSG_PIECE)
            got_idx, _ = protocol.decode_piece(payload)
            self.assertEqual(got_idx, i)

        client_sock.close()

    def test_wrong_info_hash_closes_connection(self):
        """
        A leecher presenting a different info_hash in the HANDSHAKE must
        cause the session to terminate (recv_message raises ConnectionError).
        """
        pm, meta, _ = self._build_seeder(2)
        client_sock, server_sock = _socketpair()

        self._run_session_in_thread(server_sock, pm)

        # Send HANDSHAKE with a totally wrong info_hash
        wrong_hash = hashlib.sha1(b"wrong torrent").hexdigest()
        protocol.send_handshake(client_sock, wrong_hash, "127.0.0.1:9999")

        # Server should close the connection.  We expect either an error
        # reading the (now absent) server HANDSHAKE, or it arrives but the
        # connection is subsequently closed.
        try:
            # The server sends its HANDSHAKE before reading ours (full-duplex),
            # so we may successfully read it — but then the session must close.
            mt, _ = protocol.recv_message(client_sock)
            # If we reach here, wait briefly for server to close, then expect error
            time.sleep(0.1)
            with self.assertRaises((ConnectionError, OSError)):
                protocol.recv_message(client_sock)
        except (ConnectionError, OSError):
            pass  # Expected: server shut down the connection

        client_sock.close()

    def test_not_interested_ends_session_cleanly(self):
        """NOT_INTERESTED causes the serve loop to exit without crashing."""
        pm, meta, _ = self._build_seeder(2)
        client_sock, server_sock = _socketpair()

        t = self._run_session_in_thread(server_sock, pm)

        self._leecher_handshake(client_sock, meta.info_hash)
        self._leecher_recv_bitfield(client_sock)
        self._leecher_recv_unchoke(client_sock)

        protocol.send_not_interested(client_sock)
        client_sock.close()

        t.join(timeout=2.0)
        self.assertFalse(t.is_alive(), "Session thread did not exit cleanly")

    def test_seeder_bitfield_all_ones(self):
        """A seeder's BITFIELD must indicate all pieces are available."""
        n = 8
        pm, meta, _ = self._build_seeder(n)
        client_sock, server_sock = _socketpair()

        self._run_session_in_thread(server_sock, pm)

        self._leecher_handshake(client_sock, meta.info_hash)
        bitmap_bytes = self._leecher_recv_bitfield(client_sock)

        # All bits for 8 pieces → byte 0 must be 0xFF
        bitmap = bytearray(bitmap_bytes)
        for i in range(n):
            self.assertTrue(
                PieceManager.has_piece_in_bitfield(bitmap, i),
                msg=f"Seeder bitfield missing piece {i}",
            )

        client_sock.close()


# ===========================================================================
# TestUploadServerCap
# ===========================================================================


class TestUploadServerCap(unittest.TestCase):
    """Verify the UploadServer semaphore correctly limits concurrent uploads."""

    PIECE_SIZE = 512

    def setUp(self):
        self.tmp_files = []
        self.managers  = []
        self.server: UploadServer = None

    def tearDown(self):
        if self.server:
            self.server.stop()
        for m in self.managers:
            m.close()
        for p in self.tmp_files:
            try:
                os.remove(p)
            except OSError:
                pass

    def _start_server(self, max_uploaders=2) -> tuple:
        path = make_temp_file(self.PIECE_SIZE * 4)
        self.tmp_files.append(path)
        meta = TorrentMeta.create(path, piece_size=self.PIECE_SIZE)
        pm   = PieceManager(meta, path, seeder=True)
        self.managers.append(pm)

        srv = UploadServer(
            host="127.0.0.1",
            port=0,             # OS picks a free port
            piece_manager=pm,
            peer_id="127.0.0.1:0",
            max_uploaders=max_uploaders,
        )
        self.server = srv
        # Bind manually to grab the port, then start
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv_sock.bind(("127.0.0.1", 0))
        port = srv_sock.getsockname()[1]
        srv_sock.close()

        # Patch the port into the server object, then start
        srv._port = port
        srv.start_in_thread()
        time.sleep(0.05)   # brief grace period for listen()
        return pm, meta, port

    def _connect_and_handshake(self, port, info_hash, peer_id):
        """Connect and immediately do the handshake; return the socket."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect(("127.0.0.1", port))
        protocol.send_handshake(sock, info_hash, peer_id)
        # Read server HANDSHAKE
        try:
            mt, _ = protocol.recv_message(sock)
            if mt != protocol.MSG_HANDSHAKE:
                sock.close()
                return None
        except (ConnectionError, OSError):
            sock.close()
            return None
        return sock

    def test_server_accepts_up_to_cap(self):
        """Exactly max_uploaders connections are accepted and served."""
        cap = 2
        pm, meta, port = self._start_server(max_uploaders=cap)

        sockets = []
        for i in range(cap):
            sock = self._connect_and_handshake(
                port, meta.info_hash, f"127.0.0.1:{9000 + i}"
            )
            if sock:
                sockets.append(sock)

        self.assertEqual(len(sockets), cap,
                         f"Expected {cap} accepted connections, got {len(sockets)}")
        for s in sockets:
            s.close()

    def test_server_rejects_over_cap(self):
        """
        The (max_uploaders + 1)-th connection must be rejected.
        We verify this by attempting to read from it — the server closes
        the socket immediately, so recv_message raises ConnectionError.
        """
        cap = 2
        pm, meta, port = self._start_server(max_uploaders=cap)

        # Hold open `cap` blocking sessions so slots are full
        holders = []
        for i in range(cap):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.connect(("127.0.0.1", port))
            protocol.send_handshake(sock, meta.info_hash, f"127.0.0.1:{9100 + i}")
            # Read server handshake to complete the slot occupation
            try:
                protocol.recv_message(sock)
                holders.append(sock)
            except (ConnectionError, OSError):
                sock.close()

        time.sleep(0.05)    # Give session threads time to acquire semaphore slots

        # This connection should be rejected
        extra = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        extra.settimeout(2.0)
        extra.connect(("127.0.0.1", port))
        protocol.send_handshake(extra, meta.info_hash, "127.0.0.1:9999")

        rejected = False
        try:
            protocol.recv_message(extra)
        except (ConnectionError, OSError):
            rejected = True

        self.assertTrue(rejected,
                        "Extra connection was not rejected despite exceeding cap")

        extra.close()
        for s in holders:
            s.close()


# ===========================================================================
# Runner
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
