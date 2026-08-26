"""
protocol.py
===========
Binary wire protocol for peer-to-peer communication.

Frame layout (every message)
─────────────────────────────
 Byte offset │ Width │ Type            │ Description
─────────────┼───────┼─────────────────┼─────────────────────────────────────
 0–3         │ 4 B   │ uint32 big-end  │ payload_len  (bytes of payload only)
 4           │ 1 B   │ uint8           │ msg_type
 5–…         │ N B   │ raw bytes       │ payload  (N = payload_len)

The 5-byte header is always fixed-size, so a receiver always knows exactly
how many bytes to read: first 5 (header), then payload_len more.

Message type registry
─────────────────────
 ID   │ Name             │ Payload format
──────┼──────────────────┼─────────────────────────────────────────────────
 0x00 │ CHOKE            │ empty
 0x01 │ UNCHOKE          │ empty
 0x02 │ INTERESTED       │ empty
 0x03 │ NOT_INTERESTED   │ empty
 0x04 │ HAVE             │ struct ">I"  — 4 B piece_index
 0x05 │ BITFIELD         │ raw bitmap bytes (variable)
 0x06 │ REQUEST          │ struct ">I"  — 4 B piece_index
 0x07 │ PIECE            │ struct ">I" piece_index + raw piece data
 0x08 │ HANDSHAKE        │ UTF-8 JSON  — {info_hash, peer_id}
──────┴──────────────────┴─────────────────────────────────────────────────
 0x10 │ ANNOUNCE         │ UTF-8 JSON  (tracker, Phase 3)
 0x11 │ ANNOUNCE_RESP    │ UTF-8 JSON  (tracker, Phase 3)
 0x12 │ GET_PEERS        │ UTF-8 JSON  (tracker, Phase 3)
 0x13 │ GET_PEERS_RESP   │ UTF-8 JSON  (tracker, Phase 3)

Design notes
────────────
* ``recvall`` is the single, authoritative helper for all socket reads.
  It loops until exactly *n* bytes arrive, which is the only correct way
  to consume a TCP stream (TCP may deliver data in arbitrarily-sized chunks).
* All encode functions return ``bytes`` and never touch a socket.
* All send/recv functions accept a ``socket.socket`` and do I/O.
* Encode and decode are kept deliberately symmetric so that future tests
  can validate round-trips without a network at all.
"""

import json
import socket
import struct
from typing import Tuple

# ---------------------------------------------------------------------------
# Message type constants
# ---------------------------------------------------------------------------

MSG_CHOKE           = 0x00
MSG_UNCHOKE         = 0x01
MSG_INTERESTED      = 0x02
MSG_NOT_INTERESTED  = 0x03
MSG_HAVE            = 0x04
MSG_BITFIELD        = 0x05
MSG_REQUEST         = 0x06
MSG_PIECE           = 0x07
MSG_HANDSHAKE       = 0x08

# Tracker messages (Phase 3) — defined here so protocol.py is the single
# source of truth for all numeric constants.
MSG_ANNOUNCE        = 0x10
MSG_ANNOUNCE_RESP   = 0x11
MSG_GET_PEERS       = 0x12
MSG_GET_PEERS_RESP  = 0x13

# Human-readable names (used in logging / error messages)
_MSG_NAMES = {
    MSG_CHOKE:          "CHOKE",
    MSG_UNCHOKE:        "UNCHOKE",
    MSG_INTERESTED:     "INTERESTED",
    MSG_NOT_INTERESTED: "NOT_INTERESTED",
    MSG_HAVE:           "HAVE",
    MSG_BITFIELD:       "BITFIELD",
    MSG_REQUEST:        "REQUEST",
    MSG_PIECE:          "PIECE",
    MSG_HANDSHAKE:      "HANDSHAKE",
    MSG_ANNOUNCE:       "ANNOUNCE",
    MSG_ANNOUNCE_RESP:  "ANNOUNCE_RESP",
    MSG_GET_PEERS:      "GET_PEERS",
    MSG_GET_PEERS_RESP: "GET_PEERS_RESP",
}

def msg_name(msg_type: int) -> str:
    """Return a human-readable name for a message type byte."""
    return _MSG_NAMES.get(msg_type, f"UNKNOWN(0x{msg_type:02X})")


# ---------------------------------------------------------------------------
# Frame constants
# ---------------------------------------------------------------------------

# struct format: big-endian unsigned 32-bit int (payload length) +
#                unsigned 8-bit int (message type)
_HEADER_FMT  = ">IB"
HEADER_SIZE  = struct.calcsize(_HEADER_FMT)   # always 5 bytes

# Individual piece-index packing used in HAVE / REQUEST / PIECE payloads
_INDEX_FMT   = ">I"
_INDEX_SIZE  = struct.calcsize(_INDEX_FMT)    # always 4 bytes

# Safety cap — prevent runaway memory allocation if a peer sends a bogus
# length field (256 MiB ought to be more than enough for any single piece).
_MAX_PAYLOAD = 256 * 1024 * 1024


# ===========================================================================
# Core I/O primitives
# ===========================================================================


def recvall(sock: socket.socket, n: int) -> bytes:
    """
    Read exactly *n* bytes from *sock*, looping over partial ``recv()``
    calls until the full amount arrives.

    TCP is a *stream* protocol — a single ``recv(n)`` call may return
    anywhere from 1 to n bytes depending on network conditions, kernel
    buffer state, and Nagle's algorithm.  This helper is the single,
    correct way to consume a fixed-size region of the stream.

    Parameters
    ----------
    sock : socket.socket
        A connected, blocking TCP socket.
    n : int
        Exact number of bytes to read.  Must be ≥ 0.

    Returns
    -------
    bytes
        Exactly *n* bytes.

    Raises
    ------
    ConnectionError
        If the connection is closed before *n* bytes arrive (EOF).
    OSError
        On underlying socket errors (e.g. connection reset).
    """
    if n == 0:
        return b""

    buf = bytearray(n)      # pre-allocate to avoid repeated concatenation
    view = memoryview(buf)  # zero-copy slicing into the buffer
    received = 0

    while received < n:
        chunk_size = sock.recv_into(view[received:], n - received)
        if chunk_size == 0:
            raise ConnectionError(
                f"Connection closed by peer after {received}/{n} bytes"
            )
        received += chunk_size

    return bytes(buf)


def send_message(sock: socket.socket, msg_type: int, payload: bytes = b"") -> None:
    """
    Encode and transmit one complete framed message.

    Uses ``sendall`` to guarantee the entire frame is delivered, even if
    the kernel only accepts part of it in a single call.

    Parameters
    ----------
    sock : socket.socket
        A connected, blocking TCP socket.
    msg_type : int
        One of the ``MSG_*`` constants.
    payload : bytes
        The message body.  May be empty (e.g. for CHOKE / UNCHOKE).

    Raises
    ------
    OSError
        On send failure (broken pipe, connection reset, etc.).
    """
    header = struct.pack(_HEADER_FMT, len(payload), msg_type)
    # Concatenate header + payload into one syscall where possible.
    sock.sendall(header + payload)


def recv_message(sock: socket.socket) -> Tuple[int, bytes]:
    """
    Receive exactly one complete framed message from *sock*.

    Reads the 5-byte header first, then reads exactly ``payload_len``
    more bytes for the body.

    Returns
    -------
    (msg_type, payload) : (int, bytes)

    Raises
    ------
    ConnectionError
        If the peer closes the connection.
    ValueError
        If the peer sends an implausibly large ``payload_len`` (> 256 MiB),
        which likely indicates a protocol violation or corrupt stream.
    OSError
        On underlying socket errors.
    """
    raw_header = recvall(sock, HEADER_SIZE)
    payload_len, msg_type = struct.unpack(_HEADER_FMT, raw_header)

    if payload_len > _MAX_PAYLOAD:
        raise ValueError(
            f"Received payload_len={payload_len:,} from peer "
            f"(msg_type={msg_name(msg_type)}), exceeds safety cap of "
            f"{_MAX_PAYLOAD:,} bytes. Possible protocol violation."
        )

    payload = recvall(sock, payload_len)
    return msg_type, payload


# ===========================================================================
# Frame encoders  (pure functions — no socket I/O)
# ===========================================================================


def encode_message(msg_type: int, payload: bytes = b"") -> bytes:
    """Return the complete wire frame as a ``bytes`` object (no I/O)."""
    return struct.pack(_HEADER_FMT, len(payload), msg_type) + payload


# --- Empty-payload messages --------------------------------------------------

def encode_choke()         -> bytes: return encode_message(MSG_CHOKE)
def encode_unchoke()       -> bytes: return encode_message(MSG_UNCHOKE)
def encode_interested()    -> bytes: return encode_message(MSG_INTERESTED)
def encode_not_interested() -> bytes: return encode_message(MSG_NOT_INTERESTED)


# --- HAVE ---------------------------------------------------------------

def encode_have(piece_index: int) -> bytes:
    """
    HAVE payload: 4-byte big-endian piece index.

    Sent by a peer to advertise that it has just finished downloading a piece.
    """
    payload = struct.pack(_INDEX_FMT, piece_index)
    return encode_message(MSG_HAVE, payload)


def decode_have(payload: bytes) -> int:
    """Extract the piece index from a HAVE payload."""
    if len(payload) != _INDEX_SIZE:
        raise ValueError(
            f"HAVE payload must be {_INDEX_SIZE} bytes, got {len(payload)}"
        )
    return struct.unpack(_INDEX_FMT, payload)[0]


# --- BITFIELD -----------------------------------------------------------

def encode_bitfield(bitmap: bytes) -> bytes:
    """
    BITFIELD payload: the raw bitmap bytes from ``PieceManager.bitfield_bytes()``.

    Sent immediately after the handshake so the remote peer knows which
    pieces are locally available.
    """
    return encode_message(MSG_BITFIELD, bitmap)


def decode_bitfield(payload: bytes) -> bytes:
    """Return the raw bitmap bytes from a BITFIELD payload."""
    return payload  # No extra framing — the payload *is* the bitmap.


# --- REQUEST ------------------------------------------------------------

def encode_request(piece_index: int) -> bytes:
    """
    REQUEST payload: 4-byte big-endian piece index.

    Asks the remote peer to send piece *piece_index* back as a PIECE message.
    (Simplified from real BitTorrent which also carries begin-offset and length.)
    """
    payload = struct.pack(_INDEX_FMT, piece_index)
    return encode_message(MSG_REQUEST, payload)


def decode_request(payload: bytes) -> int:
    """Extract the requested piece index from a REQUEST payload."""
    if len(payload) != _INDEX_SIZE:
        raise ValueError(
            f"REQUEST payload must be {_INDEX_SIZE} bytes, got {len(payload)}"
        )
    return struct.unpack(_INDEX_FMT, payload)[0]


# --- PIECE --------------------------------------------------------------

def encode_piece(piece_index: int, data: bytes) -> bytes:
    """
    PIECE payload: [4-byte piece_index][raw piece bytes].

    The piece index is embedded in the binary payload (not JSON) so that
    the hot upload path does minimal allocation — just one ``struct.pack``
    call and a ``bytes`` concatenation before hitting ``sendall``.
    """
    payload = struct.pack(_INDEX_FMT, piece_index) + data
    return encode_message(MSG_PIECE, payload)


def decode_piece(payload: bytes) -> Tuple[int, bytes]:
    """
    Extract ``(piece_index, piece_data)`` from a PIECE payload.

    Returns
    -------
    (piece_index, piece_data) : (int, bytes)

    Raises
    ------
    ValueError
        If the payload is shorter than the minimum 4-byte index prefix.
    """
    if len(payload) < _INDEX_SIZE:
        raise ValueError(
            f"PIECE payload too short: {len(payload)} bytes "
            f"(need at least {_INDEX_SIZE} for the index prefix)"
        )
    piece_index = struct.unpack(_INDEX_FMT, payload[:_INDEX_SIZE])[0]
    piece_data  = payload[_INDEX_SIZE:]
    return piece_index, piece_data


# --- HANDSHAKE ----------------------------------------------------------

def encode_handshake(info_hash: str, peer_id: str) -> bytes:
    """
    HANDSHAKE payload: UTF-8 JSON ``{"info_hash": "...", "peer_id": "..."}``.

    Both sides exchange handshakes immediately after the TCP connection is
    established.  The ``info_hash`` field is validated to ensure both peers
    are talking about the same torrent.
    """
    payload = json.dumps(
        {"info_hash": info_hash, "peer_id": peer_id},
        separators=(",", ":"),
    ).encode("utf-8")
    return encode_message(MSG_HANDSHAKE, payload)


def decode_handshake(payload: bytes) -> Tuple[str, str]:
    """
    Extract ``(info_hash, peer_id)`` from a HANDSHAKE payload.

    Raises
    ------
    ValueError
        If the JSON is malformed or missing required keys.
    """
    try:
        data = json.loads(payload.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Malformed HANDSHAKE payload: {exc}") from exc

    try:
        return data["info_hash"], data["peer_id"]
    except KeyError as exc:
        raise ValueError(f"HANDSHAKE missing key: {exc}") from exc


# --- Generic JSON helpers (for tracker messages in Phase 3) -------------

def encode_json_message(msg_type: int, data: dict) -> bytes:
    """Encode *data* as UTF-8 JSON and wrap in a standard frame."""
    payload = json.dumps(data, separators=(",", ":")).encode("utf-8")
    return encode_message(msg_type, payload)


def decode_json_payload(payload: bytes) -> dict:
    """Decode a UTF-8 JSON payload back into a Python dict."""
    try:
        return json.loads(payload.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Malformed JSON payload: {exc}") from exc


# ===========================================================================
# Convenience send wrappers  (thin layer over send_message)
# ===========================================================================

def send_choke(sock):          send_message(sock, MSG_CHOKE)
def send_unchoke(sock):        send_message(sock, MSG_UNCHOKE)
def send_interested(sock):     send_message(sock, MSG_INTERESTED)
def send_not_interested(sock): send_message(sock, MSG_NOT_INTERESTED)

def send_have(sock, piece_index: int):
    send_message(sock, MSG_HAVE, struct.pack(_INDEX_FMT, piece_index))

def send_bitfield(sock, bitmap: bytes):
    send_message(sock, MSG_BITFIELD, bitmap)

def send_request(sock, piece_index: int):
    send_message(sock, MSG_REQUEST, struct.pack(_INDEX_FMT, piece_index))

def send_piece(sock, piece_index: int, data: bytes):
    send_message(sock, MSG_PIECE, struct.pack(_INDEX_FMT, piece_index) + data)

def send_handshake(sock, info_hash: str, peer_id: str):
    sock.sendall(encode_handshake(info_hash, peer_id))

def send_json_message(sock: socket.socket, msg_type: int, data: dict) -> None:
    """Encode a dict as JSON and transmit it in a single framed message."""
    sock.sendall(encode_json_message(msg_type, data))

def recv_json_message(sock: socket.socket) -> Tuple[int, dict]:
    """Receive a framed message and decode its payload as JSON."""
    msg_type, payload = recv_message(sock)
    data = decode_json_payload(payload)
    return msg_type, data
