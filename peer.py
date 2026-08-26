#!/usr/bin/env python3
"""
peer.py
=======
Main CLI entry point for the P2P File Sharing System.

Glues together all four phases:
  Phase 1: TorrentMeta + PieceManager
  Phase 2: UploadServer
  Phase 3: TrackerClient (heartbeat)
  Phase 4: RarestFirstDownloader

Commands
────────
  create   Generate a .meta descriptor for a file
  seed     Share a complete file with the swarm
  leech    Download a file from the swarm

Examples
────────
  # Step 1: Create the .meta file (seeder does this once, shares it out-of-band)
  python3 peer.py create --file data.bin --piece-size 262144

  # Step 2: Start the tracker (separate terminal)
  python3 tracker.py --port 8000

  # Step 3: Start a seeder
  python3 peer.py seed --meta data.bin.meta --file data.bin --port 6001 \\
                       --tracker-host 127.0.0.1 --tracker-port 8000

  # Step 4: Start a leecher (another terminal)
  python3 peer.py leech --meta data.bin.meta --out ./downloads/ --port 6002 \\
                        --tracker-host 127.0.0.1 --tracker-port 8000

Shutdown
────────
  Press Ctrl+C (SIGINT) for a graceful shutdown sequence:
    1. Stop the downloader (signal worker threads).
    2. Stop the tracker heartbeat.
    3. Stop the upload server (close listen socket).
    4. Close the PieceManager (flush and close file handle).
"""

import argparse
import logging
import os
import signal
import sys
import time

from torrent_meta import TorrentMeta, DEFAULT_PIECE_SIZE
from piece_manager import PieceManager
from uploader import UploadServer
from tracker_client import TrackerClient
from downloader import RarestFirstDownloader

logger = logging.getLogger(__name__)


# ===========================================================================
# Command Handlers
# ===========================================================================


def cmd_create(args: argparse.Namespace) -> None:
    """Generate a .meta descriptor for a local file."""
    file_path = os.path.abspath(args.file)
    piece_size = args.piece_size

    print(f"Creating .meta for: {file_path}")
    print(f"  Piece size: {piece_size:,} bytes ({piece_size // 1024} KiB)")

    meta = TorrentMeta.create(file_path, piece_size=piece_size)

    meta_path = args.output or (file_path + ".meta")
    meta.save(meta_path)

    print(f"  File size:  {meta.file_size:,} bytes")
    print(f"  Pieces:     {meta.num_pieces}")
    print(f"  Info hash:  {meta.info_hash}")
    print(f"  Saved to:   {meta_path}")


def cmd_seed(args: argparse.Namespace) -> None:
    """Seed a complete file — announce to tracker and serve pieces."""
    meta = TorrentMeta.load(args.meta)
    file_path = os.path.abspath(args.file)
    peer_id = f"127.0.0.1:{args.port}"

    print(f"Seeding: {meta.file_name} ({meta.file_size:,} bytes, {meta.num_pieces} pieces)")
    print(f"  Peer ID:    {peer_id}")
    print(f"  Tracker:    {args.tracker_host}:{args.tracker_port}")

    # Phase 1: PieceManager in seeder mode
    pm = PieceManager(meta, file_path, seeder=True)

    # Phase 2: Upload server
    upload_server = UploadServer(
        host="0.0.0.0",
        port=args.port,
        piece_manager=pm,
        peer_id=peer_id,
        max_uploaders=args.max_uploaders,
    )

    # Phase 3: Tracker client with heartbeat
    tc = TrackerClient(
        tracker_host=args.tracker_host,
        tracker_port=args.tracker_port,
        peer_id=peer_id,
        info_hash=meta.info_hash,
        bitfield_provider=pm.bitfield_hex,
        listen_port=args.port,
        interval=args.announce_interval,
    )

    # --- Start everything ---
    upload_thread = upload_server.start_in_thread()

    # Initial announce
    try:
        resp = tc.announce()
        print(f"  Announced to tracker: {resp.get('status', 'unknown')}")
    except Exception as exc:
        print(f"  ⚠ Initial announce failed: {exc}")

    tc.start_heartbeat()

    print(f"\n✅ Seeding on port {args.port}. Press Ctrl+C to stop.\n")

    # --- Graceful shutdown on SIGINT ---
    shutdown_event = _make_shutdown_event()

    try:
        while not shutdown_event.is_set():
            shutdown_event.wait(timeout=1.0)
    except KeyboardInterrupt:
        pass
    finally:
        print("\nShutting down seeder...")
        tc.stop_heartbeat()
        upload_server.stop()
        pm.close()
        print("Seeder stopped.")


def cmd_leech(args: argparse.Namespace) -> None:
    """Download a file from the swarm."""
    meta = TorrentMeta.load(args.meta)
    peer_id = f"127.0.0.1:{args.port}"

    # Output path
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    output_file = os.path.join(out_dir, meta.file_name)

    print(f"Leeching: {meta.file_name} ({meta.file_size:,} bytes, {meta.num_pieces} pieces)")
    print(f"  Peer ID:    {peer_id}")
    print(f"  Tracker:    {args.tracker_host}:{args.tracker_port}")
    print(f"  Output:     {output_file}")
    print(f"  Workers:    {args.workers}")

    # Phase 1: PieceManager in leecher mode
    pm = PieceManager(meta, output_file, seeder=False)

    # Phase 2: Upload server (leecher also serves pieces it already has)
    upload_server = UploadServer(
        host="0.0.0.0",
        port=args.port,
        piece_manager=pm,
        peer_id=peer_id,
        max_uploaders=args.max_uploaders,
    )

    # Phase 3: Tracker client
    tc = TrackerClient(
        tracker_host=args.tracker_host,
        tracker_port=args.tracker_port,
        peer_id=peer_id,
        info_hash=meta.info_hash,
        bitfield_provider=pm.bitfield_hex,
        listen_port=args.port,
        interval=args.announce_interval,
    )

    # Phase 4: Downloader
    downloader = RarestFirstDownloader(
        meta=meta,
        piece_manager=pm,
        tracker_client=tc,
        peer_id=peer_id,
        num_workers=args.workers,
        peer_refresh_interval=args.peer_refresh,
    )

    # --- Start everything ---
    upload_thread = upload_server.start_in_thread()

    try:
        resp = tc.announce()
        print(f"  Announced to tracker: {resp.get('status', 'unknown')}")
    except Exception as exc:
        print(f"  ⚠ Initial announce failed: {exc}")

    tc.start_heartbeat()

    print(f"\n📥 Downloading... Press Ctrl+C to abort.\n")

    # --- Run downloader (blocks until complete or stopped) ---
    shutdown_event = _make_shutdown_event()

    # Run downloader on main thread, but also listen for shutdown
    def _shutdown_on_signal():
        shutdown_event.wait()
        downloader.stop()

    import threading
    sig_thread = threading.Thread(target=_shutdown_on_signal, daemon=True)
    sig_thread.start()

    try:
        downloader.start()  # Blocks until download is complete
    except KeyboardInterrupt:
        downloader.stop()
    finally:
        print("\nShutting down leecher...")
        downloader.stop()
        tc.stop_heartbeat()
        upload_server.stop()
        pm.close()

        if pm.is_complete():
            print(f"\n✅ Download complete: {output_file}")
        else:
            print(f"\n⚠ Download incomplete: {pm.completion_percent():.1f}%")
            print(f"  Partial file at: {output_file}")


# ===========================================================================
# Signal Handling Helper
# ===========================================================================


def _make_shutdown_event():
    """
    Create a threading.Event that gets set on SIGINT/SIGTERM.
    This enables clean shutdown from the main thread's wait loop.
    """
    import threading
    event = threading.Event()

    def _handler(signum, frame):
        event.set()

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)
    return event


# ===========================================================================
# Argument Parser
# ===========================================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="peer",
        description="P2P File Sharing System — Peer Node",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable DEBUG logging",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- create ---
    p_create = sub.add_parser("create", help="Generate .meta descriptor for a file")
    p_create.add_argument("--file", required=True, help="Path to the source file")
    p_create.add_argument("--piece-size", type=int, default=DEFAULT_PIECE_SIZE,
                          help=f"Piece size in bytes (default: {DEFAULT_PIECE_SIZE})")
    p_create.add_argument("--output", "-o", default=None,
                          help="Output path for .meta file (default: <file>.meta)")

    # --- Common tracker/peer args ---
    def _add_common_args(p):
        p.add_argument("--port", type=int, required=True,
                       help="Local peer port for upload server")
        p.add_argument("--tracker-host", default="127.0.0.1",
                       help="Tracker host (default: 127.0.0.1)")
        p.add_argument("--tracker-port", type=int, default=6881,
                       help="Tracker port (default: 6881)")
        p.add_argument("--max-uploaders", type=int, default=5,
                       help="Max concurrent upload connections (default: 5)")
        p.add_argument("--announce-interval", type=float, default=15.0,
                       help="Tracker re-announce interval in seconds (default: 15)")

    # --- seed ---
    p_seed = sub.add_parser("seed", help="Seed a complete file")
    p_seed.add_argument("--meta", required=True, help="Path to .meta file")
    p_seed.add_argument("--file", required=True, help="Path to the complete file")
    _add_common_args(p_seed)

    # --- leech ---
    p_leech = sub.add_parser("leech", help="Download a file from the swarm")
    p_leech.add_argument("--meta", required=True, help="Path to .meta file")
    p_leech.add_argument("--out", required=True, help="Output directory")
    _add_common_args(p_leech)
    p_leech.add_argument("--workers", type=int, default=4,
                         help="Number of concurrent download workers (default: 4)")
    p_leech.add_argument("--peer-refresh", type=float, default=10.0,
                         help="Peer list refresh interval in seconds (default: 10)")

    return parser


# ===========================================================================
# Main
# ===========================================================================


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Configure logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    handlers = {
        "create": cmd_create,
        "seed":   cmd_seed,
        "leech":  cmd_leech,
    }
    handler = handlers.get(args.command)
    if handler:
        handler(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
