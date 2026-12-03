"""Run the counting service: Redis Stream -> daily counts in Redis.

    python -m src.tools.run_consumer
    python -m src.tools.run_consumer --name counter-2     # a second instance (same group)

Ctrl+C stops it cleanly. Events not yet counted stay in the stream for next start.
"""

import argparse
import logging
import socket
import sys
import threading
from datetime import datetime
from pathlib import Path

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.counting.connection import connect
from src.counting.consumer import Consumer
from src.counting.events import CountEvent
from src.counting.rules import Rules
from src.counting.store import ApplyResult, CountStore
from src.logging_setup import setup_logging

log = logging.getLogger("run_consumer")


def print_result(e: CountEvent, res: ApplyResult) -> None:
    when = datetime.fromtimestamp(e.ts).strftime("%H:%M:%S")
    tag = "COUNTED  " if res.applied else "DUPLICATE"
    print(f"{when} {tag} {e.camera_id}/{e.line_id} {e.direction.upper():<3} "
          f"| IN={res.total_in} OUT={res.total_out} INSIDE={res.inside} PEAK={res.peak}",
          flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--name", default=f"counter-{socket.gethostname()}")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)

    setup_logging(args.log_level)
    cfg = load_config(args.config)
    client = connect(cfg.redis)
    client.ping()
    store = CountStore(client, cfg.site.id, cfg.site.timezone, cfg.redis.keep_days)
    consumer = Consumer(client, store, Rules.from_config(cfg), cfg.redis.stream,
                        cfg.redis.group, args.name, on_result=print_result)

    c = store.get_counts()
    print(f"Site {cfg.site.id}, day {c.day}: IN={c.total_in} OUT={c.total_out} "
          f"INSIDE={c.inside} PEAK={c.peak}")
    print(f"Waiting for events on {cfg.redis.stream}. Ctrl+C to stop.")

    stop = threading.Event()
    worker = threading.Thread(target=consumer.run, args=(stop,), name="consumer", daemon=True)
    worker.start()
    try:
        while worker.is_alive():
            worker.join(timeout=0.5)
    except KeyboardInterrupt:
        print("stopping...")
    finally:
        stop.set()
        worker.join(timeout=5)
    print(f"Stats: {dict(consumer.stats)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
