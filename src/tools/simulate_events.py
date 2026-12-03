"""Send fake crossing events to the Redis Stream (test the service without a camera).

    python -m src.tools.simulate_events                    # 20 events, 2 per second
    python -m src.tools.simulate_events --count 100 --rate 10
    python -m src.tools.simulate_events --duplicates 3     # also resend 3 events (must be ignored)

Uses the real cameras and lines from config/cameras.yaml.
"""

import argparse
import random
import sys
import time
from pathlib import Path

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.core.types import CrossingEvent
from src.counting.connection import connect
from src.counting.events import CountEvent
from src.counting.publisher import EventPublisher


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--rate", type=float, default=2.0, help="events per second")
    ap.add_argument("--in-ratio", type=float, default=0.6, help="share of events that are IN")
    ap.add_argument("--duplicates", type=int, default=0, help="resend this many events")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    lines = [(cam.id, ln) for cam in cfg.cameras for ln in cam.lines]
    if not lines:
        print("No lines in config: run setup_camera first")
        return 1

    pub = EventPublisher(connect(cfg.redis), cfg.redis.stream, cfg.redis.stream_maxlen)
    sent: list[CountEvent] = []
    for i in range(args.count):
        cam_id, ln = random.choice(lines)
        if ln.role == "entry_only":
            direction = "in"
        elif ln.role == "exit_only":
            direction = "out"
        else:
            direction = "in" if random.random() < args.in_ratio else "out"
        crossing = CrossingEvent(cam_id, ln.id, 10_000 + i, direction, i, time.time())
        event = CountEvent.from_crossing(crossing, cfg.site.id)
        pub.publish(event)
        sent.append(event)
        print(f"sent {i + 1:>4}/{args.count}  {cam_id}/{ln.id} {direction.upper()}", flush=True)
        time.sleep(1 / args.rate)

    for event in random.sample(sent, min(args.duplicates, len(sent))):
        pub.publish(event)
        print(f"resent duplicate {event.event_id}")

    n_in = sum(e.direction == "in" for e in sent)
    print(f"\nDone: {len(sent)} events (IN={n_in}, OUT={len(sent) - n_in}), "
          f"{args.duplicates} duplicates")
    return 0


if __name__ == "__main__":
    sys.exit(main())
