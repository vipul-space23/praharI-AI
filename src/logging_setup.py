import logging


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # ultralytics is noisy at INFO
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
