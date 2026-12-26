import json
import logging
import threading
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from predict import validate_input


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = PROJECT_ROOT / "logs" / "predictions.jsonl"

_SETUP_LOCK = threading.Lock()


def get_prediction_logger():
    logger = logging.getLogger("machine_failure.predictions")

    with _SETUP_LOCK:
        if not logger.handlers:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

            handler = RotatingFileHandler(LOG_PATH,
                                          maxBytes=1_000_000,
                                          backupCount=3,
                                          encoding="utf-8",
                                          delay=True)
            handler.setFormatter(logging.Formatter("%(message)s"))

            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            logger.propagate = False

    return logger


def predict_with_logging(predictor, payload, *, channel):
    if channel not in {"api", "streamlit"}:
        raise ValueError("Unsupported prediction channel.")

    validated = validate_input(payload)

    started = perf_counter()
    result = predictor.predict(validated)
    elapsed_ms = (perf_counter() - started) * 1000

    record = {"schema_version": 1,
        "request_id": str(uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "channel": channel,
        "latency_ms": round(elapsed_ms, 3),
        "input": validated,
        "prediction": result}

    try:
        get_prediction_logger().info(json.dumps(record, allow_nan=False))
    except OSError:
        logging.getLogger(__name__).warning("Prediction succeeded, but its log could not be written.")

    return result
