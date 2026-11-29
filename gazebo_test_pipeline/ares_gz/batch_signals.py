"""Save the current run's evidence on a batch warning, using the runner's error path."""
import json
import os
from pathlib import Path
import signal


def install_batch_signals():
    if os.environ.get("ARES_GZ_BATCH") != "1":
        return
    stopping = False

    def interrupt(signum, frame):
        nonlocal stopping
        if not stopping:
            stopping = True
            raise InterruptedError(f"Batch stop signal {signum}; experiment interrupted")

    for signum in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(signum, interrupt)
    if os.environ.get("ARES_GZ_PID_FILE"):
        Path(os.environ["ARES_GZ_PID_FILE"]).write_text(json.dumps({"pid": os.getpid()}))
