"""
Pause switch for the background monitoring loop.

The end-to-end scenario script (scripts/scenarios/run_scenario.py) sends traffic in
batches and runs the monitoring job itself at defined moments. While it runs, it writes
monitoring/.scenario_lock; the scheduler (scheduler.py) skips its runs while the lock is
present and not expired, so it cannot react to half-sent traffic. The lock carries an
expiry time, so a crashed scenario cannot pause monitoring forever.
"""

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

SCENARIO_LOCK_PATH = Path("/app/monitoring/.scenario_lock")


def pause_background_monitoring(
    minutes: int, reason: str = "end-to-end scenario", lock_path: Path = SCENARIO_LOCK_PATH
) -> None:
    """Pause the background monitoring loop for at most `minutes`."""
    now = datetime.now(timezone.utc)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(
        json.dumps(
            {
                "reason": reason,
                "created_at": now.isoformat(),
                "expires_at": (now + timedelta(minutes=minutes)).isoformat(),
            }
        ),
        encoding="utf-8",
    )


def resume_background_monitoring(lock_path: Path = SCENARIO_LOCK_PATH) -> None:
    """Remove the pause lock (no error if it is already gone)."""
    lock_path.unlink(missing_ok=True)


def background_monitoring_paused(lock_path: Path = SCENARIO_LOCK_PATH) -> bool:
    """True while a pause lock exists and has not expired (a corrupt lock is ignored)."""
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
        return datetime.now(timezone.utc) < datetime.fromisoformat(data["expires_at"])
    except FileNotFoundError:
        return False
    except Exception as e:
        logger.warning(f"Ignoring unreadable monitoring pause lock {lock_path}: {e}")
        return False
