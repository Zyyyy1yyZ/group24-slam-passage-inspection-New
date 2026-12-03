"""Turn a /markov_loc/status message into one decision the other modules can act on.

No ROS imports: Member 1's bash loop (through scripts/loc_confidence.py) and
Member 3's passage classifier (Python import) use the same rules.

    from markov_loc.confidence import interpret
    verdict = interpret(status_dict)          # status_dict = json.loads(msg.data)
    verdict["level"]  -> "OK" | "CAUTION" | "RELOCALISE" | "NO_DATA"
    verdict["exit_code"] -> 0 | 1 | 2 | 3   (for shell scripts)

Levels
------
OK          status RELIABLE and SLAM agrees (or no SLAM pose yet):
            navigate and measure passages normally.
CAUTION     status DEGRADED (pose sigma 0.10-0.50 m, heading sigma > 5 deg, or
            scans fit the map clearly worse than usual): navigation can go on;
            passage measurements are still valid but must carry the pose error
            (sigma_xy widens the door search window); before measuring a
            near-threshold passage, prefer a rescan (spin in place).
RELOCALISE  status AMBIGUOUS (two far-apart pose hypotheses) or LOST, or the
            SLAM pose disagrees with ours (Mahalanobis^2 > 11.34, 99 %):
            do not measure; spin in place / move to a distinctive spot and
            check again; if it is still RELOCALISE after the retries, stop and
            report a localisation failure (proposal).
NO_DATA     no status received in time (node not running, or message too old).
"""
from __future__ import annotations

import json
import time

OK, CAUTION, RELOCALISE, NO_DATA = "OK", "CAUTION", "RELOCALISE", "NO_DATA"
EXIT_CODE = {OK: 0, CAUTION: 1, RELOCALISE: 2, NO_DATA: 3}

THRESHOLDS = {
    "RELIABLE": "sigma_xy <= 0.10 m, sigma_theta <= 5 deg, one hypothesis, fit_ratio >= 0.70",
    "DEGRADED": "one hypothesis but sigma_xy in (0.10, 0.50] m, or sigma_theta > 5 deg, or fit_ratio < 0.70",
    "AMBIGUOUS": ">= 2 hypotheses, each >= 10 % of the probability, >= 0.50 m apart",
    "LOST": "main hypothesis < 30 % of the probability, or sigma_xy > 0.50 m",
    "slam_consistent": "false if Mahalanobis^2(SLAM pose vs our belief) > 11.34 (chi-square, 3 dof, 99 %)",
}


def interpret(status, now=None, max_age_s=None):
    """status: dict decoded from /markov_loc/status (or None)."""
    if not status:
        return _v(NO_DATA, "no localisation status received", "check that markov_localiser is running", status)
    if max_age_s is not None and status.get("stamp") is not None and now is not None:
        age = now - float(status["stamp"])
        if age > max_age_s:
            return _v(NO_DATA, f"status is {age:.1f} s old", "check that markov_localiser is running", status)
    st = status.get("status")
    slam_ok = status.get("slam_consistent")
    sig = status.get("sigma_xy")
    if st in ("AMBIGUOUS", "LOST"):
        return _v(RELOCALISE, f"localisation {st}", "spin in place / move, then check again; "
                  "stop and report failure if it persists", status)
    if slam_ok is False:
        return _v(RELOCALISE, f"SLAM pose disagrees with Markov belief "
                  f"(Mahalanobis^2 = {status.get('slam_mahalanobis_sq')})",
                  "spin in place and check again; stop and report failure if it persists", status)
    if st == "DEGRADED":
        return _v(CAUTION, f"localisation DEGRADED (sigma_xy = {sig:.3f} m)" if sig is not None
                  else "localisation DEGRADED",
                  "navigation may continue; rescan before measuring near-threshold passages", status)
    if st == "RELIABLE":
        return _v(OK, "localisation RELIABLE", "continue / measure", status)
    return _v(NO_DATA, f"unknown status {st!r}", "check the markov_localiser version", status)


def _v(level, reason, action, status):
    return {"level": level, "exit_code": EXIT_CODE[level], "reason": reason, "action": action,
            "status": None if not status else status.get("status"),
            "sigma_xy": None if not status else status.get("sigma_xy"),
            "slam_consistent": None if not status else status.get("slam_consistent")}


def parse(data: str):
    """Decode the JSON text of a /markov_loc/status message."""
    return json.loads(data)
