"""Replay timestamped video observations into V10's MuJoCo controller.

Observations are produced upstream by a video model or a human annotator.
Each JSON row has t (seconds), left, and right. States are open, blocked,
or uncertain. An uncertain lane closes immediately. Reopening requires
consecutive open observations. Stale observations expire to uncertain.
"""

import argparse
import json
import math
from heapq import merge
from pathlib import Path

import v10


STATES = {"open", "blocked", "uncertain"}
LANES = ("left", "right")


def corridor_events(observations, confirmations, max_gap):
    if not observations:
        raise ValueError("At least one observation is required.")
    if confirmations < 2 or not math.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("Require at least two confirmations and a positive finite timeout.")
    prior = -1.0
    for row in observations:
        time = row["t"]
        if not math.isfinite(time) or not 0 <= time < 90 or time <= prior:
            raise ValueError("Observation times must strictly increase within 0–90 seconds.")
        if any(row[lane] not in STATES for lane in LANES):
            raise ValueError("Each lane must be open, blocked, or uncertain.")
        prior = time

    received = [(row["t"], 0, i) for i, row in enumerate(observations)]
    expired = [(row["t"] + max_gap, 1, i) for i, row in enumerate(observations)]
    events = [(0.0, [0, 1])]
    open_counts = [0, 0]
    latest = -1
    for time, expire, index in merge(received, expired):
        if time >= 90:
            break
        if expire:
            if index != latest:
                continue
            open_counts = [0, 0]
        else:
            latest = index
            row = observations[index]
            open_counts = [
                count + 1 if row[lane] == "open" else 0
                for lane, count in zip(LANES, open_counts)
            ]
        blocked = [lane for lane, count in enumerate(open_counts) if count < confirmations]
        if blocked != events[-1][1]:
            events.append((time, blocked))
    return events


def corridor_events_committed(observations, committed_lane, open_confirmations=2,
                               committed_close_confirmations=2, other_close_confirmations=1,
                               max_gap=2):
    """Like `corridor_events`, but asymmetric about which lane the robot is
    currently relying on: a lane NOT currently in use closes on a single
    'blocked' read (fast to avoid), same as before, but the lane the robot is
    ALREADY committed to and making progress on requires the same repeated
    confirmation as a reopening before the robot distrusts it -- so a single
    noisy misread doesn't throw away an already-working plan. `committed_lane`
    is fixed for the whole replay (the lane the robot ends up relying on for
    the episode); this is a simplification that holds for the two fixed
    scenarios it was validated against, not a general online policy."""
    close_conf = {committed_lane: committed_close_confirmations,
                  1 - committed_lane: other_close_confirmations}
    received = [(row["t"], 0, i) for i, row in enumerate(observations)]
    expired = [(row["t"] + max_gap, 1, i) for i, row in enumerate(observations)]
    events = [(0.0, [0, 1])]
    open_counts = [0, 0]
    close_counts = [0, 0]
    believed_blocked = [True, True]
    latest = -1
    for time, expire, index in merge(received, expired):
        if time >= 90:
            break
        if expire:
            if index != latest:
                continue
            open_counts = [0, 0]
            close_counts = [0, 0]
        else:
            latest = index
            row = observations[index]
            for lane, name in enumerate(LANES):
                if row[name] == "open":
                    open_counts[lane] += 1
                    close_counts[lane] = 0
                elif row[name] == "blocked":
                    close_counts[lane] += 1
                    open_counts[lane] = 0
                else:
                    open_counts[lane] = 0
                    close_counts[lane] = 0
        for lane in range(2):
            if open_counts[lane] >= open_confirmations:
                believed_blocked[lane] = False
            elif close_counts[lane] >= close_conf[lane]:
                believed_blocked[lane] = True
        blocked = [lane for lane in range(2) if believed_blocked[lane]]
        if blocked != events[-1][1]:
            events.append((time, blocked))
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confirmations", type=int, default=2)
    parser.add_argument("--max-gap", type=float, default=2.0)
    parser.add_argument("--synthetic-fixture", action="store_true")
    parser.add_argument("--source-label", default="supplied video observations")
    args = parser.parse_args()
    observations = json.loads(args.observations.read_text(encoding="utf-8"))
    events = corridor_events(observations, args.confirmations, args.max_gap)
    scene = v10.scene(9)
    scene["events"] = events
    models = v10.load()
    trial = v10.run(
        *models, scene, "avoid crowd and construction", "Hybrid", "mujoco", 82009,
        reconsider_on_observation=True,
    )
    report = {
        "input_source": "synthetic test fixture" if args.synthetic_fixture else args.source_label,
        "corridor_events": events,
        **{key: trial[key] for key in (
            "goal", "safe_goal", "contact_steps", "closed_crossings", "seconds",
            "events", "decisions", "stop_reason",
        )},
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
