"""Honesty check on scenario_experiment.py: a single trial can look safe by luck
(the robot happens to cross before a corridor closes, or stalls and self-recovers
without ever truly colliding). Sweep the closure onset time across many values and
report success/stall statistics per feed, instead of one anecdote.

Uses the kinematic backend (no MuJoCo render) so the sweep runs fast; `min_clear`
still reflects true geometric overlap with the gate, so "safe" is not weakened.
"""
import json
from pathlib import Path

import numpy as np

import v10
from video_state_replay import corridor_events

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "scenario_results"
OUT.mkdir(exist_ok=True)

CMD = "avoid crowd and construction"
POLICY = "Hybrid"
SEED = 82009
ONSETS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0]


def make_vision_observations(ground_truth, final_time, hz=1.0):
    times = np.arange(0.0, final_time, 1.0 / hz)
    rows = []
    for t in times:
        blocked = next((lanes for gt_t, lanes in reversed(ground_truth) if gt_t <= t), [])
        rows.append({"t": round(float(t), 2),
                      "left": "blocked" if 0 in blocked else "open",
                      "right": "blocked" if 1 in blocked else "open"})
    return rows


def stall_seconds(events):
    """Time spent stuck after an unplanned physical 'blocked' replan, before the next
    successful select -- i.e. discovering a closure by stalling against it, not by being told."""
    total = 0.0
    pending = None
    for e in events:
        if e.get('event') == 'replan' and e.get('reason') == 'blocked':
            pending = e['t']
        elif e.get('event') == 'select' and pending is not None:
            total += e['t'] - pending
            pending = None
    return round(total, 2)


def run_one(models, scene_fn, ground_truth_fn, onset):
    gt = ground_truth_fn(onset)
    scene = scene_fn()
    vision_obs = make_vision_observations(gt, final_time=80)
    variants = {
        "operator": list(gt),
        "vision": corridor_events(vision_obs, confirmations=2, max_gap=2),
        "none": [],
    }
    row = {"onset": onset}
    for feed, events in variants.items():
        sc = dict(scene)
        sc["events"] = events
        r = v10.run(*models, sc, CMD, POLICY, "kinematic", SEED,
                    reconsider_on_observation=True, physical_events=gt)
        row[feed] = dict(
            goal=r["goal"], safe=r["safe"], safe_goal=r["safe_goal"],
            min_clearance_m=r["min_clearance_m"], closed_crossings=r["closed_crossings"],
            seconds=r["seconds"], stall_s=stall_seconds(r["events"]),
        )
    return row


def main():
    models = v10.load()

    construction = lambda onset: [(onset, [0, 1]), (onset + 6.0, [1])]
    marathon = lambda onset: [(onset, [0])]

    results = {}
    for name, gt_fn in (("construction", construction), ("marathon", marathon)):
        rows = [run_one(models, lambda: v10.scene(9), gt_fn, onset) for onset in ONSETS]
        results[name] = rows
        print(f"\n=== {name} ===")
        header = f"{'onset':>6} | " + " | ".join(
            f"{feed:>9} safe/clear/stall" for feed in ("operator", "vision", "none"))
        print(header)
        for row in rows:
            parts = []
            for feed in ("operator", "vision", "none"):
                d = row[feed]
                parts.append(f"{'OK' if d['safe_goal'] else 'FAIL':>4}/{d['min_clearance_m']:+.2f}/{d['stall_s']:>4.1f}s")
            print(f"{row['onset']:>6.1f} | " + " | ".join(parts))

    (OUT / "sweep.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nsaved", OUT / "sweep.json")


if __name__ == "__main__":
    main()
