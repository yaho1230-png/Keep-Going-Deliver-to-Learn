"""Core-thesis experiment: can the robot judge sudden route disruptions itself,
with minimal human intervention, and still complete delivery safely?

Two real-world-framed scenarios, both built on the same System2 (judgment/replanning)
+ System1 (Semantic/VLA corridor choice + Diffusion path execution) architecture:

  construction  - a corridor is suddenly closed by construction, then reopens later
                  (temporary disruption).
  marathon      - the robot's normally-preferred corridor is closed for the whole
                  trip because of a marathon route; an alternate corridor is the
                  official detour for the day (permanent-for-episode disruption).

For each scenario we compare three information sources the robot could be
updated from, holding the physical world (ground truth) identical:

  operator   - a human radios in the exact change the instant it happens
               (perfect info, but costs human labor every time).
  vision     - a simulated onboard vision/VLM feed: noisy, confirms a lane
               reopening only after repeated consistent observations, and
               distrusts (closes) a lane if observations go stale. Zero human
               labor per event.
  vision_sticky - same noisy feed, but a lane the robot is already committed
               to and making progress on needs the same repeated confirmation
               to be distrusted as a reopening does, instead of a single
               misread being enough to abandon an already-working plan.
  none       - the robot is never told anything changed (negative control):
               it only discovers a closure by physically stalling against it.

Outputs: outcomes.json (metrics per scenario/feed) and states.npz (full MuJoCo
trajectories) for rendering.
"""
import json
from pathlib import Path

import numpy as np

import v10
from video_state_replay import corridor_events, corridor_events_committed

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "scenario_results"
OUT.mkdir(exist_ok=True)

CMD = "avoid crowd and construction"
POLICY = "Hybrid"
SEED = 82009
DECAY_TAU = 10.0  # seconds before a self-discovered "blocked" belief is forgotten and re-checked
# tau must exceed one decide-fail-retry cycle (~6.6s here) or the robot forgets a
# just-failed side before ever trying the other one; swept 4/8/10/14/20 on both
# scenarios (kinematic) -- tau=4 breaks marathon (infinite same-side retry loop,
# goal=0), tau>=8 fixes construction (goal 0->1) without breaking marathon.


def make_vision_observations(ground_truth, final_time=32.0, hz=1.0, flicker_at=()):
    """Synthesize a per-second noisy vision feed around a ground-truth gate schedule.
    `flicker_at` marks timestamps where we inject a spurious single-frame misread,
    to show the hysteresis filter (corridor_events) shrugging it off."""
    times = np.arange(0.0, final_time, 1.0 / hz)
    rows = []
    for t in times:
        blocked = next((lanes for gt_t, lanes in reversed(ground_truth) if gt_t <= t), [])
        left = "blocked" if 0 in blocked else "open"
        right = "blocked" if 1 in blocked else "open"
        if round(float(t), 2) in flicker_at:
            left, right = ("blocked", "blocked")  # spurious misread
        rows.append({"t": round(float(t), 2), "left": left, "right": right})
    return rows


def run_scenario(name, physical_events, vision_obs, committed_lane):
    scene = v10.scene(9)
    models = v10.load()
    outcomes = {}
    states = {}

    variants = {
        "operator": (list(physical_events), None),
        "vision": (corridor_events(vision_obs, confirmations=2, max_gap=2), None),
        "vision_sticky": (corridor_events_committed(vision_obs, committed_lane), None),
        "none": ([], None),
        "none_decay": ([], DECAY_TAU),
    }
    for feed, (events, tau) in variants.items():
        sc = dict(scene)
        sc["events"] = events
        r = v10.run(
            *models, sc, CMD, POLICY, "mujoco", SEED,
            reconsider_on_observation=True, physical_events=physical_events,
            memory_tau=tau,
        )
        outcomes[feed] = {
            "human_updates_during_run": len(events),
            "goal": r["goal"], "safe_goal": r["safe_goal"],
            "contact_steps": r["contact_steps"], "closed_crossings": r["closed_crossings"],
            "seconds": r["seconds"], "replans": r["replans"], "stop_reason": r["stop_reason"],
            "events": r["events"],
        }
        states[f"{name}_{feed}"] = r["states"]
        print(f"[{name}/{feed}] goal={r['goal']} safe_goal={r['safe_goal']} "
              f"contact_steps={r['contact_steps']} human_updates={len(events)} "
              f"seconds={r['seconds']}")
    return outcomes, states


def main():
    all_outcomes = {}
    all_states = {}

    # Scenario 1: construction suddenly closes both corridors, then one reopens.
    # onset=5.0 is deliberately chosen (verified against both kinematic and MuJoCo
    # backends) to land AFTER the robot has already committed to a corridor, so the
    # "none" condition is not a lucky pass-through -- see scenario_sweep.py.
    construction_gt = [(5.0, [0, 1]), (11.0, [1])]
    construction_vision = make_vision_observations(
        construction_gt, final_time=80, flicker_at={14.0}  # one spurious misread near reopen
    )
    # The robot settles on lane 0 (left) for the whole construction episode
    # (confirmed via the event log: every "select" is side=0); "vision_sticky"
    # requires 2 confirmations before distrusting that lane specifically.
    out, st = run_scenario("construction", construction_gt, construction_vision, committed_lane=0)
    all_outcomes["construction"] = out
    all_states.update(st)

    # Scenario 2: marathon permanently closes the normally-preferred corridor for
    # the whole trip (no reopening) -> robot must take the signed detour for good.
    marathon_gt = [(3.0, [0])]
    marathon_vision = make_vision_observations(
        marathon_gt, final_time=80, flicker_at={17.0}
    )
    # The robot settles on lane 1 (right, the signed detour) for the whole
    # marathon episode once it replans at t=3.0.
    out, st = run_scenario("marathon", marathon_gt, marathon_vision, committed_lane=1)
    all_outcomes["marathon"] = out
    all_states.update(st)

    (OUT / "outcomes.json").write_text(json.dumps(all_outcomes, indent=2), encoding="utf-8")
    np.savez_compressed(OUT / "states.npz", **{k: v for k, v in all_states.items()})
    print("saved", OUT / "outcomes.json", "and", OUT / "states.npz")


if __name__ == "__main__":
    main()
