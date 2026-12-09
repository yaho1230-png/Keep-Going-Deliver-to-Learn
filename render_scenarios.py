"""Render the construction/marathon scenario experiment as side-by-side MuJoCo replays:
operator feed vs simulated vision feed vs no information, for each scenario.
Replay only -- reuses the states already recorded by scenario_experiment.py."""
import json
import math
from pathlib import Path

import cv2
import imageio
import numpy as np

from v10 import scene

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "scenario_results"

GROUND_TRUTH = {
    "construction": [(5.0, [0, 1]), (11.0, [1])],
    "marathon": [(3.0, [0])],
}
FEEDS = ["operator", "vision", "none"]


def label(im, s, x, y, size=.52, color=(235, 241, 249)):
    cv2.putText(im, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def box(pos, size, rgba, name=''):
    return f'<geom {f"name={chr(34)}{name}{chr(34)}" if name else ""} type="box" pos="{pos}" size="{size}" rgba="{rgba}" contype="0" conaffinity="0"/>'


def scene_xml(sc):
    world = box('0 1 -.05', '3.3 4 .05', '.76 .80 .84 1')
    for x in np.arange(-3, 3.1, .5):
        world += box(f'{x} 1 .002', '.007 4 .003', '.58 .63 .68 1')
    for y in np.arange(-3, 5.1, .5):
        world += box(f'0 {y} .002', '3.3 .007 .003', '.58 .63 .68 1')
    for x, y, hw, hh in sc['boxes']:
        world += box(f'{x} {y} .27', f'{hw} {hh} .27', '.50 .36 .23 1')
    for s, (x, y, hw, hh) in sc['gates'].items():
        world += box(f'{x} {y} .28', f'{hw} {hh} .28', '.94 .38 .07 1', f'gate{s}')
        for k in range(sc['crowd'][s]):
            world += box(f'{x-.35+.22*(k%4)} {y-.65} .008', '.08 .12 .004', '.24 .38 .89 1')
        for k in range(sc['work'][s]):
            world += box(f'{x-.35+.22*(k%4)} {y+.65} .008', '.08 .12 .004', '.95 .66 .13 1')
    world += '<geom type="cylinder" pos="0 4 .012" size=".25 .009" rgba=".1 .66 .31 1" contype="0" conaffinity="0"/>'
    robot = box('0 0 .23', '.18 .15 .13', '.95 .97 1 1') + box('.18 0 .25', '.012 .12 .05', '.04 .09 .14 1') + box('0 0 .095', '.19 .16 .04', '.09 .14 .19 1')
    for x in (-.11, .11):
        for y in (-.15, .15):
            robot += f'<geom type="cylinder" pos="{x} {y} .075" euler="90 0 0" size=".075 .027" rgba=".07 .08 .1 1" contype="0" conaffinity="0"/>'
    return f'<mujoco model="scenario replay"><compiler angle="degree"/><visual><global offwidth="640" offheight="360"/><quality shadowsize="1024"/></visual><worldbody><light pos="0 -2 8" dir="0 .3 -1" diffuse=".9 .9 .9"/>{world}<body name="robot" mocap="true" pos="0 -2 0">{robot}</body></worldbody></mujoco>'


def physical_blocked_at(t, events):
    blocked = []
    for et, lanes in events:
        if t + 1e-6 >= et:
            blocked = lanes
    return blocked


def status_at(t, events_log):
    ev = [e for e in events_log if e['t'] <= t + .001]
    return ev[-1] if ev else {}


def render_scenario(name, outcomes, states_npz):
    import mujoco as mj
    sc = scene(9)
    W, H = 640, 360
    m = mj.MjModel.from_xml_string(scene_xml(sc))
    d = mj.MjData(m)
    renderer = mj.Renderer(m, height=H, width=W)
    gids = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, f'gate{s}') for s in range(2)]
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0, 1, 0]
    cam.distance = 10
    cam.azimuth = 155
    cam.elevation = -67

    gt = GROUND_TRUTH[name]
    runs = {feed: states_npz[f"{name}_{feed}"] for feed in FEEDS}
    last = max(len(s) for s in runs.values()) - 1
    canvas_h = 40 + H + 32
    canvas_w = W * 3
    path = RESULTS / f"{name}_scenario_3d.mp4"
    title = {"construction": "SUDDEN CONSTRUCTION CLOSURE (temporary, reopens)",
             "marathon": "MARATHON DETOUR (usual sidewalk closed all trip)"}[name]
    try:
        with imageio.get_writer(str(path), fps=10, codec='libx264', pixelformat='yuv420p',
                                 macro_block_size=2, ffmpeg_log_level='error') as writer:
            for k in list(range(0, last + 1, 2)) + [last] * 15:
                canvas = np.full((canvas_h, canvas_w, 3), (29, 37, 52), np.uint8)
                label(canvas, f'KEEP GOING | {title} | Hybrid policy | MuJoCo replay', 16, 26, .68)
                for j, feed in enumerate(FEEDS):
                    states = runs[feed]
                    idx = min(k, len(states) - 1)
                    s = states[idx]
                    x, y, yaw, t = s[0], s[1], s[2], s[3]
                    phys_blocked = physical_blocked_at(t, gt)
                    d.mocap_pos[0] = [x, y, 0]
                    d.mocap_quat[0] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
                    for gi, side in zip(gids, (0, 1)):
                        m.geom_rgba[gi, 3] = 1.0 if side in phys_blocked else 0.0
                    mj.mj_forward(m, d)
                    renderer.update_scene(d, camera=cam)
                    im = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                    cv2.rectangle(im, (0, 0), (W, 36), (29, 37, 52), -1)
                    feed_label = {"operator": "OPERATOR (human radios update)",
                                  "vision": "VISION (simulated onboard feed)",
                                  "none": "NONE (no update at all)"}[feed]
                    label(im, feed_label, 10, 24, .56)
                    cv2.rectangle(im, (0, H - 46), (W, H), (29, 37, 52), -1)
                    out_row = outcomes[name][feed]
                    ev = status_at(t, out_row['events'])
                    status = ev.get('event', 'approach')
                    side = ev.get('side')
                    direction = '' if side is None else ('LEFT' if side == 0 else 'RIGHT')
                    if idx == len(states) - 1:
                        status = 'GOAL (safe)' if out_row['safe_goal'] else ('GOAL (unsafe)' if out_row['goal'] else 'STOPPED')
                    label(im, f't={t:.1f}s | {status} {direction}', 10, H - 26, .5)
                    label(im, f'human updates so far: {out_row["human_updates_during_run"]}', 10, H - 8, .46)
                    canvas[40:40 + H, j * W:(j + 1) * W] = im
                label(canvas, 'Orange block = real physical closure (robot cannot see this directly, only via its feed). Blue/yellow = crowd/construction cost markers.',
                      15, canvas_h - 12, .5)
                writer.append_data(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        cv2.imwrite(str(RESULTS / f"{name}_scenario_3d.png"), canvas)
        print("saved", path)
    finally:
        renderer.close()


def main():
    outcomes = json.loads((RESULTS / "outcomes.json").read_text(encoding="utf-8"))
    states_npz = np.load(RESULTS / "states.npz")
    for name in ("construction", "marathon"):
        render_scenario(name, outcomes, states_npz)


if __name__ == "__main__":
    main()
