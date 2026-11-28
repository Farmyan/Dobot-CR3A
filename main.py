"""Entry point.
  python main.py --mode sim --episodes 100
  python main.py --mode sim --viewer          (opens browser control panel + MuJoCo 3D viewer)
  python main.py --mode real                  (supervised; see README deployment checklist)"""
import argparse, json, time, threading, webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
import numpy as np
from config import ROBOT, WORKSPACE, CAMERA, GRIPPER, ROOT
from kinematics.forward_kinematics import SerialChain
from kinematics.inverse_kinematics import IKSolver
from kinematics.transformations import rpy_to_R, make_T, Rx, interpolate_pose
from perception.object_detection import CubeDetector
from control.pick_and_place import PickAndPlace, PAD_SUB_OFFSETS
from deployment.safety import SafetyValidator


def build_chain():
    tcp = make_T(rpy_to_R(*ROBOT.tcp_rpy), ROBOT.tcp_xyz)
    return SerialChain.from_urdf(ROBOT.urdf_path, ROBOT.base_link, ROBOT.flange_link, tcp)


def build_controller(robot, camera, chain, speed_scale=1.0):
    vmax = chain.vel_limits(ROBOT.default_vmax) * ROBOT.vel_scale * speed_scale
    amax = np.full(chain.n, ROBOT.default_amax) * ROBOT.acc_scale * speed_scale
    ik = IKSolver(chain)
    safety = SafetyValidator(chain, WORKSPACE, vmax, amax)
    det = CubeDetector(WORKSPACE.cube_size, WORKSPACE.table_z)
    return PickAndPlace(robot, camera, det, chain, ik, safety, WORKSPACE, GRIPPER, vmax, amax)


HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>DOBOT CR3A Cube Spawner</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background: #16181d; color: #f1f3f5;
         display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; }
  .card { background: #21252b; padding: 28px 34px; border-radius: 14px; box-shadow: 0 12px 32px rgba(0,0,0,0.45);
          width: 380px; text-align: center; }
  h2 { margin: 0 0 8px; font-size: 20px; }
  p { color: #adb5bd; font-size: 13px; margin: 0 0 22px; }
  button { width: 100%; padding: 14px; margin: 8px 0; border: none; border-radius: 8px; font-size: 15px;
           font-weight: 600; cursor: pointer; transition: transform 0.06s, opacity 0.15s; }
  button:active { transform: scale(0.98); }
  .btn-gen { background: #2d7ff9; color: #fff; }
  .btn-gen:hover { background: #1e6ce0; }
  .btn-clr { background: #e03131; color: #fff; }
  .btn-clr:hover { background: #c92a2a; }
  .status { margin-top: 18px; padding: 12px; background: #16181d; border-radius: 8px;
            font-size: 13px; color: #69db7c; min-height: 20px; }
</style>
</head>
<body>
  <div class="card">
    <h2>DOBOT CR3A Color Sorter</h2>
    <p>Generate 1 or 15 validated 25 mm sponge cubes &amp; matching floor pads.</p>
    <button class="btn-gen" onclick="sendCmd('generate')">Generate Random Cubes (15)</button>
    <button class="btn-gen" onclick="sendCmd('generate_one')">Generate One Cube</button>
    <button class="btn-clr" onclick="sendCmd('clear')">Clear Table</button>
    <div class="status" id="status">Ready</div>
  </div>
<script>
async function sendCmd(cmd) {
  document.getElementById('status').innerText = 'Sending: ' + cmd + '...';
  try {
    const r = await fetch('/cmd?action=' + cmd, { method: 'POST' });
    const data = await r.json();
    document.getElementById('status').innerText = data.status;
  } catch (e) {
    document.getElementById('status').innerText = 'Connection error';
  }
}
setInterval(async () => {
  try {
    const r = await fetch('/status');
    const data = await r.json();
    document.getElementById('status').innerText = data.status;
  } catch (e) {}
}, 800);
</script>
</body>
</html>
"""


def _start_browser_ui(state, robot):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/status":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"status": state["status"]}).encode())
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(HTML_PAGE.encode())

        def do_POST(self):
            if "generate" in self.path and (
                state.get("generating", False)
                or state.get("regenerate", False)
            ):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({
                    "status": "Generation already in progress..."
                }).encode())
                return

            if "generate_one" in self.path:
                state["requested_cube_count"] = 1
                state["regenerate"] = True
                state["regenerate_source"] = "browser Generate One Cube button"
                print("[RESET REQUEST] Browser Generate One Cube button", flush=True)
                state["status"] = "Generating one validated cube..."
                robot.abort_requested = True
            elif "generate" in self.path:
                state["requested_cube_count"] = 15
                state["regenerate"] = True
                state["regenerate_source"] = "browser Generate Random Cubes button"
                print("[RESET REQUEST] Browser Generate Random Cubes button", flush=True)
                state["status"] = "Generating 15 random cubes & floor zones..."
                robot.abort_requested = True
            elif "clear" in self.path:
                state["clear"] = True
                state["status"] = "Clearing table..."
                robot.abort_requested = True
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": state["status"]}).encode())

    server = HTTPServer(("127.0.0.1", 8765), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:8765"
    print(f"[Browser UI] Control panel open at {url}")
    webbrowser.open(url)
    return server


def run_interactive_viewer(env, pnp, sol_q, vw, state):
    from collections import Counter

    server = _start_browser_ui(state, pnp.robot)
    pnp.robot.viewer = vw

    placed_slots_by_color = {}
    failed_keys = set()
    zone_cache = {}

    initialized = False
    active_batch = False
    expected_counts = {}
    need_spawn_scan = True
    retry_round = 0
    empty_scans = 0

    required_colors = {"red", "yellow", "green", "blue"}

    try:
        while vw.is_running():

            if state["clear"]:
                active_batch = False
                state["clear"] = False
                state["regenerate"] = False
                pnp.robot.abort_requested = False

                placed_slots_by_color.clear()
                failed_keys.clear()
                zone_cache.clear()
                expected_counts.clear()

                env.clear_cubes()

                try:
                    pnp.go_observe()
                except Exception as exc:
                    print(f"[Clear] Recovery: {exc}", flush=True)

                state["status"] = "Table cleared."

            if state["regenerate"]:
                active_batch = False
                state["generating"] = True
                state["regenerate"] = False
                pnp.robot.abort_requested = False

                source = state.pop("regenerate_source", "startup")
                requested_cube_count = int(
                    state.pop("requested_cube_count", 15)
                )

                print(f"[RESET CONSUMED] source={source}", flush=True)

                try:
                    if not initialized:
                        counts = env.reset(
                            sol_q, num_cubes=requested_cube_count
                        )
                        initialized = True
                    else:
                        pnp.go_observe()
                        pnp.robot.set_gripper(pnp.grip.open_width)
                        env.clear_cubes()
                        counts = env.spawn_random_batch(
                            num_cubes=requested_cube_count
                        )

                    placed_slots_by_color.clear()
                    failed_keys.clear()
                    zone_cache.clear()

                    expected_counts = dict(counts or {})
                    retry_round = 0
                    empty_scans = 0
                    need_spawn_scan = True
                    active_batch = bool(expected_counts)

                    state["status"] = "Cubes generated."

                except Exception as exc:
                    active_batch = False
                    state["status"] = f"Generation failed: {exc}"
                    print(state["status"], flush=True)

                finally:
                    state["generating"] = False

            vw.sync()

            if not initialized or not active_batch:
                time.sleep(0.03)
                continue

            if pnp.robot.abort_requested:
                time.sleep(0.03)
                continue

            try:
                # Classifier positions are measured once per batch.
                if not zone_cache:
                    state["status"] = "Scanning classifier pads..."
                    pnp.go_classifier_observe()

                    if pnp.robot.abort_requested:
                        continue

                    _, detected_zones = pnp.detect_scene()

                    valid_zones = {
                        color: zone
                        for color, zone in detected_zones.items()
                        if color in required_colors
                        and 0.30 <= zone.position[0] <= 0.55
                        and abs(zone.position[1]) <= 0.25
                    }

                    if set(valid_zones) != required_colors:
                        raise RuntimeError(
                            f"Classifier scan incomplete: "
                            f"{list(valid_zones)}"
                        )

                    zone_cache.update(valid_zones)

                    print("[VX500] Classifier scan complete.", flush=True)

                    for color, zone in zone_cache.items():
                        print(
                            f"  ZONE {color}: "
                            f"{np.round(zone.position[:2], 5)}",
                            flush=True
                        )

                    need_spawn_scan = True

                # Always observe cubes from the spawn-side camera pose.
                if need_spawn_scan:
                    state["status"] = "Moving to cube observation..."
                    pnp.go_spawn_observe()

                    if pnp.robot.abort_requested:
                        continue

                    need_spawn_scan = False

                dets, _ = pnp.detect_scene()

                # Ignore detections outside the spawn workspace.
                dets = [
                    d for d in dets
                    if d.color in expected_counts
                    and -0.50 <= d.position[0] <= -0.30
                    and abs(d.position[1]) <= 0.25
                ]

                # Diagnostic only: compare VX500 detections with simulation truth.
                truth = [
                    (name, pos, color)
                    for name, pos, color in env.ground_truth_cubes()
                    if -0.50 <= pos[0] <= -0.30
                    and abs(pos[1]) <= 0.25
                ]

                print(
                    f"[VISION DEBUG] Actual={len(truth)} "
                    f"Detected={len(dets)}",
                    flush=True
                )

                unmatched = set(range(len(dets)))

                for name, pos, color in truth:
                    candidates = [
                        (float(np.linalg.norm(
                            dets[i].position[:2] - pos[:2]
                        )), i)
                        for i in unmatched
                        if dets[i].color == color
                    ]

                    if candidates:
                        error, index = min(candidates)

                        if error <= 0.020:
                            unmatched.remove(index)
                            print(
                                f"[VISION DEBUG] {name} {color} "
                                f"actual={np.round(pos[:2], 5)} "
                                f"detected={np.round(dets[index].position[:2], 5)} "
                                f"error={error * 1000:.2f}mm "
                                f"area={dets[index].area_px:.0f}",
                                flush=True
                            )
                            continue

                    print(
                        f"[VISION MISSING] {name} {color} "
                        f"actual={np.round(pos[:2], 5)}",
                        flush=True
                    )

                for index in sorted(unmatched):
                    d = dets[index]
                    print(
                        f"[VISION UNMATCHED] {d.color} "
                        f"xy={np.round(d.position[:2], 5)} "
                        f"area={d.area_px:.0f}",
                        flush=True
                    )

                placed_total = sum(placed_slots_by_color.values())
                expected_total = sum(expected_counts.values())

                print(
                    f"[VX500] Detected={len(dets)} "
                    f"colors={dict(Counter(d.color for d in dets))} "
                    f"placed={placed_total}/{expected_total}",
                    flush=True
                )

                pending = []

                for d in dets:
                    if placed_slots_by_color.get(d.color, 0) >= expected_counts[d.color]:
                        continue

                    key = (
                        d.color,
                        round(float(d.position[0]), 2),
                        round(float(d.position[1]), 2)
                    )

                    if key not in failed_keys:
                        pending.append(
                            (d, zone_cache[d.color].position[:2], key)
                        )

                if pending:
                    empty_scans = 0

                    pending.sort(
                        key=lambda item: np.linalg.norm(
                            item[0].position[:2] - item[1]
                        )
                    )

                    det_cube, z_xy, key = pending[0]

                    slot_idx = placed_slots_by_color.get(
                        det_cube.color, 0
                    )

                    if slot_idx >= len(PAD_SUB_OFFSETS):
                        raise RuntimeError(
                            f"No free slot for {det_cube.color}"
                        )

                    sub = PAD_SUB_OFFSETS[slot_idx]
                    target_xy = np.array([
                        z_xy[0] + sub[0],
                        z_xy[1] + sub[1]
                    ])

                    state["status"] = (
                        f"Sorting {det_cube.color.upper()} "
                        f"cube -> slot {slot_idx + 1}"
                    )

                    print(f"[Sort] {state['status']}", flush=True)

                    need_spawn_scan = True

                    res = pnp.pick_and_place_one(
                        det_cube, target_xy
                    )

                    if pnp.robot.abort_requested:
                        continue

                    if res.success:
                        placed_slots_by_color[det_cube.color] = slot_idx + 1

                        failed_keys.clear()
                        retry_round = 0

                        print(
                            f"[Sort] Placed "
                            f"{sum(placed_slots_by_color.values())}"
                            f"/{expected_total}",
                            flush=True
                        )

                    else:
                        failed_keys.add(key)

                        print(
                            f"[Sort] Failed {det_cube.color}: "
                            f"{res.stage}: {res.detail}",
                            flush=True
                        )

                    continue

                # Never declare completion solely from an empty image.
                if placed_total == expected_total and not dets:
                    active_batch = False
                    state["status"] = (
                        f"Sorting complete: "
                        f"{placed_total}/{expected_total} cubes."
                    )
                    print(f"[SUCCESS] {state['status']}", flush=True)
                    continue

                if failed_keys and retry_round < 3:
                    retry_round += 1
                    failed_keys.clear()

                    print(
                        f"[Sort] Retry round {retry_round}/3",
                        flush=True
                    )

                    continue

                empty_scans += 1

                if empty_scans >= 3:
                    active_batch = False
                    state["status"] = (
                        f"Sorting incomplete: "
                        f"{placed_total}/{expected_total} placed. "
                        f"{len(dets)} cubes detected."
                    )
                    print(f"[WARNING] {state['status']}", flush=True)

                else:
                    env.settle(0.10)
                    time.sleep(0.10)

            except Exception as exc:
                active_batch = False
                state["status"] = f"Sorting stopped: {exc}"
                print(f"[VX500 ERROR] {exc}", flush=True)

    finally:
        server.shutdown()
        vw.close()

def run_sim(n_episodes, viewer, seed, margin=0.0025):
    from simulation.environment import SimEnvironment, SimCamera
    from deployment.simulation_interface import SimulationInterface
    chain = build_chain()
    env = SimEnvironment(ROOT / "simulation/scene.xml", ROBOT, WORKSPACE, CAMERA, chain, seed, plan_margin=margin)

    viewer_runtime = None
    if viewer:
        import mujoco.viewer

        viewer_state = {
            "regenerate": False,
            "requested_cube_count": 15,
            "clear": False,
            "status": "Ready. Choose one cube or 15 cubes.",
        }
        viewer_robot_ref = {"robot": None}

        def key_callback(keycode):
            robot = viewer_robot_ref["robot"]
            if keycode == ord("R"):
                if (
                    viewer_state.get("generating", False)
                    or viewer_state.get("regenerate", False)
                ):
                    return
                viewer_state["requested_cube_count"] = 15
                viewer_state["regenerate"] = True
                viewer_state["regenerate_source"] = "keyboard R"
                print("[RESET REQUEST] Keyboard R", flush=True)
                if robot is not None:
                    robot.abort_requested = True
            elif keycode == ord("C"):
                viewer_state["clear"] = True
                if robot is not None:
                    robot.abort_requested = True

        early_viewer = mujoco.viewer.launch_passive(
            env.model, env.data, key_callback=key_callback
        )
        early_viewer.sync()
        viewer_runtime = (early_viewer, viewer_state, viewer_robot_ref)

    ik = IKSolver(chain)
    ik.is_valid = env.config_collision_free
    q_seed = (chain.lower + chain.upper) / 2
    sol = ik.solve(make_T(Rx(np.pi), WORKSPACE.observe_xyz), q_seed)
    assert sol is not None, "observe pose unreachable - edit WORKSPACE.observe_xyz"
    # Keep J4-J6 fixed at the calibrated observation-pose angles.

    # Validate physical TCP approach/descent for cube picks and pad placements.
    # A multi-start solver prevents one poor seed from rejecting a reachable XY.
    spawn_ik = IKSolver(chain, n_random_starts=12, seed=17)
    spawn_ik.is_valid = env.config_collision_free

    def can_reach_xy(xy, purpose="pick"):
        z_tcp = (WORKSPACE.table_z + WORKSPACE.cube_size / 2
                 + WORKSPACE.tcp_to_cube_center_z)
        Tg = make_T(Rx(np.pi), [xy[0], xy[1], z_tcp])
        Ta = make_T(Rx(np.pi), [xy[0], xy[1], z_tcp + WORKSPACE.approach_height])

        # Require a collision-free pre-grasp and a collision-free vertical descent.
        for approach_sol in spawn_ik.solve_all(Ta, sol.q):
            if not env.config_collision_free(approach_sol.q):
                continue
            q_prev = approach_sol.q
            path_ok = True
            for step in range(1, 9):
                T_step = interpolate_pose(Ta, Tg, step / 8.0)
                step_sol = spawn_ik.solve_from(T_step, q_prev)
                if (not step_sol.converged
                        or step_sol.sigma_min < spawn_ik.sigma_thresh
                        or not env.config_collision_free(step_sol.q)):
                    path_ok = False
                    break
                q_prev = step_sol.q
            if path_ok:
                return True
        return False

    env.validator_fn = can_reach_xy
    robot = SimulationInterface(env, None)
    if viewer_runtime is not None:
        viewer_runtime[2]["robot"] = robot

    pnp = build_controller(robot, SimCamera(env), chain)
    pnp.det.zone_thresh = 20000

    # Validated VX500 observation poses (joint angles in radians).
    pnp.q_spawn_observe = np.radians([
        203.6388, -2.3785, -43.7257,
        -43.8952, 89.9999, 203.6389
    ])

    pnp.q_classifier_observe = np.radians([
        22.8794, -4.8256, -41.0086,
        -44.1650, 90.0000, 202.8794
    ])
    pnp.q_observe = sol.q
    pnp.ik.is_valid = env.config_collision_free
    pnp.safety.collision_fn = env.config_collision_free

    # Target-aware collision checking for individual cube grasping.
    pnp.target_body_fn = env.cube_body_for_position
    pnp.target_collision_fn = env.config_collision_free_for_target
    pnp.attach_cube_fn = env.attach_cube
    pnp.detach_cube_fn = env.detach_cube
    pnp.is_attached_fn = env.is_cube_attached
    # Validate every cube against the complete proposed layout.
    def validate_complete_layout(points, yaws):
        from types import SimpleNamespace
        import mujoco
        from control.trajectory_planning import PlanningError

        points = np.asarray(points, dtype=float)
        yaws = np.asarray(yaws, dtype=float)
        if len(points) != len(yaws):
            raise ValueError('Layout positions and yaws must have equal length.')
        saved_qpos = env.data.qpos.copy()
        saved_qvel = env.data.qvel.copy()
        saved_ctrl = env.data.ctrl.copy()
        original_plan_place = pnp._plan_place
        original_layout_validation_mode = getattr(
            pnp, "layout_validation_mode", False
        )

        cube_z = WORKSPACE.table_z + WORKSPACE.cube_size / 2 + 0.002
        zone_target = np.array([0.410, -0.1875])
        started = time.perf_counter()
        checked_cubes = 0
        removed_cubes = 0

        try:
            env.clear_cubes()

            for i, ((x, y), yaw) in enumerate(zip(points, yaws)):
                adr = env.cube_adr[i]
                env.data.qpos[adr:adr + 7] = [
                    x, y, cube_z,
                    np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)
                ]

                dof = env.model.joint(
                    f"{env.cubes[i]}_free"
                ).dofadr[0]
                env.data.qvel[dof:dof + 6] = 0.0

            mujoco.mj_forward(env.model, env.data)


            # Validate a complete sequential removal order, not simultaneous access.
            pnp._plan_place = lambda target_xy, q_start, **kwargs: (None, None, None)
            pnp.layout_validation_mode = True

            remaining = list(range(len(points)))

            while remaining:
                found_pick = False

                # A successful pick removes an obstacle, so restart the search
                # after each removal with the updated scene.
                for i in list(remaining):
                    checked_cubes += 1

                    for j, adr in enumerate(env.jadr):
                        env.data.qpos[adr] = sol.q[j]

                    for joint_name in chain.names:
                        dof = env.model.joint(joint_name).dofadr[0]
                        env.data.qvel[dof] = 0.0

                    mujoco.mj_forward(env.model, env.data)

                    det = SimpleNamespace(
                        position=np.array([
                            points[i, 0],
                            points[i, 1],
                            WORKSPACE.table_z + WORKSPACE.cube_size / 2,
                        ]),
                        yaw=float(yaws[i]),
                    )

                    cube_started = time.perf_counter()

                    try:
                        pnp._plan_pick(det, zone_target)
                    except PlanningError as exc:
                        reason = str(exc).replace("\\n", " ")[:180]
                        print(
                            f"[Layout validator] Cube {i + 1}: BLOCKED "
                            f"({reason}) "
                            f"({time.perf_counter() - cube_started:.2f}s)",
                            flush=True,
                        )
                        continue

                    # The production pick plan passed. Simulate removing this
                    # cube from the workspace before testing the next one.
                    adr = env.cube_adr[i]
                    env.data.qpos[adr:adr + 7] = [
                        5.0 + i,
                        5.0,
                        WORKSPACE.cube_size / 2,
                        1.0, 0.0, 0.0, 0.0,
                    ]

                    dof = env.model.joint(
                        f"{env.cubes[i]}_free"
                    ).dofadr[0]
                    env.data.qvel[dof:dof + 6] = 0.0

                    mujoco.mj_forward(env.model, env.data)

                    remaining.remove(i)
                    removed_cubes += 1
                    found_pick = True

                    print(
                        f"[Layout validator] Removal "
                        f"{removed_cubes}/{len(points)}: cube {i + 1} PASS "
                        f"({time.perf_counter() - cube_started:.2f}s)",
                        flush=True,
                    )
                    break

                if not found_pick:
                    print(
                        f"[Layout validator] DEADLOCK: no valid pick among "
                        f"{len(remaining)} remaining cubes. Layout rejected.",
                        flush=True,
                    )
                    return False

            print(
                f"[Layout validator] Complete removal sequence validated "
                f"({removed_cubes}/{len(points)} cubes).",
                flush=True,
            )
            return True

        finally:
            pnp._plan_place = original_plan_place
            pnp.layout_validation_mode = original_layout_validation_mode
            env.data.qpos[:] = saved_qpos
            env.data.qvel[:] = saved_qvel
            env.data.ctrl[:] = saved_ctrl
            mujoco.mj_forward(env.model, env.data)


            print(
                f"[Layout validator] Tried {checked_cubes} pick plans; removed "
                f"{removed_cubes}/{len(points)} cubes in "
                f"{time.perf_counter() - started:.2f}s; simulation restored.",
                flush=True,
            )

    env.layout_validator_fn = validate_complete_layout

    import time


    ok_obs = env.config_collision_free(sol.q)
    print('clearance margin %.1f mm; observe pose passes the check: %s' % (margin * 1000, ok_obs))
    if not ok_obs:
        raise SystemExit('Lower the margin (--margin 0.0015).')

    if viewer:
        early_viewer, viewer_state, _ = viewer_runtime
        run_interactive_viewer(env, pnp, sol.q, early_viewer, viewer_state)
        return

    log = []
    for ep in range(n_episodes):
        import time

        print("[6/6] Starting environment reset...", flush=True)
        t0 = time.perf_counter()

        env.reset(sol.q)

        print(
            f"[6/6] Environment reset completed in {time.perf_counter() - t0:.2f}s",
            flush=True
        )
        gt_zones = env.get_zone_positions()
        t0 = time.time()
        dets, results = pnp.run()
        placed = 0
        for _, p, col in env.ground_truth_cubes():
            if p[0] < 4 and col in gt_zones and np.linalg.norm(p[:2] - gt_zones[col]) < 0.065:
                placed += 1
        from collections import Counter

        print("\\n========== PICK RESULTS ==========", flush=True)
        for i, res in enumerate(results, 1):
            status = "SUCCESS" if res.success else "FAILED"
            pos = np.asarray(res.cube_estimate).round(4).tolist() if res.cube_estimate is not None else None
            print(
                f"Cube {i}: {status} | color={res.color} | "
                f"stage={res.stage} | position={pos} | detail={res.detail}",
                flush=True
            )

        failures = Counter(res.stage for res in results if not res.success)
        print(f"Failure stages: {dict(failures)}", flush=True)

        log.append(dict(episode=ep, n_detected=len(dets), picks_attempted=len(results), placed=placed,
                        failures=dict(failures), seconds=time.time() - t0))
        print(f"ep {ep}: det={len(dets)} placed={placed}/{len(results)}", flush=True)
    (ROOT / "evaluation_results.json").write_text(json.dumps(log, indent=1))


def run_real(ip, speed):
    raise SystemExit("Real mode: configure RealVX500Camera and DobotInterface first.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sim", "real"], default="sim")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--margin", type=float, default=0.0025, help="planning clearance in metres")
    ap.add_argument("--ip", default="192.168.5.1")
    a = ap.parse_args()
    run_sim(a.episodes, a.viewer, a.seed, a.margin) if a.mode == "sim" else run_real(a.ip, 0.1)




