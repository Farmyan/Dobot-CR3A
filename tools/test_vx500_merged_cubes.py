import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import mujoco
import numpy as np

from main import build_chain
from config import ROOT, ROBOT, WORKSPACE, CAMERA
from simulation.environment import SimEnvironment, SimCamera
from perception.object_detection import CubeDetector
from perception.calibration import project_base_to_pixel

chain = build_chain()

env = SimEnvironment(
    ROOT / "simulation/scene.xml",
    ROBOT,
    WORKSPACE,
    CAMERA,
    chain,
    17,
    plan_margin=0.0025,
)

env.clear_cubes()
env.randomize_zones(["red", "yellow", "green", "blue"])

# Exact positions from the failed sorting run.
positions = [
    [-0.330, -0.210, WORKSPACE.cube_size / 2],
    [-0.330, -0.175, WORKSPACE.cube_size / 2],
]

for i, pos in enumerate(positions):
    adr = env.cube_adr[i]
    env.data.qpos[adr:adr + 7] = [
        *pos, 1.0, 0.0, 0.0, 0.0
    ]
    env._set_cube_color(i, "blue")

# Existing VX500 spawn observation pose.
q = np.radians([
    203.6388,
    -2.3785,
    -43.7257,
    -43.8952,
    89.9999,
    203.6389,
])

env.data.qpos[env.jadr] = q
env.data.qvel[:] = 0.0

mujoco.mj_forward(env.model, env.data)

camera = SimCamera(env)

detector = CubeDetector(
    WORKSPACE.cube_size,
    WORKSPACE.table_z,
    zone_area_thresh_px=20000,
)

rgb = camera.capture()
intr = camera.intrinsics
T = camera.T_base_cam()

detections, zones = detector.detect_all(rgb, intr, T)

hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
mask = detector.color_mask(hsv, "blue")

raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
annotated = raw.copy()

print("\n========== VX500 TWO-CUBE TEST ==========")

truth = [
    (name, pos, color)
    for name, pos, color in env.ground_truth_cubes()
    if -0.50 <= pos[0] <= -0.30
    and abs(pos[1]) <= 0.25
]

print(f"Actual cubes: {len(truth)}")
print(f"Detected cubes: {len(detections)}")

for name, pos, color in truth:
    print(f"ACTUAL {name}: {np.round(pos, 6)}")

    top = pos.copy()
    top[2] = WORKSPACE.table_z + WORKSPACE.cube_size

    uv = project_base_to_pixel(top, intr, T)
    u, v = np.round(uv).astype(int)

    cv2.drawMarker(
        annotated, (u, v), (0, 255, 0),
        cv2.MARKER_CROSS, 24, 2
    )

    cv2.putText(
        annotated, name, (u + 10, v - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (0, 255, 0), 2
    )

for i, det in enumerate(detections):
    print(
        f"DETECTION {i + 1}: "
        f"color={det.color} "
        f"position={np.round(det.position, 6)} "
        f"area={det.area_px:.1f} "
        f"yaw={np.degrees(det.yaw):.2f} deg"
    )

    for name, pos, color in truth:
        error = np.linalg.norm(
            det.position[:2] - pos[:2]
        ) * 1000

        print(f"  Error relative to {name}: {error:.2f} mm")

    u, v = np.round(det.pixel).astype(int)

    cv2.circle(annotated, (u, v), 9, (0, 0, 255), 2)

    cv2.putText(
        annotated, f"DET {i + 1}", (u + 12, v + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (0, 0, 255), 2
    )

contours, _ = cv2.findContours(
    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
)

for i, contour in enumerate(contours):
    area = cv2.contourArea(contour)

    if area < detector.min_area:
        continue

    (u, v), (w, h), angle = cv2.minAreaRect(contour)

    print(
        f"CONTOUR {i}: area={area:.1f} "
        f"width={w:.2f}px height={h:.2f}px "
        f"angle={angle:.2f}"
    )

    cv2.drawContours(
        annotated, [contour], -1, (0, 255, 255), 2
    )

cv2.imwrite("debug_two_cubes_rgb.png", raw)
cv2.imwrite("debug_two_cubes_mask.png", mask)
cv2.imwrite("debug_two_cubes_annotated.png", annotated)

print("\nSaved:")
print("  debug_two_cubes_rgb.png")
print("  debug_two_cubes_mask.png")
print("  debug_two_cubes_annotated.png")
print("=========================================")
