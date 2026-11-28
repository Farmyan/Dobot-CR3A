"""Multi-color cube and target floor-zone detection + ray-plane localisation."""
from dataclasses import dataclass
import numpy as np
import cv2
from .calibration import pixel_to_base_on_plane

COLOR_HSV_RANGES = {
    # Keep red's high-hue band separate from magenta so pink surfaces are
    # not lost at the edge of a narrow HSV interval. OpenCV hue is 0..179.
    "red":     [((0, 90, 50), (10, 255, 255)), ((174, 90, 50), (179, 255, 255))],
    "yellow":  [((18, 75, 60), (38, 255, 255))],
    "green":   [((45, 65, 45), (84, 255, 255))],
    "blue":    [((100, 75, 45), (135, 255, 255))],
    "magenta": [((130, 55, 45), (173, 255, 255))],
}


@dataclass
class CubeDetection:
    pixel: tuple
    position: np.ndarray    # cube centre, base frame (m)
    yaw: float              # rotation about base z, folded to [-45deg, 45deg)
    area_px: float
    color: str = "red"


@dataclass
class ZoneDetection:
    color: str
    position: np.ndarray    # zone centre on table (x, y, table_z)
    area_px: float


def fold_yaw(yaw):
    """Cube has 90-degree symmetry."""
    return (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4


class CubeDetector:
    def __init__(self, cube_size, table_z, min_area_px=120, zone_area_thresh_px=4500):
        self.size, self.table_z = cube_size, table_z
        self.min_area = min_area_px
        self.zone_thresh = zone_area_thresh_px

    def color_mask(self, hsv, color_name):
        m = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in COLOR_HSV_RANGES[color_name]:
            m = cv2.bitwise_or(m, cv2.inRange(hsv, lo, hi))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    def detect_all(self, rgb, intr, T_base_cam):
        """Return (cubes, zones) detected across all configured colors."""
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        top_z = self.table_z + self.size
        cubes, zones = [], {}

        for color_name in COLOR_HSV_RANGES:
            mask = self.color_mask(hsv, color_name)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            # Separate merged cube contours without changing normal detections.
            separated = []

            for contour in cnts:
                area = cv2.contourArea(contour)

                if area < self.min_area or area >= self.zone_thresh:
                    separated.append(contour)
                    continue

                (u, v), (w, h), _ = cv2.minAreaRect(contour)

                # Estimate the projected physical cube size.
                top = pixel_to_base_on_plane(
                    (u, v), intr, T_base_cam, top_z
                )
                px = pixel_to_base_on_plane(
                    (u + 1, v), intr, T_base_cam, top_z
                )
                py = pixel_to_base_on_plane(
                    (u, v + 1), intr, T_base_cam, top_z
                )

                sx = np.linalg.norm(px[:2] - top[:2])
                sy = np.linalg.norm(py[:2] - top[:2])

                if sx < 1e-9 or sy < 1e-9:
                    separated.append(contour)
                    continue

                expected_area = self.size ** 2 / (sx * sy)
                expected_side = np.sqrt(expected_area)

                if area < 1.8 * expected_area:
                    separated.append(contour)
                    continue

                # Restrict additional filtering to this merged contour.
                region = np.zeros_like(mask)
                cv2.drawContours(
                    region, [contour], -1, 255, cv2.FILLED
                )
                region = cv2.bitwise_and(region, mask)

                accepted = None

                for brightness in (80, 100, 120, 140, 160, 180, 200):
                    bright = cv2.inRange(
                        hsv[:, :, 2], brightness, 255
                    )
                    candidate_mask = cv2.bitwise_and(region, bright)

                    parts, _ = cv2.findContours(
                        candidate_mask,
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_NONE,
                    )

                    valid = []

                    for part in parts:
                        part_area = cv2.contourArea(part)
                        _, (pw, ph), _ = cv2.minAreaRect(part)

                        if not (
                            0.55 * expected_area
                            <= part_area
                            <= 1.45 * expected_area
                        ):
                            continue

                        if not (
                            0.70 * expected_side
                            <= min(pw, ph)
                            and max(pw, ph)
                            <= 1.35 * expected_side
                        ):
                            continue

                        valid.append(part)

                    if len(valid) >= 2:
                        accepted = valid
                        break

                if accepted is not None:
                    separated.extend(accepted)
                    print(
                        f"[VISION SPLIT] {color_name}: "
                        f"area={area:.0f}px -> "
                        f"{len(accepted)} individual cubes",
                        flush=True,
                    )
                else:
                    separated.append(contour)

            for c in separated:
                area = cv2.contourArea(c)
                if area < self.min_area:
                    continue
                (u, v), (w, h), ang = cv2.minAreaRect(cv2.convexHull(c))
                if area >= self.zone_thresh:
                    p_zone = pixel_to_base_on_plane((u, v), intr, T_base_cam, self.table_z)
                    zones[color_name] = ZoneDetection(color_name, p_zone, area)
                else:
                    top = pixel_to_base_on_plane((u, v), intr, T_base_cam, top_z)
                    a = np.radians(ang)
                    du = np.array([np.cos(a), np.sin(a)]) * 10
                    p2 = pixel_to_base_on_plane((u + du[0], v + du[1]), intr, T_base_cam, top_z)
                    yaw = fold_yaw(np.arctan2(p2[1] - top[1], p2[0] - top[0]))
                    centre = np.array([top[0], top[1], self.table_z + self.size / 2])
                    cubes.append(CubeDetection((u, v), centre, yaw, area, color=color_name))
        return cubes, zones

    def detect(self, rgb, intr, T_base_cam):
        cubes, _ = self.detect_all(rgb, intr, T_base_cam)
        return cubes

