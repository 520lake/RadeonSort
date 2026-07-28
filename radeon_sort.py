"""RadeonSort MVP: multi-class sorting with automatic grasp retries.

The simulation and basic IK pick-and-place primitive come from the Track 3
reference project. This module adds task routing, retry policy, metrics, and
continuous browser-compatible video recording.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


REFERENCE_ROOT = Path(
    os.environ.get("RADEONSORT_REFERENCE_ROOT", "/persistent/projects/reference-franka")
)
REFERENCE_PACKAGE = REFERENCE_ROOT / "franka_fruit_pick"
if str(REFERENCE_PACKAGE) not in sys.path:
    sys.path.insert(0, str(REFERENCE_PACKAGE))

import genesis as gs  # noqa: E402
import grasp_demo  # noqa: E402
import scene_config  # noqa: E402
from build_scene import SceneDomainRandomizationConfig, build_scene  # noqa: E402
from grasp_demo import TaskSpec, run_pick_place  # noqa: E402
from scene_config import FRANKA_QPOS  # noqa: E402


OBJECT_LABELS = {
    "011_banana": "banana",
    "014_lemon": "lemon",
    "018_plum": "plum",
}

TARGET_LABELS = {
    "sort_bin_banana": "YELLOW BIN",
    "sort_bin_plum": "PURPLE BIN",
    "sort_bin_lemon": "GREEN BIN",
}

# Three physically bounded sorting bins, created from the reference bowl asset.
SORT_TARGETS = {
    "011_banana": "sort_bin_banana",
    "018_plum": "sort_bin_plum",
    "014_lemon": "sort_bin_lemon",
}

SORT_BIN_LAYOUT = {
    "sort_bin_banana": {"pos": (0.59, 0.25, 0.0), "euler": (0.0, 0.0, 0.0)},
    "sort_bin_plum": {"pos": (0.58, 0.02, 0.0), "euler": (0.0, 0.0, 0.0)},
    # Kept farther inside the verified workspace than the other bins because
    # the lower-right table edge is near the Franka's wrist-limit boundary.
    "sort_bin_lemon": {"pos": (0.54, -0.18, 0.0), "euler": (0.0, 0.0, 0.0)},
}

SORT_BIN_COLORS = {
    "sort_bin_banana": {"hue": (52.0, 53.0), "sat": (0.80, 0.81), "val": (0.85, 0.86)},
    "sort_bin_plum": {"hue": (285.0, 286.0), "sat": (0.70, 0.71), "val": (0.65, 0.66)},
    "sort_bin_lemon": {"hue": (125.0, 126.0), "sat": (0.70, 0.71), "val": (0.70, 0.71)},
}

SOFT_FINGERTIP_FRICTION = "3.0 0.02 0.002"

# Attempt zero uses the reference grasp profile. Retries rotate the jaw axis.
RETRY_YAW_OFFSETS_DEG = (0.0, 15.0, -15.0, 30.0, -30.0)
RETRY_FORCE_MULTIPLIERS = (1.0, 1.25, 1.5, 1.5, 1.5)
DEFAULT_TRANSPORT_MAX_DQ = 0.006
LEMON_TRANSPORT_MAX_DQ = (0.0035, 0.0025, 0.0025, 0.0025, 0.0025)
LEMON_GRASP_HEIGHT_OFFSETS = (None, -0.01, 0.01, -0.015, 0.015)
RECOVERY_POSITION_OFFSETS = (
    (0.0, 0.0),
    (0.015, 0.0),
    (-0.015, 0.015),
    (0.0, -0.015),
)


@dataclass
class AttemptResult:
    object_id: str
    label: str
    attempt: int
    retry_yaw_deg: float
    grasp_force: float
    transport_max_dq: float
    grasp_height_offset: float | None
    recovery_position_offset: tuple[float, float]
    success: bool
    elapsed_seconds: float


class VideoRecorder:
    """Recorder compatible with grasp_demo.run_pick_place(recorder=...)."""

    def __init__(
        self,
        bundle,
        output_path: Path,
        *,
        control_fps: int = 100,
        video_fps: int = 10,
        width: int = 960,
        height: int = 540,
    ) -> None:
        self.bundle = bundle
        self.output_path = output_path
        self.capture_every = max(1, round(control_fps / video_fps))
        self.video_fps = video_fps
        self.size = (width, height)
        self.step_count = 0
        self.frame_count = 0
        self.object_label = "initializing"
        self.target_label = "-"
        self.attempt = 0
        self.max_attempts = 1
        self.strategy = "baseline grasp"
        self.completed = 0
        self.succeeded = 0
        self.retries = 0
        self.status = "RUNNING"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = imageio.get_writer(
            output_path,
            fps=video_fps,
            codec="libx264",
            quality=7,
            pixelformat="yuv420p",
            macro_block_size=2,
        )

    def set_context(
        self,
        object_label: str,
        target_label: str,
        attempt: int,
        max_attempts: int,
        strategy: str,
    ) -> None:
        self.object_label = object_label
        self.target_label = target_label
        self.attempt = attempt
        self.max_attempts = max_attempts
        self.strategy = strategy
        self.status = "RUNNING" if attempt == 1 else "RECOVERY"

    def record_result(self, success: bool, *, final_failure: bool = False) -> None:
        if success:
            self.completed += 1
            self.succeeded += 1
            self.status = "SUCCESS"
        elif final_failure:
            self.completed += 1
            self.status = "FAILED"
        else:
            self.retries += 1
            self.status = "RETRYING"
        frame = self.bundle.world_cam.render(rgb=True)[0]
        for _ in range(self.video_fps):
            self._write_frame(frame)

    def _write_frame(self, frame: np.ndarray) -> None:
        frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        frame = np.ascontiguousarray(frame)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.size[0], 64), (12, 18, 29), -1)
        cv2.rectangle(
            overlay,
            (0, self.size[1] - 104),
            (self.size[0], self.size[1]),
            (12, 18, 29),
            -1,
        )
        frame = cv2.addWeighted(overlay, 0.86, frame, 0.14, 0)
        status_colors = {
            "RUNNING": (255, 210, 80),
            "RECOVERY": (80, 190, 255),
            "RETRYING": (80, 190, 255),
            "SUCCESS": (90, 225, 120),
            "FAILED": (80, 80, 245),
        }
        cv2.putText(
            frame,
            "RadeonSort",
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.82,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Physical AI on AMD ROCm / Radeon GPU",
            (18, 53),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (185, 200, 220),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            self.status,
            (self.size[0] - 155, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            status_colors.get(self.status, (255, 255, 255)),
            2,
            cv2.LINE_AA,
        )
        lines = (
            (
                f"OBJECT  {self.object_label.upper()}    ->    "
                f"TARGET  {self.target_label}",
                self.size[1] - 72,
                0.61,
                (255, 255, 255),
            ),
            (
                f"ATTEMPT  {self.attempt}/{self.max_attempts}    "
                f"STRATEGY  {self.strategy}",
                self.size[1] - 43,
                0.54,
                (215, 225, 238),
            ),
            (
                f"SESSION  completed {self.completed}  |  "
                f"succeeded {self.succeeded}  |  retries {self.retries}",
                self.size[1] - 16,
                0.50,
                (165, 205, 255),
            ),
        )
        for text, y, scale, color in lines:
            cv2.putText(
                frame,
                text,
                (18, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                1,
                cv2.LINE_AA,
            )
        self.writer.append_data(frame)
        self.frame_count += 1

    def on_step(self, _action) -> None:
        self.step_count += 1
        if self.step_count % self.capture_every:
            return
        frame = self.bundle.world_cam.render(rgb=True)[0]
        self._write_frame(frame)

    def close(self) -> None:
        self.writer.close()


def prepare_sort_bins() -> None:
    """Register three colored copies of the bowl as physical sorting bins."""
    ycb_assets = REFERENCE_ROOT / "assets" / "ycb"
    source_bowl = ycb_assets / "024_bowl"
    if not source_bowl.exists():
        raise SystemExit(f"Missing bowl asset: {source_bowl}")
    for bin_name in SORT_BIN_LAYOUT:
        alias = ycb_assets / bin_name
        if not alias.exists():
            alias.symlink_to(source_bowl, target_is_directory=True)

    # build_scene imports these dictionaries by reference, so mutating them before
    # build_scene() makes the bins part of the same physics scene.
    scene_config.YCB_LAYOUT.pop("024_bowl", None)
    scene_config.YCB_LAYOUT.update(SORT_BIN_LAYOUT)
    scene_config.DR_APPEARANCE_PRIORS.update(SORT_BIN_COLORS)


def prepare_soft_gripper() -> Path:
    """Generate a high-friction fingertip variant without modifying the reference XML."""
    source = REFERENCE_ROOT / "assets" / "robots" / "franka" / "panda.xml"
    output_dir = Path("/persistent/projects/radeon-sort/generated_assets/franka")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "panda_soft_fingers.xml"
    mesh_link = output_dir / "assets"
    source_meshes = source.parent / "assets"
    if not mesh_link.exists():
        mesh_link.symlink_to(source_meshes, target_is_directory=True)

    xml = source.read_text(encoding="utf-8")
    pad_classes = (
        "fingertip_pad_collision_1",
        "fingertip_pad_collision_2",
        "fingertip_pad_collision_3",
        "fingertip_pad_collision_4",
        "fingertip_pad_collision_5",
    )
    for class_name in pad_classes:
        marker = f'<default class="{class_name}">'
        start = xml.index(marker)
        geom_start = xml.index("<geom ", start)
        geom_end = xml.index("/>", geom_start)
        geom = xml[geom_start:geom_end]
        if "friction=" not in geom:
            xml = (
                xml[:geom_end]
                + f' friction="{SOFT_FINGERTIP_FRICTION}"'
                + xml[geom_end:]
            )
    if not output.exists() or output.read_text(encoding="utf-8") != xml:
        output.write_text(xml, encoding="utf-8")
    return output


def run_object_with_retries(
    bundle,
    recorder: VideoRecorder,
    object_id: str,
    max_retries: int,
) -> list[AttemptResult]:
    """Sort one object, changing grasp yaw after each failed attempt."""
    results: list[AttemptResult] = []
    task = TaskSpec(
        pick_object=object_id,
        place_target=SORT_TARGETS[object_id],
        success_tol=0.075,
    )
    original_profile = grasp_demo.GRASP_PROFILES[object_id]
    original_transport_max_dq = grasp_demo.MOVE_MAX_DQ
    entity = bundle.ycb[object_id]
    home_position = entity.get_pos().detach().cpu().numpy().reshape(-1)
    home_quaternion = entity.get_quat().detach().cpu().numpy().reshape(-1)

    try:
        for attempt_index in range(max_retries + 1):
            yaw_adjustment = RETRY_YAW_OFFSETS_DEG[
                min(attempt_index, len(RETRY_YAW_OFFSETS_DEG) - 1)
            ]
            position_offset = RECOVERY_POSITION_OFFSETS[
                min(attempt_index, len(RECOVERY_POSITION_OFFSETS) - 1)
            ]
            force_multiplier = RETRY_FORCE_MULTIPLIERS[
                min(attempt_index, len(RETRY_FORCE_MULTIPLIERS) - 1)
            ]
            transport_max_dq = (
                LEMON_TRANSPORT_MAX_DQ[
                    min(attempt_index, len(LEMON_TRANSPORT_MAX_DQ) - 1)
                ]
                if object_id == "014_lemon"
                else DEFAULT_TRANSPORT_MAX_DQ
            )
            grasp_height_offset = (
                LEMON_GRASP_HEIGHT_OFFSETS[
                    min(attempt_index, len(LEMON_GRASP_HEIGHT_OFFSETS) - 1)
                ]
                if object_id == "014_lemon"
                else None
            )
            if attempt_index > 0:
                # A failed grasp may knock an item outside the reachable workspace.
                # Model a warehouse return lane by moving it back to a nearby recovery
                # station, clearing its velocity, and resetting the robot before retry.
                recovery_position = home_position.copy()
                recovery_position[0] += position_offset[0]
                recovery_position[1] += position_offset[1]
                recovery_position[2] += 0.003
                entity.set_pos(
                    recovery_position,
                    relative=False,
                    zero_velocity=True,
                    skip_forward=True,
                )
                entity.set_quat(
                    home_quaternion,
                    relative=False,
                    zero_velocity=True,
                    skip_forward=False,
                )
                bundle.franka.set_qpos(np.asarray(FRANKA_QPOS), zero_velocity=True)
            grasp_demo.GRASP_PROFILES[object_id] = replace(
                original_profile,
                yaw_offset=original_profile.yaw_offset + yaw_adjustment,
                close_force=original_profile.close_force * force_multiplier,
                center_align=(
                    original_profile.center_align
                    if grasp_height_offset is None
                    else False
                ),
                grasp_hand_z=(
                    original_profile.grasp_hand_z
                    if grasp_height_offset is None
                    else original_profile.grasp_hand_z + grasp_height_offset
                ),
            )
            grasp_demo.MOVE_MAX_DQ = transport_max_dq
            strategy = (
                "baseline grasp"
                if attempt_index == 0
                else (
                    f"yaw {yaw_adjustment:+.0f} deg | force x{force_multiplier:.2f} "
                    f"| offset ({position_offset[0]:+.3f}, {position_offset[1]:+.3f}) m"
                )
            )
            recorder.set_context(
                OBJECT_LABELS[object_id],
                TARGET_LABELS[SORT_TARGETS[object_id]],
                attempt_index + 1,
                max_retries + 1,
                strategy,
            )
            started = time.perf_counter()
            success, _ = run_pick_place(bundle, task, recorder=recorder)
            elapsed = time.perf_counter() - started
            result = AttemptResult(
                object_id=object_id,
                label=OBJECT_LABELS[object_id],
                attempt=attempt_index + 1,
                retry_yaw_deg=yaw_adjustment,
                grasp_force=original_profile.close_force * force_multiplier,
                transport_max_dq=transport_max_dq,
                grasp_height_offset=grasp_height_offset,
                recovery_position_offset=position_offset,
                success=bool(success),
                elapsed_seconds=round(elapsed, 3),
            )
            results.append(result)
            recorder.record_result(
                bool(success),
                final_failure=(not success and attempt_index == max_retries),
            )
            print(
                f"[RadeonSort] {result.label}: attempt={result.attempt} "
                f"yaw_adjust={result.retry_yaw_deg:+.0f} "
                f"force={result.grasp_force:.1f} "
                f"transport_dq={result.transport_max_dq:.4f} "
                f"height_offset={result.grasp_height_offset} "
                f"recovery_offset={result.recovery_position_offset} "
                f"success={result.success}"
            )
            if success:
                break
    finally:
        grasp_demo.GRASP_PROFILES[object_id] = original_profile
        grasp_demo.MOVE_MAX_DQ = original_transport_max_dq

    return results


def save_metrics(
    output_dir: Path,
    requested_objects: list[str],
    attempts: list[AttemptResult],
    video_frames: int,
) -> dict:
    final_by_object = {
        object_id: any(a.object_id == object_id and a.success for a in attempts)
        for object_id in requested_objects
    }
    successes = sum(final_by_object.values())
    retries = sum(max(0, sum(a.object_id == obj for a in attempts) - 1) for obj in requested_objects)
    summary = {
        "project": "RadeonSort",
        "backend": "AMD ROCm / Genesis amdgpu",
        "objects_requested": len(requested_objects),
        "objects_succeeded": successes,
        "success_rate": round(successes / len(requested_objects), 4),
        "total_attempts": len(attempts),
        "total_retries": retries,
        "video_frames": video_frames,
        "object_results": final_by_object,
        "attempts": [asdict(item) for item in attempts],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "attempts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=AttemptResult.__dataclass_fields__.keys())
        writer.writeheader()
        writer.writerows(asdict(item) for item in attempts)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RadeonSort robust multi-class sorting MVP")
    parser.add_argument(
        "--objects",
        nargs="+",
        choices=tuple(OBJECT_LABELS),
        default=list(OBJECT_LABELS),
        help="Objects to sort in order.",
    )
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/persistent/projects/radeon-sort/outputs/latest"),
    )
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not REFERENCE_PACKAGE.exists():
        raise SystemExit(
            f"Reference project not found at {REFERENCE_ROOT}. "
            "Set RADEONSORT_REFERENCE_ROOT to its location."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    prepare_sort_bins()
    soft_gripper_path = prepare_soft_gripper()
    gs.init(backend=gs.cpu if args.cpu else gs.gpu)
    bundle = build_scene(
        show_viewer=False,
        n_envs=1,
        add_world_cam=True,
        add_wrist_cam=True,
        robot_mjcf_path=soft_gripper_path,
        scene_dr=SceneDomainRandomizationConfig(
            enabled=True,
            randomize_object_color=True,
            seed=7,
        ),
    )
    recorder = VideoRecorder(
        bundle,
        args.output_dir / "radeon_sort_demo.mp4",
        video_fps=args.video_fps,
    )
    attempts: list[AttemptResult] = []
    try:
        for object_id in args.objects:
            attempts.extend(
                run_object_with_retries(bundle, recorder, object_id, args.max_retries)
            )
    finally:
        recorder.close()

    final_frame = bundle.world_cam.render(rgb=True)[0]
    imageio.imwrite(args.output_dir / "final_frame.png", final_frame)
    summary = save_metrics(args.output_dir, args.objects, attempts, recorder.frame_count)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[RadeonSort] outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
