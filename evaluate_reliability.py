"""Batch reliability evaluation for RadeonSort."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from genesis.utils.geom import euler_to_quat

import radeon_sort
from build_scene import SceneDomainRandomizationConfig, build_scene
from scene_config import FRANKA_QPOS


@dataclass
class TrialResult:
    trial: int
    seed: int
    object_id: str
    label: str
    start_x: float
    start_y: float
    start_yaw_deg: float
    first_attempt_success: bool
    final_success: bool
    attempts: int
    retries: int
    elapsed_seconds: float


class NullRecorder:
    """Keep the grasp primitive's recorder interface without rendering frames."""

    frame_count = 0

    def set_context(self, _object_label: str, _attempt: int) -> None:
        pass

    def on_step(self, _action) -> None:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RadeonSort randomized reliability evaluation")
    parser.add_argument("--trials-per-object", type=int, default=10)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--position-jitter", type=float, default=0.025)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument(
        "--fixed-trial-seed",
        type=int,
        default=None,
        help="Replay one exact randomized pose seed (normally used with one trial/object).",
    )
    parser.add_argument(
        "--objects",
        nargs="+",
        choices=tuple(radeon_sort.OBJECT_LABELS),
        default=list(radeon_sort.OBJECT_LABELS),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/persistent/projects/radeon-sort/outputs/reliability"),
    )
    parser.add_argument(
        "--record-video",
        action="store_true",
        help="Record each trial to an MP4 for failure diagnosis.",
    )
    parser.add_argument("--video-fps", type=int, default=10)
    return parser.parse_args()


def reset_pick_objects(bundle, homes: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    for object_id, (position, quaternion) in homes.items():
        entity = bundle.ycb[object_id]
        reset_position = position.copy()
        reset_position[2] += 0.003
        entity.set_pos(
            reset_position,
            relative=False,
            zero_velocity=True,
            skip_forward=True,
        )
        entity.set_quat(
            quaternion,
            relative=False,
            zero_velocity=True,
            skip_forward=False,
        )
    bundle.franka.set_qpos(np.asarray(FRANKA_QPOS), zero_velocity=True)


def place_randomized_target(
    bundle,
    object_id: str,
    home_position: np.ndarray,
    rng: np.random.Generator,
    jitter: float,
) -> tuple[float, float, float]:
    x = float(home_position[0] + rng.uniform(-jitter, jitter))
    y = float(home_position[1] + rng.uniform(-jitter, jitter))
    yaw = float(rng.uniform(-180.0, 180.0))
    position = home_position.copy()
    position[:2] = (x, y)
    position[2] += 0.005
    entity = bundle.ycb[object_id]
    entity.set_pos(position, relative=False, zero_velocity=True, skip_forward=True)
    entity.set_quat(
        euler_to_quat(np.array([0.0, 0.0, yaw])),
        relative=False,
        zero_velocity=True,
        skip_forward=False,
    )
    return x, y, yaw


def summarize(results: list[TrialResult], objects: list[str], args: argparse.Namespace) -> dict:
    total = len(results)
    first_successes = sum(item.first_attempt_success for item in results)
    final_successes = sum(item.final_success for item in results)
    per_object = {}
    for object_id in objects:
        rows = [row for row in results if row.object_id == object_id]
        per_object[object_id] = {
            "label": radeon_sort.OBJECT_LABELS[object_id],
            "trials": len(rows),
            "first_attempt_success_rate": round(
                sum(row.first_attempt_success for row in rows) / len(rows), 4
            ),
            "final_success_rate": round(sum(row.final_success for row in rows) / len(rows), 4),
            "average_retries": round(sum(row.retries for row in rows) / len(rows), 3),
            "average_seconds": round(sum(row.elapsed_seconds for row in rows) / len(rows), 3),
        }
    return {
        "project": "RadeonSort",
        "backend": "AMD ROCm / Genesis amdgpu",
        "seed": args.seed,
        "trials_per_object": args.trials_per_object,
        "position_jitter_m": args.position_jitter,
        "max_retries": args.max_retries,
        "total_trials": total,
        "first_attempt_success_rate": round(first_successes / total, 4),
        "final_success_rate": round(final_successes / total, 4),
        "average_retries": round(sum(item.retries for item in results) / total, 3),
        "average_seconds": round(sum(item.elapsed_seconds for item in results) / total, 3),
        "per_object": per_object,
    }


def main() -> None:
    args = parse_args()
    if args.trials_per_object < 1:
        raise SystemExit("--trials-per-object must be at least 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures_dir = args.output_dir / "failures"
    failures_dir.mkdir(parents=True, exist_ok=True)

    radeon_sort.prepare_sort_bins()
    soft_gripper_path = radeon_sort.prepare_soft_gripper()
    radeon_sort.gs.init(backend=radeon_sort.gs.gpu)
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
    homes = {
        object_id: (
            bundle.ycb[object_id].get_pos().detach().cpu().numpy().reshape(-1),
            bundle.ycb[object_id].get_quat().detach().cpu().numpy().reshape(-1),
        )
        for object_id in radeon_sort.OBJECT_LABELS
    }
    rng = np.random.default_rng(args.seed)
    results: list[TrialResult] = []

    for object_id in args.objects:
        for trial_index in range(1, args.trials_per_object + 1):
            trial_seed = (
                args.fixed_trial_seed
                if args.fixed_trial_seed is not None
                else int(rng.integers(0, 2**31 - 1))
            )
            trial_rng = np.random.default_rng(trial_seed)
            reset_pick_objects(bundle, homes)
            x, y, yaw = place_randomized_target(
                bundle,
                object_id,
                homes[object_id][0],
                trial_rng,
                args.position_jitter,
            )
            if args.record_video:
                recorder = radeon_sort.VideoRecorder(
                    bundle,
                    args.output_dir
                    / f"{radeon_sort.OBJECT_LABELS[object_id]}_trial{trial_index}_seed{trial_seed}.mp4",
                    video_fps=args.video_fps,
                )
            else:
                recorder = NullRecorder()
            started = time.perf_counter()
            try:
                attempts = radeon_sort.run_object_with_retries(
                    bundle,
                    recorder,
                    object_id,
                    args.max_retries,
                )
            finally:
                if args.record_video:
                    recorder.close()
            elapsed = time.perf_counter() - started
            row = TrialResult(
                trial=trial_index,
                seed=trial_seed,
                object_id=object_id,
                label=radeon_sort.OBJECT_LABELS[object_id],
                start_x=round(x, 5),
                start_y=round(y, 5),
                start_yaw_deg=round(yaw, 3),
                first_attempt_success=attempts[0].success,
                final_success=any(attempt.success for attempt in attempts),
                attempts=len(attempts),
                retries=len(attempts) - 1,
                elapsed_seconds=round(elapsed, 3),
            )
            results.append(row)
            print(
                f"[evaluate] {row.label} trial={trial_index}/{args.trials_per_object} "
                f"first={row.first_attempt_success} final={row.final_success} "
                f"retries={row.retries}"
            )
            if not row.final_success:
                frame = bundle.world_cam.render(rgb=True)[0]
                imageio.imwrite(
                    failures_dir / f"{row.label}_trial{trial_index}_seed{trial_seed}.png",
                    frame,
                )

    summary = summarize(results, args.objects, args)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / "trials.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TrialResult.__dataclass_fields__.keys())
        writer.writeheader()
        writer.writerows(asdict(row) for row in results)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[evaluate] outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
