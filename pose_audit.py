"""Compare source humans and G1 geometry on synchronized output frames."""
import argparse
import json
import multiprocessing as mp
from collections import Counter
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import batch
import pilot


REVIEWED = "000045 000138 000300 000634 M003428 M003530 M003651 M003747 M003767 M003845 M003851 M004095".split()
CONTROLS = "000009 000014 000002 000215 000353 000819 004698".split()
PARTS = ("upper_arm", "forearm", "elbow_plane", "thigh", "shin", "knee_plane")


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def angle(a, b):
    return np.rad2deg(np.arccos(np.clip(np.sum(a * b, axis=-1), -1, 1)))


def chest_frame(pelvis, shoulders):
    left = unit(shoulders[:, 0] - shoulders[:, 1])
    front = unit(np.cross(left, shoulders.mean(axis=1) - pelvis))
    return np.stack((front, left, np.cross(front, left)), axis=-1)


def descriptors(pelvis, shoulders, arms, legs, root_rotation):
    chest = chest_frame(pelvis, shoulders)
    values, bend = {}, {}
    for side, name in enumerate(("left", "right")):
        for chain, frame, parts in ((arms, chest, PARTS[:3]), (legs, root_rotation, PARTS[3:])):
            proximal, distal = np.moveaxis(unit(np.diff(chain[:, side], axis=1)), 1, 0)
            normal = np.cross(proximal, distal)
            for part, vector in zip(parts, (proximal, distal, unit(normal))):
                values[f"{name}_{part}"] = np.einsum("tji,tj->ti", frame, vector)
            bend[f"{name}_{parts[2]}"] = np.linalg.norm(normal, axis=1)
    torso = np.swapaxes(root_rotation, 1, 2) @ chest
    values["torso_up"] = torso[:, :, 2]
    values["torso_left"] = torso[:, :, 1]
    return values, bend


def audit(human, human_root, local_pose, qpos, robot_points, order):
    h_arms, h_legs = human[:, [[16,18,20],[17,19,21]]], human[:, [[1,4,7],[2,5,8]]]
    g_root = Rotation.from_quat(qpos[:, 3:7], scalar_first=True)
    r_arms, r_legs = robot_points[:, 1:7].reshape(-1, 2, 3, 3), robot_points[:, 7:].reshape(-1, 2, 3, 3)
    left, lb = descriptors(human[:, 0], h_arms[:, :, 0], h_arms, h_legs, human_root)
    right, rb = descriptors(robot_points[:, 0], r_arms[:, :, 0], r_arms, r_legs, g_root.as_matrix())
    sustained = []
    for part, direction in left.items():
        degrees = angle(direction, right[part])
        valid = (np.minimum(lb[part], rb[part]) >= .35) if part in lb else np.ones(len(degrees), bool)
        # Fixed-duration windows count contiguous evidence. Straight elbows / knees are masked.
        width = min(15, len(degrees))
        window = np.ones(width)
        total = np.convolve(np.where(valid, degrees, 0), window, mode="valid")
        coverage = np.convolve(valid, window, mode="valid")
        score = np.where(coverage >= .8 * width, total / np.maximum(coverage, 1), -1)
        start = int(score.argmax())
        if score[start] >= 0:
            sustained.append(dict(part=part, mean_deg=float(score[start]), start_frame=start, end_frame=start+width))
    sustained.sort(key=lambda e: -e["mean_deg"])

    joint = np.rad2deg(np.abs(np.diff(qpos[:, 7:], axis=0)))
    root = np.rad2deg((g_root[:-1].inv() * g_root[1:]).magnitude())
    steps = np.column_stack((joint, root))
    h_local = Rotation.from_rotvec(local_pose.reshape(-1, 3)).as_matrix().reshape(-1, 22, 3, 3)
    delta = np.swapaxes(h_local[:-1], -1, -2) @ h_local[1:]
    source = np.rad2deg(Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude()).reshape(-1, 22).max(axis=1)
    excess = steps.max(axis=1) - source
    settled = min(5, len(excess))
    body_peak = int(excess[settled:].argmax()) + settled if settled < len(excess) else None
    events = []
    for frame in sorted({0, int(excess.argmax()), *([] if body_peak is None else [body_peak])}):
        col = int(steps[frame].argmax())
        events.append(dict(frame=frame, part=(*order, "root")[col], g1_deg=float(steps[frame, col]),
                           source_max_deg=float(source[frame]), excess_deg=float(excess[frame])))
    return dict(sustained=sustained, jumps=events,
                startup_excess_deg=float(excess[:settled].max()),
                motion_excess_deg=float(excess[body_peak]) if body_peak is not None else None)


class PoseWorker:
    def __init__(self, root):
        import mujoco as mj

        self.root, self.mj = root, mj
        path = pilot.GMR / "assets/unitree_g1/g1_mocap_29dof.xml"
        self.model = mj.MjModel.from_xml_path(str(path))
        self.data = mj.MjData(self.model)
        cfg = json.loads((pilot.GMR / "general_motion_retargeting/ik_configs/smplx_to_g1.json").read_text())
        self.offset = Rotation.from_quat(cfg["ik_match_table1"]["pelvis"][4], scalar_first=True).as_matrix()
        self.order = [self.model.joint(int(i)).name for i in np.argsort(self.model.jnt_qposadr)[1:]]
        contract = json.loads((root / "dataset.json").read_text())
        if self.order != contract["joint_names"] or contract["fps"] != batch.FPS:
            raise ValueError("Unexpected joint order or FPS")
        links = ["pelvis"] + [f"{side}_{part}_link" for parts in (
            ("shoulder_yaw", "elbow", "wrist_yaw"), ("hip_yaw", "knee", "ankle_roll"))
            for side in ("left", "right") for part in parts]
        self.body_ids = [self.model.body(name).id for name in links]
        self.models = {}
        self.actor_poses = None

    def source(self, row):
        humanml = pilot.DATA / "HumanML3D"
        if row["source"] == "AMASS":
            (poses, trans, _, _, _), gender, betas = batch.load_amass(row, humanml, pilot.DATA / "AMASS/raw")
            if gender not in self.models:
                self.models[gender] = pilot.load_model(pilot.HERE / f".cache/humanml3d/smplh/{gender}/model.npz")
            positions, rotations = pilot.human_fk(self.models[gender], poses, trans, betas)
        elif row["source"] == "HumanAct12":
            root = pilot.DATA / "HumanAct12"
            if self.actor_poses is None:
                self.actor_poses = batch.actor_data(root)["poses"]
            positions, rotations, _, _, _ = batch.load_humanact_motion(
                row, humanml, root, self.actor_poses[row["actor_clip_index"]]
            )
            local = rotations.copy()
            local[:, 1:] = np.swapaxes(rotations[:, pilot.PARENTS[1:]], -1, -2) @ rotations[:, 1:]
            poses = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 66)
        else:
            raise ValueError(f"Unsupported source {row['source']}")
        if row["mirrored"]:
            positions = positions[:, batch.MIRROR_ORDER] * batch.REFLECT
            rotations = rotations[:, batch.MIRROR_ORDER] * batch.REFLECT[:, None] * batch.REFLECT[None, :]
        return positions, rotations[:, 0] @ self.offset, poses

    def compare(self, job):
        row, path, first_hit = job
        sid = row["id"]
        result = dict(id=sid, source=row["source"], reviewed_issue=sid in REVIEWED, motion=path,
                      video=str(Path(path).parent.parent / "videos" / f"{sid}.mp4"),
                      fps=batch.FPS, initial_arm_hit=first_hit)
        try:
            qpos = np.load(self.root / path, allow_pickle=False)
            positions, human_root, local_pose = self.source(row)
            result.update(self.evaluate(qpos, positions, human_root, local_pose))
        except (OSError, ValueError, KeyError) as error:
            result["error"] = f"{type(error).__name__}: {error}"
        return result

    def evaluate(self, qpos, positions, human_root, local_pose):
        if len(qpos) != len(positions) or len(qpos) < 2:
            raise ValueError("Expected aligned trajectories of at least two frames")
        points = np.empty((len(qpos), len(self.body_ids), 3))
        for i, pose in enumerate(qpos):
            self.data.qpos[:] = pose
            self.mj.mj_kinematics(self.model, self.data)
            points[i] = self.data.xpos[self.body_ids]
        result = audit(positions, human_root, local_pose, qpos, points, self.order)
        result["jump_hit"] = max(x["excess_deg"] for x in result["jumps"]) >= 15
        result["sustained_hit"] = any(x["mean_deg"] >= 90 for x in result["sustained"])
        result["review_priority"] = result["sustained_hit"] or (result["motion_excess_deg"] or 0) >= 40
        return result


def initialize(root):
    global WORKER
    WORKER = PoseWorker(root)


def compare(job):
    return WORKER.compare(job)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--samples", nargs="+")
    selection.add_argument("--all-originals", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    root = pilot.DATA / "HumanML3D-G1"
    selected = set(args.samples or REVIEWED + CONTROLS)
    with (root / "metadata.jsonl").open() as stream:
        meta = {r["id"]: r for r in map(json.loads, stream)
                if args.all_originals and r["status"] == "converted" or r["id"] in selected}
    train = {}
    if not args.all_originals:
        with (root / "quality_review_manifest.jsonl").open() as stream:
            train = {r["id"]: r for r in map(json.loads, stream) if r["id"] in selected}
    with (root / "quality_review/arm_scan.jsonl").open() as stream:
        arm = {r["id"] for r in map(json.loads, stream) if r["events"]}
    jobs = [(r, train.get(r["id"], r)["motion"], r["id"] in arm) for r in meta.values()]
    print(f"Comparing {len(jobs)} clips with {args.workers} workers", flush=True)
    # Validate the contract before creating the pool.
    initialize(root)
    start = time.monotonic()
    stats = Counter()
    sources = {}

    def lines(results):
        for n, row in enumerate(results, 1):
            counters = sources.setdefault(row["source"], Counter())
            for counts in (stats, counters):
                counts["total"] += 1
                if "error" in row:
                    counts["errors"] += 1
                    continue
                a, b, c = row["jump_hit"], row["sustained_hit"], row["initial_arm_hit"]
                for name, flag in (("jump", a), ("sustained", b), ("both", a and b), ("either", a or b),
                                   ("review_priority", row["review_priority"]),
                                   ("initial_arm_hit", c), ("either_without_initial_arm_hit", (a or b) and not c)):
                    counts[name] += int(flag)
            if n % 500 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} checked, {stats['either']} flagged, {stats['errors']} errors, "
                      f"{time.monotonic() - start:.1f}s", flush=True)
            yield batch.json_line(row)

    if args.workers == 1:
        batch.write_atomic(args.output, lines(map(compare, jobs)))
    else:
        with mp.get_context("spawn").Pool(args.workers, initialize, (root,)) as pool:
            batch.write_atomic(args.output, lines(pool.imap_unordered(compare, jobs, chunksize=8)))
    summary = dict(mode="originals" if args.all_originals else "selected",
                   thresholds=dict(jump_excess_deg=15, sustained_mean_deg=90,
                                   review_motion_excess_deg=40, startup_frames=5),
                   overall=stats, by_source=sources)
    batch.write_atomic(args.output.with_suffix(".summary.json"), [batch.json_line(summary)])
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
