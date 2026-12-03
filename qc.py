"""Screen G1 references for arm twist and retry flagged motions."""
import argparse
import csv
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "data/HumanML3D-G1"


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


REPAIR_WORKER = None
POSE_WORKER = None


class TemporalIK:
    """Track each frame from the preceding robot pose using the fine GMR tasks."""

    def __init__(self, gmr):
        import mink

        self.gmr = gmr
        cost = np.r_[np.zeros(6), np.full(gmr.model.nv - 6, 10.0)]
        self.prior = mink.PostureTask(gmr.model, cost)
        gmr.tasks2.append(self.prior)
        gmr.use_ik_match_table1 = False
        for side in ("left", "right"):
            tasks = gmr.human_body_to_task2
            tasks[side + "_foot"].set_orientation_cost(10)
            tasks[side + "_hip"].set_orientation_cost(2)
            tasks[side + "_knee"].set_orientation_cost(1)
            tasks[side + "_knee"].set_position_cost(20)

    def reset(self):
        self.gmr.configuration.update(self.gmr.model.qpos0)
        self.warmup = 16

    def retarget(self, frame):
        for _ in range(self.warmup):
            before = self.gmr.configuration.q.copy()
            self.prior.set_target(before)
            pose = self.gmr.retarget(frame)
            if np.max(np.abs(pose - before)) < 1e-4:
                break
        self.warmup = 1
        return pose


def repair_clip(job):
    import batch
    import pilot
    from arm_twist import screen_arm_twist
    from refinement import refine_motion

    global REPAIR_WORKER, POSE_WORKER
    args, row = job
    if REPAIR_WORKER is None:
        REPAIR_WORKER = batch.Worker(args)
        for tasks in (REPAIR_WORKER.gmr.human_body_to_task1, REPAIR_WORKER.gmr.human_body_to_task2):
            for side in ("left", "right"):
                tasks[side + "_elbow"].set_orientation_cost(1)
                tasks[side + "_elbow"].set_position_cost(25)
                tasks[side + "_wrist"].set_orientation_cost(1)
        if args.dual_rule:
            from pose_audit import PoseWorker

            POSE_WORKER = PoseWorker(args.root)
            REPAIR_WORKER.temporal_ik = TemporalIK(REPAIR_WORKER.gmr)
    worker = REPAIR_WORKER
    mj, gmr, model, data = worker.mj, worker.gmr, worker.model, worker.data
    names, targets = worker.names, worker.targets
    root, output, sid = args.root, args.root / args.name, row["id"]
    order = [model.joint(int(i)).name for i in worker.joint_ids]
    limits = model.jnt_range[worker.joint_ids]

    def twist(q):
        return screen_arm_twist(q, fps=batch.FPS, joint_order=order, lower_rad=limits[:, 0], upper_rad=limits[:, 1])

    result = {"id": sid, "accepted": False}
    try:
        if row["source"] == "HumanAct12":
            human, rotations, official, contacts, _ = worker.humanact_motion(row)
            if worker.actor_ik is None:
                _, actor_gmr, actor_ids, *_ = batch.build_robot()
                worker.actor_ik = batch.HumanActIK(actor_gmr, worker.body_model("male")[0], actor_ids)
                for side in ("left", "right"):
                    tasks = actor_gmr.human_body_to_task2
                    tasks[side + "_elbow"].set_orientation_cost(1)
                    tasks[side + "_elbow"].set_position_cost(25)
                    tasks[side + "_wrist"].set_orientation_cost(1)
            ik = worker.actor_ik
        else:
            (poses, trans, ref, contacts, _), gender, betas = batch.load_amass(row, args.humanml, args.amass)
            human, rotations = pilot.human_fk(worker.body_model(gender), poses, trans, betas)
            official = ref[:, :, [0, 2, 1]] * batch.REFLECT
            ik = None
        if row["mirrored"]:
            human = human[:, batch.MIRROR_ORDER] * batch.REFLECT
            rotations = rotations[:, batch.MIRROR_ORDER] * batch.REFLECT[:, None] * batch.REFLECT[None, :]
        if ik is not None:
            raw = ik.convert(names, targets, human, rotations)
        elif args.dual_rule:
            worker.temporal_ik.reset()
            raw = pilot.retarget(worker.temporal_ik, names, targets, human, rotations)
        else:
            gmr.use_ik_match_table1 = True
            # Reuse the original GMR profile with only the three arm costs changed.
            gmr.configuration.update(model.qpos0)
            raw = pilot.retarget(gmr, names, targets, human, rotations)
        q, _ = refine_motion(model, raw, batch.FPS, contacts,
                             contact_transition_seconds=0.035 if ik else 0)
        if ik:
            _, markers, meshes = worker.soles.measure(q)
            q[:, 2] += .002 - min(markers.min(), meshes.min())
        result["events"] = twist(q)
        if args.dual_rule:
            from scipy.spatial.transform import Rotation

            local = rotations.copy()
            local[:, 1:] = np.swapaxes(rotations[:, pilot.PARENTS[1:]], -1, -2) @ rotations[:, 1:]
            pose = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 66)
            def check(candidate, arm_events):
                scored = POSE_WORKER.evaluate(candidate, human, rotations[:, 0] @ POSE_WORKER.offset, pose)
                limits_ok = bool(np.all(candidate[:, 7:] >= limits[:, 0] - 1e-4)
                                 and np.all(candidate[:, 7:] <= limits[:, 1] + 1e-4))
                return dict(events=arm_events, pose_check=scored, joint_limits_ok=limits_ok)

            result.update(check(q, result["events"]), profile="temporal_ik")
            previous = root / "quality_review/motions" / f"{sid}.npy"
            if previous.is_file() and (
                result["events"] or result["pose_check"]["review_priority"] or not result["joint_limits_ok"]
            ):
                alternate = np.load(previous, allow_pickle=False)
                if alternate.shape == q.shape and np.isfinite(alternate).all():
                    test = check(alternate, twist(alternate))
                    result["previous_arm_repair_passed"] = (
                        not test["events"] and not test["pose_check"]["review_priority"] and test["joint_limits_ok"]
                    )
                    if result["previous_arm_repair_passed"]:
                        q = alternate
                        result.update(test, profile="previous_arm_ik")
        passed = not result["events"] and (
            not args.dual_rule or (not result["pose_check"]["review_priority"] and result["joint_limits_ok"])
        )
        rejected_dir = getattr(args, "rejected_video_dir", None)
        if passed and rejected_dir is not None:
            raise ValueError("Recomputed repair passed, unlike the recorded rejection")
        if passed or rejected_dir is not None:
            video = (rejected_dir or output / "videos") / f"{sid}.mp4"
            with TemporaryDirectory(dir=output) as tmp:
                tmp = Path(tmp)
                pilot.render_preview(mj, model, data, q[::2], official[::2], human[::2],
                                     sid + (" IK retry - rejected" if rejected_dir else " IK retry"), tmp / "preview.mp4",
                                     fps=batch.VIDEO_FPS, size=batch.VIDEO_SIZE, renderer=worker.renderer)
                if passed:
                    motion = output / "motions" / f"{sid}.npy"
                    np.save(tmp / "motion.npy", q)
                    (tmp / "motion.npy").replace(motion)
                    result["motion"] = str(motion.relative_to(root))
                (tmp / "preview.mp4").replace(video)
            result.update(accepted=passed, video=str(video.relative_to(root)))
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def video_sets(args):
    import batch
    import pilot

    root = args.root
    qc = root / args.name
    audit = {r["id"]: r for r in read_rows(qc / "audit.jsonl")}
    source = {r["id"]: r for r in read_rows(root / "metadata.jsonl") if r["status"] == "converted"}
    if audit.keys() != source.keys():
        raise ValueError("Expected a completed full dual-rule audit")
    groups = {name: {} for name in (
        "01_initial_flagged", "02_repaired_passed", "03_repaired_failed", "04_initial_clear"
    )}
    for sid, row in audit.items():
        repair = row["repair"]
        if row["arm_events"] or row["initial_pose_hit"]:
            if repair is None or repair.get("error"):
                raise ValueError(f"{sid}: missing valid repair result")
            groups["01_initial_flagged"][sid] = root / source[sid]["video"]
            if row["accepted"]:
                groups["02_repaired_passed"][sid] = root / repair["video"]
            else:
                groups["03_repaired_failed"][sid] = None
        else:
            groups["04_initial_clear"][sid] = root / source[sid]["video"]
    destination = qc / "video_sets"
    for name, entries in groups.items():
        folder = destination / name
        folder.mkdir(parents=True, exist_ok=True)
        for sid, path in entries.items():
            if path is None:
                continue
            target = folder / f"{sid}.mp4"
            if not target.exists():
                os.link(path, target)
            elif not target.samefile(path):
                raise ValueError(f"{target}: exists and points to a different video")
        print(name, len(entries), flush=True)

    args.humanml, args.amass, args.humanact = (pilot.DATA / p for p in ("HumanML3D", "AMASS/raw", "HumanAct12"))
    args.smplh = pilot.HERE / ".cache/humanml3d/smplh"
    args.rejected_video_dir = destination / "03_repaired_failed"
    pending = [(args, source[sid]) for sid in groups["03_repaired_failed"]
               if not (args.rejected_video_dir / f"{sid}.mp4").is_file()]
    print(f"Rendering {len(pending)} rejected repairs with {args.repair_workers} workers", flush=True)
    errors = []
    if pending:
        with mp.get_context("spawn").Pool(args.repair_workers) as pool:
            for n, result in enumerate(pool.imap_unordered(repair_clip, pending), 1):
                if result.get("error") or not result.get("video"):
                    errors.append(result)
                if n % 50 == 0 or n == len(pending):
                    print(f"Rejected videos checked: {n}/{len(pending)}, errors: {len(errors)}", flush=True)
    batch.write_atomic(destination / "render_errors.jsonl", map(batch.json_line, errors))
    if errors:
        raise RuntimeError(f"{len(errors)} rejected videos failed; see render_errors.jsonl")
    for name, entries in groups.items():
        actual = {p.stem for p in (destination / name).glob("*.mp4") if p.stat().st_size > 0}
        if actual != entries.keys():
            raise RuntimeError(f"{name}: video IDs differ from the completed audit")
    print("All four video sets verified", flush=True)


def screen(args):
    from arm_twist import screen_arm_twist
    import batch
    import pilot

    root = args.root
    output = root / args.name
    (output / "motions").mkdir(parents=True, exist_ok=True)
    (output / "videos").mkdir(exist_ok=True)
    source = read_rows(root / "metadata.jsonl")
    rows = [r for r in source if r["status"] == "converted" and (not args.samples or r["id"] in args.samples)]
    mj, gmr, ids, names, targets, _ = batch.build_robot()
    model = gmr.model
    limits = model.jnt_range[ids]
    order = [model.joint(int(i)).name for i in ids]
    contract = json.loads((root / "dataset.json").read_text())
    if contract["joint_names"] != order or contract["fps"] != batch.FPS:
        raise ValueError("Dataset joint order or frame rate differs from the GMR QC contract")

    def twist(q):
        return screen_arm_twist(q, fps=batch.FPS, joint_order=order, lower_rad=limits[:, 0], upper_rad=limits[:, 1])

    # Complete the reference-only scan before launching repairs or physics.
    scan_path = output / "arm_scan.jsonl"
    pose_hits = set()
    if args.dual_rule:
        review = root / "quality_review"
        hits = {r["id"]: r["events"] for r in read_rows(review / "arm_scan.jsonl")}
        with (review / "pose_audit_priority_candidates.csv").open() as stream:
            pose_hits = {r["id"] for r in csv.DictReader(stream)}
        if not (pose_hits <= set(hits) and all(r["id"] in hits for r in rows)):
            raise ValueError("The two screening reports must cover the same original dataset")
    else:
        hits = {r["id"]: twist(np.load(root / r["motion"], allow_pickle=False)) for r in rows}
        batch.write_atomic(scan_path, (batch.json_line(dict(id=i, events=e)) for i, e in hits.items()))
    selected = {r["id"] for r in rows if hits[r["id"]] or r["id"] in pose_hits}
    print(f"Initial candidates: {len(selected)} of {len(rows)} clips", flush=True)

    args.humanml, args.amass, args.humanact = (pilot.DATA / p for p in ("HumanML3D", "AMASS/raw", "HumanAct12"))
    args.smplh = pilot.HERE / ".cache/humanml3d/smplh"
    audit_path = output / "repairs.jsonl"
    repairs = {r["id"]: r for r in read_rows(audit_path)} if audit_path.exists() else {}
    repairs = {
        sid: result for sid, result in repairs.items()
        if not result["accepted"] or all((root / result[key]).is_file() for key in ("motion", "video"))
    }
    pending = [(args, row) for row in rows if row["id"] in selected and row["id"] not in repairs]
    if pending:
        print(f"Arm IK: {len(pending)} remaining, {args.repair_workers} workers", flush=True)
        with mp.get_context("spawn").Pool(args.repair_workers) as pool, audit_path.open("a") as history:
            for result in pool.imap_unordered(repair_clip, pending):
                history.write(batch.json_line(result))
                history.flush()
                repairs[result["id"]] = result
                if len(repairs) % 25 == 0:
                    print(f"Arm IK repairs checked: {len(repairs)}", flush=True)

    audits, kept = [], []
    training = {r["id"]: r for r in read_rows(root / "manifest.jsonl")}
    for row in rows:
        sid = row["id"]
        repair = repairs.get(sid)
        accepted = repair["accepted"] if repair is not None else sid not in selected
        audits.append(dict(id=sid, arm_events=hits[sid], initial_pose_hit=sid in pose_hits,
                           repair=repair, accepted=accepted))
        train_row = training.get(sid)
        if accepted and args.dual_rule and repair and train_row is None:
            train_row = batch.training_row(row)
        if accepted and train_row is not None:
            kept.append(dict(train_row, motion=(repair or row)["motion"]))
    batch.write_atomic(output / "audit.jsonl", map(batch.json_line, audits))
    # Keep relative paths anchored at the dataset root so Steer-T2M reads the manifest directly.
    batch.write_atomic(root / f"{args.name}_manifest.jsonl", map(batch.json_line, kept))
    print(f"QC finished: {len(kept)} training rows, {sum(not r['accepted'] for r in audits)} not accepted, "
          f"{sum(bool(r.get('error')) for r in repairs.values())} execution errors", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dual-rule", action="store_true")
    parser.add_argument("--video-sets", action="store_true", help="Collect the four sets from a completed dual-rule audit")
    parser.add_argument("--name")
    parser.add_argument("--samples", nargs="+")
    parser.add_argument("--repair-workers", type=int, default=20)
    parser.add_argument("--egl-devices", type=int, nargs="+")
    args = parser.parse_args()
    if args.video_sets:
        args.dual_rule = True
    args.name = args.name or ("dual_quality_review" if args.dual_rule else "quality_review")
    if args.dual_rule and args.name == "quality_review":
        parser.error("Use a separate output name for dual-rule results")
    if args.repair_workers < 1 or Path(args.name).name != args.name:
        parser.error("Expected a positive worker count and a single output-directory name")
    args.root = args.root.resolve()
    output = args.root / args.name
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".qc.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (video_sets if args.video_sets else screen)(args)
