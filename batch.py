"""Build and render a resumable HumanML3D-G1 reference dataset."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
import fcntl
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import re
import shutil
import sqlite3
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

import pilot
from refinement import SolePoints, refine_motion


FPS = 50
VIDEO_FPS = 25
VIDEO_SIZE = (320, 280)
FORMAT = "mujoco_qpos36"
STEER_MIN_FRAMES = 12  # max_delay + 1 in Steer-T2M/main's T5 and Qwen configs.
SPLITS = ("train", "val", "test")
LEFT = [1, 4, 7, 10, 13, 16, 18, 20]
RIGHT = [2, 5, 8, 11, 14, 17, 19, 21]
MIRROR_ORDER = np.arange(22)
MIRROR_ORDER[LEFT], MIRROR_ORDER[RIGHT] = RIGHT, LEFT
REFLECT = np.array([-1, 1, 1])
SWAP_YZ = np.eye(3)[[0, 2, 1]]
ACTOR_FILE = "HumanAct12Poses/humanact12poses.pkl"
HUMANACT_VERTICAL_ORIGIN = "one_offset_from_lowest_g1_sole"
HUMANACT_IK_PROFILE = "foot_direction_temporal_v2"


class ClipIssue(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def parse_caption(raw, line_number):
    record = {"line": line_number, "raw_line": raw, "scope": "invalid"}
    try:
        text, tokens, start, end = raw.rsplit("#", 3)
        times = [float(start), float(end)]
    except ValueError:
        return record
    record.update(text=text, pos_tagged=tokens, original_time_fields=[start, end])
    normalized = [0.0 if math.isnan(x) else x for x in times]
    if not text.strip() or not all(math.isfinite(x) for x in normalized):
        return record
    a, b = normalized
    record["annotation_seconds_20fps"] = [a, b]
    if a == b == 0:
        record["scope"] = "full"
    elif 0 <= a < b:
        record["scope"] = "segment"
    return record


def write_atomic(path, lines):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False,
                            mode="w", encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            for line in lines:
                stream.write(line)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def json_line(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def scan(root, amass, index):
    content = index.read_bytes()
    if pilot.sha256(content) != pilot.INDEX_SHA256:
        raise ValueError("index.csv does not match the pinned official HumanML3D index")
    indexed = {Path(row["new_name"]).stem: row
               for row in csv.DictReader(io.StringIO(content.decode("utf-8-sig")))}
    records = {}
    for split in SPLITS:
        for sample_id in (root / f"{split}.txt").read_text().split():
            if not re.fullmatch(r"M?\d{6}", sample_id) or sample_id in records:
                raise ValueError(f"Invalid or duplicated ID in official splits: {sample_id}")
            base = sample_id.removeprefix("M")
            text_path = root / "texts" / f"{sample_id}.txt"
            captions = [parse_caption(line, n) for n, line in
                        enumerate(text_path.read_text(encoding="utf-8").splitlines(), 1)] if text_path.is_file() else []
            row = indexed.get(base)
            record = dict(id=sample_id, base_id=base, mirrored=base != sample_id, split=split, index=row,
                          captions=captions, motion=None, video=None, status="pending")
            if row is None:
                record.update(status="missing_index")
            else:
                local = Path(row["source_path"]).relative_to("pose_data").with_suffix(".npz")
                if local.parts[0] == "humanact12":
                    record.update(source="HumanAct12", humanact_file=local.with_suffix(".npy").name,
                                  status="needs_separate_source")
                else:
                    record.update(source="AMASS", amass_file=local.as_posix())
                    if not (amass / local).is_file():
                        record.update(status="missing_amass")
            records[sample_id] = record
    return records


def actor_data(root):
    # This is the trusted local copy of ACTOR's published HumanAct12 pose archive.
    with (root / ACTOR_FILE).open("rb") as stream:
        return pickle.load(stream)


def pose_signature(joints):
    frames = np.linspace(0, len(joints) - 1, 6, dtype=int)
    offsets = joints[frames][:, [1, 4, 7, 10, 15, 20, 21]] - joints[frames, :1]
    distances = np.rint(np.square(offsets).sum(axis=-1) * 1e6).astype(np.int64)
    return len(joints), distances.tobytes()


def match_humanact(records, root):
    if not (root / ACTOR_FILE).is_file() or not (root / "raw").is_dir():
        return
    data = actor_data(root)
    lookup = {}
    for index, joints in enumerate(data["joints3D"]):
        lookup.setdefault(pose_signature(joints), []).append(index)
    matched = {}
    for record in records.values():
        if record.get("source") != "HumanAct12":
            continue
        filename = record["humanact_file"]
        if filename not in matched:
            path = root / "raw" / filename
            result = {"status": "missing_humanact_joints"}
            if path.is_file():
                joints = np.load(path, allow_pickle=False)
                candidates = lookup.get(pose_signature(joints), [])
                matches = []
                raw = (joints - joints[:1, :1]).reshape(-1, 3)
                for index in candidates:
                    actor = data["joints3D"][index]
                    actor = (actor - actor[:1, :1]).reshape(-1, 3)
                    u, _, vt = np.linalg.svd(raw.T @ actor)
                    to_raw = u @ vt
                    error = float(np.sqrt(np.mean(np.square(actor @ to_raw.T - raw))))
                    to_gmr = SWAP_YZ @ to_raw
                    if error < 1e-6 and np.linalg.det(to_gmr) > 0:
                        matches.append((index, to_gmr, error))
                result = {"status": "missing_humanact_smpl_pose"}
                if len(matches) == 1:
                    index, basis, error = matches[0]
                    result = dict(status="pending", actor_clip_index=index, actor_to_z_up=basis.tolist(),
                                  actor_joint_match_rms_m=error)
                elif matches:
                    result = {"status": "ambiguous_humanact_pose"}
            matched[filename] = result
        record.update(matched[filename])


def interpolate_pose(poses, translation, source_positions):
    lower = np.floor(source_positions).astype(np.int64)
    upper = np.minimum(lower + 1, len(poses) - 1)
    fraction = source_positions - lower
    left = Rotation.from_rotvec(poses[lower, :66].reshape(-1, 3))
    right = Rotation.from_rotvec(poses[upper, :66].reshape(-1, 3))
    delta = (left.inv() * right).as_rotvec().reshape(-1, 22, 3)
    rotation = left * Rotation.from_rotvec((delta * fraction[:, None, None]).reshape(-1, 3))
    weight = fraction.reshape((len(fraction),) + (1,) * (translation.ndim - 1))
    xyz = translation[lower] + weight * (translation[upper] - translation[lower])
    return rotation.as_rotvec().reshape(-1, 66), xyz


def sample_clip(sample_id, humanml, poses, trans, indices, stride, trim, source_fps):
    reference = np.load(humanml / "new_joints" / f"{sample_id}.npy", allow_pickle=False)
    features = np.load(humanml / "new_joint_vecs" / f"{sample_id}.npy", mmap_mode="r", allow_pickle=False)
    effective = len(indices) - 1
    if effective == 1 and reference.shape == (22, 3):
        reference = reference[None]
    if effective < 1 or reference.shape != (effective, 22, 3) or features.shape != (effective, 263):
        raise ClipIssue("timing_mismatch", f"Index crop {len(indices)}, joints {reference.shape}, vectors {features.shape}")
    if not np.isfinite(reference).all() or not np.isin(features[:, -4:], [0, 1]).all():
        raise ClipIssue("invalid_reference", "Non-finite reference joints or nonbinary foot flags")
    count = math.ceil((indices[-1] - indices[0]) * FPS / source_fps - 1e-9)
    timeline = np.arange(count) / FPS
    relative = timeline * source_fps / stride
    stance_index = np.clip(np.floor(relative + 1e-9).astype(int), 0, effective - 1)
    reference_50 = reference[stance_index].copy()
    remainder = (relative - stance_index)[:, None, None]
    reference_50 += remainder * (reference[np.minimum(stance_index + 1, effective - 1)] - reference_50)
    poses_50, trans_50 = interpolate_pose(poses, trans, indices[0] + timeline * source_fps)
    timing = dict(source_fps=source_fps, stride=stride, leading_trim_20fps=trim, source_frames=len(poses),
                  humanml_frames=effective, source_frame_range=[int(indices[0]), int(indices[-1])],
                  source_span_seconds=float((indices[-1] - indices[0]) / source_fps), fps=FPS,
                  frames=count, duration_seconds=count / FPS)
    return poses_50, trans_50, reference_50, features[stance_index, -4:], timing


def load_amass(entry, humanml, amass):
    row = entry["index"]
    with np.load(amass / entry["amass_file"], allow_pickle=False) as data:
        poses, trans, betas = data["poses"], data["trans"], data["betas"]
        gender = data["gender"].item()
        source_fps = float(data["mocap_framerate"])
    gender = gender.decode("ascii") if isinstance(gender, bytes) else str(gender)
    if poses.ndim != 2 or poses.shape[1] != 156 or trans.shape != (len(poses), 3) or betas.size < 10:
        raise ClipIssue("unsupported_motion_schema", "Expected AMASS SMPL+H poses, trans and betas")
    if not math.isfinite(source_fps) or source_fps < pilot.FPS:
        raise ClipIssue("invalid_source_fps", str(source_fps))
    stride = int(source_fps / pilot.FPS)
    dataset = Path(entry["amass_file"]).parts[0]
    trim = pilot.LEADING_TRIM.get(dataset, 0)
    indices = np.arange(0, len(poses), stride)[trim:][int(row["start_frame"]):int(row["end_frame"])]
    clip = sample_clip(entry["id"], humanml, poses, trans, indices, stride, trim, source_fps)
    return clip, gender, betas.reshape(-1)[:10]


def timed_captions(captions, timing):
    for original in captions:
        caption = original.copy()
        if caption["scope"] == "segment":
            a, b = [min(timing["humanml_frames"], int(x * pilot.FPS))
                    for x in caption["annotation_seconds_20fps"]]
            begin, end = [min(timing["frames"], math.ceil(x * timing["stride"] * FPS
                          / timing["source_fps"] - 1e-9)) for x in (a, b)]
            caption.update(humanml_frame_range=[a, b], frame_range=[begin, end])
            if end - begin < 2:
                caption["scope"] = "invalid_segment"
        yield caption


def training_row(record):
    descriptions = []
    for caption in record["captions"]:
        if caption["scope"] == "full":
            descriptions.append(caption["text"])
        elif caption["scope"] == "segment":
            begin, end = caption["frame_range"]
            if end - begin >= STEER_MIN_FRAMES:
                descriptions.append(dict(text=caption["text"], start_seconds=begin / FPS, end_seconds=end / FPS))
    if descriptions and record["frames"] >= STEER_MIN_FRAMES:
        return dict(id=record["id"], motion=record["motion"], fps=FPS,
                    motion_format=FORMAT, split=record["split"], descriptions=descriptions)
    return None


def build_robot():
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, str(pilot.GMR))
    import mujoco as mj
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting.params import IK_CONFIG_DICT
    from smplx.joint_names import JOINT_NAMES

    ik_path = IK_CONFIG_DICT["smplx"]["unitree_g1"]
    targets = list(json.loads(ik_path.read_text())["human_scale_table"])
    with redirect_stdout(io.StringIO()):
        gmr = GeneralMotionRetargeting("smplx", "unitree_g1", verbose=False)
    joints = np.argsort(gmr.model.jnt_qposadr)[1:]
    if (gmr.model.nq, gmr.model.nv) != (36, 35) or not np.array_equal(
        gmr.model.jnt_qposadr[joints], np.arange(7, 36)
    ):
        raise ValueError("Expected GMR Unitree G1 29 DoF MJCF")
    return mj, gmr, joints, JOINT_NAMES[:22], targets, ik_path


class HumanActIK:
    def __init__(self, gmr, rest_joints, joint_ids):
        import mink

        self.gmr = gmr
        self.rest_joints = rest_joints
        self.gmr.use_ik_match_table1 = False
        self.leg_qpos = self.gmr.model.jnt_qposadr[joint_ids[:12]]
        self.leg_limits = self.gmr.model.jnt_range[joint_ids[:12]]
        cost = np.zeros(self.gmr.model.nv)
        cost[self.gmr.model.jnt_dofadr[joint_ids[:12]]] = 14
        self.prior = mink.PostureTask(self.gmr.model, cost)
        self.gmr.tasks2.append(self.prior)
        tasks = self.gmr.human_body_to_task2
        for side in ("left", "right"):
            tasks[f"{side}_foot"].set_orientation_cost(8)
            tasks[f"{side}_hip"].set_orientation_cost(1)
            tasks[f"{side}_knee"].set_orientation_cost(0)
            tasks[f"{side}_knee"].set_position_cost(25)
        self.filter = butter(2, 7, fs=FPS, output="sos")

    def retarget(self, frame):
        # Set the temporal prior once per output frame, including each warm-up step.
        for _ in range(self.initial_passes):
            before = self.gmr.configuration.q.copy()
            self.prior.set_target_from_configuration(self.gmr.configuration)
            pose = self.gmr.retarget(frame)
            if np.max(np.abs(pose - before)) < 1e-4:
                break
        self.initial_passes = 1
        return pose

    def convert(self, names, targets, positions, orientations):
        self.gmr.configuration.update(self.gmr.model.qpos0)
        self.initial_passes = 30
        orientations = orientations.copy()
        for side, ankle, toe in (("left", 7, 10), ("right", 8, 11)):
            direction = gaussian_filter1d(positions[:, toe] - positions[:, ankle], 1.1, axis=0)
            horizontal = np.linalg.norm(direction[:, :2], axis=1)
            yaw = np.arctan2(direction[:, 1], direction[:, 0])
            known = np.flatnonzero(horizontal > 1e-4)
            if known.size:
                yaw = np.interp(np.arange(len(yaw)), known, np.unwrap(yaw[known]))
            rest = self.rest_joints[toe] - self.rest_joints[ankle]
            rest_pitch = np.arctan2(rest[1], np.linalg.norm(rest[[0, 2]]))
            pitch = np.clip(np.arctan2(direction[:, 2], horizontal) - rest_pitch, -0.9, 0.9)
            foot = Rotation.from_euler("ZYX", np.column_stack((yaw, -pitch, np.zeros(len(yaw)))))
            offset = self.gmr.rot_offsets1[f"{side}_foot"]
            orientations[:, toe] = (foot * offset.inv()).as_matrix()
        qpos = pilot.retarget(self, names, targets, positions, orientations)
        legs = sosfiltfilt(self.filter, qpos[:, self.leg_qpos], axis=0, padlen=min(9, len(qpos) - 1))
        qpos[:, self.leg_qpos] = np.clip(legs, self.leg_limits[:, 0], self.leg_limits[:, 1])
        return qpos


def load_humanact_motion(entry, humanml, humanact, poses):
    joints = np.load(humanact / "raw" / entry["humanact_file"], allow_pickle=False)
    poses, human, reference, contacts, timing = sample_clip(
        entry["id"], humanml, poses, joints[:, :22] @ SWAP_YZ, np.arange(len(joints)), 1, 0, pilot.FPS
    )
    local = Rotation.from_rotvec(poses.reshape(-1, 3)).as_matrix().reshape(-1, 22, 3, 3)
    rotations = np.empty_like(local)
    rotations[:, 0] = np.asarray(entry["actor_to_z_up"]) @ local[:, 0]
    for joint, parent in enumerate(pilot.PARENTS[1:], 1):
        rotations[:, joint] = rotations[:, parent] @ local[:, joint]
    return human, rotations, reference[:, :, [0, 2, 1]], contacts, timing


class Worker:
    def __init__(self, args):
        identity = mp.current_process()._identity
        if args.egl_devices and identity:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(args.egl_devices[(identity[-1] - 1) % len(args.egl_devices)])
        self.args = args
        self.mj, self.gmr, self.joint_ids, self.names, self.targets, _ = build_robot()
        self.model = self.gmr.model
        self.data = self.mj.MjData(self.model)
        self.soles = SolePoints(self.mj, self.model, self.data)
        self.renderer = self.mj.Renderer(self.model, height=VIDEO_SIZE[1], width=VIDEO_SIZE[0])
        self.body_models = {}
        self.actor_poses = None
        self.actor_ik = None

    def body_model(self, gender):
        if gender not in self.body_models:
            body_file = self.args.smplh / gender / "model.npz"
            if gender not in ("male", "female", "neutral") or not body_file.is_file():
                raise ClipIssue("missing_body_model", f"SMPL+H {gender}")
            self.body_models[gender] = pilot.load_model(body_file)
        return self.body_models[gender]

    def humanact_motion(self, entry):
        if self.actor_poses is None:
            self.actor_poses = actor_data(self.args.humanact)["poses"]
        return load_humanact_motion(
            entry, self.args.humanml, self.args.humanact, self.actor_poses[entry["actor_clip_index"]]
        )

    def convert(self, entry):
        sample_id = entry["id"]
        gender = None
        if entry["source"] == "HumanAct12":
            human, rotations, official, contacts, timing = self.humanact_motion(entry)
        else:
            clip, gender, betas = load_amass(entry, self.args.humanml, self.args.amass)
            poses, translation, reference, contacts, timing = clip
            human, rotations = pilot.human_fk(self.body_model(gender), poses, translation, betas)
            official = reference[:, :, [0, 2, 1]] * REFLECT
        if entry["mirrored"]:
            human = human[:, MIRROR_ORDER] * REFLECT
            rotations = rotations[:, MIRROR_ORDER] * REFLECT[:, None] * REFLECT[None, :]
        if entry["source"] == "HumanAct12":
            if self.actor_ik is None:
                _, actor_gmr, actor_joint_ids, _, _, _ = build_robot()
                self.actor_ik = HumanActIK(actor_gmr, self.body_model("male")[0], actor_joint_ids)
            raw = self.actor_ik.convert(self.names, self.targets, human, rotations)
        else:
            self.gmr.configuration.update(self.model.qpos0)
            raw = pilot.retarget(self.gmr, self.names, self.targets, human, rotations)
        qpos, foot_report = refine_motion(
            self.model, raw, FPS, contacts,
            contact_transition_seconds=0.035 if entry["source"] == "HumanAct12" else 0.0,
        )
        if entry["source"] == "HumanAct12":
            # The recovered HumanAct12 skeleton still uses the capture camera's absolute Z.
            # A single translation puts the lowest sole on the display datum and preserves elevation changes.
            _, markers, meshes = self.soles.measure(qpos)
            old_origin = float(min(markers.min(), meshes.min()))
            shift = 0.002 - old_origin
            qpos[:, 2] += shift
            foot_report["sole_marker_min_z_m_left_right"] = (markers.min(axis=0) + shift).tolist()
            foot_report["vertical_origin"] = dict(
                method=HUMANACT_VERTICAL_ORIGIN, native_sole_min_z_m=old_origin,
                added_root_z_m=shift, display_clearance_m=0.002
            )
        robot = pilot.robot_positions(self.mj, self.model, self.data, qpos)
        metrics = {**pilot.report_metrics(self.model, self.joint_ids, qpos, official, human, robot), **foot_report}
        if entry["source"] == "HumanAct12":
            metrics["humanact12_source_joints"] = metrics.pop("amass_smplh")
            metrics["humanact12_ik_profile"] = HUMANACT_IK_PROFILE
        leg_velocity = np.diff(qpos[:, 7:19], axis=0) * FPS
        metrics["max_leg_step_deg"] = float(np.degrees(np.abs(leg_velocity).max()) / FPS)
        if len(leg_velocity) > 1:
            metrics["leg_acceleration_rms_rad_s2"] = float(
                np.sqrt(np.mean(np.square(np.diff(leg_velocity, axis=0) * FPS)))
            )
        captions = list(timed_captions(entry["captions"], timing))
        preview_text = next((c["text"] for c in captions if c["scope"] == "full"), "")
        result = dict(entry, **timing, gender=gender, captions=captions, metrics=metrics,
                      motion=f"motions/{sample_id}.npy", video=f"videos/{sample_id}.mp4", status="converted",
                      video_fps=VIDEO_FPS, video_frames=(len(qpos) + 1) // 2)
        with TemporaryDirectory(prefix=f"{sample_id}-", dir=self.args.output / ".work") as directory:
            scratch = Path(directory)
            np.save(scratch / "motion.npy", qpos)
            pilot.render_preview(self.mj, self.model, self.data, qpos[::2], official[::2], human[::2],
                                 f"{sample_id}  {preview_text[:115]}", scratch / "preview.mp4",
                                 fps=VIDEO_FPS, size=VIDEO_SIZE, renderer=self.renderer,
                                 source_label="HumanAct12 source" if gender is None else "AMASS SMPL+H")
            if (scratch / "preview.mp4").stat().st_size == 0:
                raise ValueError("Empty video")
            (scratch / "motion.npy").replace(self.args.output / result["motion"])
            (scratch / "preview.mp4").replace(self.args.output / result["video"])
        return result


def initialize_worker(args):
    global WORKER
    try:
        WORKER = Worker(args)
    except Exception as error:
        WORKER = error


def convert_worker(entry):
    if isinstance(WORKER, Exception):
        raise RuntimeError("Could not initialize a GMR render worker") from WORKER
    try:
        return WORKER.convert(entry)
    except ClipIssue as error:
        return dict(entry, status=error.status, error=str(error))
    except Exception as error:
        return dict(entry, status="failed", error=f"{type(error).__name__}: {error}")


def publish(output, records, completed):
    counts, train = Counter(), Counter()
    exclusions_path = output / "review_exclusions.json"
    exclusions = json.loads(exclusions_path.read_text()) if exclusions_path.is_file() else {}

    def manifest_rows():
        for sample_id in records:
            if sample_id in exclusions:
                continue
            record = completed.get(sample_id)
            if record is None or record["status"] != "converted":
                continue
            if record["metrics"]["limit_violation_count_over_1e_4_rad"]:
                continue
            row = training_row(record)
            if row is not None:
                train[row["split"]] += 1
                yield json_line(row)

    def metadata_rows():
        for sample_id, entry in records.items():
            record = completed.get(sample_id, entry)
            counts[record["status"]] += 1
            yield json_line(record)

    write_atomic(output / "manifest.jsonl", manifest_rows())
    write_atomic(output / "metadata.jsonl", metadata_rows())
    summary = {"statuses": dict(counts), "steer_t2m_splits": dict(train), "official_ids": len(records)}
    write_atomic(output / "progress.json", [json_line(summary)])
    print(json_line(summary), end="", flush=True)


def run(args):
    records = scan(args.humanml, args.amass, args.index)
    match_humanact(records, args.humanact)
    if args.samples and not set(args.samples) <= records.keys():
        raise ValueError(f"Unknown IDs: {sorted(set(args.samples) - records.keys())}")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for subdir in ("splits", "motions", "videos", ".work"):
            (output / subdir).mkdir(exist_ok=True)
        for split in SPLITS:
            shutil.copyfile(args.humanml / f"{split}.txt", output / "splits" / f"{split}.txt")
        if shutil.which("ffmpeg") is None:
            raise FileNotFoundError("ffmpeg")
        _, robot, joint_ids, _, _, ik_path = build_robot()
        spec = dict(version=1, robot="unitree_g1", motion_format=FORMAT, fps=FPS, video_fps=VIDEO_FPS,
                    dtype="float32", frame_layout=["root_xyz", "root_quat_wxyz", "joint_angles"],
                    position_unit="metre", angle_unit="radian", up_axis="Z",
                    joint_names=[robot.model.joint(int(j)).name for j in joint_ids],
                    humanml3d_commit=pilot.HML_COMMIT, index_sha256=pilot.INDEX_SHA256,
                    robot_mjcf_sha256=pilot.sha256(Path(robot.xml_file).read_bytes()),
                    gmr_ik_config_sha256=pilot.sha256(ik_path.read_bytes()),
                    gmr_commit=subprocess.check_output(["git", "-C", pilot.GMR, "rev-parse", "HEAD"], text=True).strip(),
                    foot_refinement="local_stance_anchors", uniform_flat_floor=False)
        spec_path = output / "dataset.json"
        if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
            raise ValueError(f"Dataset configuration differs from {spec_path}")
        write_atomic(spec_path, [json_line(spec)])
        with sqlite3.connect(output / ".batch.sqlite3") as db:
            db.execute("CREATE TABLE IF NOT EXISTS clips (id TEXT PRIMARY KEY, record TEXT NOT NULL)")
            completed = {}
            redo_humanact = set()
            for sample_id, value in db.execute("SELECT id, record FROM clips"):
                record = json.loads(value)
                if (
                    record.get("source") == "HumanAct12" and record["status"] == "converted"
                    and (
                        record.get("metrics", {}).get("vertical_origin", {}).get("method") != HUMANACT_VERTICAL_ORIGIN
                        or record.get("metrics", {}).get("humanact12_ik_profile") != HUMANACT_IK_PROFILE
                    )
                ):
                    redo_humanact.add(sample_id)
                    continue
                if record["status"] == "converted" and not all(
                    (output / record[asset]).is_file() and (output / record[asset]).stat().st_size > 0
                    for asset in ("motion", "video")
                ):
                    continue
                if record["status"] == "converted" or not args.retry_failed:
                    completed[sample_id] = record
            selected = args.samples or records
            work = [records[s] for s in dict.fromkeys(selected)
                    if records[s]["status"] == "pending" and s not in completed]
            work.sort(key=lambda record: record["id"] not in redo_humanact)
            publish(output, records, completed)
            print(f"Processing {len(work)} clips with {args.workers} workers", flush=True)
            if work:
                last = time.monotonic()
                with mp.get_context("spawn").Pool(args.workers, initialize_worker, (args,)) as pool:
                    for n, result in enumerate(pool.imap_unordered(convert_worker, work), 1):
                        sample_id = result["id"]
                        completed[sample_id] = result
                        with db:
                            db.execute("INSERT OR REPLACE INTO clips VALUES (?, ?)", (sample_id, json_line(result)))
                        if n <= 10 or n % 50 == 0:
                            print(f"{n}/{len(work)} {sample_id} {result['status']} {result.get('error', '')}", flush=True)
                        if time.monotonic() - last >= 60:
                            publish(output, records, completed)
                            last = time.monotonic()
            publish(output, records, completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--humanml", type=Path, default=pilot.DATA / "HumanML3D")
    parser.add_argument("--amass", type=Path, default=pilot.DATA / "AMASS" / "raw")
    parser.add_argument("--humanact", type=Path, default=pilot.DATA / "HumanAct12")
    parser.add_argument("--index", type=Path, default=pilot.HERE / ".cache/humanml3d/index.csv")
    parser.add_argument("--smplh", type=Path, default=pilot.HERE / ".cache/humanml3d/smplh")
    parser.add_argument("--output", type=Path, default=pilot.DATA / "HumanML3D-G1")
    parser.add_argument("--samples", nargs="+", metavar="ID")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--egl-devices", type=int, nargs="+")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    run(args)


if __name__ == "__main__":
    main()
