"""Run selected HumanML3D → AMASS → GMR pilot clips."""

import argparse
from contextlib import nullcontext
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation
from refinement import refine_motion


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
GMR = HERE.parent / "GMR"
HML_COMMIT = "9176e8fb446b71c7d2a725eb5cf6fec1ae3b3c23"
INDEX_SHA256 = "80226910d7259655ab5f411fd807b7651037341b4806fde025946a74d62b1065"
FPS = 20
SAMPLE_IDS = ("000009", "000014")
LEADING_TRIM = {
    "Eyes_Japan_Dataset": 60,
    "MPI_HDM05": 60,
    "TotalCapture": 20,
    "MPI_Limits": 20,
    "Transitions_mocap": 10,
}
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_inputs(index, humanml, amass, sample_ids=SAMPLE_IDS):
    index_bytes = index.read_bytes()
    index_hash = sha256(index_bytes)
    if index_hash != INDEX_SHA256:
        raise ValueError(f"{index}: index.csv does not match HumanML3D commit {HML_COMMIT}")
    rows = {
        Path(row["new_name"]).stem: row
        for row in csv.DictReader(io.StringIO(index_bytes.decode("utf-8-sig")))
    }
    splits = {
        name: set((humanml / f"{name}.txt").read_text().split())
        for name in ("train", "val", "test")
    }
    clips = {}
    for sample_id in sample_ids:
        if sample_id not in rows:
            raise ValueError(f"{sample_id}: missing non-mirrored sample in the official index")
        row = rows[sample_id]
        source = Path(row["source_path"])
        if source.parts[0] != "pose_data" or len(source.parts) != 4 or ".." in source.parts:
            raise ValueError(f"{sample_id}: unexpected official source path {source}")
        motion_path = amass / source.relative_to("pose_data").with_suffix(".npz")
        with np.load(motion_path) as motion:
            poses = motion["poses"]
            translation = motion["trans"]
            betas = motion["betas"]
            gender = motion["gender"].item()
            source_fps = float(motion["mocap_framerate"])
        if isinstance(gender, bytes):
            gender = gender.decode("ascii")
        if (
            gender != "male"
            or poses.ndim != 2
            or poses.shape[1] != 156
            or translation.shape != (len(poses), 3)
            or betas.ndim != 1
            or len(betas) < 10
        ):
            raise ValueError(f"{sample_id}: expected a male AMASS SMPL+H motion in {motion_path}")
        if not np.isfinite(source_fps) or source_fps < FPS:
            raise ValueError(f"{sample_id}: unsupported source frame rate {source_fps}")
        stride = int(source_fps / FPS)
        trim = LEADING_TRIM.get(source.parts[1], 0)
        start, end = int(row["start_frame"]), int(row["end_frame"])
        raw_indices = np.arange(0, len(poses), stride)[trim:][start:end]
        reference = np.load(humanml / "new_joints" / f"{sample_id}.npy")
        features = np.load(humanml / "new_joint_vecs" / f"{sample_id}.npy", mmap_mode="r")
        effective = len(raw_indices) - 1
        if (
            effective < 2
            or reference.shape != (effective, 22, 3)
            or features.shape != (effective, 263)
            or not np.isfinite(reference).all()
        ):
            raise ValueError(
                f"{sample_id}: temporal alignment mismatch "
                f"(raw crop {len(raw_indices)}, joints {reference.shape}, features {features.shape})"
            )
        (split,) = [name for name, ids in splits.items() if sample_id in ids]
        caption_lines = (humanml / "texts" / f"{sample_id}.txt").read_text().splitlines()
        captions = [line.rsplit("#", 3) for line in caption_lines if line]
        caption = next(text for text, _, first, last in captions if float(first) == float(last) == 0)
        indices = raw_indices[:-1]
        metadata = {
            "sample_id": sample_id,
            "split": split,
            "caption_lines": caption_lines,
            "index_row": row,
            "amass_path": str(motion_path.resolve()),
            "gender": gender,
            "source_fps": source_fps,
            "source_frame_count": len(poses),
            "downsample_stride": stride,
            "leading_trim_frames": trim,
            "crop_frame_count": len(raw_indices),
            "official_joints_frame_count": len(reference),
            "official_features_frame_count": len(features),
            "source_frame_indices": indices.tolist(),
            "source_timestamps_seconds": (indices / source_fps).tolist(),
            "source_window_seconds": [float(raw_indices[0] / source_fps), float(raw_indices[-1] / source_fps)],
            "pilot_fps": FPS,
        }
        # HumanML3D appends two low-speed contact flags per foot, left before right.
        contact_flags = np.asarray(features[:, -4:])
        if not np.isin(contact_flags, [0, 1]).all():
            raise ValueError(f"{sample_id}: expected binary HumanML3D foot contact flags")
        clips[sample_id] = (
            poses[indices], translation[indices], betas[:10], reference, caption, contact_flags.astype(bool), metadata
        )
    return index_hash, clips


def load_model(path):
    with np.load(path) as model:
        template = model["v_template"]
        shapedirs = model["shapedirs"]
        regressor = model["J_regressor"]
        tree = model["kintree_table"]
    if (
        template.shape != (6890, 3)
        or shapedirs.ndim != 3
        or shapedirs.shape[:2] != template.shape
        or shapedirs.shape[2] < 16
        or regressor.shape != (52, len(template))
        or tree.shape != (2, 52)
        or tuple(tree[0, 1:22]) != PARENTS[1:]
        or tuple(tree[1, :22]) != tuple(range(22))
    ):
        raise ValueError(f"{path}: expected an extended SMPL+H joint regressor, shape basis and tree")
    return regressor[:22] @ template, np.einsum("jv,vck->jck", regressor[:22], shapedirs[:, :, :10])


def human_fk(model, poses, translation, betas):
    # SMPL+H's shaped joint locations are independent of skinning and hand descendants.
    template, shape_basis = model
    rest = template + np.einsum("jck,k->jc", shape_basis, betas)
    local = Rotation.from_rotvec(poses[:, :66].reshape(-1, 3)).as_matrix().reshape(-1, 22, 3, 3)
    world = np.empty_like(local)
    joints = np.empty((len(poses), 22, 3), dtype=np.float64)
    world[:, 0] = local[:, 0]
    joints[:, 0] = rest[0] + translation
    for joint, parent in enumerate(PARENTS[1:], start=1):
        world[:, joint] = world[:, parent] @ local[:, joint]
        joints[:, joint] = joints[:, parent] + world[:, parent] @ (rest[joint] - rest[parent])
    return joints, world


def retarget(gmr, joint_names, targets, joints, rotations):
    indices = [joint_names.index(name) for name in targets]
    quaternions = Rotation.from_matrix(rotations[:, indices].reshape(-1, 3, 3)).as_quat(
        scalar_first=True
    ).reshape(len(joints), len(indices), 4)
    output = np.stack([
        gmr.retarget({
            name: (position, quaternion)
            for name, position, quaternion in zip(targets, frame, orientation)
        })
        for frame, orientation in zip(joints[:, indices], quaternions)
    ])
    if output.shape != (len(joints), 36) or not np.isfinite(output).all():
        raise ValueError("GMR returned invalid G1 qpos")
    norms = np.linalg.norm(output[:, 3:7], axis=1)
    if np.any(norms < 1e-8):
        raise ValueError("GMR returned a zero root quaternion")
    output[:, 3:7] /= norms[:, None]
    for frame in range(1, len(output)):
        if output[frame, 3:7] @ output[frame - 1, 3:7] < 0:
            output[frame, 3:7] *= -1
    return output


def robot_positions(mj, model, data, qpos):
    ids = [model.body(name).id for name in (
        "pelvis", "left_shoulder_yaw_link", "right_shoulder_yaw_link",
        "left_wrist_yaw_link", "right_wrist_yaw_link", "left_toe_link", "right_toe_link",
    )]
    points = []
    for pose in qpos:
        data.qpos[:] = pose
        mj.mj_forward(model, data)
        if not np.isfinite(data.xpos).all():
            raise ValueError("MuJoCo FK returned invalid link positions")
        points.append(data.xpos[ids].copy())
    return np.array(points)


def motion_metrics(points):
    # Columns are pelvis, L/R shoulder, L/R wrist, L/R toe, in a Z-up frame.
    path = points[:, 0, :2] - points[0, 0, :2]
    return {
        "wrist_minus_shoulder_z_max_m": np.max(points[:, 3:5, 2] - points[:, 1:3, 2], axis=0).tolist(),
        "signed_root_path_area_m2": float(
            0.5 * np.sum(path[:-1, 0] * path[1:, 1] - path[:-1, 1] * path[1:, 0])
        ),
    }


def report_metrics(model, joint_ids, qpos, official, recovered, robot):
    angles = qpos[:, 7:]
    limits = model.jnt_range[joint_ids]
    violations = np.maximum(limits[:, 0] - angles, angles - limits[:, 1])
    return {
        "limit_violation_count_over_1e_4_rad": int(np.count_nonzero(violations > 1e-4)),
        "max_limit_violation_rad": float(max(0, violations.max())),
        "max_joint_step_rad": float(np.abs(np.diff(angles, axis=0)).max()),
        "max_root_translation_step_m": float(np.linalg.norm(np.diff(qpos[:, :3], axis=0), axis=1).max()),
        "humanml3d": motion_metrics(official[:, [0, 16, 17, 20, 21, 10, 11]]),
        "amass_smplh": motion_metrics(recovered[:, [0, 16, 17, 20, 21, 10, 11]]),
        "g1": motion_metrics(robot),
        "visual_review": "pending",
    }


def render_preview(mj, model, data, qpos, official, recovered, caption, path, *,
                   fps=FPS, size=(360, 320), renderer=None, source_label="AMASS SMPL+H"):
    from PIL import Image, ImageDraw

    width, height = size
    footer = 40
    # Keep each subject in view while retaining its world-space path in the inset.
    views, paths = [], []
    for joints in (official, recovered):
        across = (joints[0, 1] - joints[0, 2]) + (joints[0, 16] - joints[0, 17])
        yaw = np.arctan2(across[1], across[0])
        aligned = Rotation.from_euler("z", -yaw).apply(joints.reshape(-1, 3)).reshape(joints.shape)
        paths.append(aligned[:, 0, :2] - aligned[0, 0, :2])
        aligned[:, :, :2] -= aligned[:, :1, :2].copy()
        aligned[:, :, 2] -= (aligned[:, :, 2].min() + aligned[:, :, 2].max()) / 2
        points = Rotation.from_euler("z", np.pi / 9).apply(aligned.reshape(-1, 3))
        views.append(points[:, [0, 2]].reshape(len(joints), 22, 2))
    scale = (height - 85) / max(1.8, *(2 * np.abs(points).max() for points in views))
    pixels = [points * [scale, -scale] + [width / 2, height / 2] for points in views]
    camera = mj.MjvCamera()
    root_rotation = Rotation.from_quat(qpos[0, 3:7], scalar_first=True)
    forward = root_rotation.apply([1, 0, 0])
    heading = np.arctan2(forward[1], forward[0])
    camera.azimuth = np.degrees(heading) + 160
    camera.elevation = -12
    camera.distance = 3.2
    paths.append(Rotation.from_euler("z", -np.pi / 2 - heading).apply(qpos[:, :3] - qpos[0, :3])[:, :2])
    path_width = max(float(np.ptp(track, axis=0).max()) for track in paths)
    path_pixels = []
    if path_width > 0.25:
        for track in paths:
            centered = track - (track.min(axis=0) + track.max(axis=0)) / 2
            path_pixels.append(centered * [65 / path_width, -65 / path_width] + [width - 50, 66])
    ffmpeg = [
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{width * 3}x{height + footer}", "-framerate", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-threads", "1", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]
    context = nullcontext(renderer) if renderer is not None else mj.Renderer(model, height=height, width=width)
    with context as renderer, subprocess.Popen(
        ffmpeg, stdin=subprocess.PIPE
    ) as encoder:
        for number, pose in enumerate(qpos):
            frame = Image.new("RGB", (width * 3, height + footer), "#15202c")
            draw = ImageDraw.Draw(frame)
            for panel, title in enumerate(("HumanML3D reference", source_label, "Unitree G1")):
                x_offset = width * panel
                if panel == 2:
                    data.qpos[:] = pose
                    mj.mj_forward(model, data)
                    camera.lookat = (pose[0], pose[1], 0.75)
                    renderer.update_scene(data, camera=camera)
                    frame.paste(Image.fromarray(renderer.render()), (x_offset, 0))
                else:
                    points = pixels[panel][number] + [x_offset, 0]
                    for child, parent in enumerate(PARENTS[1:], start=1):
                        color = "#fbb95d" if child in (2, 5, 8, 11, 14, 17, 19, 21) else "#a5d8ff"
                        draw.line([tuple(points[parent]), tuple(points[child])], fill=color, width=4)
                draw.rectangle((x_offset + 6, 6, x_offset + 150, 27), fill="#15202c")
                draw.text((x_offset + 12, 9), title, fill="white")
                if path_pixels:
                    track = path_pixels[panel] + [x_offset, 0]
                    draw.rectangle((x_offset + width - 92, 8, x_offset + width - 8, 108), fill="#15202c")
                    draw.text((x_offset + width - 88, 10), "Top view", fill="white")
                    draw.line([tuple(point) for point in track], fill="#637384", width=2)
                    draw.line([tuple(point) for point in track[:number + 1]], fill="#a5d8ff", width=2)
                    x, y = track[number]
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#fbb95d")
            draw.text((12, height + 11), f"{number / fps:5.2f}s   {caption}", fill="white")
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f"ffmpeg could not encode {path.name}")


def run(args, index_hash, clips):
    model_path = args.smplh_model
    if model_path is None or not model_path.is_file():
        raise FileNotFoundError("Provide the licensed AMASS Extended SMPL+H male model via --smplh-model")
    body_model = load_model(model_path)
    sys.path.insert(0, str(GMR))
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco as mj
    from smplx.joint_names import JOINT_NAMES
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting.params import IK_CONFIG_DICT

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to encode the pilot previews")
    ik_path = IK_CONFIG_DICT["smplx"]["unitree_g1"]
    config = json.loads(ik_path.read_text())
    targets = list(config["human_scale_table"])
    common = {
        "humanml3d_commit": HML_COMMIT,
        "index_path": str(args.index.resolve()),
        "index_sha256": index_hash,
        "smplh_model_path": str(model_path.resolve()),
        "smplh_model_sha256": sha256(model_path.read_bytes()),
        "gmr_commit": subprocess.check_output(["git", "-C", GMR, "rev-parse", "HEAD"], text=True).strip(),
        "gmr_human_target_config": str(ik_path),
        "gmr_human_target_config_sha256": sha256(ik_path.read_bytes()),
        "gmr_robot": "unitree_g1",
        "gmr_solver": "daqp",
        "gmr_damping": 0.5,
        "gmr_human_scale_multiplier": 1.0,
        "gmr_velocity_limit": False,
        "gmr_ground_offset_m": 0.0,
        "source_axis": "AMASS Z-up",
        "output_quaternion_order": "wxyz",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pilot-", dir=args.output) as temporary:
        stage = Path(temporary)
        for sample_id, (poses, translation, betas, reference, caption, contact_flags, metadata) in clips.items():
            gmr = GeneralMotionRetargeting("smplx", "unitree_g1", verbose=False)
            model = gmr.model
            joint_ids = np.argsort(model.jnt_qposadr)[1:]
            if (
                (model.nq, model.nv, model.njnt) != (36, 35, 30)
                or not np.array_equal(model.jnt_qposadr[joint_ids], np.arange(7, 36))
                or not np.all(model.jnt_type[joint_ids] == mj.mjtJoint.mjJNT_HINGE)
            ):
                raise ValueError("Expected the GMR 29 DoF free-root G1 model")
            data = mj.MjData(model)
            recovered, rotations = human_fk(body_model, poses, translation, betas)
            # Undo the official axis mapping for display and metric sign comparisons.
            official = reference[:, :, [0, 2, 1]] * [-1, 1, 1]
            raw_qpos = retarget(gmr, JOINT_NAMES[:22], targets, recovered, rotations)
            contacts = contact_flags
            if args.floor_z is not None:
                height = reference[:, [7, 10, 8, 11], 1]
                contacts = contacts & (height <= np.quantile(height, 0.05, axis=0) + 0.05)
            qpos, foot_report = refine_motion(
                model, raw_qpos, FPS, contacts, floor_z=args.floor_z, optimize_legs=args.refine_feet
            )
            robot = robot_positions(mj, model, data, qpos)
            metrics = {**report_metrics(model, joint_ids, qpos, official, recovered, robot), **foot_report}
            result = {
                **common, **metadata,
                "robot_mjcf": str(gmr.xml_file),
                "robot_mjcf_sha256": sha256(Path(gmr.xml_file).read_bytes()),
                "joint_names_in_qpos_order": [model.joint(int(joint)).name for joint in joint_ids],
                "qpos_shape": list(qpos.shape),
                "qpos_dtype": str(qpos.dtype),
                "metrics": metrics,
            }
            sample = stage / sample_id
            sample.mkdir()
            np.save(sample / "qpos.npy", qpos)
            render_preview(mj, model, data, qpos, official, recovered, caption, sample / "preview.mp4")
            (sample / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        for sample_id in clips:
            destination = args.output / sample_id
            destination.mkdir(exist_ok=True)
            for artifact in (stage / sample_id).iterdir():
                artifact.replace(destination / artifact.name)
            print(f"{sample_id} -> {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index", type=Path, default=HERE / ".cache" / "humanml3d" / "index.csv",
        help=f"Official index.csv from {HML_COMMIT} (default: .cache/humanml3d/index.csv)",
    )
    parser.add_argument("--humanml", type=Path, default=DATA / "HumanML3D")
    parser.add_argument("--amass", type=Path, default=DATA / "AMASS" / "raw")
    parser.add_argument("--output", type=Path, default=DATA / "HumanML3D-G1" / "pilot")
    parser.add_argument("--smplh-model", type=Path, help="AMASS Extended SMPL+H male/model.npz")
    parser.add_argument("--samples", nargs="+", default=SAMPLE_IDS, metavar="ID")
    parser.add_argument("--refine-feet", default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument("--floor-z", type=float, help="Only set for clips with a known flat floor")
    parser.add_argument("--check-only", action="store_true", help="Check the selected inputs without running GMR")
    args = parser.parse_args()
    index_hash, clips = load_inputs(args.index, args.humanml, args.amass, args.samples)
    if args.check_only:
        print(json.dumps({
            "humanml3d_commit": HML_COMMIT,
            "index_sha256": index_hash,
            "samples": [clip[-1] for clip in clips.values()],
        }, indent=2))
        return
    try:
        run(args, index_hash, clips)
    except FileNotFoundError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
