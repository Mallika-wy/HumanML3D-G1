"""Dataset-independent contact refinement for the GMR Unitree G1."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.optimize import Bounds, minimize


CLEARANCE = 0.0001


class SolePoints:
    """Track rear/front collision sphere pairs for each foot."""

    def __init__(self, mj, model, data):
        self.mj, self.model, self.data = mj, model, data
        self.bodies = np.repeat([model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")], 2)
        regions = []
        for region, body in enumerate(self.bodies):
            ids = np.flatnonzero(
                (model.geom_bodyid == body) & (model.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
            )
            pair = ids[(model.geom_pos[ids, 0] > 0) == bool(region % 2)]
            if len(pair) != 2:
                raise ValueError("Expected two GMR G1 contact spheres per sole region")
            regions.append(pair)
        self.geom_ids = np.stack(regions)
        self.radii = model.geom_size[self.geom_ids, 0].mean(axis=1)
        self.meshes = []
        for foot in self.bodies[::2]:
            (geom,) = np.flatnonzero((model.geom_bodyid == foot) & (model.geom_type == mj.mjtGeom.mjGEOM_MESH))
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            self.meshes.append((geom, model.mesh_vert[start:start + model.mesh_vertnum[mesh]]))

    def set_pose(self, pose):
        self.data.qpos[:] = pose
        self.mj.mj_forward(self.model, self.data)
        points = self.data.geom_xpos[self.geom_ids].mean(axis=1)
        points[:, 2] -= self.radii
        return points

    def measure(self, qpos):
        spheres = self.geom_ids.reshape(2, 4)
        points, markers, meshes = [], [], []
        for pose in qpos:
            points.append(self.set_pose(pose))
            markers.append((self.data.geom_xpos[spheres, 2] - self.model.geom_size[spheres, 0]).min(axis=1))
            meshes.append([
                np.min(vertices @ self.data.geom_xmat[geom].reshape(3, 3)[2]) + self.data.geom_xpos[geom, 2]
                for geom, vertices in self.meshes
            ])
        return np.array(points), np.array(markers), np.array(meshes)


def infer_contacts(points, fps):
    velocity = np.gradient(points, 1 / fps, axis=0)
    height = points[..., 2]
    local_low = minimum_filter1d(height, 2 * max(1, round(0.15 * fps)) + 1, axis=0)
    return (np.linalg.norm(velocity, axis=2) <= 0.20) & (height <= local_low + 0.035)


def contact_metrics(points, contacts, fps, surfaces):
    adjacent = contacts[:-1] & contacts[1:]
    speed = np.diff(points, axis=0)[adjacent] * fps
    measured = contacts & np.isfinite(surfaces)
    return {
        "contact_interval_count": int(adjacent.sum()),
        "horizontal_speed_rms_m_s": float(np.sqrt(np.square(speed[:, :2]).sum(axis=1).mean())) if speed.size else None,
        "vertical_speed_rms_m_s": float(np.sqrt(np.square(speed[:, 2]).mean())) if speed.size else None,
        "surface_height_error_rms_m": (
            float(np.sqrt(np.square((points[..., 2] - surfaces)[measured]).mean())) if measured.any() else None
        ),
    }


def refine_feet(sole, initial, contacts, initial_points, surfaces, fps):
    qpos = initial.copy()
    desired = initial_points.copy()
    for region, mask in enumerate(contacts.T):
        boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        for start, end in boundaries.reshape(-1, 2):
            stance = initial_points[start:end, region]
            anchor = np.median(stance, axis=0)
            correction = anchor - stance
            scale = np.maximum(1, np.linalg.norm(correction, axis=1, keepdims=True) / 0.04)
            desired[start:end, region] += correction / scale
    known = np.isfinite(surfaces)
    desired[..., 2][known] = surfaces[known] + 0.002
    model = sole.model
    leg_joints = [
        j for j in range(model.njnt)
        if any(model.joint(j).name.startswith(f"{side}_{part}_") for side in ("left", "right")
               for part in ("hip", "knee", "ankle"))
    ]
    if len(leg_joints) != 12:
        raise ValueError("Expected the 12 Unitree G1 leg joints")
    columns = model.jnt_qposadr[leg_joints]
    dofs = model.jnt_dofadr[leg_joints]
    lo = np.maximum(model.jnt_range[leg_joints, 0], initial[:, columns] - 0.25)
    hi = np.minimum(model.jnt_range[leg_joints, 1], initial[:, columns] + 0.25)
    if np.any(lo > hi):
        raise ValueError("Initial G1 leg pose is too far outside the joint limits")
    axis_weight = np.array([0.7, 0.7, 1.0])[:, None]
    jacobian = np.empty((3, model.nv))
    damping = 0.12 ** 2
    identity = np.eye(len(columns))
    for _ in range(6):
        update = np.zeros((len(qpos), len(columns)))
        for frame in np.flatnonzero(contacts.any(axis=1)):
            points = sole.set_pose(qpos[frame])
            blocks, errors = [], []
            for region in np.flatnonzero(contacts[frame]):
                sole.mj.mj_jac(model, sole.data, jacobian, None, points[region], int(sole.bodies[region]))
                blocks.append(axis_weight * jacobian[:, dofs])
                errors.append(axis_weight[:, 0] * (desired[frame, region] - points[region]))
            j = np.vstack(blocks)
            bias = initial[frame, columns] - qpos[frame, columns]
            update[frame] = np.linalg.solve(j.T @ j + damping * identity, j.T @ np.concatenate(errors) + damping * bias)
        update = gaussian_filter1d(np.clip(update, -0.06, 0.06), 0.04 * fps, axis=0)
        update[~contacts.any(axis=1)] = 0
        qpos[:, columns] = np.clip(qpos[:, columns] + update, lo, hi)
    return qpos


def ground_root(qpos, markers, meshes, contacts, fps, floor_z):
    support = contacts.reshape(-1, 2, 2).any(axis=2)
    bound = np.minimum(markers, meshes).min(axis=1) - floor_z - CLEARANCE
    support_z = np.min(np.where(support, meshes, np.inf), axis=1)
    target = np.where(support.any(axis=1), support_z - floor_z - CLEARANCE, 0.0)
    weight = (2 * (fps / 20) ** 2) ** 2

    def loss(shift):
        diff = shift - target
        curvature = np.diff(shift, n=2)
        gradient = diff.copy()
        gradient[:-2] += weight * curvature
        gradient[1:-1] -= 2 * weight * curvature
        gradient[2:] += weight * curvature
        return 0.5 * (diff @ diff + weight * (curvature @ curvature)), gradient

    fit = minimize(
        loss, np.minimum(target, bound), jac=True, method="L-BFGS-B", bounds=Bounds(-np.inf, bound),
        options={"ftol": 1e-15, "gtol": 1e-8, "maxiter": 2000},
    )
    if not fit.success:
        raise RuntimeError(f"G1 ground alignment failed: {fit.message}")
    result = qpos.copy()
    result[:, 2] -= fit.x
    return result


def ground_metrics(meshes, contacts, floor_z):
    support = contacts.reshape(-1, 2, 2).any(axis=2)
    height = meshes - floor_z
    clearance = np.min(np.where(support, height, np.inf), axis=1)[support.any(axis=1)]
    return {
        "min_mesh_z_m": float(height.min()),
        "median_support_clearance_m": float(np.median(clearance)) if clearance.size else None,
        "p95_support_clearance_m": float(np.quantile(clearance, 0.95)) if clearance.size else None,
        "p95_flagged_foot_clearance_m": float(np.quantile(height[support], 0.95)) if clearance.size else None,
    }


def refine_motion(model, qpos, fps, contacts=None, *, surface_heights=None, floor_z=None,
                  optimize_legs=True, contact_transition_seconds=0.0):
    """Return refined float32 qpos and diagnostics, independent of the input storage format.

    qpos is (T, 36), Z-up in metres and wxyz. Contacts and world-space surface
    heights, when supplied, are (T, 4) in L heel, L toe, R heel, R toe order.
    NaN surface heights use the local stance anchor. An explicit floor_z enables
    flat-floor root alignment. Otherwise root height is preserved.
    """
    import mujoco as mj

    qpos = np.asarray(qpos, dtype=np.float64)
    if (model.nq, model.nv, model.njnt) != (36, 35, 30) or (
        model.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
        or not np.all(model.jnt_type[1:] == mj.mjtJoint.mjJNT_HINGE)
    ):
        raise ValueError("Expected a free-root 29 DoF G1 MJCF")
    if (
        qpos.ndim != 2 or qpos.shape[1] != 36 or len(qpos) < 2 or not np.isfinite(qpos).all()
        or not np.allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1, atol=1e-4)
        or not np.isfinite(fps) or fps <= 0
    ):
        raise ValueError("Expected finite qpos[T,36] with unit root quaternions, at least two frames and positive fps")
    sole = SolePoints(mj, model, mj.MjData(model))
    original_points, markers_before, meshes_before = sole.measure(qpos)
    inferred = contacts is None
    if inferred:
        contacts = infer_contacts(original_points, fps)
        if floor_z is not None:
            contacts &= original_points[..., 2] <= floor_z + 0.08
    else:
        contacts = np.asarray(contacts)
        if contacts.shape != (len(qpos), 4) or not np.isin(contacts, [0, 1]).all():
            raise ValueError("Expected binary foot contacts[T,4]")
        contacts = contacts.astype(bool)
    if floor_z is not None and (not np.isfinite(floor_z) or surface_heights is not None):
        raise ValueError("Provide either a finite flat floor or region surface heights")
    surfaces = np.full(contacts.shape, np.nan if floor_z is None else floor_z)
    if surface_heights is not None:
        surfaces = np.asarray(surface_heights, dtype=np.float64)
        if surfaces.shape != contacts.shape or np.isinf(surfaces).any():
            raise ValueError("Expected finite surface heights or NaN in an array of shape [T,4]")
    stable = contacts.copy()
    for mask in stable.T:
        boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        for start, end in boundaries.reshape(-1, 2):
            if end - start < max(2, int(np.ceil(0.15 * fps))):
                mask[start:end] = False
    grounded = qpos
    if floor_z is not None:
        grounded = ground_root(qpos, markers_before, meshes_before, contacts, fps, floor_z)
    grounded_points, _, grounded_meshes = sole.measure(grounded)
    candidate = grounded
    if optimize_legs and stable.any():
        candidate = refine_feet(sole, grounded, stable, grounded_points, surfaces, fps)
        if contact_transition_seconds > 0:
            # Blend the IK edit across stance boundaries before measuring the final contacts.
            correction = gaussian_filter1d(candidate[:, 7:] - grounded[:, 7:],
                                          contact_transition_seconds * fps, axis=0)
            limits = model.jnt_range[np.argsort(model.jnt_qposadr)[1:]]
            candidate[:, 7:] = np.clip(grounded[:, 7:] + correction, limits[:, 0], limits[:, 1])
        if floor_z is not None:
            _, markers, meshes = sole.measure(candidate)
            candidate = ground_root(candidate, markers, meshes, contacts, fps, floor_z)
    result = candidate.astype(np.float32)
    points, markers, meshes = sole.measure(result)
    if floor_z is not None and min(markers.min(), meshes.min()) < floor_z - 1e-6:
        raise ValueError("Grounded foot intersects the supplied flat floor")
    report = {
        "sole_marker_min_z_m_left_right": markers.min(axis=0).tolist(),
        "foot_refinement": {
            "enabled": bool(optimize_legs),
            "contacts": "inferred" if inferred else "provided",
            "surface": "flat_floor" if floor_z is not None else (
                "per_region_heights" if surface_heights is not None else "local_stance_anchors"
            ),
            "stable_contact_frames": int(stable.any(axis=1).sum()),
            "root_only": contact_metrics(grounded_points, stable, fps, surfaces),
            "final": contact_metrics(points, stable, fps, surfaces),
            "max_leg_angle_edit_rad": float(np.abs(result[:, 7:] - grounded[:, 7:]).max()),
        },
    }
    if floor_z is not None:
        report["ground_alignment"] = {
            "method": "G1 sole mesh FK with smoothed root Z correction on a supplied flat floor",
            "floor_z_m": float(floor_z),
            "support_frame_count": int(contacts.any(axis=1).sum()),
            "root_z_offset_range_m": [float(np.min(result[:, 2] - qpos[:, 2])), float(np.max(result[:, 2] - qpos[:, 2]))],
            "before": ground_metrics(meshes_before, contacts, floor_z),
            "root_only": ground_metrics(grounded_meshes, contacts, floor_z),
            "after": ground_metrics(meshes, contacts, floor_z),
        }
    return result, report


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    import mujoco

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qpos", type=Path)
    parser.add_argument("--mjcf", required=True, type=Path)
    parser.add_argument("--fps", required=True, type=float)
    parser.add_argument("--contacts", type=Path)
    parser.add_argument("--surface-heights", type=Path)
    parser.add_argument("--floor-z", type=float)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.qpos.resolve() == args.output.resolve() or args.output.suffix != ".npy":
        parser.error("Use a different .npy file for --output")
    model = mujoco.MjModel.from_xml_path(str(args.mjcf.resolve()))
    output, report = refine_motion(
        model, np.load(args.qpos), args.fps, np.load(args.contacts) if args.contacts else None,
        surface_heights=np.load(args.surface_heights) if args.surface_heights else None, floor_z=args.floor_z,
    )
    np.save(args.output, output)
    print(json.dumps(report, indent=2, allow_nan=False))
