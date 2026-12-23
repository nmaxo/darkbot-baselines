"""Isaac RGB-D observations and iDP3 point clouds. Optical axes right, down, forward."""

import numpy as np


def configure(fixture, scale=0.5):
    """Call once, before build_scene. Capture after each rendered physics step."""
    cfg = fixture["simulation"]
    cfg["render_every"] = round(0.1 / cfg["physics_dt"])
    for camera in fixture["cameras"].values():
        for dim, f, c in [("width", "fx", "cx"), ("height", "fy", "cy")]:
            size = round(camera[dim] * scale)
            if size < 1:
                raise ValueError("Invalid scaled camera size")
            ratio = size / camera[dim]
            camera[f] *= ratio
            camera[c] *= ratio
            camera[dim] = size


def calibration(fixture, bodies):
    from ..kinematics import pose

    K, transforms = [], []
    for c in fixture["cameras"].values():
        p = bodies[c["parent_link"]]
        T = pose(p) @ pose(c["position_m"] + c["orientation_wxyz"])
        transforms.append(T.astype(np.float32))
        K.append([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    return np.array(K, np.float32), np.stack(transforms)


def cloud(depth, mask, K, world_T_camera, *, seed=0, noise_mm=0):
    """Fuse calibrated views into the first optical frame and sample without using labels."""
    if (
        depth.shape != mask.shape
        or len(K) != len(depth)
        or len(world_T_camera) != len(depth)
    ):
        raise ValueError("RGB-D calibration and mask shapes do not match")
    rng = np.random.default_rng(seed)
    primary_T_world = np.linalg.inv(world_T_camera[0])
    points = []
    for z, m, k, T in zip(depth, mask, K, world_T_camera, strict=True):
        idx = np.flatnonzero(np.isfinite(z) & (z > 0) & (z <= 2))
        if len(idx) > 16384:
            idx = rng.choice(idx, 16384, replace=False)
        y, x = np.divmod(idx, z.shape[1])
        d = z.ravel()[idx].astype(np.float32)
        if noise_mm:
            d += rng.normal(0, 0.001 * noise_mm, len(d))
            d = d.clip(0.001)
        # RTX samples at pixel centres relative to the upper-left image boundary.
        xyz = (
            np.column_stack(
                (
                    (x + 0.5 - k[0, 2]) / k[0, 0],
                    (y + 0.5 - k[1, 2]) / k[1, 1],
                    np.ones_like(x),
                )
            ).astype("f4")
            * d[:, None]
        )
        A = primary_T_world @ T
        points.append(np.column_stack((xyz @ A[:3, :3].T + A[:3, 3], m.ravel()[idx])))
    p = np.concatenate(points)
    if not len(p) or not np.isfinite(p).all():
        raise ValueError("No valid depth cloud")
    # Keep one observed sample per 5 mm cell, never average across instance boundaries.
    cells = np.floor(p[:, :3] * 200).astype(np.int64)
    keys = (cells[:, 0] * 8192 + cells[:, 1]) * 8192 + cells[:, 2]
    _, first = np.unique(keys, return_index=True)
    if len(first) < 4096:
        first = np.concatenate([first, rng.choice(first, 4096 - len(first))])
    return p[rng.choice(first, 4096, replace=False)].astype("f4", copy=False)


def capture(scene, fixture, seed=0, noise_mm=0):
    """Read both current Isaac annotators, matching ROS ground-truth instance semantics."""
    from darkbot_simulation.labels import target_instance_mask

    robot = scene["robot"]
    bodies = dict(
        zip(
            robot.body_names,
            robot.data.body_link_state_w[0, :, :7].cpu().numpy(),
            strict=True,
        )
    )
    K, transforms = calibration(fixture, bodies)
    rgb, depth, mask = [], [], []
    for name in fixture["cameras"]:
        data = scene[name].data
        output = data.output
        labels = output["instance_segmentation_fast"][0, ..., 0].cpu().numpy()
        mapping = data.info[0]["instance_segmentation_fast"]["idToLabels"]
        mask.append(target_instance_mask(labels, mapping))
        rgb.append(output["rgb"][0, :, :, :3].cpu().numpy())
        depth.append(output["distance_to_image_plane"][0, ..., 0].cpu().numpy())
    frame = {
        "depth": np.stack(depth),
        "mask": np.stack(mask).astype("u1"),
        "K": K,
        "world_T_camera": transforms,
    }
    return dict(
        **frame,
        point_cloud=cloud(**frame, seed=seed, noise_mm=noise_mm),
        rgb=np.stack(rgb),
        cloud_seed=np.int64(seed),
        noise_mm=np.float64(noise_mm),
    )
