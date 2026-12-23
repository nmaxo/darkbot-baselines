"""Fixed-base differential IK in the vendor URDF, metres and radians."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation as R


def T(xyz, rotation=None):
    a = np.eye(4)
    a[:3, 3] = xyz
    if rotation is not None:
        a[:3, :3] = rotation
    return a


def pose(v):
    return T(v[:3], R.from_quat(np.roll(v[3:7], -1)).as_matrix())


def six(rot):
    return rot[:, :2].T.flatten()


def rotation(v):
    a, b = v.reshape(2, 3)
    x = a / np.linalg.norm(a)
    z = np.cross(x, b)
    z /= np.linalg.norm(z)
    return np.stack((x, np.cross(z, x), z), axis=1)


class Chain:
    def __init__(self, path, names):
        joints = {
            j.find("child").get("link"): j for j in ET.parse(path).findall("joint")
        }
        stack = []
        link = "astribot_arm_left_end_effector"
        while link != "astribot_torso_base":
            j = joints[link]
            stack.append(j)
            link = j.find("parent").get("link")
        parts = []
        limits = []
        current = np.eye(4)
        for j in reversed(stack):
            o = j.find("origin")
            current = current @ T(
                np.fromstring(o.get("xyz"), sep=" "),
                R.from_euler("xyz", np.fromstring(o.get("rpy"), sep=" ")).as_matrix(),
            )
            if j.get("type") == "fixed":
                continue
            assert (
                j.get("name") == names[len(parts)]
                and j.find("axis").get("xyz") == "0 0 1"
            )
            limits.append(
                [float(j.find("limit").get(k)) for k in ("lower", "upper", "velocity")]
            )
            parts.append(current)
            current = np.eye(4)
        self.origins = np.array(parts)
        self.tip = current
        self.lo, self.hi, self.speed = np.array(limits).T

    def fk(self, q, jac=False):
        z = self.origins.copy()
        z[:, :3, :3] = z[:, :3, :3] @ R.from_euler("z", q[:11, None]).as_matrix()
        for i in range(1, len(z)):
            z[i] = z[i - 1] @ z[i]
        end = z[-1] @ self.tip
        if not jac:
            return end
        axes = z[:, :3, 2]
        return end, np.column_stack((np.cross(axes, end[:3, 3] - z[:, :3, 3]), axes)).T

    def solve(self, q, goal, steps=12):
        q = q.copy()
        weights = np.r_[np.full(4, 0.18), np.ones(7)]
        for _ in range(steps):
            actual, j = self.fk(q, True)
            e = np.r_[
                goal[:3, 3] - actual[:3, 3],
                R.from_matrix(goal[:3, :3] @ actual[:3, :3].T).as_rotvec(),
            ]
            if np.linalg.norm(e) < 0.00015:
                break
            w = weights.copy()
            for _ in range(3):
                jt = (j * w).T
                dq = jt @ np.linalg.solve(j @ jt + 0.0002 * np.eye(6), e)
                blocked = ((q[:11] <= self.lo + 0.001) & (dq < 0)) | (
                    (q[:11] >= self.hi - 0.001) & (dq > 0)
                )
                if not (blocked & (w > 0)).any():
                    break
                w[blocked] = 0
            q[:11] = np.clip(q[:11] + np.clip(dq, -0.12, 0.12), self.lo, self.hi)
        return q
