"""Self-contained WebSocket + msgpack policy server for iDP3 (Improved 3D Diffusion Policy)."""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import msgpack
import numpy as np
try:
    from websockets.asyncio.server import serve
except ImportError:
    from websockets import serve  # websockets < 13

from pick.kinematics import Chain, rotation, six
from pick.learning.inference import Policy
from pick.vision import cloud as build_vision_cloud

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

JOINT_ORDER = [
    "astribot_torso_joint_1", "astribot_torso_joint_2", "astribot_torso_joint_3", "astribot_torso_joint_4",
    "astribot_arm_left_joint_1", "astribot_arm_left_joint_2", "astribot_arm_left_joint_3",
    "astribot_arm_left_joint_4", "astribot_arm_left_joint_5", "astribot_arm_left_joint_6", "astribot_arm_left_joint_7",
    "astribot_head_joint_1", "astribot_head_joint_2",
    "astribot_arm_right_joint_1", "astribot_arm_right_joint_2", "astribot_arm_right_joint_3",
    "astribot_arm_right_joint_4", "astribot_arm_right_joint_5", "astribot_arm_right_joint_6", "astribot_arm_right_joint_7",
]


def decode_arr(d: dict) -> np.ndarray:
    return np.frombuffer(d["data"], dtype=np.dtype(d["dtype"])).reshape(d["shape"])


class Session:
    def __init__(self, policy: Policy, chain: Chain, seed: int = 42):
        self.policy = policy
        self.chain = chain
        self.seed = seed
        self.history_clouds: list[np.ndarray] = []
        self.history_states: list[np.ndarray] = []
        self.goal_tcp: np.ndarray | None = None
        self.step = 0

    def reset(self) -> None:
        self.history_clouds.clear()
        self.history_states.clear()
        self.goal_tcp = None
        self.step = 0
        self.policy.generator.manual_seed(self.seed)

    def infer(self, obs: dict) -> np.ndarray:
        names = obs["observation.joint_names"]
        raw_q = decode_arr(obs["observation.state"]).astype(np.float64)
        by_name = dict(zip(names, raw_q))
        q20 = np.array([by_name[n] for n in JOINT_ORDER], dtype=np.float64)
        l1 = by_name.get("astribot_gripper_left_joint_L1", 0.0)
        opening = float(0.09 * np.clip(1.0 - l1 / 1.0, 0.0, 1.0))

        tcp = self.chain.fk(q20)
        if self.goal_tcp is None:
            self.goal_tcp = tcp.copy()
        st = np.r_[tcp[:3, 3], six(tcp[:3, :3]), opening, q20].astype(np.float32)

        d_head = decode_arr(obs["depth_head"])
        m_head = (decode_arr(obs["labels_head"]) > 0).astype(np.uint8)
        d_wrist = decode_arr(obs["depth_left_wrist"])
        m_wrist = (decode_arr(obs["labels_left_wrist"]) > 0).astype(np.uint8)
        K_head = np.asarray(obs["K_head"], dtype=np.float32)
        K_wrist = np.asarray(obs["K_left_wrist"], dtype=np.float32)
        T_head = np.asarray(obs["base_T_head"], dtype=np.float32)
        T_wrist = np.asarray(obs["base_T_left_wrist"], dtype=np.float32)

        cloud = build_vision_cloud(
            np.stack([d_head, d_wrist]),
            np.stack([m_head, m_wrist]),
            np.stack([K_head, K_wrist]),
            np.stack([T_head, T_wrist]),
            seed=100 + self.step,
        )
        self.step += 1

        self.history_clouds.append(cloud)
        self.history_states.append(st)
        prev_c = self.history_clouds[-2] if len(self.history_clouds) > 1 else cloud
        prev_s = self.history_states[-2] if len(self.history_states) > 1 else st

        raw_chunk = self.policy.predict(np.stack([prev_c, cloud]), np.stack([prev_s, st]))[:8]
        q_cur = q20.copy()
        out = []
        for a in raw_chunk:
            self.goal_tcp[:3, 3] += np.clip(a[:3], -0.04, 0.04)
            delta_r = rotation(a[3:9])
            self.goal_tcp[:3, :3] = delta_r @ self.goal_tcp[:3, :3]
            q_cur = self.chain.solve(q_cur, self.goal_tcp)
            open_cmd = float(0.09 * np.clip(1.0 - a[9], 0.0, 1.0))
            out.append(np.r_[q_cur, open_cmd])
        return np.asarray(out, dtype=np.float64)


async def run_server(args: argparse.Namespace) -> None:
    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}. Run ./download_weights.sh first."
        )
    chain = Chain(str(args.urdf), JOINT_ORDER[:11])
    policy = Policy(str(args.checkpoint), device=args.device, seed=args.seed)
    logging.info("iDP3 loaded from %s on %s", args.checkpoint, args.device)

    async def handler(ws):
        sess = Session(policy, chain, seed=args.seed)
        async for raw in ws:
            req = msgpack.unpackb(raw, raw=False)
            if req.get("method") == "reset":
                sess.reset()
                await ws.send(msgpack.packb({"ok": True}, use_bin_type=True))
            else:
                actions = sess.infer(req["observation"])
                await ws.send(msgpack.packb({"actions": actions.tolist()}, use_bin_type=True))

    async with serve(handler, args.host, args.port, max_size=None, compression=None):
        logging.info("iDP3 WebSocket server listening on ws://%s:%d", args.host, args.port)
        await asyncio.Future()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "weights/latest.pt")
    p.add_argument("--urdf", type=Path, default=ROOT / "assets/astribot_whole_body_with_gripper_vendor.urdf")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8010)
    asyncio.run(run_server(p.parse_args()))


if __name__ == "__main__":
    main()
