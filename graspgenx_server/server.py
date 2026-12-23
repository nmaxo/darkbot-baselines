"""Self-contained WebSocket + msgpack RemoteGraspModel server for GraspGenX (CPU)."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("GRASPGENX_GRIPPER_CFG_DIR", str(ROOT))
os.environ.setdefault("GRASPGENX_CHECKPOINT_DIR", str(ROOT / "weights"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("GRASPGENX_GPU_OBB", "0")
sys.path.insert(0, str(ROOT))

import msgpack
import numpy as np
import torch
from websockets.asyncio.server import serve

from graspgenx.grasp_server import GraspGen, GraspGenXSampler
from graspgenx.utils.checkpoint_io import load_model_cfg
from graspgenx.x_grippers import make_sweep_volume_gripper_info

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def load_sampler(root: Path) -> tuple[GraspGenXSampler, np.ndarray]:
    os.chdir(root)
    gen_dir = root / "weights/release/gen"
    dis_dir = root / "weights/release/dis"
    if not any(gen_dir.glob("*.pth")) or not any(dis_dir.glob("*.pth")):
        raise FileNotFoundError(
            f"GraspGenX weights missing in {root / weights/release}. Run ./download_weights.sh first."
        )
    gripper_data = json.loads((root / "gripper.json").read_text())
    tf = np.asarray(gripper_data["gripper_T_eef"], dtype=np.float64)
    cfg = load_model_cfg(str(gen_dir), str(dis_dir))
    model = GraspGen.from_config(cfg.diffusion, cfg.discriminator)
    model.load_state_dict(cfg.eval.gen_checkpoint, cfg.eval.dis_checkpoint)
    model.eval()
    info = make_sweep_volume_gripper_info(**gripper_data["sweep"])
    return GraspGenXSampler(cfg, gripper_info=info, model=model), tf


def sample_grasps(
    pc: np.ndarray,
    sampler: GraspGenXSampler,
    tf: np.ndarray,
    n: int,
    seed: int,
    front_deg: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    raw, confidence = sampler.run_inference_batch(
        [pc], sampler, num_grasps=n, topk_num_grasps=n, remove_outliers=True
    )[0]
    scores = confidence.numpy()
    order = np.argsort(-scores, kind="stable")
    poses = raw.numpy()[order] @ tf
    scores = scores[order]
    flip = poses[:, 2, 2] < 0
    poses[flip, :3, 0] *= -1
    poses[flip, :3, 2] *= -1
    if front_deg is not None:
        keep = -poses[:, 0, 1] >= np.cos(np.deg2rad(front_deg))
        if keep.any():
            poses, scores = poses[keep], scores[keep]
    return poses, scores


def decode_arr(d: dict) -> np.ndarray:
    return np.frombuffer(d["data"], dtype=np.dtype(d["dtype"])).reshape(d["shape"])


def encode_arr(arr: np.ndarray) -> dict:
    c = np.ascontiguousarray(arr)
    return {"dtype": str(c.dtype), "shape": list(c.shape), "data": c.tobytes()}


async def run_server(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    t0 = time.monotonic()
    sampler, tf = load_sampler(ROOT)
    logging.info("GraspGenX CPU sampler ready in %.2fs", time.monotonic() - t0)

    async def handler(ws):
        async for raw in ws:
            req = msgpack.unpackb(raw, raw=False)
            try:
                t_start = time.monotonic()
                pts = decode_arr(req["inputs"]["object_pcd"]).astype(np.float32)
                poses, scores = sample_grasps(
                    pts, sampler, tf, n=args.num_grasps, seed=args.seed, front_deg=args.front_deg
                )
                dt = time.monotonic() - t_start
                logging.info(
                    "GraspGenX: pts=%d -> %d grasps in %.2fs (top1=%.3f)",
                    len(pts), len(scores), dt, float(scores[0]) if len(scores) else 0.0,
                )
                reply = {"grasps": encode_arr(poses.astype(np.float64)), "scores": scores.tolist()}
            except Exception as exc:
                logging.exception("GraspGenX inference failed")
                reply = {"error": str(exc)}
            await ws.send(msgpack.packb(reply, use_bin_type=True))

    async with serve(handler, args.host, args.port, max_size=None, compression=None):
        logging.info("GraspGenX WebSocket server listening on ws://%s:%d", args.host, args.port)
        await asyncio.Future()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8020)
    p.add_argument("--num-grasps", type=int, default=200)
    p.add_argument("--seed", type=int, default=12026)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--front-deg", type=float, default=None, help="Optional frontal approach filter (e.g. 35)")
    asyncio.run(run_server(p.parse_args()))


if __name__ == "__main__":
    main()
