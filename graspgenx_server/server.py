import asyncio
import logging
import os
import sys
import time
from pathlib import Path

GGX_DIR = Path("/home/maksim/darkbot-grasp-eval/ggx")
os.chdir(GGX_DIR)
sys.path.insert(0, str(GGX_DIR))
sys.path.insert(0, str(GGX_DIR / "repo"))
os.environ["GRASPGENX_GRIPPER_CFG_DIR"] = str(GGX_DIR)
os.environ["GRASPGENX_CHECKPOINT_DIR"] = str(GGX_DIR / "weights")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["GRASPGENX_GPU_OBB"] = "0"

import msgpack
import numpy as np
import torch
from websockets.asyncio.server import serve

from infer import sample, setup

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

t0 = time.monotonic()
sampler, tf = setup()
logging.info("GraspGenX CPU sampler ready in %.2fs", time.monotonic() - t0)


def decode_arr(d):
    return np.frombuffer(d["data"], dtype=np.dtype(d["dtype"])).reshape(d["shape"])


def encode_arr(arr: np.ndarray) -> dict:
    c = np.ascontiguousarray(arr)
    return {"dtype": str(c.dtype), "shape": list(c.shape), "data": c.tobytes()}


async def handler(ws):
    async for raw in ws:
        req = msgpack.unpackb(raw, raw=False)
        try:
            t_start = time.monotonic()
            pts = decode_arr(req["inputs"]["object_pcd"]).astype(np.float32)
            poses, scores, _ = sample(pts, sampler, tf, n=200, seed=12026)
            dt = time.monotonic() - t_start
            logging.info(
                "GraspGenX: pts=%d -> %d grasps in %.2fs (top1=%.3f, top5=%.3f)",
                len(pts), len(scores), dt, float(scores[0]) if len(scores) else 0.0,
                float(scores[min(4, len(scores) - 1)]) if len(scores) else 0.0,
            )
            reply = {"grasps": encode_arr(poses.astype(np.float64)), "scores": scores.tolist()}
        except Exception as exc:
            logging.exception("GraspGenX error")
            reply = {"error": str(exc)}
        await ws.send(msgpack.packb(reply, use_bin_type=True))


async def main():
    async with serve(handler, "127.0.0.1", 8020, max_size=None, compression=None):
        logging.info("GraspGenX WebSocket server listening on ws://127.0.0.1:8020")
        await asyncio.Future()


asyncio.run(main())
