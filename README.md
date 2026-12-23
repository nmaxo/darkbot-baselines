# darkbot-baselines

Lightweight OpenPI-style WebSocket + `msgpack` servers connecting external research models to [`DarkbotManipulation/darkbot_manipulation`](https://github.com/DarkbotManipulation/darkbot_manipulation) without adding heavy ML dependencies to the platform repo.

## Servers

### 1. `idp3_server/server.py` (Continuous control policy, port `8010`)
- Wraps an **iDP3 (Improved 3D Diffusion Policy)** checkpoint from `darkbot-grasp-eval`.
- Fuses calibrated `head` + `left_wrist` depth & masks into the `head` optical frame via `pick.vision.cloud`.
- Maps predicted 10D delta-TCP + gripper actions to 21D joint + gripper targets using `pick.kinematics.Chain`.
- Run with `python -m manipulation.policy_runner --policy-ws ws://127.0.0.1:8010 ...`

### 2. `graspgenx_server/server.py` (`RemoteGraspModel`, port `8020`)
- Wraps **GraspGenX** CPU sampler (`sweep_volume_v2`, 0 MB VRAM).
- Implements the `RemoteGraspModel` WebSocket + `msgpack` contract (`object_pcd` in `base_link` → `grasps` `(K, 4, 4)` + `scores`).
- Enable in `models.yaml` (`remote_grasp_models.graspgenx`) and `warehouse_isaac.yaml` (`grasp_strategies: [graspgenx]`) with zero edits to `darkbot_manipulation` core.

## Note on weights & environments
Model weights and upstream repos (`darkbot-grasp-eval`, `GraspGenX`) are **not** stored in this repository. Adjust paths (`CKPT`, `URDF`, `GGX_DIR`) at the top of each `server.py` to match your local setup.
