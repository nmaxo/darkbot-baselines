# darkbot-baselines

Self-contained WebSocket + `msgpack` baseline servers for [`DarkbotManipulation/darkbot_manipulation`](https://github.com/DarkbotManipulation/darkbot_manipulation).
Zero hardcoded paths, zero external repo checkouts required.

## Quick start

```bash
git clone https://github.com/nmaxo/darkbot-baselines.git
cd darkbot-baselines
./download_weights.sh   # fetches iDP3 + GraspGenX checkpoints from GitHub Release v0.1
```

### 1. iDP3 Diffusion Policy server (`:8010`)
```bash
python3 -m venv .venv_idp3 && source .venv_idp3/bin/activate
pip install -r idp3_server/requirements.txt
python idp3_server/server.py --port 8010 --device cuda
```

### 2. GraspGenX `RemoteGraspModel` server (`:8020`, CPU-only, 0 MB VRAM)
```bash
python3 -m venv .venv_ggx && source .venv_ggx/bin/activate
pip install -r graspgenx_server/requirements.txt
python graspgenx_server/server.py --port 8020 --front-deg 35
```
Connect from `darkbot_manipulation` via `models.yaml` (`remote_grasp_models.graspgenx.url: ws://127.0.0.1:8020`) and `warehouse_isaac.yaml` (`grasp_strategies: [graspgenx]`).
