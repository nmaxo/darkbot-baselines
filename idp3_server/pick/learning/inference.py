"""Sim-only receding-horizon inference in base-frame units."""

import numpy as np
import torch
from diffusers import DDIMScheduler
from torch import nn
from torch.nn import functional as F

from .networks import ConditionalUnet1D, MultiStagePointNetEncoder, PointNetEncoderXYZ

VARIANTS = ("idp3", "idp3_nomask", "dp3_1024", "dp3_4096", "bc")
HORIZON = 16


class Model(nn.Module):
    def __init__(self, variant, width, noise_steps, fused=False):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown policy {variant}")
        self.fused = fused and variant.startswith("idp3")
        self.variant = variant
        self.channels = 3 if variant == "idp3_nomask" else 4
        self.stride = 4 if variant == "dp3_1024" else 1
        self.state_mlp = nn.Sequential(nn.Linear(30, 64), nn.ReLU(), nn.Linear(64, 64))
        if variant.startswith("idp3"):
            self.extractor = MultiStagePointNetEncoder(self.channels)
            cond_dim = 2 * (128 + 64)
        else:
            self.extractor = PointNetEncoderXYZ(self.channels)
            cond_dim = 2 * (64 + 64)
        if variant == "bc":
            self.head = nn.Sequential(
                nn.Linear(cond_dim, 256), nn.ReLU(), nn.Linear(256, HORIZON * 10)
            )
        else:
            self.head = ConditionalUnet1D(cond_dim, width)
            self.scheduler = DDIMScheduler(
                num_train_timesteps=noise_steps,
                beta_schedule="squaredcos_cap_v2",
                prediction_type="sample",
            )
            self.scheduler.set_timesteps(10)
        self.register_buffer("center", torch.zeros(10))
        self.register_buffer("radius", torch.ones(10))

    @torch.no_grad()
    def fit(self, actions):
        low, high = torch.aminmax(actions, dim=0)
        self.center.copy_((low + high) / 2)
        self.radius.copy_((high - low) / 2)

    def condition(self, points, states):
        x = points.flatten(0, 1)[:, :: self.stride, : self.channels]
        features = self.extractor.fused(x) if self.fused else self.extractor(x)
        robot = self.state_mlp(states.flatten(0, 1))
        return torch.cat((features, robot), dim=-1).reshape(len(points), -1)

    def loss(self, points, states, actions):
        context = self.condition(points, states)
        scale = torch.where(self.radius < 5e-5, 1.0, self.radius)
        target = (actions - self.center) / scale
        if self.variant == "bc":
            pred = self.head(context).reshape_as(target)
        else:
            t = torch.randint(
                self.scheduler.config.num_train_timesteps,
                (len(points),),
                device=points.device,
            )
            noisy = self.scheduler.add_noise(target, torch.randn_like(target), t)
            pred = self.head(noisy, t, context)
        return F.mse_loss(pred, target)

    def sample(self, points, states, generator):
        context = self.condition(points, states)
        if self.variant == "bc":
            sequence = self.head(context).reshape(-1, HORIZON, 10)
        else:
            sequence = torch.randn(
                len(points), HORIZON, 10, device=points.device, generator=generator
            )
            for t in self.scheduler.timesteps:
                pred = self.head(sequence, t.to(points.device), context)
                sequence = self.scheduler.step(pred.float(), t, sequence).prev_sample
        # The first action is aligned with the previous observation.
        scale = torch.where(self.radius < 5e-5, 1.0, self.radius)
        return (sequence[:, 1:].float() * scale).clamp(
            -self.radius, self.radius
        ) + self.center


class Policy:
    def __init__(self, path, device="cuda", seed=42):
        self.device = torch.device(device)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.model = Model(**ckpt["config"])
        self.model.load_state_dict(ckpt["ema"])
        self.model.to(self.device).eval()
        self.generator = torch.Generator(device=self.device).manual_seed(seed)

    @torch.inference_mode()
    def predict(self, point_cloud, state):
        """[2,4096,4] XYZ + target mask, [2,30] state -> [15,10] physical actions."""
        x, s = np.asarray(point_cloud), np.asarray(state)
        if x.shape != (2, 4096, 4) or s.shape != (2, 30):
            raise ValueError(
                f"Expected two consecutive observations, got {x.shape}, {s.shape}"
            )
        if not np.isfinite(x).all() or not np.isfinite(s).all():
            raise ValueError("Non-finite observation")
        points, states = (
            torch.as_tensor(
                np.ascontiguousarray(a), dtype=torch.float32, device=self.device
            )[None]
            for a in (x, s)
        )
        action = self.model.sample(points, states, self.generator)[0].cpu().numpy()
        if not np.isfinite(action).all():
            raise FloatingPointError("Non-finite prediction")
        action[:, 9] = action[:, 9].clip(0, 1)
        return action
