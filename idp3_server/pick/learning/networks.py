"""FiLM branches from Yanjie Ze's iDP3 and DP3, MIT (see LICENSE and README)."""

import itertools
import math

import torch
from torch import nn
from torch.nn.functional import linear


class MultiStagePointNetEncoder(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.act = nn.LeakyReLU(negative_slope=0.0)
        self.conv_in = nn.Conv1d(in_channels, 128, 1)
        self.layers = nn.ModuleList(nn.Conv1d(128, 128, 1) for _ in range(4))
        self.global_layers = nn.ModuleList(nn.Conv1d(256, 128, 1) for _ in range(4))
        self.conv_out = nn.Conv1d(512, 128, 1)

    def fused(self, points):
        # A 1x1 convolution is pointwise. Project each global vector once before broadcasting.
        x = linear(points, self.conv_in.weight.squeeze(-1), self.conv_in.bias).relu()
        stages = []
        for local, fusion in zip(self.layers, self.global_layers):
            x = linear(x, local.weight.squeeze(-1), local.bias).relu()
            a, b = fusion.weight.squeeze(-1).chunk(2, dim=1)
            pooled = x.max(1, keepdim=True).values
            x = (linear(x, a) + linear(pooled, b, fusion.bias)).relu()
            stages.append(x)
        x = linear(
            torch.cat(stages, dim=-1),
            self.conv_out.weight.squeeze(-1),
            self.conv_out.bias,
        )
        return x.max(1).values

    def forward(self, points):
        x = self.act(self.conv_in(points.transpose(1, 2)))
        stages = []
        for local, fusion in zip(self.layers, self.global_layers):
            x = self.act(local(x))
            pooled = x.max(-1, keepdim=True).values.expand_as(x)
            x = self.act(fusion(torch.cat((x, pooled), dim=1)))
            stages.append(x)
        return self.conv_out(torch.cat(stages, dim=1)).max(-1).values


class PointNetEncoderXYZ(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        layers = []
        for out in (64, 128, 256):
            layers.extend((nn.Linear(in_channels, out), nn.LayerNorm(out), nn.ReLU()))
            in_channels = out
        self.mlp = nn.Sequential(*layers)
        self.final_projection = nn.Sequential(nn.Linear(256, 64), nn.LayerNorm(64))

    def forward(self, points):
        return self.final_projection(self.mlp(points).max(1).values)


class Conv1dBlock(nn.Module):
    def __init__(self, inp, out):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(inp, out, 5, padding=2), nn.GroupNorm(8, out), nn.Mish()
        )

    def forward(self, x):
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    def __init__(self, inp, out, cond_dim):
        super().__init__()
        self.blocks = nn.ModuleList((Conv1dBlock(inp, out), Conv1dBlock(out, out)))
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * out))
        self.residual_conv = nn.Conv1d(inp, out, 1) if inp != out else nn.Identity()

    def forward(self, x, cond):
        scale, bias = self.cond_encoder(cond).unsqueeze(-1).chunk(2, 1)
        return self.blocks[1](scale * self.blocks[0](x) + bias) + self.residual_conv(x)


class SinusoidalPosEmb(nn.Module):
    def forward(self, t):
        freq = torch.exp(torch.arange(64, device=t.device) * (-math.log(10000) / 63))
        angles = t[:, None] * freq
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class Resample(nn.Module):
    def __init__(self, width, up=False):
        super().__init__()
        self.conv = (
            nn.ConvTranspose1d(width, width, 4, 2, 1)
            if up
            else nn.Conv1d(width, width, 3, 2, 1)
        )

    def forward(self, x):
        return self.conv(x)


class ConditionalUnet1D(nn.Module):
    def __init__(self, global_cond_dim, width):
        super().__init__()
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(), nn.Linear(128, 512), nn.Mish(), nn.Linear(512, 128)
        )

        def block(inp, out):
            return ConditionalResidualBlock1D(inp, out, global_cond_dim + 128)

        dims = [10, width, 2 * width, 4 * width]
        self.down_modules = nn.ModuleList(
            nn.ModuleList(
                (
                    block(a, b),
                    block(b, b),
                    Resample(b) if b < dims[-1] else nn.Identity(),
                )
            )
            for a, b in itertools.pairwise(dims)
        )
        self.mid_modules = nn.ModuleList(block(dims[-1], dims[-1]) for _ in range(2))
        self.up_modules = nn.ModuleList(
            nn.ModuleList((block(b * 2, a), block(a, a), Resample(a, up=True)))
            for a, b in reversed(list(itertools.pairwise(dims[1:])))
        )
        self.final_conv = nn.Sequential(
            Conv1dBlock(width, width), nn.Conv1d(width, 10, 1)
        )

    def forward(self, sample, t, global_cond):
        cond = torch.cat(
            (self.diffusion_step_encoder(t.expand(sample.size(0))), global_cond), dim=-1
        )
        x = sample.transpose(1, 2)
        skips = []
        for first, second, down in self.down_modules:
            x = second(first(x, cond), cond)
            skips.append(x)
            x = down(x)
        for block in self.mid_modules:
            x = block(x, cond)
        for first, second, up in self.up_modules:
            x = torch.cat((x, skips.pop()), dim=1)
            x = up(second(first(x, cond), cond))
        return self.final_conv(x).transpose(1, 2)
