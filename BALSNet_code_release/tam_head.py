# -*- coding: utf-8 -*-
"""Task-Aligned Mask Head (TAM-Seg Head) for BALSNet.

TAM-Seg Head extends the YOLO11m-seg segmentation head with a lightweight
alignment branch on the mask-coefficient path:

    local context (depthwise 3x3)
        -> DySample-based geometric resampling
        -> semantic gate

Only the mask-coefficient branch is aligned. The box and classification
branches and the prototype branch remain unchanged, which isolates the effect
of alignment on mask quality.

Initialization
--------------
TAMAlign is identity-initialized: the depthwise 3x3 kernel is set to identity,
the DySample offset weights and bias are set to zero, and the last gate layer
is zero-initialized. Before training, the patched model therefore produces the
same output as the base YOLO11m-seg model up to float32 coordinate rounding.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.head import Detect, Segment
import ultralytics.nn.tasks as tasks

from dysample import DySample

__all__ = ["TAMAlign", "TAMSegment", "patch"]


class TAMAlign(nn.Module):
    """Single-scale alignment unit: local context -> DySample -> semantic gate."""

    def __init__(self, c, k=3):
        super().__init__()
        self.k = k

        # Local context: depthwise 3x3 with identity kernel initialization.
        self.pre = nn.Conv2d(c, c, k, padding=k // 2, groups=c, bias=False)
        with torch.no_grad():
            self.pre.weight.zero_()
            self.pre.weight[:, 0, k // 2, k // 2] = 1.0

        # Same-resolution resampling; zero-initialized offsets start from identity.
        self.sampler = DySample(c, scale=1, style="lp", groups=1)
        nn.init.zeros_(self.sampler.offset.weight)
        nn.init.zeros_(self.sampler.offset.bias)

        # Semantic gate: GAP -> 1x1 -> ReLU -> 1x1 -> tanh, zero-initialized output.
        hidden = max(c // 4, 16)
        self.gate1 = nn.Conv2d(c, hidden, 1)
        self.gate2 = nn.Conv2d(hidden, c, 1)
        nn.init.zeros_(self.gate2.weight)
        nn.init.zeros_(self.gate2.bias)

    def forward(self, x):
        y = self.pre(x)
        w = self.sampler(y)
        g = torch.tanh(self.gate2(F.relu(self.gate1(F.adaptive_avg_pool2d(w, 1)))))
        return w * (1.0 + g)


class TAMSegment(Segment):
    """Segment head that aligns the mask-coefficient features before prediction."""

    def __init__(self, nc=80, nm=32, npr=256, ch=()):
        super().__init__(nc, nm, npr, ch)
        self.tam = nn.ModuleList(TAMAlign(x) for x in ch)

    def forward(self, x):
        p = self.proto(x[0])  # prototype branch unchanged
        bs = p.shape[0]

        xs = [self.tam[i](x[i]) for i in range(self.nl)]
        mc = torch.cat([self.cv4[i](xs[i]).view(bs, self.nm, -1) for i in range(self.nl)], 2)

        # Detection branch keeps the original features for box and class prediction.
        x = Detect.forward(self, x)

        if self.training:
            return x, mc, p
        return (torch.cat([x, mc], 1), p) if self.export else (torch.cat([x[0], mc], 1), (x[1], mc, p))


def patch():
    """Map 'Segment' in the model YAML parser to TAMSegment."""
    tasks.Segment = TAMSegment
    return TAMSegment


def tam_param_count(model):
    head = model.model[-1] if hasattr(model, "model") else model
    return sum(p.numel() for n, p in head.named_parameters() if n.startswith("tam."))