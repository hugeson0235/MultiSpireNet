"""One shared, non-causal Transformer with a distinct token for each legal action."""

import struct
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import _native

# width, depth, attention heads
SIZES = {"small": (128, 2, 2), "medium": (256, 4, 4), "large": (512, 8, 8)}


@dataclass(frozen=True, slots=True)
class Observation:
    character: int
    level: int
    offsets: np.ndarray
    ids: np.ndarray
    weights: np.ndarray
    actions: np.ndarray
    kinds: np.ndarray

    @classmethod
    def decode(cls, frame: _native.Frame, character: int, level: int) -> "Observation":
        """Views of one immutable Rust buffer. No seed, private state or outcome inputs."""
        data = frame.data
        n, m = struct.unpack_from("<II", data)
        a = frame.choices
        if n == 0 or a < 1 or len(data) != 8 + 4 * (n + m) + 5 * a:
            raise ValueError("invalid observation dimensions")
        start = 8 + 4 * n
        end = start + 4 * m
        return cls(
            character,
            level,
            np.frombuffer(data, "<u4", n, 8),
            np.frombuffer(data, "<u2", m, start),
            np.frombuffer(data, "<f2", m, start + 2 * m),
            np.frombuffer(data, "<u4", a, end),
            np.frombuffer(data, "u1", a, end + 4 * a),
        )


@dataclass(slots=True)
class Inputs:
    character: Tensor
    level: Tensor
    offsets: Tensor
    ids: Tensor
    weights: Tensor
    entities: Tensor
    actions: Tensor
    kinds: Tensor


def _padded(rows: list[np.ndarray], fill: int) -> np.ndarray:
    out = np.full((len(rows), max(map(len, rows))), fill, dtype=np.int64)
    for i, row in enumerate(rows):
        out[i, : len(row)] = row
    return out


def collate(rows: list[Observation], device: torch.device | str = "cpu") -> Inputs:
    """Pool only real features, then pad entity and action indices for attention."""
    if not rows:
        raise ValueError("empty batch")
    counts = np.array([len(r.offsets) for r in rows], dtype=np.int64)
    starts = np.cumsum(counts) - counts
    feature_counts = np.array([len(r.ids) for r in rows], dtype=np.int64)
    offsets = np.concatenate([r.offsets for r in rows], dtype=np.int64)
    offsets += np.repeat(np.cumsum(feature_counts) - feature_counts, counts)
    col = np.arange(counts.max())
    # Zero is the padding index. Entity indices refer to the packed embedding table.
    entities = np.where(col < counts[:, None], starts[:, None] + col + 1, 0)
    actions = _padded([r.actions for r in rows], -1) + 1  # +1 for the global token
    kinds = _padded([r.kinds for r in rows], 0)

    def tensor(array: np.ndarray) -> Tensor:
        return torch.from_numpy(array).to(device, non_blocking=True)

    return Inputs(
        tensor(np.array([r.character for r in rows], dtype=np.int64)),
        tensor(np.array([r.level for r in rows], dtype=np.int64)),
        tensor(offsets),
        tensor(np.concatenate([r.ids for r in rows], dtype=np.int64)),
        tensor(np.concatenate([r.weights for r in rows], dtype=np.float32)),
        tensor(entities),
        tensor(actions),
        tensor(kinds),
    )


class Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, self.heads, d // self.heads).unbind(2)
        attended = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=valid[:, None, None, :],
        )
        x = x + self.projection(attended.transpose(1, 2).reshape(b, t, d))
        return x + self.ffn(x)


class Policy(nn.Module):
    def __init__(self, size: str, *, bf16: bool = False):
        super().__init__()
        self.bf16 = bf16
        self.checkpoint_tokens: int | None = None
        width, depth, heads = SIZES[size]
        self.features = nn.EmbeddingBag(_native.N_FEATURES, 64, mode="sum")
        self.stem = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, width))
        self.characters = nn.Embedding(6, width)
        self.ascensions = nn.Embedding(11, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.actor = nn.Linear(width, 1, bias=False)
        self.kind_bias = nn.Embedding(128, 1, padding_idx=0)
        self.critic = nn.Linear(width, 1)
        nn.init.zeros_(self.kind_bias.weight)
        nn.init.normal_(self.actor.weight, std=0.01 / width**0.5)
        nn.init.zeros_(self.critic.bias)

    def forward(self, x: Inputs) -> tuple[Tensor, Tensor]:
        with torch.autocast(device_type=x.ids.device.type, enabled=self.bf16, dtype=torch.bfloat16):
            logits, value = self._forward(x)
        # Log-probabilities, GAE and the optimization objective always use float32.
        return logits.float(), value.float()

    def _forward(self, x: Inputs) -> tuple[Tensor, Tensor]:
        pooled = self.features(x.ids, x.offsets, per_sample_weights=x.weights)
        entities = F.pad(self.stem(pooled), (0, 0, 1, 0))[x.entities]
        context = self.characters(x.character) + self.ascensions(x.level)
        sequence = torch.cat((context.unsqueeze(1), entities), dim=1)
        valid = F.pad(x.entities != 0, (1, 0), value=True)
        # One long observation pads the entire minibatch. Recompute block activations
        # for large training passes without changing the batch or PPO update order.
        recompute = (
            self.checkpoint_tokens is not None
            and torch.is_grad_enabled()
            and valid.numel() >= self.checkpoint_tokens
        )
        for block in self.blocks:
            if recompute:
                sequence = checkpoint(block, sequence, valid, use_reentrant=False)
            else:
                sequence = block(sequence, valid)
        sequence = self.norm(sequence)
        scores = self.actor(sequence).squeeze(-1).gather(1, x.actions)
        logits = scores + self.kind_bias(x.kinds).squeeze(-1)
        return logits.masked_fill(x.actions == 0, -torch.inf), self.critic(sequence[:, 0]).squeeze(
            -1
        )
