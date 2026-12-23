"""
models.py — All neural network components.

Components
----------
ProjectionHead   : small MLP mapping E(x) → CLIP embedding space
DebiasedClassifier : backbone + classifier head + projection head
"""

from typing import Callable, Dict, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# ── Projection Head ───────────────────────────────────────────────────────────


class ProjectionHead(nn.Module):
    """
    2-layer MLP: backbone_dim → hidden_dim → out_dim (CLIP space).
    BatchNorm + GELU in the hidden layer; L2-normalize the output so it
    lives on the unit hypersphere alongside CLIP embeddings.
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        return F.normalize(z, dim=-1)  # unit-norm for cosine arithmetic


# ── Backbones ─────────────────────────────────────────────────────────────────
#
# Every backbone is a module whose forward returns logits, plus two submodule
# paths: `hook`, whose output is E(x), and `head`, the final nn.Linear, whose
# input is exactly E(x) (last_layer.py retrains it on E(x); the test checks
# logits == head(embed)).  All of them take the data pipeline's ImageNet-
# normalised 224px input, which is what their pretrained weights expect; a
# backbone trained with other statistics (CLIP) renormalises inside.


class _PooledEncoder(nn.Module):
    """A Hugging Face vision transformer as a classifier:
    fc(pool(encoder(x).pooler_output)), where pooler_output is the final
    LayerNorm's CLS token and `pool` is an identity the embedding hook uses."""

    def __init__(self, encoder: nn.Module, embed_dim: int, input_norm=None):
        super().__init__()
        self.input_norm = input_norm
        self.encoder = encoder
        self.pool = nn.Identity()
        self.fc = nn.Linear(embed_dim, 2)  # replaced in build_backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_norm is not None:
            x = self.input_norm(x)
        return self.fc(self.pool(self.encoder(pixel_values=x).pooler_output))


def _torchvision(fn, weights):
    return lambda pretrained: fn(weights=weights if pretrained else None)


def _dinov2_vitb14(pretrained: bool) -> nn.Module:
    """DINOv2 ViT-B/14 (facebook/dinov2-base, 768-d CLS).  At 224px it sees
    16x16 patches; the position embeddings (trained at 518px) are interpolated
    by the model.  Same ImageNet mean/std as the data pipeline."""
    from transformers import Dinov2Config, Dinov2Model

    enc = (
        Dinov2Model.from_pretrained("facebook/dinov2-base")
        if pretrained
        else Dinov2Model(Dinov2Config())  # the ViT-B/14 defaults
    )
    return _PooledEncoder(enc, enc.config.hidden_size)


def _clip_vit_b16(pretrained: bool) -> nn.Module:
    """Optional, not in the experiments: the image tower of CLIP ViT-B/16
    (openai/clip-vit-base-patch16, 768-d CLS before the joint projection),
    fine-tuned like the others.  Inputs are renormalised to CLIP's statistics."""
    from transformers import CLIPVisionConfig, CLIPVisionModel

    from .clip_preprocess import RenormalizeForCLIP

    enc = (
        CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16")
        if pretrained
        else CLIPVisionModel(CLIPVisionConfig(patch_size=16))
    )
    return _PooledEncoder(enc, enc.config.hidden_size, RenormalizeForCLIP())


class BackboneSpec(NamedTuple):
    build: Callable[[bool], nn.Module]  # pretrained -> module returning logits
    hook: str  # submodule whose output is E(x)
    head: str  # submodule path of the final nn.Linear (input E(x))
    embed_dim: int


BACKBONE_SPECS: Dict[str, BackboneSpec] = {
    "resnet18": BackboneSpec(
        _torchvision(models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
        "avgpool",
        "fc",
        512,
    ),
    "resnet50": BackboneSpec(
        _torchvision(models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
        "avgpool",
        "fc",
        2048,
    ),
    # encoder.ln is the LayerNorm after the blocks, applied to the full sequence
    # (B, 197, 768); the head reads its CLS token
    "vit_b_16": BackboneSpec(
        _torchvision(models.vit_b_16, models.ViT_B_16_Weights.IMAGENET1K_V1),
        "encoder.ln",
        "heads.head",
        768,
    ),
    # features -> norm -> permute -> avgpool -> flatten -> head
    "swin_t": BackboneSpec(
        _torchvision(models.swin_t, models.Swin_T_Weights.IMAGENET1K_V1),
        "flatten",
        "head",
        768,
    ),
    # classifier = LayerNorm2d, Flatten, Linear: E(x) is after the LayerNorm
    "convnext_tiny": BackboneSpec(
        _torchvision(models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
        "classifier.1",
        "classifier.2",
        768,
    ),
    # avgpool -> flatten -> classifier = Dropout(0.2), Linear
    "efficientnet_b0": BackboneSpec(
        _torchvision(
            models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1
        ),
        "avgpool",
        "classifier.1",
        1280,
    ),
    "dinov2_vitb14": BackboneSpec(_dinov2_vitb14, "pool", "fc", 768),
    "clip_vit_b16": BackboneSpec(_clip_vit_b16, "pool", "fc", 768),
}
BACKBONES = tuple(BACKBONE_SPECS)


def build_backbone(name: str, num_classes: int, pretrained: bool = True):
    """(backbone, spec): the named backbone with its final linear replaced by a
    fresh nn.Linear(embed_dim, num_classes)."""
    if name not in BACKBONE_SPECS:
        raise ValueError(f"Unsupported backbone {name!r}. Choose one of {BACKBONES}.")
    spec = BACKBONE_SPECS[name]
    backbone = spec.build(pretrained)
    parent, _, attr = spec.head.rpartition(".")
    owner = backbone.get_submodule(parent) if parent else backbone
    old = getattr(owner, attr)
    assert isinstance(old, nn.Linear) and old.in_features == spec.embed_dim
    setattr(owner, attr, nn.Linear(spec.embed_dim, num_classes))
    return backbone, spec


# ── Main model ────────────────────────────────────────────────────────────────


class DebiasedClassifier(nn.Module):
    """
    Wraps a backbone classifier and attaches a projection head.

    Forward pass returns a dict so callers can access everything they need
    without multiple forward passes:

        {
          "logits"  : (B, num_classes)  — task classification logits
          "embed"   : (B, embed_dim)    — penultimate activations E(x)
          "proj"    : (B, clip_dim)     — P(E(x)), unit-normalised
        }

    The hook-based approach extracts E(x) (penultimate layer) without
    modifying the backbone's forward signature.
    """

    def __init__(self, backbone_name: str, num_classes: int, cfg):
        super().__init__()

        self.backbone, spec = build_backbone(backbone_name, num_classes, cfg.pretrained)
        self._head_path = spec.head
        self._hook_layer = self.backbone.get_submodule(spec.hook)

        self.proj_head = ProjectionHead(
            in_dim=spec.embed_dim,
            hidden_dim=cfg.proj_hidden_dim,
            out_dim=cfg.proj_out_dim,
        )

        self._embed: torch.Tensor | None = None
        self._hook_handle = self._hook_layer.register_forward_hook(self._save_embed)

    # ── Hook ──────────────────────────────────────────────────────────────────

    def _save_embed(self, module, input, output):
        """Forward hook: store penultimate activations as (B, D).

        (B, C, 1, 1) pooled maps (ResNet / EfficientNet avgpool) are flattened;
        (B, 1 + patches, D) token sequences (torchvision ViT encoder.ln) give
        the CLS token; (B, D) features (Swin / ConvNeXt flatten, the HF
        encoders' pool) are kept as they are.  Cloned, because EfficientNet's
        head applies dropout in place to a view of its avgpool output.
        """
        if output.dim() == 4:
            self._embed = output.flatten(1).clone()
        elif output.dim() == 3:
            self._embed = output[:, 0].clone()
        else:
            self._embed = output.clone()

    @property
    def head(self) -> nn.Linear:
        """The final linear classifier, whose input is E(x)."""
        return self.backbone.get_submodule(self._head_path)

    def remove_hooks(self):
        """Call this if the model is no longer needed to free resources."""
        self._hook_handle.remove()

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> dict:
        logits = self.backbone(x)  # triggers the hook
        embed = self._embed  # (B, embed_dim)
        proj = self.proj_head(embed)  # (B, clip_dim), unit-normalised
        return {"logits": logits, "embed": embed, "proj": proj}


# ── Convenience factory ───────────────────────────────────────────────────────


def build_model(cfg, num_classes: int = 2) -> DebiasedClassifier:
    return DebiasedClassifier(
        backbone_name=cfg.backbone,
        num_classes=num_classes,
        cfg=cfg,
    )
