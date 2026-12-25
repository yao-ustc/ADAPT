"""Attention-map quality scoring functions.
From the paper (Section 4.1):
  - Spatial Smoothness (S_smooth)  → smoothness_score

"""

import torch
import torch.nn.functional as F

from .config import ADAPTConfig, default_config


@torch.no_grad()
def calculate_smoothness_score(attn_map: torch.Tensor) -> float:
    """Score the original 2-D attention map by its mean Sobel gradient magnitude."""
    if attn_map.ndim != 2:
        raise ValueError("Expected a 2-D patch map.")
    if attn_map.numel() == 0 or attn_map.max() == attn_map.min():
        return 0.0

    x = attn_map.float()[None, None]
    sobel_x = x.new_tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])[None, None]
    sobel_y = sobel_x.transpose(-1, -2).contiguous()
    gx = F.conv2d(x, sobel_x, padding=1)
    gy = F.conv2d(x, sobel_y, padding=1)
    magnitude = torch.sqrt(gx ** 2 + gy ** 2).mean()
    return 1.0 / (1.0 + magnitude.item())


def calculate_attention_layer_weights(
    attention_layers_data: dict[int, torch.Tensor], cfg: ADAPTConfig | None = None
) -> dict[int, float]:
    """Rescale scores across layers, then apply softmax. Layer IDs only label outputs."""
    cfg = cfg or default_config
    if not attention_layers_data:
        return {}

    scores = [calculate_smoothness_score(m) for m in attention_layers_data.values()]
    # Keep small differences between near-one scores during min-max rescaling.
    values = torch.tensor(scores, dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite VE layer scores.")
    spread = values.max() - values.min()
    if spread > 0:
        values = (values - values.min()) / spread
    # Equal scores give uniform weights, including when all maps are constant.
    weights = torch.softmax(values.float() * cfg.LAYER_SOFTMAX_SCALE, dim=0)
    return dict(zip(attention_layers_data, weights.tolist()))
