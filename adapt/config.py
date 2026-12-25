"""Settings for the spatial-smoothness VE demo."""

from dataclasses import dataclass


@dataclass
class ADAPTConfig:
    IMAGE_PATCH_DIM: int = 24
    ANCHOR_NUM_TOKENS: int = 5
    LAYER_SOFTMAX_SCALE: float = 10.0

    # Mask refinement, applied after layer fusion.
    BOUNDARY_PATCH_THICKNESS: int = 2
    DEFAULT_ENHANCE_COE: float = 10.0
    DEFAULT_KERNEL_SIZE: int = 3
    EDGE_HALVING_FACTOR: float = 0.5
    POINT_SMOOTHING_KERNEL_SIZE: int = 5
    HEATMAP_THRESHOLD_PERCENTILE: float = 0.4


default_config = ADAPTConfig()
