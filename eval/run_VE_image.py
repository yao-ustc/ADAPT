"""Generate one question-conditioned visual enhancement (VE) image with LLaVA-1.5."""

import argparse
import os
import sys
from pathlib import Path

# Support running this file directly from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def save_heatmap(path, view, values, *, raw):
    """Overlay the fused attention or refined mask on the actual CLIP input crop."""
    import cv2
    import numpy as np
    from PIL import Image

    data = values.detach().float().cpu().numpy()
    if raw:
        # Log color range is 0.25x to 4x the spatial mean. This is display-only.
        ratio = data / max(float(data.mean()), 1e-12)
        data = (np.log2(np.maximum(ratio, 1e-12)) + 2.0) / 4.0
    grid = cv2.resize(data, (view.shape[1], view.shape[0]), interpolation=cv2.INTER_LINEAR)
    levels = np.rint(np.clip(grid, 0., 1.) * 255).astype(np.uint8)
    colors = cv2.applyColorMap(levels, cv2.COLORMAP_INFERNO)[:, :, ::-1]
    overlay = np.rint(0.36 * view + 0.64 * colors).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(path)


def build_ve_image(args):
    import torch
    from PIL import Image
    from transformers import set_seed
    from llava.mm_utils import get_model_name_from_path
    from llava.model.builder import load_pretrained_model
    from llava.model.language_model.llava_llama import LlavaConfig
    from llava.utils import disable_torch_init

    from adapt import ADAPTConfig, blend_mask, compute_anchor, revise_mask
    from adapt.hook_logger import read_attention
    from adapt.scorer import calculate_attention_layer_weights

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this LLaVA example.")
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    set_seed(args.seed)
    disable_torch_init()
    config = LlavaConfig.from_pretrained(args.model_path)
    if args.vision_tower:
        config.mm_vision_tower = args.vision_tower
    name = get_model_name_from_path(args.model_path)
    if "llava" not in name.lower():
        name = "llava-" + name
    tokenizer, model, processor, _ = load_pretrained_model(
        args.model_path, None, name, config=config, device_map="cuda:0",
        attn_implementation="eager",
    )
    model.eval()
    cfg = ADAPTConfig(
        IMAGE_PATCH_DIM=model.get_vision_tower().num_patches_per_side,
        ANCHOR_NUM_TOKENS=args.initial_phase_calls,
        EDGE_HALVING_FACTOR=args.edge_halving_factor,
    )
    maps = read_attention(model, tokenizer, processor, image, args.question, cfg, args.temperature)
    weights = calculate_attention_layer_weights(maps, cfg=cfg)
    anchor = compute_anchor(maps, cfg=cfg, weights=weights)
    if args.show_top_layers:
        top = sorted(weights, key=weights.get, reverse=True)[:args.show_top_layers]
        print("Top layers", [(i, round(weights[i], 4)) for i in top])
    result = blend_mask(image, anchor, output_path=args.output_ve, cfg=cfg)
    if args.save_anchor_raw or args.save_mask_overlay:
        mask = revise_mask(anchor, cfg=cfg)
    if args.save_anchor_raw:
        args.save_anchor_raw.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((mask * 255).byte().numpy()).save(args.save_anchor_raw)
        print("Saved mask", args.save_anchor_raw)
    if args.save_heatmap or args.save_mask_overlay:
        view = processor.preprocess(
            image, return_tensors="np", do_normalize=False, do_rescale=False
        )["pixel_values"][0].transpose(1, 2, 0)
        if args.save_heatmap:
            save_heatmap(args.save_heatmap, view, anchor, raw=True)
            print("Saved attention overlay", args.save_heatmap)
        if args.save_mask_overlay:
            save_heatmap(args.save_mask_overlay, view, mask, raw=False)
            print("Saved mask overlay", args.save_mask_overlay)
    print("Saved VE image", args.output_ve, result.size)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="liuhaotian/llava-v1.5-7b")
    parser.add_argument("--vision-tower", help="Optional CLIP model ID or local path")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--question", default="Describe this image in detail.")
    parser.add_argument("--output-ve", type=Path, default=Path("ve_output.jpg"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--initial-phase-calls", type=int, default=5, metavar="K")
    parser.add_argument("--temperature", type=float, default=0.2, help="Use 0 for greedy decoding")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--edge-halving-factor", type=float, default=0.5)
    parser.add_argument("--save-anchor-raw", type=Path, help="Save the refined patch mask as a grayscale image")
    parser.add_argument("--save-heatmap", type=Path, help="Overlay the fused attention on the CLIP input")
    parser.add_argument("--save-mask-overlay", type=Path, help="Overlay the refined mask on the CLIP input")
    parser.add_argument("--show-top-layers", type=int, default=0, metavar="N")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    paths = (args.image, args.output_ve, args.save_anchor_raw, args.save_heatmap, args.save_mask_overlay)
    files = [f.resolve() for f in paths if f]
    if len(files) != len(set(files)):
        parser.error("Use distinct paths for the input and each output.")
    if args.initial_phase_calls < 1 or args.show_top_layers < 0 or args.temperature < 0:
        parser.error("K must be positive. Temperature and top-layer count must be nonnegative.")
    if not 0 <= args.edge_halving_factor <= 1:
        parser.error("Edge halving factor must be in [0, 1].")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    build_ve_image(args)


if __name__ == "__main__":
    main()
