<div align="center">
<h1> ADAPT: Attention Dynamics Alignment with Preference Tuning for Faithful MLLMs (ECCV 2026) </h1>

<a href="https://arxiv.org/abs/2606.31054"><img src="https://img.shields.io/badge/arXiv-2606.31054-red"></a>
<a href="https://github.com/yao-ustc/ADAPT"><img src="https://img.shields.io/badge/Github-Project page-blue" alt="Project Page"></a>


**Zhiyuan Yao**<sup>1</sup>, **Zheren Fu**<sup>1</sup>, **Zhixiao Zheng**<sup>1</sup>, **Jiajun Li**<sup>2</sup>, **Yi Tu**<sup>2</sup>, **Zhendong Mao**<sup>1,*</sup>

<sup>1</sup> University of Science and Technology of China &nbsp;&nbsp;  
<sup>2</sup> Huawei Technologies Ltd  

</div>



## Motivation

Our investigation reveals that MLLM hallucination involves a predictable two-stage degradation of visual attention during generation:

1. **Strong Visual Anchoring Phase** — early tokens are firmly grounded in query-relevant visual evidence, with concentrated and adaptive cross-attention patterns.

2. **Prior-Dominated Generation Phase** — as output length increases, cross-attention progressively decays: it becomes unfocused (spread across many tokens), spatially biased (collapsed to irrelevant regions), and less responsive to newly generated text. The model increasingly relies on language priors, making hallucinations more probable in later tokens.

![Cross-attention degradation is associated with hallucinations](image/1.png)

This degradation manifests in three measurable signals:
- Cross-attention drifts away from text-relevant regions and becomes spatially unfocused or biased.
- Cross-attention becomes increasingly rigid, with a decreasing change rate in response to new tokens.
- The overall attention mass on visual tokens drops across layers as decoding proceeds.

Together, these signals form a reliable precursor of hallucination—and a direct target for intervention.

## ADAPT Framework

ADAPT addresses hallucination at three synergistic stages:

### 1. Cross-Attention Visual Anchor

We extract cross-attention from the first $K$ early decoding tokens (the reliable Visually Grounded Phase) and refine them into a stable visual anchor. Each layer's attention map is scored with three complementary criteria:
- **Spectral Consistency** — penalizes high-frequency noise via FFT energy ratio.
- **Spatial Smoothness** — favors contiguous object regions over fragmented activations.
- **Adaptive Focus** — matches the attention concentration to the query-dependent target entropy.

The layer-wise scores are projected to fusion weights via a learned linear combination and Softmax, producing a weighted multi-layer attention map. We then apply spatial bias correction using a debiasing mask estimated from noise-image runs, which suppresses attention-sink tokens that attract spurious focus regardless of image content. The resulting anchor is query-aware, layer-selective, and corrected for positional bias.

### 2. Attention-Supervised Inference (ASI)

During autoregressive decoding, we monitor cross-attention against the anchor using the **Anchor-Modulated Concentration (AMC)** index:

$$S_{\text{AMC}}(A_t \| A_{\text{anchor}}) = \frac{\sum_i a_{i,t}^2 \cdot w_i^{\text{anchor}}}{(\sum_i a_{i,t})^2}$$

AMC jointly penalizes unfocused attention (via $a_i^2$) and spatial bias (via down-weighting regions with near-zero anchor weights). When $S_{\text{AMC}}$ falls below a threshold $\tau$, we apply sparse corrective steering:

$$\hat{a}_{i,t} = a_{i,t} + \alpha \cdot \log(w_i^{\text{anchor}} + \epsilon)$$

This injects an anchor-derived log-prior that softly re-steers attention toward visually grounded regions without imposing a hard constraint. In practice, intervention is sparse—activating primarily in the Prior-Dominated Phase where hallucinations are most likely.

### 3. Visual Attention Guidance DPO (VAG-DPO)

We strengthen the model's intrinsic preference for visually grounded responses through preference optimization. Unlike standard DPO that contrasts at the textual level, VAG-DPO contrasts under different visual evidence conditions:
- **Chosen** — factual response conditioned on an anchor-enhanced image that highlights query-relevant regions.
- **Rejected** — hallucinatory response paired with a noise-injected image, creating a "blind" condition.

By explicitly decoupling visual grounding from linguistic priors, VAG-DPO penalizes high-confidence hallucinations and encourages generation probabilities to remain contingent on valid visual support.

![ADAPT Framework Overview](image/main.png)

## Main Results

ADAPT achieves state-of-the-art performance across multiple hallucination benchmarks, reducing hallucination rates by **40–60%** across mainstream backbones (LLaVA-v1.5-7B/13B, Qwen2.5-VL-3B/7B).

| Benchmark | Baseline (7B) | ADAPT (7B) | Reduction |
|-----------|:------------:|:---------:|:---------:|
| AMBER Chair | 7.8 | **3.8** | 51% |
| AMBER Hal | 36.4 | **15.2** | 58% |
| AMBER Cog | 4.2 | **1.2** | 71% |
| POPE Adv. Precision | 76.1 | **91.9** | +15.8 pts |

A lightweight training-free variant (**ADAPT-TF**) already surpasses most prior methods, while the full ADAPT achieves the best overall results. Despite the multi-stage design, ADAPT introduces only **1.42×** inference-time overhead—significantly more efficient than competing approaches (VCD: 2.03×, OPERA: 7.20×, GF-SCD: 3.96×).

## Repository Structure

```text
ADAPT/
├── adapt/
│   ├── config.py          # Configuration class and default hyperparameters
│   ├── hook_manager.py    # Lightweight PyTorch hook registration system
│   ├── hook_logger.py     # Cross-attention recording 
│   ├── scorer.py          # Spatial smoothness scoring and layer fusion 
│   ├── anchor.py          # Visual anchor construction, refinement, and visualization
│   └── utils.py           # Image I/O and tensor conversion utilities
├── eval/
│   ├── run_VE_image.py    # Convert any image to Visual Enhanced (VE) image
│   ├── test_images/       # Sample test images
│   └── results/           # Output VE images and anchor heatmaps
├── image/                 # Paper figures
├── requirements.txt
├── setup.py
└── README.md
```

## Installation

### Prerequisites

ADAPT requires a working LLaVA environment. Install LLaVA first:

```bash
git clone https://github.com/haotian-liu/LLaVA.git
cd LLaVA
pip install -e .
```

### Install ADAPT

```bash
git clone https://github.com/yao-ustc/ADAPT.git
cd ADAPT
pip install -e .
```


> **Note**
> 
> The VE demo uses Spatial Smoothness as the sole criterion for attention layer weighting.
> During evaluation, the VE-enhanced image must be fed back into the
> **same conversation** in the second stage, preserving the original
> image, question, and previously generated context to continue response
> generation. 

## VE Image Generation

Given an image and a question, the script creates a second view that keeps high-attention regions clear and fades low-attention regions toward white.

The script records visual attention from up to five early decoding tokens by default. It leaves the model's attention weights unchanged. After collection, it scores each layer once, fuses the maps into a visual anchor, and renders the enhanced image. This repository currently provides only a simplified implementation of the Visual Enhancement (VE) module described in the paper.


```bash
python eval/run_VE_image.py \
    --model-path /path/to/llava-v1.5-7b \
    --image input.jpg \
    --question "Describe this image in detail." \
    --output-ve output_ve.jpg \
    --gpu 0
```

![Qualitative examples of ADAPT attention supervision](image/4.png)

## Citation

If you find ADAPT useful for your research, please cite:

```bibtex
@inproceedings{yao2026adapt,
  title     = {ADAPT: Attention Dynamics Alignment with Preference Tuning for Faithful MLLMs},
  author    = {Yao, Zhiyuan and Fu, Zheren and Zheng, Zhixiao and Li, Jiajun and Tu, Yi and Mao, Zhendong},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```

## License

This project is released under the MIT License.
