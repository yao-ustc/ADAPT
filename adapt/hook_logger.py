import torch

from .hook_manager import init_hookmanager


class MaskHookLogger:
    def __init__(self, image_start, cfg):
        self.st = image_start
        self.patch_dim = cfg.IMAGE_PATCH_DIM
        self.ed = self.st + self.patch_dim ** 2
        self.initial_phase_calls = cfg.ANCHOR_NUM_TOKENS
        self.attns = []

    @torch.no_grad()
    def save_attention(self, ret):
        """Record at most K single-query rows and return the original tensor unchanged."""
        if len(self.attns) < self.initial_phase_calls and ret.shape[2] == 1:
            if ret.shape[0] != 1 or ret.shape[-1] < self.ed:
                raise ValueError("Expected one image and a complete image-token interval.")
            self.attns.append(ret[:, :, :, self.st:self.ed].detach().to("cpu", copy=True))
        return ret

    def get_anchor_map(self):
        if not self.attns:
            raise RuntimeError("No early attention was recorded. Check the model and prompt.")
        early = torch.cat(self.attns, dim=0)
        return early.float().mean(dim=(0, 1)).reshape(self.patch_dim, self.patch_dim)


def hook_logger_multi(model, image_start, cfg):
    loggers = {}
    for i, layer in enumerate(model.model.layers):
        target = layer.self_attn
        init_hookmanager(target)
        logger = MaskHookLogger(image_start, cfg)
        target.hook_manager.register("after_softmax", logger.save_attention)
        loggers[i] = logger
    return loggers


@torch.inference_mode()
def read_attention(model, tokenizer, processor, image, question, cfg, temperature):
    from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token

    conversation = conv_templates["llava_v1"].copy()
    conversation.append_message(conversation.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + question)
    conversation.append_message(conversation.roles[1], None)
    tokens = tokenizer_image_token(
        conversation.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    )
    positions = (tokens == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]
    if positions.numel() != 1:
        raise ValueError("Provide one image and a question without image placeholders.")
    pixels = processor.preprocess(image, return_tensors="pt")["pixel_values"]
    sampling = {"do_sample": temperature > 0}
    if temperature > 0:
        sampling["temperature"] = temperature
    # The extra forward step exposes the attention of generated token k.
    loggers = hook_logger_multi(model, positions.item(), cfg)
    try:
        output = model.generate(
            tokens[None].to(model.device),
            images=pixels.to(device=model.device, dtype=model.dtype),
            use_cache=True,
            output_attentions=True,
            return_dict_in_generate=True,
            max_new_tokens=cfg.ANCHOR_NUM_TOKENS + 1,
            num_beams=1,
            **sampling,
        )

        for i, logger in loggers.items():
            if not logger.attns:
                for step in (output.attentions or ())[1:]:
                    if step[i] is not None:
                        logger.save_attention(step[i])
        return {i: logger.get_anchor_map() for i, logger in loggers.items()}
    finally:
        for i, logger in loggers.items():
            manager = model.model.layers[i].self_attn.hook_manager
            manager.unregister("after_softmax", logger.save_attention)
