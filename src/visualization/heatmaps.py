import numpy as np
import torch
import torch.nn.functional as F


def generate_attention_heatmap(model, image, freq_cue):
    if image.dim() == 3:
        image = image.unsqueeze(0)
    if freq_cue.dim() == 3:
        freq_cue = freq_cue.unsqueeze(0)

    with torch.no_grad():
        u1_low = model.backbone.block_1(image)
        u2_low = model.backbone.block_1(freq_cue)
        a1_low, _ = model.rfam_low(u1_low, u2_low)

    attn = a1_low[0]
    if attn.dim() == 3:
        attn = attn.unsqueeze(0)
    attn_resized = F.interpolate(attn, size=(image.shape[2], image.shape[3]),
                                 mode="bilinear", align_corners=False)
    attn_map = attn_resized[0, 0].cpu().numpy()

    attn_colored = plt_cmap(attn_map)
    overlay = 0.5 * attn_colored + 0.5 * _input_to_display(image)
    return np.clip(overlay, 0, 1)


def plt_cmap(gray_map):
    gray_norm = np.clip(gray_map, 0, 1)
    colored = np.stack([gray_norm] * 3, axis=-1)
    return colored


def _input_to_display(image):
    img = image[0].cpu().numpy().transpose(1, 2, 0)
    img = np.clip(img * 0.5 + 0.5, 0, 1)
    return img
