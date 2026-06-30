import numpy as np
import torch
import torch.nn as nn
from scipy.fft import dctn, idctn


class FrequencyCue(nn.Module):
    def __init__(self, alpha=0.33, mode="highpass"):
        super().__init__()
        self.alpha = alpha
        self.mode = mode

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            return [self._process_single(img) for img in x]
        return self._process_single(x)

    def _process_single(self, x):
        is_batched = x.dim() == 4
        if not is_batched:
            x = x.unsqueeze(0)

        b, c, h, w = x.shape
        x_np = x.detach().cpu().numpy()

        gray = 0.299 * x_np[:, 0, :, :] + 0.587 * x_np[:, 1, :, :] + 0.114 * x_np[:, 2, :, :]

        out_list = []
        for i in range(b):
            dct_coeffs = dctn(gray[i], type=2, norm="ortho")
            mask = self._make_mask(h, w, dct_coeffs.dtype)
            filtered = dct_coeffs * mask
            idct_result = idctn(filtered, type=2, norm="ortho")
            out_list.append(idct_result)

        freq = np.stack(out_list, axis=0)
        freq = np.clip(freq, 0, None)
        freq_3ch = np.stack([freq, freq, freq], axis=1)
        result = torch.from_numpy(freq_3ch).to(x.device, x.dtype)

        if not is_batched:
            result = result.squeeze(0)
        return result

    def _make_mask(self, h, w, dtype):
        v_max = h - 1
        u_max = w - 1
        u = np.arange(w)
        v = np.arange(h)
        u_grid, v_grid = np.meshgrid(u, v, indexing="xy")

        norm = np.maximum(np.abs(u_grid) / u_max, np.abs(v_grid) / v_max)
        tri = np.maximum(0, 1 - norm / self.alpha)

        if self.mode == "highpass":
            mask = 1.0 - tri
        elif self.mode == "midpass":
            alpha_high = self.alpha + 0.2
            tri_low = np.maximum(0, 1 - norm / self.alpha)
            tri_high = np.maximum(0, 1 - norm / alpha_high)
            mask = tri_high - tri_low
        else:
            mask = np.ones((h, w), dtype=dtype)

        return mask.astype(dtype)
