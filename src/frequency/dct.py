import numpy as np
import torch
import torch.nn as nn
from scipy.fft import dctn, idctn


class FrequencyCue(nn.Module):
    """Paper-faithful frequency-aware cue (RFAM Eq. 1-3).

    Applies a hard triangular high-pass mask in the DCT domain of the
    grayscale image and returns the 3-channel IDCT result. The input must be
    the PRE-normalization [0, 1] float view (the reference computes the DCT on
    the augmented image before ImageNet Normalize).

    ``signed=False`` (default) keeps the historical behaviour: the IDCT
    residual is half-wave rectified to [0, 1]. ``signed=True`` preserves the
    signed residual (clipped to ``signed_clip``) so the frequency stream is not
    forced to discard negative high-frequency energy before normalization.
    The signed path must be fed the augmented [0, 1] view directly; converting
    it to a PIL image would destroy the sign.
    """

    def __init__(self, alpha=0.33, mode="highpass", signed=False, signed_clip=3.0):
        super().__init__()
        self.alpha = alpha
        self.mode = mode
        self.signed = bool(signed)
        self.signed_clip = float(signed_clip)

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
            mask = self.make_mask(h, w, dct_coeffs.dtype)
            filtered = dct_coeffs * mask
            idct_result = idctn(filtered, type=2, norm="ortho")
            out_list.append(idct_result)

        freq = np.stack(out_list, axis=0)
        if self.signed:
            freq = np.clip(freq, -self.signed_clip, self.signed_clip)
        else:
            freq = np.clip(freq, 0, 1)
        freq_3ch = np.stack([freq, freq, freq], axis=1)
        result = torch.from_numpy(freq_3ch).to(x.device, x.dtype)

        if not is_batched:
            result = result.squeeze(0)
        return result

    def make_mask(self, h, w, dtype=np.float32):
        """Hard triangular mask in the DCT domain.

        High-pass: zero the top-left triangle, spelled exactly like the
        reference ``high_pass_filter`` loop: ``mask[i, j] = 0`` for
        ``i < round(alpha * w)`` and ``j < round(alpha * w) - i - 1``
        (equivalent to ``i + j < round(alpha * w) - 1``). The analytic
        region ``{(u, v) : u/u_max + v/v_max < alpha}`` differs from this
        loop spelling by at most one coefficient row at the boundary, so the
        loop spelling is kept to match the reference output exactly.

        Mid-pass: additionally zero the bottom-right triangle mirrored about
        the center, matching the reference ``mid_pass_filter``.
        """
        mask = np.ones((h, w), dtype=dtype)
        n = round(self.alpha * w)

        def zero_top_left():
            if n <= 1:
                return
            i = np.arange(n)[:, None]
            j = np.arange(n)[None, :]
            low = (i + j) < (n - 1)
            mask[:n, :n] = np.where(low, 0, mask[:n, :n])

        zero_top_left()

        if self.mode == "midpass":
            if n <= 1:
                return mask
            xx, yy = np.meshgrid(np.arange(n), np.arange(n), indexing="xy")
            low = yy < (n - xx - 1)
            rows = (w - 1 - xx).ravel()[low.ravel()]
            cols = (h - 1 - yy).ravel()[low.ravel()]
            mask[rows, cols] = 0

        return mask
