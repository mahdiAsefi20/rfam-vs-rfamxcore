import numpy as np

from datasets.base_dataset import make_similarity_map


def _mask_from_patch_values(patch_vals, k, side=10):
    mask = np.zeros((k * side, k * side), dtype=np.float32)
    for i, val in enumerate(patch_vals):
        r, c = divmod(i, k)
        mask[r * side:(r + 1) * side, c * side:(c + 1) * side] = val
    return mask


def _patch_means(mask, k, side=10):
    return np.mean(mask.reshape(k, side, k, side), axis=(1, 3)).flatten()


class TestMakeSimilarityMapEq9:
    def test_shape_is_k2_by_k2(self):
        mask = np.zeros((100, 100), dtype=np.float32)
        sim = make_similarity_map(mask, k=5)
        assert sim.shape == (25, 25)

    def test_all_fake_patch_pair_gives_one(self):
        mask = np.ones((50, 50), dtype=np.float32)
        sim = make_similarity_map(mask, k=5)
        assert np.allclose(sim, 1.0)

    def test_all_real_patch_pair_gives_one(self):
        mask = np.zeros((50, 50), dtype=np.float32)
        sim = make_similarity_map(mask, k=5)
        assert np.allclose(sim, 1.0)

    def test_real_vs_fake_pair_gives_zero(self):
        k = 5
        vals = np.zeros(k * k)
        vals[0] = 1.0
        mask = _mask_from_patch_values(vals, k)
        sim = make_similarity_map(mask, k=k)
        p = _patch_means(mask, k)
        fake_idx = int(np.argmax(p))
        real_idx = int(np.argmin(p))
        assert sim[fake_idx, real_idx] == 0.0
        assert sim[real_idx, fake_idx] == 0.0

    def test_half_fake_pair_gives_quarter(self):
        k = 5
        vals = np.zeros(k * k)
        vals[0] = 1.0
        vals[1] = 0.5
        mask = _mask_from_patch_values(vals, k)
        sim = make_similarity_map(mask, k=k)
        p = _patch_means(mask, k)
        fake = int(np.argmax(p))
        half = int(np.argmin(np.abs(p - 0.5)))
        assert np.isclose(sim[fake, half], 1 - (p[fake] - p[half]) ** 2)

    def test_mask_values_are_patch_means(self):
        k = 5
        vals = np.zeros(k * k)
        vals[:3] = 1.0
        mask = _mask_from_patch_values(vals, k)
        p = _patch_means(mask, k)
        assert np.allclose(p[:3], 1.0)
        assert np.allclose(p[3:], 0.0)
