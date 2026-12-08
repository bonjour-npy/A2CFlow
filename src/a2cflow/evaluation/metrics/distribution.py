import numpy as np
from scipy.linalg import sqrtm


def compute_frechet_distance(reference: np.ndarray, restored: np.ndarray) -> float:
    ref_mean = reference.mean(axis=0)
    gen_mean = restored.mean(axis=0)
    mean_term = np.square(ref_mean - gen_mean).sum()
    if max(len(reference), len(restored)) < reference.shape[1]:
        # For small sample sets, the nuclear norm gives the same covariance
        # cross term without a large square root of a rank-deficient matrix.
        ref = (reference.astype(np.float64) - ref_mean) / np.sqrt(len(reference) - 1)
        gen = (restored.astype(np.float64) - gen_mean) / np.sqrt(len(restored) - 1)
        cross_term = np.linalg.svd(ref @ gen.T, compute_uv=False).sum()
        covariance_term = np.square(ref).sum() + np.square(gen).sum() - 2 * cross_term
        return float(mean_term + max(0.0, covariance_term))

    ref_cov = np.cov(reference, rowvar=False)
    gen_cov = np.cov(restored, rowvar=False)
    cross_term = sqrtm(ref_cov @ gen_cov)
    return float(np.real(mean_term + np.trace(ref_cov + gen_cov - 2 * cross_term)))
