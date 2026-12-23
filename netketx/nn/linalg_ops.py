def _safe_inverse(x, eps):
    return x / (x**2 + eps)
