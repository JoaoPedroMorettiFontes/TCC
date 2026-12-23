"""Métricas de privacidade e utilidade."""

from __future__ import annotations

import numpy as np
import torch


def relative_l2(recovered: np.ndarray, target: np.ndarray) -> float:
    """Erro relativo L2 ||r - t|| / ||t||."""
    target = np.asarray(target, dtype=np.float64)
    denom = float(np.linalg.norm(target))
    if denom == 0.0:
        return float("nan")
    return float(np.linalg.norm(np.asarray(recovered, dtype=np.float64) - target) / denom)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2))


def psnr(a: np.ndarray, b: np.ndarray, max_val: float = 1.0) -> float:
    err = mse(a, b)
    if err == 0.0:
        return float("inf")
    return float(10.0 * np.log10(max_val**2 / err))


def ssim_image(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    """SSIM entre duas imagens 2D, via scikit-image (janela uniforme 7x7, padrão da biblioteca)."""
    from skimage.metrics import structural_similarity

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(structural_similarity(a, b, data_range=data_range))


def recovery_metrics(recovered: np.ndarray, target: np.ndarray) -> dict:
    return {
        "rel_l2": relative_l2(recovered, target),
        "cosine": cosine_similarity(recovered, target),
        "mse": mse(recovered, target),
    }


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int = 512,
    device: str = "cpu",
) -> dict:
    """Avalia acurácia e perda média do modelo sobre um conjunto."""
    model = model.to(device)
    model.eval()
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = 0
    for start in range(0, len(x), batch_size):
        xb = x[start : start + batch_size].to(device)
        yb = y[start : start + batch_size].to(device)
        logits = model(xb)
        total_loss += float(loss_fn(logits, yb).item())
        correct += int((logits.argmax(dim=1) == yb).sum().item())
    return {
        "accuracy": correct / len(x),
        "loss": total_loss / len(x),
        "num_samples": int(len(x)),
    }
