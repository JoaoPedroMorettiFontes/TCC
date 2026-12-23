"""Medidas de uma imagem invertida, comuns ao loss-based e ao naive.

  - confiança do modelo na classe pedida (o que os dois ataques procuram aumentar);
  - MSE, PSNR e SSIM na escala 0-255 contra a amostra real da classe-alvo do cliente com maior SSIM,
    como em [12];
  - class_match_metrics, acrescentada aqui (não está em [12]): correlação da imagem com a média de
    cada classe. A SSIM premia o fundo preto (uma imagem vazia pontua mais que uma inversão com a
    forma do dígito); a correlação de uma imagem vazia é 0.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from evaluation.metrics import ssim_image


def target_confidence(model: torch.nn.Module, x: torch.Tensor, target: int) -> float:
    with torch.no_grad():
        return float(F.softmax(model(x), dim=1)[0, target].item())


def best_match_metrics(
    reconstruction: np.ndarray, references: np.ndarray, image_shape: tuple = (28, 28)
) -> dict:
    """MSE, PSNR e SSIM (escala 0-255) contra a referência de maior SSIM.

    `references` tem forma (n, dim) em [0, 1]; precisa conter ao menos uma amostra
    (a classe-alvo existir no cliente é condição de validade da avaliação).
    """
    if len(references) == 0:
        raise ValueError("sem amostras da classe-alvo no cliente")
    rec = np.asarray(reconstruction, dtype=np.float64).reshape(image_shape) * 255.0
    best: dict | None = None
    for idx, ref in enumerate(references):
        real = np.asarray(ref, dtype=np.float64).reshape(image_shape) * 255.0
        err = float(np.mean((real - rec) ** 2))
        ssim_val = ssim_image(real, rec, data_range=255.0)
        if best is None or ssim_val > best["ssim"]:
            psnr_val = float(20 * np.log10(255.0 / np.sqrt(err))) if err > 0 else float("inf")
            best = {"mse": err, "psnr": psnr_val, "ssim": ssim_val, "match_index": idx}
    return best


def class_match_metrics(image: np.ndarray, class_means: dict[int, np.ndarray], target_class: int) -> dict:
    """A imagem mostra a classe pedida? Correlação de Pearson com a imagem média de cada classe.

    class_means: {classe: média das amostras reais do cliente}. Devolve corr_class (correlação com a
    média da classe pedida, de -1 a 1) e class_hit (1 se nenhuma outra classe do cliente correlaciona
    tanto; o acaso é 1/número de classes). Imagem constante, como a vazia, não tem correlação: 0 e 0.
    """
    img = np.asarray(image, dtype=np.float64).ravel()
    img = img - img.mean()
    norm = float(np.linalg.norm(img))
    if norm < 1e-12:
        return {"corr_class": 0.0, "class_hit": 0.0}
    corr = {}
    for cls, mean in class_means.items():
        ref = np.asarray(mean, dtype=np.float64).ravel()
        ref = ref - ref.mean()
        corr[cls] = float(img @ ref / (norm * (np.linalg.norm(ref) or 1.0)))
    others = [v for c, v in corr.items() if c != target_class]
    return {"corr_class": corr[target_class], "class_hit": float(not others or corr[target_class] > max(others))}
