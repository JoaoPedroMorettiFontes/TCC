"""Inversão de modelo sobre pesos de cliente: ataques "loss-based" e "naive".

Portados do artigo SBSeg 2025 (Manhaes, Ferreira, Thomaz, Campista; código MIT em
github.com/GTA-UFRJ/Model-Inversion-DP-Module, MNIST_FL_inversion_comparison.py) para
PyTorch, de modo a operar sobre qualquer modelo da plataforma.

Fidelidade ao original (verificada no código, não só no texto do artigo):
  - loss-based: imagem inicial nula; descida de gradiente na entropia cruzada da
    classe-alvo; clip em [0, 1] a cada passo; 3000 iterações; taxa 0.01. O código
    original declara momentum=0.9 mas não o aplica (velocity = -lr * grad), então o
    padrão aqui é momentum=0.0; o parâmetro existe para estudar o efeito.
  - naive: imagem inicial com 50 pixels aleatórios em U(0.5, 1); a cada iteração
    perturba 30 pixels com N(0, 0.02), aceita se a confiança da classe-alvo não
    diminui; para ao atingir 0.999 ou 3000 iterações.
  - métricas (MSE, PSNR, SSIM) na escala 0-255, contra a amostra real da classe-alvo
    do cliente com maior SSIM.

Acrescentado aqui (não está no original): class_match_metrics, a correlação da imagem com a média
de cada classe. A SSIM premia o fundo preto (uma imagem vazia pontua mais que uma inversão com a
forma do dígito); a correlação de uma imagem vazia é 0.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from evaluation.metrics import ssim_image
from attacks.visual import quantize, snapshot_steps
from experiments import progress


def _target_confidence(model: torch.nn.Module, x: torch.Tensor, target: int) -> float:
    with torch.no_grad():
        return float(F.softmax(model(x), dim=1)[0, target].item())


def invert_loss_based(
    model: torch.nn.Module,
    target_class: int,
    input_dim: int = 784,
    iterations: int = 3000,
    learning_rate: float = 0.01,
    momentum: float = 0.0,
    progress_info: dict | None = None,
    frames: list | None = None,
) -> tuple[np.ndarray, dict]:
    """Reconstrói uma entrada minimizando a entropia cruzada da classe-alvo.

    frames: lista que recebe a imagem nas iterações de snapshot_steps(iterations), para a interface
    mostrar a imagem se formando. Só copia; não muda o cálculo.

    progress_info: identificação (classe, método, alvo/controle) dos eventos "inversion"
    emitidos durante a otimização quando o acompanhamento ao vivo está ativo.
    """
    model.eval()
    x = torch.zeros(1, input_dim, dtype=torch.float32)
    velocity = torch.zeros_like(x)
    target = torch.tensor([target_class], dtype=torch.long)
    last_loss = float("nan")
    live = progress.active()
    every = max(1, iterations // 100)
    ticks = set(snapshot_steps(iterations)) if frames is not None else set()
    if 0 in ticks:
        frames.append(quantize(x.numpy()[0]))
    for it in range(iterations):
        x.requires_grad_(True)
        loss = F.cross_entropy(model(x), target)
        (grad,) = torch.autograd.grad(loss, x)
        last_loss = float(loss.item())
        with torch.no_grad():
            velocity = momentum * velocity - learning_rate * grad
            x = (x.detach() + velocity).clamp_(0.0, 1.0)
        if it + 1 in ticks:
            frames.append(quantize(x.numpy()[0]))
        if live and (it % every == 0 or it == iterations - 1):
            progress.emit("inversion", **(progress_info or {}), it=it + 1, iterations=iterations,
                          loss=last_loss, force=it in (0, iterations - 1),
                          image=progress.encode_images(x.numpy(), shape=(28, 28)))
    return x.detach().reshape(-1).numpy().astype(np.float64), {
        "iterations": iterations,
        "final_loss": last_loss,
        "final_confidence": _target_confidence(model, x, target_class),
    }


def invert_naive(
    model: torch.nn.Module,
    target_class: int,
    seed: int,
    input_dim: int = 784,
    target_certainty: float = 0.999,
    max_iterations: int = 3000,
    init_pixels: int = 50,
    perturbation_pixels: int = 30,
    sigma: float = 0.02,
    progress_info: dict | None = None,
    frames: list | None = None,
) -> tuple[np.ndarray, dict]:
    """Escalada por perturbação localizada aceita quando não reduz a confiança.

    frames: como em invert_loss_based; se a busca para antes, a última imagem se repete até o fim.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    x = np.zeros(input_dim, dtype=np.float32)
    active = rng.choice(input_dim, init_pixels, replace=False)
    x[active] = rng.uniform(0.5, 1.0, size=init_pixels).astype(np.float32)

    certainty = _target_confidence(model, torch.from_numpy(x)[None], target_class)
    iterations = 0
    live = progress.active()
    every = max(1, max_iterations // 100)
    ticks = snapshot_steps(max_iterations) if frames is not None else []
    if ticks:
        frames.append(quantize(x))
    while certainty < target_certainty and iterations < max_iterations:
        candidate = x.copy()
        idx = rng.choice(input_dim, perturbation_pixels, replace=False)
        candidate[idx] += rng.normal(0.0, sigma, size=perturbation_pixels).astype(np.float32)
        np.clip(candidate, 0.0, 1.0, out=candidate)
        new_certainty = _target_confidence(model, torch.from_numpy(candidate)[None], target_class)
        if new_certainty >= certainty:
            x, certainty = candidate, new_certainty
        iterations += 1
        if iterations in ticks:
            frames.append(quantize(x))
        if live and iterations % every == 0:
            progress.emit("inversion", **(progress_info or {}), it=iterations, iterations=max_iterations,
                          confidence=certainty, image=progress.encode_images(x, shape=(28, 28)))
    if live:
        progress.emit("inversion", **(progress_info or {}), it=iterations, iterations=max_iterations,
                      confidence=certainty, force=True, image=progress.encode_images(x, shape=(28, 28)))
    if ticks:
        frames.extend([quantize(x)] * (len(ticks) - len(frames)))
    return x.astype(np.float64), {"iterations": iterations, "final_confidence": certainty}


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
