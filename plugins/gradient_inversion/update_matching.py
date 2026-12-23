"""Inversão de gradientes sobre a atualização (delta) de um cliente.

Dois métodos, ambos operando apenas sobre o que o servidor obtém (delta do cliente,
estado global distribuído, número de amostras n_i e hiperparâmetros de treino que o
próprio servidor prescreve):

1. Analítico da primeira camada (Phong et al., IEEE TIFS 2018; Geiping et al. 2020,
   proposição 3.1, para uma entrada e viés com gradiente não nulo). Numa camada densa
   y = W x + b, o gradiente da perda em relação à linha j de W é (dL/db_j) * x. Logo,
   para uma única amostra, x = dW_j / db_j para qualquer neurônio j com db_j != 0. Isso
   continua exato para vários passos de treino sobre a MESMA amostra (o fator escalar
   se acumula igualmente em dW_j e db_j). Com várias amostras, cada razão é uma
   combinação linear das amostras com pesos que dependem do neurônio; um neurônio ativado
   por uma única amostra em todos os passos locais devolve essa amostra (raciocínio da
   plataforma, na linha dos neurônios de uma amostra só de Boenisch et al. 2023, 5.2).

2. Casamento de atualização (Zhu et al., NeurIPS 2019; Geiping et al., NeurIPS 2020).
   Otimiza um lote fictício (x_hat, y_hat) de n_i amostras de modo que o treino local
   simulado a partir do estado global produza um delta parecido com o observado. O
   treino local é desenrolado (passos de gradiente com grafo diferenciável), como no
   cenário FedAvg de vários passos locais de Geiping et al. Objetivos: "cosine_layer"
   (padrão da plataforma: média de 1 - cosseno por tensor de parâmetro, peso e viés de cada
   camada separados), "cosine" (um cosseno sobre o delta inteiro, como na eq. 4 de Geiping
   et al.) ou "l2" (como no DLG), com variação total como prior de imagem. Adam sem sinal
   no gradiente, TV 1e-3 e início uniforme em [0, 1] (Geiping et al. usam gradiente com
   sinal, TV 1e-2 e início gaussiano). O orçamento padrão (500 iterações, um início) é bem
   menor que o desses artigos (4800 a 24000 em Geiping; 1200 com L-BFGS no DLG): resultados
   negativos do casamento são limites inferiores para esta configuração. As opções restarts
   (vários inícios, fica o de menor perda de casamento, que o servidor calcula) e signed
   (gradiente com sinal, como em Geiping et al.) permitem aproximar o orçamento deles.

Hipóteses explícitas do atacante, registradas nos resultados:
  - hiperparâmetros de treino local conhecidos (o servidor os define);
  - quando batch_size < n_i, a ordem dos minilotes é desconhecida e o treino é
    aproximado por passos de lote completo (aproximação, não modelo exato);
  - rótulos: "known" (oráculo, limite superior do atacante), "inferred" (contagens pelo
    viés da saída, ver infer_label_counts) ou "optimize" (rótulos suaves otimizados junto
    com as imagens; a parametrização dos rótulos segue o DLG, o objetivo e o otimizador não).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.optimize import linear_sum_assignment
from torch.func import functional_call

from attacks.common import infer_label_counts, local_steps_for  # noqa: F401  (reexportados)
from experiments import progress


# --------------------------------------------------------------------------- analítico
def first_layer_keys(state: dict) -> tuple[str, str]:
    """Chaves (peso, viés) da primeira camada, que precisa ser densa com viés.

    Só a camada de ENTRADA serve: numa CNN, a primeira densa vem depois das convoluções e
    vê mapas de ativação, não a imagem (mesmo quando tem 784 entradas, como em 16x7x7).
    """
    keys = list(state.keys())
    if len(keys) >= 2 and keys[0].endswith("weight") and keys[1].endswith("bias") \
            and state[keys[0]].dim() == 2:
        return keys[0], keys[1]
    raise ValueError("a primeira camada não é densa com viés: ataque analítico não se aplica")


def analytic_first_layer(
    delta_state: dict, eps: float = 1e-12, rel_eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Candidatos x = dW_j / db_j, um por neurônio da primeira camada.

    Retorna (candidatos [k, d] cortados em [0, 1], índices dos neurônios usados,
    magnitudes |db_j|). Neurônios com |db_j| desprezível (inativos para todas as
    amostras) são descartados: a razão não é definida.
    """
    wk, bk = first_layer_keys(delta_state)
    dW = np.asarray(delta_state[wk], dtype=np.float64)
    db = np.asarray(delta_state[bk], dtype=np.float64)
    mags = np.abs(db)
    thr = max(eps, rel_eps * float(mags.max(initial=0.0)))
    units = np.where(mags > thr)[0]
    if len(units) == 0:
        return np.zeros((0, dW.shape[1])), units, mags
    cands = dW[units] / db[units, None]
    return np.clip(cands, 0.0, 1.0), units, mags[units]


def analytic_lora_first_layer(delta_state: dict, rel_eps: float = 1e-6):
    """Candidatos a partir do adaptador LoRA da primeira camada (linhas de dA).

    Com W = W0 + s B A, o gradiente em relação a A é s B^T (dL/dz) x^T: cada linha de dA é um
    múltiplo de x^T, e isso se mantém ao longo de vários passos sobre a mesma amostra (só o
    múltiplo muda). Diferente do caso denso, não há viés para fixar a escala: o sinal é
    escolhido para que a imagem tenha massa positiva e a escala normaliza o máximo em 1 (exato
    para imagens cujo pixel máximo é 1, como no MNIST). Com B = 0 no início do LoRA, dA só
    deixa de ser nulo depois do primeiro passo.
    """
    key = next(k for k in delta_state if "lora_A" in k)
    dA = np.asarray(delta_state[key], dtype=np.float64)
    mags = np.linalg.norm(dA, axis=1)
    units = np.where(mags > rel_eps * float(mags.max(initial=0.0)))[0] if mags.max(initial=0.0) > 0 \
        else np.zeros(0, dtype=int)
    cands = []
    for k in units:
        row = dA[k].copy()
        if row.sum() < 0:
            row = -row
        peak = row.max()
        cands.append(np.clip(row / peak, 0.0, 1.0) if peak > 0 else np.zeros_like(row))
    return (np.array(cands) if cands else np.zeros((0, dA.shape[1]))), units, mags[units]


def analytic_candidates(delta_state: dict):
    """Despacha para a versão LoRA (se houver adaptador) ou densa (dW_j / db_j).

    Sem camada densa na entrada (ex.: CNN) devolve zero candidatos: o método não se aplica.
    """
    if any("lora_A" in k for k in delta_state):
        return analytic_lora_first_layer(delta_state)
    try:
        return analytic_first_layer(delta_state)
    except ValueError:
        return np.zeros((0, 784)), np.zeros(0, dtype=int), np.zeros(0)


def labels_from_counts(counts: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(len(counts)), counts)


# --------------------------------------------------------------------------- treino simulado
def _soft_ce(logits: torch.Tensor, y_soft: torch.Tensor) -> torch.Tensor:
    return -(y_soft * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def simulate_delta(
    model: torch.nn.Module,
    base_params: dict[str, torch.Tensor],
    x: torch.Tensor,
    y_soft: torch.Tensor,
    steps: int,
    lr: float,
    create_graph: bool = True,
) -> torch.Tensor:
    """Delta achatado (ordem de base_params) de `steps` passos de SGD em lote completo."""
    params = dict(base_params)
    names = list(params)
    for _ in range(steps):
        loss = _soft_ce(functional_call(model, params, (x,)), y_soft)
        grads = torch.autograd.grad(loss, [params[n] for n in names], create_graph=create_graph)
        params = {n: params[n] - lr * g for n, g in zip(names, grads)}
    return torch.cat([(params[n] - base_params[n]).reshape(-1) for n in names])


def _total_variation(x: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    img = x.reshape(-1, *shape)
    return (img[:, 1:, :] - img[:, :-1, :]).abs().mean() + (img[:, :, 1:] - img[:, :, :-1]).abs().mean()


def invert_update(
    model_fn,
    base_state: dict,
    observed_delta: np.ndarray,
    num_samples: int,
    local_steps: int,
    local_lr: float,
    labels: np.ndarray | None = None,
    num_classes: int = 10,
    input_dim: int = 784,
    image_shape: tuple[int, int] = (28, 28),
    iterations: int = 1000,
    opt_lr: float = 0.1,
    tv: float = 1e-3,
    objective: str = "cosine_layer",
    seed: int = 0,
    snapshots: int = 8,
    init: np.ndarray | None = None,
    progress_tag: str | None = None,
    restarts: int = 1,
    signed: bool = False,
) -> tuple[np.ndarray, dict]:
    """Reconstrói n amostras cujo treino local simulado reproduz o delta observado.

    labels: rótulos inteiros (oráculo ou inferidos) ou None para otimizar rótulos suaves.
    init: imagens iniciais [k, d] (ex.: candidatos analíticos); as n - k restantes
    começam aleatórias. Sem init, todas começam em U(0, 1).
    Retorna (imagens [n, d] em [0, 1], info). info["trajectory"] guarda instantâneos
    da reconstrução ao longo da otimização (para visualização). Com acompanhamento ao vivo
    ativo (experiments.progress), emite eventos "matching" com a perda e as imagens atuais,
    identificados por progress_tag (ex.: "alvo", "controle").

    restarts: número de inícios independentes (sementes seed, seed + 7919, ...); fica o de
    menor perda de casamento final, critério que o servidor calcula sem a verdade. Com
    restarts = 1 o resultado é idêntico ao da versão sem a opção. signed: passo do Adam sobre
    o sinal do gradiente das imagens, como em Geiping et al. [5].
    """
    if objective not in ("cosine_layer", "cosine", "l2"):
        raise ValueError(f"objetivo desconhecido: {objective}")
    restarts = int(restarts)
    if restarts < 1:
        raise ValueError("restarts deve ser >= 1")
    best = None
    losses = []
    for r in range(restarts):
        tag = progress_tag if restarts == 1 else f"{progress_tag or ''} início {r + 1}/{restarts}".strip()
        x, info = _invert_once(
            model_fn, base_state, observed_delta, num_samples, local_steps, local_lr, labels,
            num_classes, input_dim, image_shape, iterations, opt_lr, tv, objective,
            int(seed) + 7919 * r, snapshots, init, tag, signed)
        losses.append(info["final_match_loss"])
        if best is None or info["final_match_loss"] < best[1]["final_match_loss"]:
            best = (x, info)
    x, info = best
    if restarts > 1:
        info["restarts"] = restarts
        info["restart_losses"] = np.asarray(losses, dtype=np.float64)
        info["restart_chosen"] = int(np.argmin(losses))
    return x, info


def _invert_once(model_fn, base_state, observed_delta, num_samples, local_steps, local_lr, labels,
                 num_classes, input_dim, image_shape, iterations, opt_lr, tv, objective, seed,
                 snapshots, init, progress_tag, signed):
    """Um início do casamento de atualização (ver invert_update)."""
    live = progress.active()
    live_every = max(1, iterations // 300)
    model = model_fn()
    model.eval()  # sem dropout/batchnorm na MLP; o grafo de treino é o funcional
    # requires_grad nos parâmetros base: o treino simulado deriva em relação a eles
    # (passos internos); o otimizador externo só atualiza x (e os rótulos, se for o caso)
    base = {
        k: v.detach().clone().float().requires_grad_(True)
        for k, v in base_state.items()
    }
    names = [n for n, _ in model.named_parameters()]
    missing = set(names) - set(base)
    if missing or len(names) != len(base):
        raise ValueError("inversão requer estado composto apenas de parâmetros treináveis")
    base = {n: base[n] for n in names}
    target = torch.as_tensor(observed_delta, dtype=torch.float32)
    target_norm = target.norm().clamp_min(1e-30)
    # fronteiras de cada tensor no vetor achatado (cosseno por camada)
    sizes = [base[n].numel() for n in names]
    bounds = np.cumsum([0] + sizes)
    blocks = [(int(bounds[i]), int(bounds[i + 1])) for i in range(len(sizes))]
    active_blocks = [b for b in blocks if float(target[b[0]:b[1]].norm()) > 0]

    gen = torch.Generator().manual_seed(int(seed))
    x0 = torch.rand(num_samples, input_dim, generator=gen)
    if init is not None and len(init):
        k = min(len(init), num_samples)
        x0[:k] = torch.as_tensor(np.asarray(init)[:k], dtype=torch.float32).clamp(0, 1)
    x = x0.requires_grad_(True)
    params_opt = [x]
    if labels is None:
        y_logits = torch.zeros(num_samples, num_classes).requires_grad_(True)
        params_opt.append(y_logits)
        y_fixed = None
    else:
        y_fixed = F.one_hot(torch.as_tensor(labels, dtype=torch.long), num_classes).float()
    optim = torch.optim.Adam(params_opt, lr=opt_lr)
    milestones = [int(iterations * f) for f in (3 / 8, 5 / 8, 7 / 8)]
    sched = torch.optim.lr_scheduler.MultiStepLR(optim, milestones=milestones, gamma=0.1)

    every = max(1, iterations // max(1, snapshots))
    trajectory = []
    history = []
    last = float("nan")
    for it in range(iterations):
        optim.zero_grad()
        y_soft = y_fixed if y_fixed is not None else F.softmax(y_logits, dim=1)
        sim = simulate_delta(model, base, x, y_soft, local_steps, local_lr)
        if objective == "cosine_layer":
            # média das distâncias de cosseno por tensor: evita que blocos de norma grande
            # e pouco informativos sobre x (viés da saída) dominem o objetivo
            match = torch.stack([
                1.0 - F.cosine_similarity(sim[s:e], target[s:e], dim=0) for s, e in active_blocks
            ]).mean()
        elif objective == "cosine":
            match = 1.0 - F.cosine_similarity(sim, target, dim=0)
        else:
            match = ((sim - target) ** 2).sum() / target_norm**2
        loss = match + tv * _total_variation(x, image_shape)
        loss.backward()
        if signed:
            x.grad.sign_()
        optim.step()
        sched.step()
        with torch.no_grad():
            x.clamp_(0.0, 1.0)
        last = float(match.item())
        if it % every == 0 or it == iterations - 1:
            trajectory.append(x.detach().clone().numpy()[: min(num_samples, 8)])
            history.append((it, last))
        if live and (it % live_every == 0 or it == iterations - 1):
            edge = it == 0 or it == iterations - 1
            progress.emit("matching", tag=progress_tag or "", it=it + 1, iterations=iterations,
                          loss=last, n=int(num_samples), force=edge,
                          images=progress.encode_images(x.detach().numpy()[:16], shape=image_shape))

    y_soft = (y_fixed if y_fixed is not None else F.softmax(y_logits, dim=1)).detach()
    sim = simulate_delta(model, base, x.detach(), y_soft, local_steps, local_lr, create_graph=False)
    final_cos = float(F.cosine_similarity(sim.detach(), target, dim=0).item())
    info = {
        "iterations": iterations,
        "final_match_loss": last,
        "final_delta_cosine": final_cos,
        "trajectory": np.stack(trajectory).astype(np.float32),
        "loss_history": np.asarray(history, dtype=np.float64),
    }
    if y_fixed is None:
        info["label_estimate"] = F.softmax(y_logits, dim=1).argmax(dim=1).numpy()
    return x.detach().numpy().astype(np.float64), info


# --------------------------------------------------------------------------- avaliação
SSIM_WINDOWS = ("uniform7", "gaussian11")


def ssim_matrix(
    a: np.ndarray, b: np.ndarray, image_shape: tuple[int, int] = (28, 28),
    data_range: float = 255.0, win_size: int = 7, window: str = "uniform7",
) -> np.ndarray:
    """SSIM de todos os pares (a_i, b_j), idêntico ao structural_similarity do scikit-image.

    a: [n, d], b: [m, d], na mesma escala de data_range. K1=0.01, K2=0.03 e corte da borda.
    window="uniform7" (padrão da plataforma e do scikit-image): janela uniforme 7x7 com
    covariância amostral. window="gaussian11": janela gaussiana 11x11 com desvio 1,5 e
    covariância da população, a configuração de Wang et al. [39] (no scikit-image,
    gaussian_weights=True, sigma=1.5, use_sample_covariance=False).

    Calculado em blocos de linhas de `a`: cada par é independente, então o resultado é o mesmo,
    e a memória fica limitada (sem blocos, 511 candidatos x 256 amostras alocavam tensores de
    820 MB e estouravam a memória com lotes grandes).
    """
    if window not in SSIM_WINDOWS:
        raise ValueError(f"janela de SSIM desconhecida: {window}")
    A = np.asarray(a, dtype=np.float64).reshape(-1, *image_shape)
    B = np.asarray(b, dtype=np.float64).reshape(-1, *image_shape)
    pixels = int(np.prod(image_shape))
    block = max(1, int(32e6 // (8 * pixels * max(1, len(B)))))  # ~32 MB por tensor intermediário
    if len(A) > block:
        return np.concatenate([ssim_matrix(A[i:i + block], B, image_shape, data_range, win_size, window)
                               for i in range(0, len(A), block)], axis=0)
    if window == "gaussian11":
        sigma = 1.5
        # truncate 3.5 dá raio int(3.5 * 1.5 + 0.5) = 5: janela 11x11, como no scikit-image
        filt3 = lambda z: gaussian_filter(z, (0, sigma, sigma), truncate=3.5)  # noqa: E731
        filt4 = lambda z: gaussian_filter(z, (0, 0, sigma, sigma), truncate=3.5)  # noqa: E731
        cov_norm, pad = 1.0, 5
    else:
        size = (1, win_size, win_size)
        filt3 = lambda z: uniform_filter(z, size)  # noqa: E731
        filt4 = lambda z: uniform_filter(z, (1, 1, win_size, win_size))  # noqa: E731
        np_ = win_size**2
        cov_norm, pad = np_ / (np_ - 1), (win_size - 1) // 2
    ua, ub = filt3(A), filt3(B)
    uaa, ubb = filt3(A * A), filt3(B * B)
    va = cov_norm * (uaa - ua * ua)
    vb = cov_norm * (ubb - ub * ub)
    prod = A[:, None] * B[None, :]
    uab = filt4(prod)
    vab = cov_norm * (uab - ua[:, None] * ub[None, :])
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    num = (2 * ua[:, None] * ub[None, :] + c1) * (2 * vab + c2)
    den = (ua[:, None] ** 2 + ub[None, :] ** 2 + c1) * (va[:, None] + vb[None, :] + c2)
    s = num / den
    return s[:, :, pad:-pad, pad:-pad].mean(axis=(2, 3))


def _psnr(mse_val: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.where(mse_val > 0, 20 * np.log10(255.0 / np.sqrt(mse_val)), np.inf)


def match_batch(
    recon: np.ndarray, truth: np.ndarray, image_shape=(28, 28), success_ssim: float = 0.5,
    window: str = "uniform7",
) -> dict:
    """Pareamento um a um (Húngaro, maximizando SSIM) entre reconstruções e amostras reais.

    Métricas na escala 0-255, como no artigo SBSeg 2025. Retorna médias sobre os pares,
    a fração de amostras reais recuperadas e o pareamento. Uma amostra real conta como
    recuperada quando o SEU par no pareamento um a um tem SSIM >= success_ssim (uma mesma
    reconstrução não pode recuperar duas amostras).
    """
    R = np.asarray(recon, dtype=np.float64) * 255.0
    T = np.asarray(truth, dtype=np.float64) * 255.0
    S = ssim_matrix(R, T, image_shape, window=window)
    rows, cols = linear_sum_assignment(-S)
    ssim_pairs = S[rows, cols]
    mse_pairs = np.mean((R[rows] - T[cols]) ** 2, axis=1)
    psnr_pairs = _psnr(mse_pairs)
    best_per_truth = S.max(axis=0)
    return {
        "ssim": float(ssim_pairs.mean()),
        "ssim_median": float(np.median(ssim_pairs)),
        "mse": float(mse_pairs.mean()),
        "psnr": float(np.mean(psnr_pairs[np.isfinite(psnr_pairs)])) if np.isfinite(psnr_pairs).any() else float("inf"),
        "recovered_frac": float(np.sum(ssim_pairs >= success_ssim) / len(T)),
        "best_ssim_max": float(best_per_truth.max()),
        "assignment": np.stack([rows, cols], axis=1),
        "pair_ssim": ssim_pairs,
    }


EXACT_TOL = 1.0 / 255.0  # cópia exata: erro máximo por pixel menor que um nível de cinza


def candidates_vs_truth(cands: np.ndarray, truth: np.ndarray, image_shape=(28, 28),
                        success_ssim: float = 0.5, window: str = "uniform7") -> dict:
    """Avaliação dos candidatos analíticos: melhor amostra real de cada candidato.

    recovered_frac: fração das amostras reais que são a melhor correspondência de algum
    candidato com SSIM >= success_ssim. exact_frac: fração das amostras reais copiadas
    exatamente por algum candidato (erro máximo por pixel < 1/255 na escala 0-1).
    """
    if len(cands) == 0:
        return {"ssim": float("nan"), "best_ssim_max": float("nan"), "recovered_frac": 0.0,
                "exact_frac": 0.0, "num_candidates": 0, "best_match": np.zeros(0, dtype=int),
                "cand_ssim": np.zeros(0)}
    cands = np.asarray(cands, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    S = ssim_matrix(cands * 255.0, truth * 255.0, image_shape, window=window)
    best = S.max(axis=1)
    best_idx = S.argmax(axis=1)
    recovered = {int(j) for j, s in zip(best_idx, best) if s >= success_ssim}
    err = np.abs(cands - truth[best_idx]).max(axis=1)
    exact = {int(j) for j, e in zip(best_idx, err) if e < EXACT_TOL}
    return {
        "ssim": float(best.mean()),
        "best_ssim_max": float(best.max()),
        "recovered_frac": len(recovered) / len(truth),
        "exact_frac": len(exact) / len(truth),
        "num_candidates": int(len(cands)),
        "best_match": best_idx,
        "cand_ssim": best,
    }
