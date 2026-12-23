"""Prévia de uma configuração, antes de rodar: rede, clientes, participação e o que o servidor vê.

Sem Streamlit (testável por pytest). Nada aqui treina. O que aparece é calculado pelas mesmas funções
da execução: a partição (data/partitions.py), a escolha dos participantes (FederatedServer, com o
seletor e, se for o caso, a composição proposta pelo ataque) e o modelo (models/). Por isso a prévia
de quem participa em cada rodada coincide com a execução.

Os desenhos são SVG: aparecem na interface e podem ser baixados para o texto (standalone_svg).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from functools import lru_cache
from html import escape

import numpy as np

from attacks.catalogo import fixed_model
from experiments import catalog

# as mesmas cores em toda a prévia
EXPOSED, HIDDEN, IDLE = "#eb6834", "#2a78d6", "#8c8c8c"
STATUS_COLOR = {"exposto": EXPOSED, "na soma": HIDDEN, "fora": IDLE}
STATUS_TEXT = {"exposto": "o servidor vê o modelo deste cliente",
               "na soma": "o servidor só vê este cliente dentro da soma",
               "fora": "não participa da rodada"}


# =========================================================================== cálculo
@lru_cache(maxsize=8)
def train_labels(dataset: str, root: str, params: str = "") -> np.ndarray:
    """Rótulos de treino do conjunto (lidos uma vez por processo)."""
    import json

    from data.datasets import load_dataset_flat

    return load_dataset_flat(dataset, root=root, params=json.loads(params) if params else None)[1].numpy()


def client_histogram(cfg: dict) -> np.ndarray:
    """Matriz [clientes, 10]: quantas amostras de cada classe cada cliente recebe nesta configuração."""
    import json

    from data.partitions import build_partition

    data = cfg["data"]
    params = json.dumps(data["dataset_params"], sort_keys=True) if data.get("dataset_params") else ""
    y = train_labels(data.get("dataset", "mnist"), data.get("root", "data/raw"), params)
    n, seed = int(data["num_clients"]), int(cfg["experiment"].get("seed", 0) or 0)
    parts = build_partition(data, y, n, seed)
    return np.stack([np.bincount(y[np.asarray(parts[c], dtype=int)], minlength=10) for c in range(n)])


@dataclass
class Round:
    """Uma rodada prevista. known: clientes cujo delta o servidor obtém (em claro ou por subtração)."""

    index: int
    participants: list[int]
    frozen: bool
    known: set = field(default_factory=set)
    by_subtraction: set = field(default_factory=set)
    observed: bool = True  # o ataque usa esta rodada (attack.attack_round e aquecimento)

    def status(self, client: int) -> str:
        if client not in self.participants:
            return "fora"
        return "exposto" if client in self.known else "na soma"


def hides_individual(cfg: dict) -> bool:
    comp = catalog.defenses(True).get((cfg.get("defense") or {}).get("name", "none"))
    return bool(comp is not None and comp.hides_individual)


def schedule(cfg: dict) -> list[Round]:
    """Quem participa em cada rodada e o que o servidor passa a conhecer, sem treinar."""
    from experiments.runner import attack_round_of, build_attack, server_config
    from federated.participant_selection import build_selector
    from federated.server import FederatedServer

    n, seed = int(cfg["data"]["num_clients"]), int(cfg["experiment"].get("seed", 0) or 0)
    config, rounds = server_config(cfg), int(cfg["training"]["rounds"])
    attack = build_attack(cfg.get("attack"), model_fn=None, seed=seed) if config.active_composition else None
    server = FederatedServer({}, {c: None for c in range(n)},
                             build_selector(cfg.get("participation") or {}, n, seed), config=config)
    until, start = attack_round_of(cfg) or rounds, int(config.freeze_after_round or 0)
    in_clear = config.observation_mode == "individual" and not hides_individual(cfg)
    visible = set(config.visible_clients) if config.observation_mode == "partial" else set()
    out = []
    for r in range(rounds):
        who = server._select_participants(r, attack=attack)
        known, extra = (set(who), set()) if in_clear else (visible & set(who), set())
        hidden = set(who) - known
        if config.observation_mode == "partial" and len(hidden) == 1:
            known, extra = known | hidden, hidden
        out.append(Round(r, who, bool(config.keep_global_fixed or (start and r >= start)), known, extra,
                         start <= r < until))
    return out


def isolation_round(rounds: list[Round], sizes: np.ndarray, target: int) -> int | None:
    """Primeira rodada em que a matriz P acumulada separa o alvo dos demais (None = nunca).

    O alvo é separável quando o vetor e_alvo está no espaço gerado pelas linhas de P: aí
    pinv(P) A devolve o delta dele. Só vale com o modelo global fixo.
    """
    rows, ends = [], []
    for r in rounds:
        if not r.observed or not r.frozen or not r.participants:
            continue
        w = np.zeros(len(sizes))
        w[r.participants] = np.maximum(sizes[r.participants], 1)
        for c in r.known:
            rows.append(np.eye(len(sizes))[c])
            ends.append(r.index)
            w[c] = 0.0
        if w.any():
            rows.append(w / w.sum())
            ends.append(r.index)
    if not rows or target >= len(sizes):
        return None
    P, e = np.stack(rows), np.eye(len(sizes))[target]

    def separable(k: int) -> bool:
        coef = np.linalg.lstsq(P[:k].T, e, rcond=None)[0]
        return bool(np.linalg.norm(P[:k].T @ coef - e) < 1e-8)

    if not separable(len(P)):
        return None
    lo, hi = 1, len(P)
    while lo < hi:  # acrescentar linhas nunca desfaz a separação: busca binária
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if separable(mid) else (mid + 1, hi)
    return ends[lo - 1]


# =========================================================================== em palavras
def access_text(cfg: dict, rounds: list[Round] | None = None, sizes: np.ndarray | None = None) -> dict:
    """{"vê": [...], "pode": [...], "alvo": "..."}: o acesso do servidor nesta configuração, em frases."""
    server = cfg.get("server") or {}
    obs, hides = server.get("observation", "individual"), hides_individual(cfg)
    visible = sorted({int(c) for c in server.get("visible_clients") or []})
    attack = cfg.get("attack") or {}
    sees = ["o modelo global de cada rodada", "quem participa e com quantas amostras",
            "a soma ponderada das atualizações da rodada"]
    if obs == "individual" and not hides:
        sees.append("**o modelo local de cada cliente**, no momento do envio (modelo global + atualização)")
    elif obs == "partial":
        names = ", ".join(map(str, visible)) or "nenhum"
        sees.append(f"**o modelo local de alguns clientes** ({names})")
    elif obs == "individual":
        sees.append("nenhum modelo local: a defesa escolhida esconde cada envio, e a opção de ver cada cliente "
                    "não tem efeito")
    else:
        sees.append("nenhum modelo local")
    can = []
    if server.get("keep_global_fixed"):
        can.append("mantém o modelo global fixo desde a primeira rodada")
    elif server.get("freeze_after_round"):
        can.append(f"congela o modelo global depois da rodada {server['freeze_after_round']}")
    if server.get("active_composition"):
        can.append("escolhe os participantes de cada rodada como o ataque pedir")
    if server.get("model_manipulation"):
        can.append("envia aos clientes um modelo adulterado")
    out = {"vê": sees, "pode": can, "alvo": ""}
    comp = catalog.attacks(True).get(attack.get("name", "none"))
    if comp is None or not comp.uses_target:
        return out
    target = int(attack.get("target_client") or 0)
    used = [r for r in rounds or [] if r.observed]
    if attack.get("regime") == "global":
        out["alvo"] = "O ataque usa só o modelo global, que o servidor sempre tem."
        return out
    seen = [r for r in used if target in r.known and attack.get("regime") != "aggregate"]
    if seen:
        how = " por subtração (soma menos os clientes visíveis)" if target in seen[-1].by_subtraction else ""
        out["alvo"] = (f"O servidor obtém o modelo do cliente {target}{how}. O ataque usa a última vez em que isso "
                       f"acontece: rodada {seen[-1].index + 1}.")
    elif rounds is not None and sizes is not None and fixed_model(server):
        k = isolation_round(rounds, sizes, target)
        out["alvo"] = (f"O servidor nunca vê o cliente {target} sozinho, mas as somas acumuladas bastam para "
                       f"separá-lo a partir da rodada {k + 1}." if k is not None else
                       f"O servidor não vê o cliente {target}, e as somas destas rodadas não bastam para separá-lo.")
    elif rounds is not None:
        out["alvo"] = (f"O servidor não vê o cliente {target}, e com o modelo mudando a cada rodada as somas não "
                       "bastam para separá-lo.")
    return out


# =========================================================================== SVG
def _svg(width: int, height: int, body: list[str], title: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" role="img" '
            f'aria-label="{escape(title)}" font-family="Source Sans Pro, Helvetica, Arial, sans-serif" '
            f'font-size="12" fill="currentColor"><title>{escape(title)}</title>' + "".join(body) + "</svg>")


def standalone_svg(svg: str) -> str:
    """O mesmo desenho para um arquivo: fundo branco e texto escuro no lugar da cor do tema."""
    return svg.replace("<title>", '<rect width="100%" height="100%" fill="#ffffff"/><title>', 1).replace(
        "currentColor", "#262730")


def image_html(svg: str, dark: bool = False) -> str:
    """O desenho como <img>, na cor de texto do tema. O Streamlit remove o elemento <svg> do st.html, mas não a imagem."""
    data = base64.b64encode(svg.replace("currentColor", "#fafafa" if dark else "#262730").encode("utf-8")).decode()
    label = svg.split('aria-label="', 1)[1].split('"', 1)[0]
    return f'<img src="data:image/svg+xml;base64,{data}" alt="{label}" style="width:100%;height:auto;display:block">'


def _text(x, y, s, size=12, anchor="start", weight="normal", color="currentColor", opacity=1.0) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
            f'fill="{color}" opacity="{opacity}">{escape(str(s))}</text>')


def _line(x1, y1, x2, y2, color="currentColor", width=1.0, opacity=1.0, dash="") -> str:
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
            f'stroke-width="{width}" opacity="{opacity}"{extra}/>')


def _arrow(x1, y1, x2, y2, color="currentColor", width=1.6) -> str:
    ang = np.arctan2(y2 - y1, x2 - x1)
    pts = [(x2, y2)] + [(x2 - 9 * np.cos(ang + s), y2 - 9 * np.sin(ang + s)) for s in (0.42, -0.42)]
    return _line(x1, y1, x2 - 5 * np.cos(ang), y2 - 5 * np.sin(ang), color, width) + \
        f'<polygon points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="{color}"/>'


def _box(x, y, w, h, color="currentColor", fill_opacity=0.06, dash="") -> str:
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{color}" fill-opacity="{fill_opacity}" '
            f'stroke="{color}" stroke-width="1.4"{extra}/>')


def _lock(x, y, color) -> str:
    return (f'<path d="M{x - 5},{y - 2} v-4 a5,5 0 0 1 10,0 v4" fill="none" stroke="{color}" stroke-width="2"/>'
            f'<rect x="{x - 8}" y="{y - 2}" width="16" height="12" rx="2" fill="{color}"/>')


MAX_CLIENTS = 24


def scene_svg(cfg: dict, rnd: Round) -> str:
    """A rodada desenhada: clientes à esquerda, o caminho do envio e o que chega ao servidor."""
    n = int(cfg["data"]["num_clients"])
    server, attack = cfg.get("server") or {}, cfg.get("attack") or {}
    comp = catalog.attacks(True).get(attack.get("name", "none"))
    dcomp = catalog.defenses(True).get((cfg.get("defense") or {}).get("name", "none"))
    target = int(attack.get("target_client") or 0) if comp is not None and comp.uses_target else None
    shown = list(range(min(n, MAX_CLIENTS)))
    if target is not None and target < n and target not in shown:
        shown[-1] = target
    rows = 6 if n <= 12 else 8
    cols = int(np.ceil(len(shown) / rows))
    pos = {c: (42 + 40 * (i // rows), 58 + (232 / rows) * (i % rows) + 116 / rows) for i, c in enumerate(shown)}
    edge = 42 + 40 * (cols - 1) + 18
    sx, sy, vx = 306, 160, 430
    protected = bool(dcomp is not None and dcomp.hides_individual)
    b = [_text(24, 22, "Clientes", 16, weight="600"),
         _text(24, 39, f"{len(rnd.participants)} de {n} participam", 13, opacity=0.75)]
    # caminho dos envios: laranja vai direto ao servidor (ele vê aquele modelo); azul entra na soma
    for c in shown:
        st = rnd.status(c)
        if st == "fora":
            continue
        x, y = pos[c]
        b.append(_line(x + 13, y, sx - 26, sy, HIDDEN, 1.1, 0.5))
        if st == "exposto" and c not in rnd.by_subtraction:
            ty = 70 + 26 * (c % 2)
            b.append(f'<path d="M{x + 13:.1f},{y:.1f} C{edge + 70},{y:.1f} {sx - 40},{ty - 26} {vx - 6},{ty}" '
                     f'fill="none" stroke="{EXPOSED}" stroke-width="1.2" opacity="0.6"/>')
    for c in shown:
        x, y = pos[c]
        st = rnd.status(c)
        color = STATUS_COLOR[st]
        b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="12" fill="{color}" '
                 f'fill-opacity="{0.0 if st == "fora" else 1.0}" stroke="{color}" stroke-width="1.4" '
                 f'opacity="{0.55 if st == "fora" else 1.0}"'
                 + (' stroke-dasharray="3 3"' if st == "fora" else "") + "/>")
        b.append(_text(x, y + 4.5, c, 13, "middle", "600", "currentColor" if st == "fora" else "#ffffff",
                       0.6 if st == "fora" else 1.0))
        if c == target:
            b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="16" fill="none" stroke="currentColor" '
                     f'stroke-width="2"/>')
    if n > len(shown):
        b.append(_text(24, 304, f"+ {n - len(shown)} não desenhados", 13, opacity=0.75))
    # a soma
    b.append(f'<circle cx="{sx}" cy="{sy}" r="26" fill="{HIDDEN}" fill-opacity="0.12" stroke="{HIDDEN}" '
             f'stroke-width="1.6"/>')
    b.append(_lock(sx, sy - 2, HIDDEN) if protected else _text(sx, sy + 7, "Σ", 20, "middle", "600", HIDDEN))
    b.append(_text(sx, sy + 46, dcomp.extra.get("short", dcomp.label.split(" (")[0]) if protected else "soma",
                   13, "middle"))
    b.append(_arrow(sx + 28, sy, vx - 2, sy, HIDDEN))
    if dcomp is not None and not protected:
        b += [_text(sx, sy + 66, "defesa:", 12, "middle", opacity=0.75),
              _text(sx, sy + 82, dcomp.label.split(" (")[0].lower(), 13, "middle")]
    # servidor
    active = bool(rnd.frozen or server.get("active_composition") or server.get("model_manipulation"))
    b += [_box(vx, 40, 202, 212), _text(vx + 12, 62, "Servidor", 16, weight="600"),
          _text(vx + 84, 62, "ativo" if active else "passivo", 13, opacity=0.75),
          _text(vx + 12, 84, "Nesta rodada vê:", 13, opacity=0.75)]
    known = sorted(rnd.known)
    label = "modelo de: " + ", ".join(map(str, known)) if len(known) <= 5 else f"modelo de {len(known)} clientes"
    lines = [(True, "o modelo global", "currentColor"), (True, "a soma dos envios", HIDDEN),
             (bool(known), label if known else "nenhum modelo local", EXPOSED if known else IDLE)]
    for i, (ok, s, color) in enumerate(lines):
        y = 108 + 23 * i
        b.append(f'<circle cx="{vx + 18}" cy="{y - 4}" r="5" fill="{color}" fill-opacity="{1 if ok else 0}" '
                 f'stroke="{color}" stroke-width="1.4"/>')
        b.append(_text(vx + 30, y, s, 14, weight="600" if i == 2 and ok else "normal"))
    if rnd.by_subtraction:
        b.append(_text(vx + 30, 171, f"({', '.join(map(str, sorted(rnd.by_subtraction)))} por subtração)", 13,
                       opacity=0.8))
    if comp is not None:
        name = (comp.extra.get("short") or comp.label).split("\\n")[0]
        b.append(_text(vx + 12, 200, "Ataque:", 13, opacity=0.75))
        b.append(_text(vx + 12, 219, name, 14, weight="600"))
        b.append(_text(vx + 12, 238, (f"alvo: cliente {target}" if target is not None else "sem cliente-alvo")
                       + ("" if rnd.observed else " (fora do ataque)"), 13, opacity=0.8))
    # volta do modelo global
    bad = bool(server.get("model_manipulation") and rnd.frozen)
    back = "modelo adulterado" if bad else ("modelo global, congelado" if rnd.frozen else "modelo global atualizado")
    color = EXPOSED if bad else "currentColor"
    b.append(f'<path d="M{vx + 100},252 V296 H{edge + 14}" fill="none" stroke="{color}" stroke-width="1.6" '
             f'opacity="0.8"/>')
    b.append(_arrow(edge + 20, 296, edge + 4, 296, color))
    b.append(_text((vx + 100 + edge) / 2, 289, back, 13, "middle", "600" if bad else "normal", color))
    # legenda
    x = 24
    for st, s in (("exposto", "o servidor vê o modelo"), ("na soma", "só dentro da soma"), ("fora", "não participa")):
        b.append(f'<circle cx="{x + 5}" cy="334" r="5" fill="{STATUS_COLOR[st]}" '
                 f'fill-opacity="{0 if st == "fora" else 1}" stroke="{STATUS_COLOR[st]}" stroke-width="1.4"/>')
        b.append(_text(x + 15, 338.5, s, 13))
        x += 30 + 6.6 * len(s)
    if target is not None:
        b.append(f'<circle cx="{x + 6}" cy="334" r="6" fill="none" stroke="currentColor" stroke-width="2"/>')
        b.append(_text(x + 17, 338.5, "cliente-alvo", 13))
    return _svg(640, 348, b, f"Rodada {rnd.index + 1}: o que circula e o que o servidor vê")


# --------------------------------------------------------------------------- rede
def _br(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def network_layers(model: dict) -> tuple[list[dict], list[dict]]:
    """(colunas de neurônios, ligações) da rede configurada. Cada ligação: parâmetros enviados e como treina.

    Modelo de extensão: uma coluna por tensor treinável, lida do próprio modelo.
    """
    name = model.get("name", "mlp")
    if name in ("mlp", "pretrained_mlp", "lora_mlp"):
        hidden = [int(h) for h in model.get("hidden_dims", [10] if name == "mlp" else [100])]
        dims = [784, *hidden, 10]
        cols = [{"n": d, "label": lab} for d, lab in zip(dims, ["entrada", *["oculta"] * len(hidden), "saída"])]
        links = []
        for i, (a, c) in enumerate(zip(dims[:-1], dims[1:])):
            if name == "lora_mlp":
                on = model.get("lora_layers", "all") == "all" or i == 0
                r = int(model.get("rank", 4))
                links.append({"kind": "lora" if on else "frozen", "params": r * (a + c) if on else 0, "rank": r})
            else:
                links.append({"kind": "dense", "params": a * c + c})
        return cols, links
    if name == "cnn":
        cols, links, c_in, side = [{"n": 784, "label": "entrada"}], [], 1, 28
        k = int(model.get("kernel_size", 5))
        for ch in [int(c) for c in model.get("channels", [8, 16])]:
            side //= 2
            cols.append({"n": ch, "label": "filtros", "side": side})
            links.append({"kind": "conv", "params": c_in * ch * k * k + ch, "note": f"{k}x{k}"})
            c_in = ch
        prev = c_in * side * side
        hidden = [int(h) for h in model.get("hidden_dims", [])]
        for h, lab in zip([*hidden, 10], [*["oculta"] * len(hidden), "saída"]):
            cols.append({"n": h, "label": lab})
            links.append({"kind": "dense", "params": prev * h + h})
            prev = h
        return cols, links
    from models import make_model_fn

    net = make_model_fn(name, seed=0, **{k: v for k, v in model.items() if k != "name"})()
    cols, links = [{"n": 784, "label": "entrada"}], []
    for key, p in net.named_parameters():
        if p.ndim >= 2:
            cols.append({"n": int(p.shape[0]), "label": key.rsplit(".", 1)[0]})
            links.append({"kind": "dense" if p.ndim == 2 else "conv", "params": int(p.numel())})
        elif links:
            links[-1]["params"] += int(p.numel())
    return cols, links


def network_svg(cfg: dict) -> str:
    """A rede em colunas de neurônios; as ligações mostram o que é treinado e enviado a cada rodada."""
    server = cfg.get("server") or {}
    cols, links = network_layers(cfg.get("model") or {})
    crafted = bool(server.get("model_manipulation"))
    W, H, top, bottom = 640, 236, 26, 150
    xs = np.linspace(58, W - 58, len(cols))
    dots = 7

    def ys(n):
        k = min(n, dots)
        return np.linspace(top + 6, bottom - 6, k) if k > 1 else np.array([(top + bottom) / 2])

    b = []
    for i, link in enumerate(links):
        x1, x2 = xs[i] + 8, xs[i + 1] - 8
        ya, yb = ys(cols[i]["n"]), ys(cols[i + 1]["n"])
        frozen = link["kind"] in ("lora", "frozen")
        color = EXPOSED if crafted and i == 0 else (IDLE if frozen else HIDDEN)
        for y1 in ya:
            for y2 in yb:
                b.append(_line(x1, y1, x2, y2, color, 0.8, 0.22 if frozen else 0.34, "3 3" if frozen else ""))
        mid = (x1 + x2) / 2
        if link["kind"] == "lora":  # desvio estreito: entrada -> r -> saída, só ele é treinado
            ry = np.linspace(66, 110, min(link["rank"], 4)) if link["rank"] > 1 else np.array([88.0])
            for r in ry:
                b += [_line(x1, y, mid, r, HIDDEN, 1.0, 0.5) for y in ya[::2]]
                b += [_line(mid, r, x2, y, HIDDEN, 1.0, 0.5) for y in yb[::2]]
            b += [f'<circle cx="{mid:.1f}" cy="{r:.1f}" r="5" fill="{HIDDEN}"/>' for r in ry]
            b.append(_text(mid, 18, f"posto {link['rank']}", 13, "middle", "600", HIDDEN))
        elif link.get("note"):
            b.append(_text(mid, 18, link["note"], 13, "middle", opacity=0.8))
        elif crafted and i == 0:
            b.append(_text(mid, 18, "adulterada", 13, "middle", "600", EXPOSED))
        b.append(_text(mid, 190, _br(link["params"]) if link["params"] else "congelada", 13, "middle", "600",
                       HIDDEN if link["params"] else IDLE))
    for x, col in zip(xs, cols):
        for y in ys(col["n"]):
            if col.get("side"):
                b += [f'<rect x="{x - 7 + d:.1f}" y="{y - 7 + d:.1f}" width="12" height="12" rx="2" fill="{HIDDEN}" '
                      f'fill-opacity="{0.35 if d else 0.9}"/>' for d in (3, 0)]
            else:
                b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="currentColor" opacity="0.75"/>')
        if col["n"] > dots:
            b.append(_text(x, bottom + 8, "⋮", 13, "middle", opacity=0.7))
        b.append(_text(x, 171, f"{col['label']} {col['n']}" + (f" ({col['side']}x{col['side']})" if col.get("side")
                                                             else ""), 13, "middle"))
    total = sum(link["params"] for link in links)
    b.append(_text(20, 213, f"Azul: treinado e enviado, {_br(total)} parâmetros por cliente a cada rodada "
                            f"({4 * total / 1024:.0f} KB sem cifra).", 13, opacity=0.85))
    if any(link["kind"] in ("lora", "frozen") for link in links):
        b.append(_text(20, 230, "Tracejado: congelado, não é enviado.", 13, opacity=0.85))
    return _svg(W, H, b, "Rede treinada pelos clientes")
