"""Interface local da plataforma de ataques e defesas de privacidade em FL.

Uso:  streamlit run ui/app.py
Abas: início (vitrine do núcleo e das extensões); configurar e executar; ao vivo (treino e ataque
acompanhados enquanto rodam); resultados de uma execução; explorador de suites (distribuições,
mapa de capacidade, curvas de DP); comparar execuções; guia completo; referências.

Nenhum ataque ou defesa tem código próprio neste arquivo. As opções, os campos e as descrições vêm do
catálogo (experiments/catalog.py); os painéis de cada ataque, do módulo que ele declara em
`interface` (attacks/model_inversion/interface.py e o interface.py de cada extensão). Ataque sem painel
próprio é mostrado por _generic_attack_section.

As execuções disparadas pela interface rodam num processo separado (ui/live.py) que grava
eventos de progresso; a aba Ao vivo os lê a cada 1,5 s. TCC_UI_INLINE=1 roda no próprio
processo (bloqueante), como nos testes.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

from experiments import catalog  # noqa: E402
from ui import diagnostics as dg  # noqa: E402
from ui import live  # noqa: E402
from ui import preview  # noqa: E402
from ui import services as svc  # noqa: E402
from ui import viz  # noqa: E402
from ui import widgets as w  # noqa: E402

st.set_page_config(page_title="Privacidade em FL", layout="wide")
st.title("Plataforma de ataques e defesas de privacidade em aprendizado federado")
st.caption(
    "Resultados negativos são válidos: a plataforma mede quando cada ataque funciona e quando "
    "deixa de funcionar, sempre com as condições explícitas e com controles."
)

DEFAULT_PRESET = "vitrine_loss_based"
CORE_DATASETS = [n for n, c in catalog.datasets().items() if c.is_core]
TAB_LABELS = ["Início", "Configurar e executar", "Ao vivo", "Resultados", "Explorar suites",
              "Comparar execuções", "Guia", "Referências"]
# com chave, a aba ativa fica em st.session_state["aba"]: botões podem levar a outra aba
# (o Streamlit não troca de aba sozinho; sem isso "Abrir na aba Resultados" não dava sinal nenhum)
tab_home, tab_run, tab_live, tab_res, tab_suite, tab_cmp, tab_guide, tab_ref = st.tabs(
    TAB_LABELS, key="aba", on_change="rerun")
# Só a aba aberta é desenhada (cada troca de aba reexecuta o script). O Streamlit descarta o
# estado de um widget que não foi desenhado, então os seletores das outras abas são
# reatribuídos aqui para sobreviver; a aba Configurar e executar é sempre desenhada (o
# formulário nunca perde o que foi preenchido).
for _key in ("res_run", "live_sel", "suite_name", "suite_metric", "guide_sec", "cmp_runs", "home_preset",
             *[k for k in st.session_state if str(k).startswith("vit_")]):  # vitrine de cada ataque
    if _key in st.session_state:
        st.session_state[_key] = st.session_state[_key]


def _default_choice(key: str, options: list, default) -> None:
    """Valor inicial (ou inválido) de um seletor com chave, sem passar `index` ao widget (que
    conflitaria com o valor guardado no estado da sessão)."""
    if st.session_state.get(key) not in options:
        st.session_state[key] = default if default in options else options[0]


STATUS_PT = {"running": "rodando", "done": "concluída", "error": "erro", "interrupted": "interrompida"}


def _idx(options: list, value, default: int = 0) -> int:
    return options.index(value) if value in options else default


_LEVEL_STYLE = {"erro": ("red", "Problema"), "aviso": ("orange", "Atenção"), "ok": ("green", "OK"),
                "info": ("blue", "Nota")}


def _diagnosis(findings: list, title: str = "Diagnóstico") -> None:
    """Caixa com o diagnóstico automático (ui/diagnostics.py), do mais grave ao informativo."""
    if not findings:
        return
    with st.container(border=True):
        st.markdown(f"**{title}**")
        lines = []
        for f in findings:
            color, label = _LEVEL_STYLE.get(f.level, ("gray", f.level))
            lines.append(f"- :{color}[**{label}: {f.title}**]" + (f". {f.text}" if f.text else ""))
        st.markdown("\n".join(lines))


def _queue_progress() -> None:
    """Suites sendo produzidas agora (fila em segundo plano): feitas x previstas."""
    pending = viz.queue_status()
    if not pending:
        return
    st.markdown("**Suites em produção**")
    for q in pending:
        total = q["previstas"] or max(q["feitas"], 1)
        st.progress(min(1.0, q["feitas"] / total), text=f"{q['suite']}: {q['feitas']} de {total} execuções")
    tail = viz.queue_log_tail(lines=1)
    if tail:
        st.caption("Fila: " + tail[-1])


def _start_run() -> None:
    """Dispara a execução configurada e leva para a aba Ao vivo (callback do botão Executar)."""
    cfg = st.session_state.get("_cfg_to_run")
    if not cfg:
        return
    inline = os.environ.get("TCC_UI_INLINE") == "1"
    job = live.start_job(cfg, inline=inline)
    st.session_state["live_job"] = job.name
    st.session_state["live_sel"] = job.name  # a aba Ao vivo abre nesta execução
    if inline:
        state = live.load_state(job)
        if state["done"]:
            st.session_state["last_run"] = state["done"]["run_dir"]
            st.session_state["_run_msg"] = ("ok", f"Concluído: acurácia final {state['done']['accuracy']:.4f} em "
                                                  f"{state['done']['wall_time_s']:.1f}s. Veja as abas Ao vivo e "
                                                  "Resultados.")
        else:
            st.session_state["_run_msg"] = ("erro", (state["error"] or {}).get("message", "execução interrompida"))
    else:
        st.session_state["_run_msg"] = ("ok", "Execução iniciada em segundo plano; cliques na interface não a "
                                              "interrompem. Para mudar a configuração e disparar outra, volte à "
                                              "aba Configurar e executar.")
    st.session_state["aba"] = "Ao vivo"


def _open_in_results(run_name: str) -> None:
    """Seleciona a execução na aba Resultados e muda para ela."""
    st.session_state["res_run"] = run_name
    st.session_state["aba"] = "Resultados"


# --------------------------------------------------------------------------- prévia
# a prévia acompanha a rolagem do formulário, com rolagem própria se não couber na janela
PREVIEW_CSS = """<style>
div[data-testid="stColumn"]:has([class*="st-key-previa"]) {position: sticky; top: 3.75rem; align-self: flex-start;
  max-height: calc(100vh - 4.5rem); overflow-y: auto;}
@media (max-width: 900px) {div[data-testid="stColumn"]:has([class*="st-key-previa"]) {position: static; max-height: none;}}
</style>"""


def _dark() -> bool:
    return st.context.theme.type == "dark"


def _draw(svg: str) -> None:
    """Mostra um desenho de ui/preview.py na cor de texto do tema em uso."""
    st.html(preview.image_html(svg, dark=_dark()))


@st.cache_data(max_entries=64, show_spinner=False)
def _preview_data(text: str) -> tuple:
    """(rodadas previstas, amostras por cliente, histograma de classes) de uma configuração em JSON."""
    cfg = json.loads(text)
    hist = preview.client_histogram(cfg)
    return preview.schedule(cfg), hist.sum(axis=1), hist


def _access_markdown(text: dict) -> None:
    st.markdown("**O servidor vê:** " + "; ".join(text["vê"]) + "."
                + ("  \n**Também:** " + "; ".join(text["pode"]) + "." if text["pode"] else "")
                + (f"  \n**O alvo:** {text['alvo']}" if text["alvo"] else ""))


# --------------------------------------------------------------------------- início
def _panels(kind_core: bool) -> list[tuple]:
    """(componente, módulo de painéis) dos ataques ligados que trazem painéis próprios."""
    comps = [c for c in catalog.attacks().values() if c.is_core == kind_core]
    return [(c, m) for c in comps if (m := catalog.interface_of(c)) is not None]


def _showcases(panels: list[tuple], runs: pd.DataFrame, key: str) -> None:
    """Vitrine: um cenário por vez, entre os que os ataques trazem e já foram executados."""
    latest = {} if runs.empty else runs.drop_duplicates("name").set_index("name")["run"].to_dict()
    specs = {spec["name"]: (spec, mod) for _, mod in panels for spec in getattr(mod, "SHOWCASES", ())
             if spec["name"] in latest}
    if not specs:
        st.info("Nenhuma execução de vitrine ainda. Rode `python scripts/vitrine_runs.py` para ver cada "
                "ataque num cenário favorável a ele e a defesa que o enfraquece.")
        return
    _default_choice(key, list(specs), next(iter(specs)))
    name = st.radio("Cenário", list(specs), key=key, horizontal=True, label_visibility="collapsed",
                    format_func=lambda n: specs[n][0]["short"])
    spec, mod = specs[name]
    run = w.load_run(latest[name])
    with st.container(border=True):
        st.markdown(f"#### {spec['title']}")
        st.markdown(spec["story"])
        # execuções que o cenário usa: a própria e as de comparação, lidas só quando pedidas
        result = mod.render_showcase(spec, _RunsByName(latest))
        if result:
            st.markdown(result)
        st.button("Ver esta execução completa na aba Resultados", key=f"vit::{name}",
                  on_click=_open_in_results, args=(latest[name],))
        with st.expander("Detalhes técnicos"):
            st.markdown(f"- **Precisão do modelo global** (acertos no teste): "
                        f"{run['summary']['final']['accuracy']:.3f}\n"
                        f"- **Configuração**: {svc.config_summary(run['config'])}\n"
                        f"- **Execução**: `{latest[name]}`")


class _RunsByName(dict):
    """{nome da configuração: execução mais recente}, carregada só na primeira consulta."""

    def __init__(self, latest: dict):
        super().__init__()
        self._latest = latest

    def __contains__(self, name) -> bool:
        return name in self._latest

    def __missing__(self, name):
        self[name] = w.load_run(self._latest[name])
        return self[name]

    def get(self, name, default=None):
        return self[name] if name in self else default


def _render_home() -> None:
    st.markdown(
        "No aprendizado federado, vários clientes treinam um modelo juntos **sem enviar suas fotos**: "
        "cada um manda ao servidor só uma atualização do modelo. A plataforma mede o que um servidor "
        "curioso ou desonesto consegue descobrir a partir do modelo e dessas atualizações, e quanto cada "
        "defesa protege e custa."
    )
    runs = svc.list_runs()
    core, extensions = _panels(True), _panels(False)
    for comp, mod in core:
        st.subheader(comp.label)
        st.caption(comp.description + (f" Referências: {comp.references}." if comp.references else ""))
        _showcases([(comp, mod)], runs, f"vit_{comp.name}")
        if hasattr(mod, "render_home"):
            mod.render_home()
    with st.expander("Como a plataforma funciona: o que circula, o que o servidor vê e como navegar"):
        _home_overview()
    if extensions:
        st.subheader("Extensões")
        st.caption("Outros ataques da literatura, acrescentados pela mesma interface que qualquer pessoa pode usar: "
                   + "; ".join(c.label for c, _ in extensions) + ". Cada um fica numa pasta de plugins/ e pode ser "
                   "desligado ou removido (aba Configurar e executar, Ataques e defesas disponíveis).")
        _showcases(extensions, runs, "vit_ext")
        for _, mod in extensions:
            if hasattr(mod, "render_home"):
                mod.render_home()


def _home_overview() -> None:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("O que circula e o que o servidor vê")
        presets = svc.list_presets()
        _default_choice("home_preset", list(presets), DEFAULT_PRESET)
        demo = st.selectbox("Cenário", list(presets), key="home_preset")
        cfg = svc.load_preset(demo)
        rounds, sizes = _preview_data(json.dumps(cfg, sort_keys=True))[:2]
        used = [r for r in rounds if r.observed] or rounds
        _draw(preview.scene_svg(cfg, used[-1]))
        _access_markdown(preview.access_text(cfg, rounds, sizes))
    with c2:
        st.subheader("Como navegar")
        st.markdown(
            "1. **Configurar e executar**: escolha um cenário base e ajuste dados, modelo, treino, "
            "servidor, defesa e ataque. A execução roda em segundo plano.\n"
            "2. **Ao vivo**: acompanhe a execução enquanto roda: acurácia por rodada, quem "
            "participa, o que o servidor vê e as imagens do ataque se formando.\n"
            "3. **Resultados**: a execução completa, com controles e métricas finais.\n"
            "4. **Explorar suites**: distribuições sobre dezenas de sementes, com testes estatísticos.\n"
            "5. **Guia**: o documento que explica cada conceito, decisão e citação."
        )
        suites = viz.list_suites()
        st.metric("Suites com resultados", len(suites))
        folder = Path(viz.SUITES_DIR)
        st.caption(f"Pasta das suítes: {folder.relative_to(ROOT).as_posix() if folder.is_relative_to(ROOT) else folder}")
        _queue_progress()


with tab_home:
    if tab_home.open:  # só a aba aberta é desenhada
        _render_home()


# --------------------------------------------------------------------------- executar
def _model_fields(base: dict, k, form: dict, form_errors: list) -> None:
    """Campos do bloco Modelo; mudam conforme o tipo escolhido."""
    bmodel = base.get("model") or {"name": "mlp"}
    names = svc.model_names()
    mname = st.selectbox("Arquitetura", names, _idx(names, bmodel.get("name", "mlp")), key=k("model"),
                         format_func=lambda n: svc.label_of("model", n))
    form["model_name"] = mname
    same = bmodel.get("name", "mlp") == mname
    src = bmodel if same else {}
    mk = lambda f: k(f"{mname}::{f}")  # noqa: E731  (campos por arquitetura)
    comp = svc.component("model", mname)
    st.caption(comp.description + ("" if comp.is_core else f" Origem: {comp.origin}."))

    def dims_input(label, default, help_text, allow_empty=False):
        text = st.text_input(label, svc.dims_text(src.get("hidden_dims", default)), key=mk("hid"),
                             help=help_text)
        try:
            dims = svc.parse_dims(text)
            if not dims and not allow_empty:
                raise ValueError
            return dims
        except ValueError:
            form_errors.append(f"{label}: use inteiros positivos separados por vírgula")
            return None

    if not comp.is_core:  # modelo de extensão: os campos são os parâmetros que ele declara
        form["model_params"] = {p.key: _param_widget(p, catalog.get_path(src, p.key), mk(p.key), form_errors)
                                for p in comp.params}
    elif mname == "mlp":
        form["hidden_dims"] = dims_input(
            "Camadas ocultas (neurônios por camada)", [10],
            "ex.: 10 (cenário de [12]), 100, ou 256, 128 para duas camadas; camadas largas vazam "
            "mais por amostra")
        form["activation"] = st.selectbox("Ativação", svc.ACTIVATIONS,
                                          _idx(svc.ACTIVATIONS, src.get("activation", "relu")), key=mk("act"),
                                          help="sigmoid é a do DLG original (suave); relu é o padrão")
        inits = ["default", "paper"]
        form["init"] = st.selectbox("Inicialização", inits, _idx(inits, src.get("init", "default")),
                                    key=mk("init"), help="paper: N(0; 0,01) e viés nulo, como em [12]")
    elif mname == "cnn":
        text = st.text_input("Canais das convoluções", svc.dims_text(src.get("channels", [8, 16])),
                             key=mk("ch"), help="uma camada por valor; cada uma é seguida de MaxPool 2x2")
        try:
            form["channels"] = svc.parse_dims(text)
        except ValueError:
            form_errors.append("Canais das convoluções: use inteiros positivos separados por vírgula")
        form["kernel_size"] = st.selectbox("Tamanho do filtro", [3, 5, 7],
                                           _idx([3, 5, 7], int(src.get("kernel_size", 5))), key=mk("k"))
        form["hidden_dims"] = dims_input("Camadas densas antes da saída (opcional)", [],
                                         "vazio: convoluções direto para a saída", allow_empty=True)
        form["activation"] = st.selectbox("Ativação", svc.ACTIVATIONS,
                                          _idx(svc.ACTIVATIONS, src.get("activation", "relu")), key=mk("act"))
    else:
        form["hidden_dims"] = dims_input("Camadas ocultas do modelo-base", [100],
                                         "o modelo-base é pré-treinado uma vez e fica em cache")
        form["pretrain_dataset"] = st.selectbox(
            "Pré-treino em", CORE_DATASETS, _idx(CORE_DATASETS, src.get("pretrain_dataset", "fashion_mnist")),
            key=mk("pre"), help="o modelo público que os clientes adaptam")
        if mname == "lora_mlp":
            form["rank"] = st.number_input("Posto do LoRA (r)", 1, 256, int(src.get("rank", 4)), key=mk("rank"),
                                           help="só os adaptadores A (r x entrada) e B (saída x r) são "
                                                "treinados e enviados")
            layers = ["all", "first"]
            form["lora_layers"] = st.selectbox(
                "Camadas com adaptador", layers, _idx(layers, src.get("lora_layers", "all")), key=mk("ll"),
                help="all: todas as camadas densas; first: só a primeira (as demais ficam congeladas)")
    preview = svc.model_summary(svc.apply_form(base, {k2: v for k2, v in form.items() if v is not None})["model"]) \
        if not form_errors else None
    if preview:
        st.caption(f"**{preview['desc']}**: {preview['params']:,} parâmetros enviados por rodada"
                   .replace(",", "."))



# --------------------------------------------------------------------------- campos do catálogo
def _param_widget(p, current, key: str, form_errors: list):
    """Um campo da interface para o parâmetro `p` (experiments/catalog.py, Param)."""
    value = p.default if current is None else current
    label, help_text = p.label, p.help or None
    if p.kind == "bool":
        return st.checkbox(label, bool(value), key=key, help=help_text)
    if p.kind == "int":
        lo = int(p.min) if p.min is not None else None
        hi = int(p.max) if p.max is not None else None
        v = int(value or 0)
        v = max(lo, v) if lo is not None else v
        return int(st.number_input(label, lo, hi, v, key=key, help=help_text))
    if p.kind == "float":
        v = float(value or 0.0)
        fmt = "%.4g" if (v and abs(v) < 1e-3) else "%.4f"
        return float(st.number_input(label, None if p.min is None else float(p.min),
                                     None if p.max is None else float(p.max), v, format=fmt, key=key,
                                     help=help_text))
    if p.kind == "choice":
        options = list(p.choices)
        return st.selectbox(label, options, _idx(options, value), key=key, help=help_text)
    if p.kind == "multichoice":
        options = list(p.choices)
        chosen = [v for v in (value or []) if v in options]
        return st.multiselect(label, options, chosen, key=key, help=help_text)
    if p.kind == "int_list":
        text = st.text_input(label, svc.dims_text(value or []), key=key, help=help_text)
        try:
            return svc.parse_dims(text)
        except ValueError:
            form_errors.append(f"{label}: use inteiros positivos separados por vírgula")
            return None
    return st.text_input(label, "" if value is None else str(value), key=key, help=help_text)


def _component_picker(kind: str, title: str, base: dict, k, form: dict, form_errors: list) -> None:
    """Seletor de ataque ou defesa e os campos dos parâmetros que o componente declara.

    Tudo vem do catálogo (experiments/catalog.py): núcleo e extensões aparecem do mesmo jeito, sem
    lista fixa na tela.
    """
    names = svc.attack_names() if kind == "attack" else svc.defense_names()
    block = base.get(kind) or {}
    current = block.get("name", "none")
    if current not in names:
        st.warning(f"{title.lower()} '{current}' do cenário não está no catálogo (extensão ausente?)")
    none_label = "Nenhum" if kind == "attack" else "Nenhuma"

    def fmt(n):
        comp = svc.component(kind, n)
        return none_label if comp is None else f"{comp.label} ({n})"

    name = st.selectbox(title, names, _idx(names, current), key=k(kind), format_func=fmt)
    form[kind] = name
    comp = svc.component(kind, name)
    if comp is None:
        st.caption("Sem ataque: só o treinamento federado." if kind == "attack"
                   else "Sem defesa: cada delta chega em claro.")
        return
    st.caption(comp.description + (f" Referências: {comp.references}." if comp.references else "")
               + ("" if comp.is_core else f" Origem: {comp.origin}."))
    src = block if current == name else {}
    values: dict = {}
    pk = lambda key: k(f"{kind}::{name}::{key}")  # noqa: E731  (campos por componente)
    basic = [p for p in comp.params if not p.advanced]
    advanced = [p for p in comp.params if p.advanced]
    for p in basic:
        values[p.key] = _param_widget(p, catalog.get_path(src, p.key), pk(p.key), form_errors)
    if advanced:
        with st.expander("Parâmetros avançados"):
            for p in advanced:
                values[p.key] = _param_widget(p, catalog.get_path(src, p.key), pk(p.key), form_errors)
    form[f"{kind}_params"] = {key: v for key, v in values.items() if v is not None}


def _toggle_component(kind: str, name: str, key: str) -> None:
    catalog.set_enabled(kind, name, bool(st.session_state[key]))


def _catalog_panel() -> None:
    """Lista do catálogo com liga e desliga por componente e a busca de extensões novas."""
    st.caption("Desmarque para desligar um componente: ele e os cenários que o usam somem da interface e não "
               "rodam, sem apagar nada. A escolha fica em plugins/desativados.yaml.")
    columns = st.columns(2)
    for col, kind, title, comps in ((columns[0], "attack", "Ataques", catalog.attacks(True)),
                                    (columns[1], "defense", "Defesas", catalog.defenses(True))):
        col.markdown(f"**{title}**")
        for comp in comps.values():
            key = f"on::{kind}::{comp.name}"
            st.session_state[key] = catalog.is_enabled(kind, comp.name)
            col.checkbox(f"{comp.label} (`{comp.name}`)", key=key, help=comp.description,
                         on_change=_toggle_component, args=(kind, comp.name, key))
            col.caption(comp.origin[0].upper() + comp.origin[1:]
                        + (f". {comp.references}" if comp.references else ""))
    others = [f"{title}: " + ", ".join(c.label + ("" if c.is_core else f" ({c.origin})") for c in comps.values())
              for title, comps in (("**Modelos**", catalog.models()), ("**Conjuntos de dados**", catalog.datasets()))]
    st.markdown("  \n".join(others))
    st.caption("Para acrescentar um ataque, uma defesa, um modelo ou um conjunto de dados, crie um arquivo .py ou "
               "uma pasta em plugins/ que registre o componente (register_attack, register_defense, register_model "
               "ou register_dataset, de experiments/catalog.py) e clique em Procurar extensões novas: ele aparece aqui e nos seletores abaixo. Para remover, apague o "
               "arquivo ou a pasta. Mudanças numa extensão já carregada exigem reiniciar a interface. Exemplos e "
               "instruções: plugins/README.md.")
    if st.button("Procurar extensões novas em plugins/", key="rescan_plugins"):
        novos = catalog.rescan_plugins()
        st.toast(f"{len(novos)} extensão(ões) nova(s) carregada(s)" if novos else "nenhuma extensão nova")
        if novos:
            st.rerun()
    for ref, err in catalog.PLUGIN_ERRORS.items():
        st.error(f"Extensão com erro, não carregada: {ref}: {err}")


# --------------------------------------------------------------------------- prévia (continuação)
def _participation_chart(rounds: list, cfg: dict, chosen: int):
    """Rodadas x clientes, com as cores da cena; com muitas rodadas, uma janela em volta da escolhida."""
    n = int(cfg["data"]["num_clients"])
    span = max(20, 3000 // n)
    lo = 0 if len(rounds) <= span else min(max(0, chosen - span // 2), len(rounds) - span)
    shown = rounds[lo:lo + span]
    df = pd.DataFrame([{"rodada": r.index + 1, "cliente": c, "situação": preview.STATUS_TEXT[r.status(c)]}
                       for r in shown for c in range(n)])
    names = [preview.STATUS_TEXT[s] for s in preview.STATUS_COLOR]
    gap = alt.Scale(paddingInner=0.12, paddingOuter=0.06)
    x = alt.X("rodada:O", title="rodada", scale=gap, axis=alt.Axis(labelOverlap=True, labelAngle=0))
    y = alt.Y("cliente:O", title="cliente", scale=gap, axis=alt.Axis(labelOverlap=True))
    heat = alt.Chart(df).mark_rect().encode(
        x=x, y=y,
        color=alt.Color("situação:N", scale=alt.Scale(domain=names, range=list(preview.STATUS_COLOR.values())),
                        legend=None),
        opacity=alt.condition(alt.datum["situação"] == preview.STATUS_TEXT["fora"], alt.value(0.18), alt.value(1.0)),
        tooltip=["rodada", "cliente", "situação"])
    mark = alt.Chart(df[df["rodada"] == chosen + 1]).mark_rect(
        fill=None, stroke="#fafafa" if _dark() else "#262730", strokeWidth=1.8).encode(x=x, y=y)
    return (heat + mark).properties(height=int(min(320, 60 + 18 * n)))


def _preview_inputs(cfg: dict, errors: list) -> tuple | None:
    """Dados das duas prévias; None (com aviso) enquanto a configuração não puder ser desenhada."""
    try:
        return (*_preview_data(json.dumps(cfg, sort_keys=True)), preview.network_svg(cfg))
    except Exception as exc:  # noqa: BLE001  (configuração inválida: o erro já aparece no formulário)
        st.info("A prévia aparece quando a configuração estiver válida." + ("" if errors else f" ({exc})"))
        return None


def _preview_model(cfg: dict, errors: list) -> None:
    """Ao lado da parte 1: a rede e os dados de cada cliente."""
    st.html(PREVIEW_CSS)
    st.markdown("### Prévia: rede e dados")
    data = _preview_inputs(cfg, errors)
    if data is None:
        return
    st.caption("Muda a cada campo ao lado, sem treinar.")
    hist, net = data[2:]
    st.markdown("**A rede que cada cliente treina**")
    _draw(net)
    st.markdown("**Os dados de cada cliente**")
    df = pd.DataFrame([{"cliente": c, "classe": j, "amostras": int(v)} for c, row in enumerate(hist)
                       for j, v in enumerate(row)])
    st.altair_chart(alt.Chart(df).mark_rect(stroke="white", strokeWidth=0.4).encode(
        x=alt.X("cliente:O", title="cliente", axis=alt.Axis(labelOverlap=True, labelAngle=0)),
        y=alt.Y("classe:O", title="classe"),
        color=alt.Color("amostras:Q", scale=alt.Scale(scheme="blues"), title="amostras"),
        tooltip=["cliente", "classe", "amostras"]).properties(height=240), width="stretch")
    st.download_button("Baixar a rede (SVG)", preview.standalone_svg(net), "rede.svg", "image/svg+xml", key="dl_net")


def _preview_server(cfg: dict, errors: list) -> None:
    """Ao lado da parte 2: quem participa, o que circula e o que o servidor vê."""
    st.markdown("### Prévia: servidor e clientes")
    data = _preview_inputs(cfg, errors)
    if data is None:
        return
    rounds, sizes = data[:2]
    st.caption("Calculada com as mesmas funções da execução, sem treinar.")
    total = len(rounds)
    last = max((r.index for r in rounds if r.observed), default=total - 1) + 1
    if not 1 <= st.session_state.get("prev_round", 0) <= total:
        st.session_state["prev_round"] = last
    chosen = (st.slider("Rodada mostrada", 1, total, key="prev_round") if total > 1 else 1) - 1
    scene = preview.scene_svg(cfg, rounds[chosen])
    _draw(scene)
    _access_markdown(preview.access_text(cfg, rounds, sizes))
    st.markdown("**Quem participa em cada rodada**")
    st.altair_chart(_participation_chart(rounds, cfg, chosen), width="stretch")
    freeze = int((cfg.get("server") or {}).get("freeze_after_round") or 0)
    notes = [f"modelo congelado a partir da rodada {freeze + 1}"] if freeze and freeze < total else []
    if (cfg.get("attack") or {}).get("attack_round"):
        notes.append(f"o ataque usa o que foi visto até a rodada {last}")
    if notes:
        text = "; ".join(notes)
        st.caption(text[0].upper() + text[1:] + ".")
    st.download_button("Baixar a rodada (SVG)", preview.standalone_svg(scene), "rodada.svg", "image/svg+xml",
                       key="dl_scene")


with tab_run:
    names = list(svc.list_presets())
    _default_choice("preset", names, DEFAULT_PRESET)
    preset = st.selectbox("Cenário base (preset YAML)", names, key="preset",
                          help="ponto de partida; todos os campos abaixo podem ser alterados. Primeiro os do "
                               "núcleo, depois os que cada extensão traz")
    base = svc.load_preset(preset)
    k = lambda field: f"{preset}::{field}"  # noqa: E731  (chaves por preset: trocar preset recarrega defaults)
    with st.expander(f"Ataques e defesas disponíveis ({len(catalog.attacks())} ataques, "
                     f"{len(catalog.defenses())} defesas ligados)"):
        _catalog_panel()
    form: dict = {}
    form_errors: list[str] = []

    col_form1, col_prev1 = st.columns([7, 5], gap="large")
    col_form2, col_prev2 = st.columns([7, 5], gap="large")

    with col_form1:
        st.markdown("### 1. Dados, modelo e treino local")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### Dados")
            form["name"] = st.text_input("Nome da execução", base["experiment"]["name"], key=k("name"))
            form["seed"] = st.number_input("Semente", 0, 10**6, int(base["experiment"].get("seed", 0)), key=k("seed"))
            datasets = svc.dataset_names()
            form["dataset"] = st.selectbox(
                "Conjunto de dados", datasets, _idx(datasets, base["data"].get("dataset", "mnist")), key=k("ds"),
                format_func=lambda n: svc.label_of("dataset", n), help="todos com imagens 28x28 e 10 classes")
            dcomp = svc.component("dataset", form["dataset"])
            if dcomp.params:
                src = base["data"].get("dataset_params") if base["data"].get("dataset") == form["dataset"] else None
                form["dataset_params"] = {
                    p.key: _param_widget(p, catalog.get_path(src or {}, p.key), k(f"ds::{dcomp.name}::{p.key}"),
                                         form_errors) for p in dcomp.params}
            form["num_clients"] = st.number_input("Clientes", 2, 50, int(base["data"]["num_clients"]), key=k("n"))
            form["samples_per_client"] = st.number_input(
                "Amostras por cliente", 1, 5000, int(base["data"].get("samples_per_client", 50)), key=k("spc"))
            form["partition"] = st.selectbox(
                "Partição", svc.PARTITIONS, _idx(svc.PARTITIONS, base["data"].get("partition", "iid")), key=k("part"),
                help="iid: blocos disjuntos; random_overlap: sorteio por cliente (como em [12]); dirichlet: rótulos "
                     "desbalanceados entre clientes")
            if form["partition"] == "dirichlet":
                form["dirichlet_alpha"] = st.number_input(
                    "alpha de Dirichlet", 0.01, 100.0, float(base["data"].get("dirichlet_alpha", 0.5)),
                    format="%.2f", key=k("alpha"), help="menor = clientes mais desbalanceados")
            form["batch_size"] = st.number_input(
                "Tamanho do lote", 1, 5000, int(base["data"].get("batch_size", 16)), key=k("bs"))
        with c2:
            st.markdown("##### Modelo")
            _model_fields(base, k, form, form_errors)
            st.markdown("##### Treino local")
            form["rounds"] = st.number_input("Rodadas", 1, 500, int(base["training"]["rounds"]), key=k("rounds"))
            form["local_epochs"] = st.number_input(
                "Épocas locais", 1, 50, int(base["training"].get("local_epochs", 5)), key=k("ep"))
            form["lr"] = st.number_input(
                "Taxa de aprendizado", 0.0001, 5.0, float(base["training"].get("lr", 0.1)), format="%.4f",
                key=k("lr"))
            form["momentum"] = st.number_input(
                "Momento do SGD", 0.0, 0.99, float(base["training"].get("momentum", 0.0) or 0.0), format="%.2f",
                key=k("mom"), help="0 = SGD simples, como em [12]")
            devices = ["cpu", "cuda"]
            form["device"] = st.selectbox("Dispositivo", devices,
                                          _idx(devices, base["training"].get("device", "cpu")), key=k("dev"))

    with col_form2:
        st.markdown("### 2. Servidor, defesa e ataque")
        c4, c5 = st.columns(2)
        with c4:
            st.markdown("##### Acesso do servidor")
            srv = base.get("server", {})
            form["observation"] = st.selectbox(
                "O que o servidor vê a cada rodada", svc.OBSERVATIONS,
                _idx(svc.OBSERVATIONS, srv.get("observation", "individual")), key=k("obs"),
                format_func=lambda o: svc.OBSERVATION_LABELS[o],
                help="o modelo global ele sempre tem. Agregação segura e cifra homomórfica escondem cada envio, "
                     "qualquer que seja a escolha aqui; em alguns clientes, a exceção são os que ele vê")
            if form["observation"] == "partial":
                ids = list(range(int(form["num_clients"])))
                form["visible_clients"] = st.multiselect(
                    "Clientes que o servidor vê", ids, [c for c in srv.get("visible_clients") or [1] if c in ids],
                    key=k("vis"), help="por exemplo, clientes em conluio com ele: entregam o próprio modelo, com ou "
                                       "sem agregação segura")
            st.caption("Servidor ativo: o que ele faz além de olhar")
            form["keep_global_fixed"] = st.checkbox(
                "Modelo global fixo (servidor ativo)", bool(srv.get("keep_global_fixed", False)), key=k("fix"),
                help="o servidor descarta os agregados desde a rodada 0: o delta de cada cliente se repete "
                     "(condição 1 do isolamento), mas a rede NÃO aprende. Para treinar e depois atacar, "
                     "desmarque e use Congelar modelo global após a rodada")
            form["freeze_after_round"] = st.number_input(
                "Congelar modelo global após a rodada (0 = não congela)", 0, 500,
                int(srv.get("freeze_after_round") or 0), key=k("frz"),
                help="aquecimento com todos os clientes; depois modelo fixo e composição de grupos")
            form["active_composition"] = st.checkbox(
                "Composição ativa dos grupos (servidor ativo)", bool(srv.get("active_composition", False)),
                key=k("act"))
            manipulators = [c.label for c in catalog.attacks().values() if c.extra.get("manipulates_model")]
            if manipulators or srv.get("model_manipulation"):  # só com um ataque ligado que use a capacidade
                form["model_manipulation"] = st.checkbox(
                    "Adulterar o modelo enviado (servidor ativo)", bool(srv.get("model_manipulation", False)),
                    key=k("manip"),
                    help="nas rodadas congeladas o servidor envia aos clientes um modelo fabricado pelo ataque, e não "
                         "o modelo global, que não muda. Extensão do modelo de ameaça: o servidor deixa de seguir o "
                         f"protocolo. Usado por: {'; '.join(manipulators) or 'nenhum ataque ligado'}")
            st.markdown("##### Participação")
            part = base.get("participation", {})
            form["participation"] = st.selectbox(
                "Seleção de participantes", svc.PARTICIPATION_MODES,
                _idx(svc.PARTICIPATION_MODES, part.get("mode", "full")), key=k("pmode"),
                format_func=lambda m: svc.PARTICIPATION_LABELS[m])
            if form["participation"] in ("random", "rotation"):
                form["subset_size"] = st.number_input(
                    "Clientes por rodada", 1, 50, int(part.get("subset_size", 3)), key=k("subset"))
            if form["participation"] == "fixed_group":
                form["group"] = st.text_input(
                    "Clientes do grupo fixo (ids separados por vírgula)",
                    ", ".join(str(c) for c in part.get("group", [0, 1, 2])), key=k("grp"),
                    help="o mesmo grupo participa de toda rodada")
            if form["participation"] == "batch_partition":
                form["group_size"] = st.number_input(
                    "Tamanho do lote fixo de clientes", 1, 50, int(part.get("group_size", 2)),
                    key=k("gsz"), help="defesa de So et al. (2023): clientes do mesmo lote sempre juntos")
                form["groups_per_round"] = st.number_input(
                    "Lotes por rodada", 1, 50, int(part.get("groups_per_round", 1)), key=k("gpr"))

        with c5:
            st.markdown("##### Defesa")
            _component_picker("defense", "Defesa", base, k, form, form_errors)
            st.markdown("##### Ataque")
            _component_picker("attack", "Ataque", base, k, form, form_errors)
            if form["attack"] != "none":
                form["attack_round"] = st.number_input(
                    "Rodada do ataque (0 = depois da última)", 0, 500,
                    int((base.get("attack") or {}).get("attack_round") or 0), key=k("atk_round"),
                    help="o ataque usa só o que o servidor viu até o fim desta rodada, contando a partir de 1; o "
                         "treino continua até o fim. Serve para comparar um ataque cedo com um ataque tarde")

        cfg = svc.apply_form(base, {key: v for key, v in form.items() if v is not None}) if not form_errors else base
        errors, warnings = svc.validate_config(cfg)
        errors = form_errors + errors
        st.markdown(f"**Resumo**: {svc.config_summary(cfg)}")
        for msg in errors:
            st.error(msg)
        for msg in warnings:
            st.warning(msg)
        with st.expander("Configuração efetiva (YAML)"):
            text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
            st.code(text, language="yaml")
            st.download_button("Baixar YAML", text, file_name=f"{cfg['experiment']['name']}.yaml",
                               mime="text/yaml", key="dl_yaml",
                               help="roda igual pela linha de comando: python main.py --config arquivo.yaml")

    with col_prev1, st.container(key="previa_rede"):
        _preview_model(cfg, errors)
    with col_prev2, st.container(key="previa_servidor"):
        _preview_server(cfg, errors)

    st.session_state["_cfg_to_run"] = cfg  # o callback do botão lê a configuração daqui
    st.button("Executar experimento", type="primary", disabled=bool(errors), key="run_btn", on_click=_start_run,
              help="dispara a execução e abre a aba Ao vivo")


# --------------------------------------------------------------------------- ao vivo
def _live_header(state: dict, status: str, d: Path) -> None:
    frac, label = live.fraction_done(state)
    st.progress(float(frac), text=label)
    setup = state.get("setup") or {}
    rounds = state["rounds"]
    m = st.columns(5)
    m[0].metric("Estado", STATUS_PT.get(status, status))
    m[1].metric("Tempo decorrido", f"{state['t']:.0f} s")
    eta = live.eta_seconds(state)
    m[2].metric("Restante (treino)", f"{eta:.0f} s" if eta is not None else "-")
    if rounds:
        acc = rounds[-1].get("test_accuracy")
        prev = rounds[-2].get("test_accuracy") if len(rounds) > 1 else None
        m[3].metric("Acurácia do modelo global", f"{acc:.4f}",
                    f"{acc - prev:+.4f}" if prev is not None else None)
    if setup:
        m[4].metric("Parâmetros enviados", f"{setup.get('num_params', 0):,}".replace(",", "."))
    if state.get("phase") and status == "running":
        st.caption(f"Etapa atual: **{state['phase']}**")
    if state.get("error"):
        st.error(state["error"].get("message"))
        with st.expander("Detalhes do erro"):
            st.code(state["error"].get("traceback", ""), language="text")
    elif status == "interrupted":
        st.warning("O processo terminou sem registrar o fim (encerrado, ou o computador suspendeu). "
                   "Últimas linhas do log:")
        st.code(live.read_log_tail(d) or "(log vazio)", language="text")


def _live_setup(state: dict) -> None:
    setup = state.get("setup")
    if not setup:
        st.info("Carregando dados e montando o modelo...")
        return
    with st.expander("Configuração, dados e cliente-alvo", expanded=not state["rounds"]):
        model = setup.get("model") or {}
        summ = svc.model_summary(model)
        defense = setup.get("defense") or {}
        dp = defense.get("dp") or {}
        dtext = defense.get("name", "none") + (
            f" (sigma {dp.get('noise_scale')}, {dp.get('convention', 'relative_delta')}"
            + (f", recorte {dp['clip_norm']}" if dp.get("clip_norm") else "") + ")" if dp else "")
        s1, s2 = st.columns([2, 3])
        s1.markdown(
            f"- **Dados**: {setup['dataset']}, partição {setup['partition']}, {setup['num_clients']} clientes "
            f"(amostras: {', '.join(map(str, setup['client_sizes']))})\n"
            f"- **Modelo**: {summ['desc']} ({setup.get('num_params', 0):,} parâmetros enviados)\n"
            f"- **Treino local**: {setup['local_epochs']} épocas, lr {setup['lr']}, lote {setup['batch_size']} "
            f"({dg.steps_per_round(dg.facts_from_setup(setup))} passos de SGD por cliente por rodada)\n"
            f"- **Servidor**: observa `{setup['observation']}`"
            + (f" (clientes {', '.join(map(str, setup['visible_clients']))})" if setup.get("visible_clients") else "")
            + f", participação `{setup['participation']}`"
            + (f", congela após a rodada {setup['freeze_after_round']}" if setup.get("freeze_after_round") else "")
            + (", modelo fixo" if setup.get("keep_global_fixed") else "")
            + (", composição ativa" if setup.get("active_composition") else "") + "\n"
            f"- **Defesa**: {dtext}\n"
            f"- **Ataque**: {setup['attack']}"
            + (f" sobre o cliente {setup['target_client']}" if setup.get("target_client") is not None else "")
            + (f", com o que foi visto até a rodada {setup['attack_round']}" if setup.get("attack_round") else "")
        )
        hist = live.class_hist_frame(state)
        if not hist.empty:
            s2.altair_chart(alt.Chart(hist).mark_rect(stroke="white", strokeWidth=1).encode(
                x=alt.X("classe:O", title="classe"), y=alt.Y("cliente:O", title="cliente"),
                color=alt.Color("amostras:Q", scale=alt.Scale(scheme="blues"), title="amostras"),
                tooltip=["cliente", "classe", "amostras"],
            ).properties(height=max(120, 22 * setup["num_clients"]),
                         title="Amostras por classe em cada cliente"), width="stretch")
        imgs = live.target_images(state)
        if imgs is not None and len(imgs):
            labels = setup.get("target_labels") or []
            st.image(w.mosaic_image(imgs, ncols=16, factor=2), width="content",
                     caption=f"Verdade: amostras do cliente-alvo (rótulos {' '.join(map(str, labels))}). "
                             "O ataque não as lê; aparecem só para comparar com as reconstruções.")


def _live_training(state: dict, d: Path) -> None:
    setup = state.get("setup") or {}
    rounds = state["rounds"]
    if not rounds:
        cl = state.get("client")
        if cl:
            st.caption(f"Rodada {cl['round'] + 1}: cliente {cl['client']} treinado ({cl['done']}/{cl['total']}).")
        return
    st.markdown("#### Treinamento federado")
    df = live.rounds_frame(state)
    freeze = setup.get("freeze_after_round")
    ncls = int((setup.get("model") or {}).get("num_classes", 10))
    t1, t2 = st.columns(2)
    t1.altair_chart(w.acc_chart(df, "rodada", "acurácia", "Acurácia do modelo global no teste", ncls,
                               vline=freeze), width="stretch")
    loss_chart, loss_note = w.loss_chart(df, "rodada", "perda", "Perda no teste (entropia cruzada)", ncls,
                                        vline=freeze)
    t2.altair_chart(loss_chart, width="stretch")
    if loss_note:
        t2.caption(loss_note)
    if setup.get("keep_global_fixed"):
        st.warning("Modelo global fixo desde a primeira rodada (servidor ativo): os agregados são descartados, "
                   "então acurácia e perda não mudam por construção. Os clientes treinam localmente (veja o "
                   "tamanho dos deltas abaixo), mas nada disso entra no modelo global. Para a rede aprender "
                   "e depois ser atacada, use Congelar modelo global após a rodada.")
    elif freeze:
        st.caption(f"Linha tracejada: congelamento do modelo global após a rodada {freeze} (servidor ativo). "
                   "Dali em diante a acurácia fica parada de propósito: o servidor mantém o modelo fixo "
                   "para que o delta de cada cliente se repita.")

    p1, p2 = st.columns([2, 3])
    part = live.participation_frame(state)
    p1.altair_chart(alt.Chart(part).mark_rect(stroke="white", strokeWidth=0.5).encode(
        x=alt.X("cliente:O", title="cliente"), y=alt.Y("rodada:O", title="rodada"),
        color=alt.Color("peso:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), title="p_ri"),
        tooltip=["rodada", "cliente", alt.Tooltip("peso:Q", format=".3f"), "congelado"],
    ).properties(height=min(420, max(160, 14 * len(rounds) + 40)), title="Quem participa (matriz P)"), width="stretch")

    with p2:
        follow = st.toggle("Seguir a rodada atual", value=True, key=f"follow::{d.name}")
        if follow or len(rounds) == 1:
            ev = rounds[-1]
        else:
            idx = st.slider("Rodada", 0, len(rounds) - 1, len(rounds) - 1, key=f"rsel::{d.name}")
            ev = rounds[idx]
        imgs = live.view_images(ev)
        if imgs is not None:
            factor = 3 if imgs.shape[-1] >= 20 else 10
            st.image(w.mosaic_image(imgs, ncols=10, factor=factor, signed=True), width="content")
            st.caption(f"**O que o servidor vê na rodada {ev['round']}**: {ev.get('view_label')}, "
                       f"{ev.get('view_desc')}. Vermelho positivo, azul negativo, branco zero; cada quadro na "
                       "sua escala. Com o delta em claro e poucas amostras, as linhas já lembram as imagens "
                       "do cliente; no agregado elas se misturam com as dos outros.")
            nulls = live.null_views(ev)
            if nulls:
                st.warning(f"{len(nulls)} de {len(imgs)} quadros são nulos (em branco): essa parte do delta é "
                           "exatamente zero. Na primeira camada de uma MLP com ReLU isso indica neurônios "
                           "mortos, que não recebem gradiente; é o sintoma típico de taxa de aprendizado alta "
                           "demais para o lote.")
        norms = live.norms_frame(ev)
        norms = w.finite(norms, "norma") if not norms.empty else norms
        if not norms.empty:
            domain = ["visível ao servidor", "verdade (oculta)"]
            pos = norms["norma"][norms["norma"] > 0]
            nlog = bool(len(pos) >= 2 and pos.max() / pos.min() > 100)
            st.altair_chart(w.bars(norms, "cliente", "norma",
                                  f"Tamanho do delta de cada participante (rodada {ev['round']})",
                                  "norma L2 (log)" if nlog else "norma L2", log=nlog, color="fonte",
                                  color_domain=domain, color_range=[w.SERIES[0], w.NEUTRAL], offset="fonte",
                                  height=180), width="stretch")
            if nlog:
                st.caption("Normas em escalas muito diferentes (mais de 100 vezes): eixo em escala log.")
            if not ev.get("visible_norms"):
                st.caption(f"Observação agregada: o servidor não vê nenhuma barra azul, só a norma do "
                           f"agregado ({ev.get('aggregate_norm', 0):.4g}). As barras cinza são a verdade, "
                           "medida pela plataforma e oculta ao servidor.")
            else:
                st.caption("Azul: o que o servidor recebe. Cinza: a verdade antes de qualquer defesa, medida "
                           "pela plataforma (com DP as duas diferem pelo ruído).")

    mod = catalog.interface_of(catalog.provider("isolate_updates"))
    if setup.get("observation") in ("aggregate", "partial") and hasattr(mod, "render_live_rounds"):
        mod.render_live_rounds(state)


def _live_attack(state: dict) -> None:
    """Painel ao vivo do ataque (render_live do interface.py dele), depois das rodadas de treino."""
    name = (state.get("setup") or {}).get("attack", "none")
    started = any(state[k] for k in ("analytic", "imprint", "matching", "inversion", "other", "membership"))
    if name == "none" or not (started or state["done"]):
        return
    comp = svc.component("attack", name)
    st.markdown(f"#### Ataque: {comp.label if comp else name}")
    mod = catalog.interface_of(comp)
    if hasattr(mod, "render_live"):
        mod.render_live(state)
    for ev in {e.get("group"): e for e in state["other"].get("comparison", [])}.values():
        # ataque sem painel próprio que emite progress.emit("comparison", ...): a última imagem de cada grupo
        img = live.progress.decode_images(ev.get("recon"))
        if img is not None:
            st.image(w.mosaic_image(img.reshape(len(img), 28, 28), ncols=min(16, len(img)), factor=3), width="content",
                     caption=f"{ev.get('group') or 'Reconstrução'}: iteração {ev.get('it', '')}")


def _live_done(state: dict) -> None:
    done = state.get("done")
    if not done:
        return
    att = done.get("attack") or {}
    parts = [f"acurácia final {done['accuracy']:.4f}", f"{done['wall_time_s']:.1f} s"]
    comp = svc.component("attack", (state.get("setup") or {}).get("attack"))
    if comp is not None and comp.summarize is not None and att:
        parts.append(comp.summarize(att))
    st.success("Concluída: " + "; ".join(parts) + f". Registro completo em `{Path(done['run_dir']).name}` "
               "(e a mais recente na aba Resultados).")


def _live_dashboard(dir_str: str, was_running: bool) -> None:
    d = Path(dir_str)
    key = f"live_state::{d.name}"
    state = live.refresh(st.session_state.get(key) or live.new_state(), d)
    st.session_state[key] = state
    status = live.job_status(d)
    if was_running and status != "running":
        if state.get("done"):
            st.session_state["last_run"] = state["done"]["run_dir"]
        st.rerun(scope="app")  # para de atualizar e atualiza as outras abas
    _live_header(state, status, d)
    if state.get("setup"):
        facts = dg.facts_from_setup(state["setup"])
        rdf = pd.DataFrame([{"round": r.get("round"), "test_accuracy": r.get("test_accuracy"),
                             "test_loss": r.get("test_loss"), "erro_isolamento": r.get("iso_err")}
                            for r in state["rounds"]])
        att = (state.get("done") or {}).get("attack")
        _diagnosis(dg.diagnose(facts, rdf, att, live=not state.get("done")),
                   "Diagnóstico" if state.get("done") else "Diagnóstico até agora")
    _live_setup(state)
    _live_training(state, d)
    _live_attack(state)
    _live_done(state)


def _render_live() -> None:
    run_msg = st.session_state.pop("_run_msg", None)  # aviso do botão Executar (que abre esta aba)
    if run_msg:
        (st.success if run_msg[0] == "ok" else st.error)(run_msg[1])
    jobs = live.list_jobs()
    if not jobs:
        st.info("Nenhuma execução acompanhada ainda. Configure e dispare uma na aba Configurar e executar.")
    else:
        ids = [j["id"] for j in jobs]
        status_of = {j["id"]: j["status"] for j in jobs}
        if st.session_state.get("live_sel") not in ids:
            st.session_state["live_sel"] = st.session_state.get("live_job") if \
                st.session_state.get("live_job") in ids else ids[0]
        h1, h2 = st.columns([4, 1])
        # o estado fica fora do rótulo: o seletor com chave não reescreve rótulos de opções já enviadas
        chosen = h1.selectbox("Execução", ids, key="live_sel")
        running = status_of[chosen] == "running"
        others = [i for i in ids if status_of[i] == "running" and i != chosen]
        if running and h2.button("Encerrar", key="live_stop", help="mata o processo desta execução"):
            live.stop_job(live.live_dir() / chosen)
            st.rerun()
        if others:
            st.caption("Também rodando: " + ", ".join(others) + " (dividem o processador).")
        st.fragment(_live_dashboard, run_every=1.5 if running else None)(str(live.live_dir() / chosen), running)


with tab_live:
    if tab_live.open:  # só a aba aberta é desenhada
        _render_live()


# --------------------------------------------------------------------------- resultados
def _generic_attack_section(att: dict, artifacts: dict) -> None:
    """Resultados de um ataque sem painel próprio (por exemplo, uma extensão de plugins/).

    Mostra as métricas escalares, os pares ataque x controle (chaves *_control) e os artefatos:
    vetores do tamanho de imagens viram mosaicos; os demais, tabelas.
    """
    comp = svc.component("attack", att.get("attack"))
    st.subheader(comp.label if comp is not None else f"Ataque {att.get('attack')}")
    if comp is not None:
        st.caption(comp.description + ("" if comp.is_core else f" Origem: {comp.origin}."))
    if att.get("error"):
        st.error(att["error"])
    scalars = {k: v for k, v in att.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    pairs = [(k, k + "_control") for k in scalars if k + "_control" in scalars]
    if pairs:
        cols = st.columns(min(4, len(pairs)))
        for i, (k, kc) in enumerate(pairs):
            cols[i % len(cols)].metric(k, f"{scalars[k]:.4g}", f"controle {scalars[kc]:.4g}", delta_color="off")
    table = pd.DataFrame([{"métrica": k, "valor": v} for k, v in scalars.items()])
    if not table.empty:
        st.dataframe(table, width="stretch", hide_index=True)
    for key, arr in (artifacts or {}).items():
        a = np.asarray(arr)
        if a.dtype.kind == "f" and a.ndim in (1, 2) and a.shape[-1] == 784:
            st.markdown(f"**{key}**")
            st.image(w.mosaic_image(a.reshape(-1, 784)[:64]), clamp=True)
        elif a.ndim == 1 and a.size <= 100:
            st.markdown(f"**{key}**")
            st.dataframe(pd.DataFrame({"índice": np.arange(a.size), "valor": a}), hide_index=True)
    other = {k: v for k, v in att.items() if k not in scalars}
    if other:
        with st.expander("Demais campos do resultado"):
            st.json(other)


def _render_results() -> None:
    runs = svc.list_runs()
    if runs.empty:
        st.info("Nenhuma execução registrada em results/.")
    else:
        options = runs["run"].tolist()
        last = Path(st.session_state.get("last_run", "")).name
        # execução recém-terminada: passa a ser a selecionada (uma vez; depois vale a escolha do usuário)
        if last in options and st.session_state.get("_res_seen") != last:
            st.session_state["_res_seen"] = last
            st.session_state["res_run"] = last
        _default_choice("res_run", options, options[0])
        chosen = st.selectbox("Execução", options, key="res_run")
        run = w.load_run(chosen)
        summ = run["summary"]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Acurácia final", f"{summ['final']['accuracy']:.4f}")
        m2.metric("Rodadas", summ["run"]["rounds"])
        m3.metric("Defesa", summ["defense"]["name"])
        m4.metric("Modelo", svc.model_summary(run["config"].get("model") or {})["desc"])
        m5.metric("Tempo (s)", f"{summ['run']['wall_time_s']:.1f}")
        st.caption(svc.config_summary(run["config"]))
        att = run["attack"]
        facts = dg.facts_from_config(run["config"])
        _diagnosis(dg.diagnose(facts, run["rounds"], att, run["artifacts"]))
        w.compare_panel(w.comparisons_of(run), chosen)

        if not run["rounds"].empty:
            r = run["rounds"]
            st.subheader("Utilidade por rodada")
            u1, u2 = st.columns(2)
            freeze = (run["config"].get("server") or {}).get("freeze_after_round")
            u1.altair_chart(w.acc_chart(r, "round", "test_accuracy", "Acurácia no teste", facts["num_classes"],
                                       vline=freeze), width="stretch")
            if "test_loss" in r:
                lchart, lnote = w.loss_chart(r, "round", "test_loss", "Perda no teste (entropia cruzada)",
                                            facts["num_classes"], vline=freeze)
                u2.altair_chart(lchart, width="stretch")
                if lnote:
                    u2.caption(lnote)
            if "process_rss_mb" in r:
                st.caption(f"Memória do processo: pico {r['process_rss_mb'].max():.0f} MB")

        mod = catalog.interface_of(svc.component("attack", att.get("attack")))
        if hasattr(mod, "render_results"):
            mod.render_results(run)
        elif att:
            _generic_attack_section(att, run["artifacts"])

        with st.expander("Configuração e ambiente"):
            st.code(yaml.safe_dump(run["config"], sort_keys=False, allow_unicode=True), language="yaml")
            st.json(run["environment"])


with tab_res:
    if tab_res.open:  # só a aba aberta é desenhada
        _render_results()


# --------------------------------------------------------------------------- suites
def _render_suites() -> None:
    suites = viz.list_suites()
    if not suites:
        st.info(f"Nenhuma suite com rows.csv em {viz.SUITES_DIR}. Rode scripts/run_suite.py ou "
                "scripts/run_queue.py (ou aponte TCC_SUITES_DIR).")
        _queue_progress()
    else:
        _queue_progress()
        _default_choice("suite_name", suites, suites[0])
        name = st.selectbox("Suite", suites, key="suite_name")
        data = viz.load_suite(name)
        rows, spec = data["rows"], data["spec"]
        if data["description"]:
            st.caption(data["description"])
        metrics = viz.numeric_metrics(rows)
        preferred = [m for m in (spec.get("metrics") or []) if m in metrics] or metrics[:1]
        c1, c2, c3 = st.columns([3, 1, 1])
        _default_choice("suite_metric", metrics, preferred[0])
        metric = c1.selectbox("Métrica", metrics, key="suite_metric")
        vals = rows[metric].dropna()
        spans = bool(len(vals) and (vals > 0).all()
                     and vals.quantile(0.95) / max(vals.quantile(0.05), 1e-300) > 100)
        logy = c2.checkbox("Escala log", value=spans, key=f"suite_log::{name}::{metric}",
                           help="ligada por padrão quando a métrica cobre várias ordens de grandeza")
        refs = {spec.get("reference"), *(c.get("reference") for c in spec.get("conditions") or [])} - {None}
        c3.metric("Execuções", len(rows))
        df = rows[["condition", "seed", metric]].dropna()
        if logy:
            df = df[df[metric] > 0]
        df["referência"] = np.where(df["condition"].isin(refs), "referência", "condição")
        order = list(dict.fromkeys(df["condition"]))
        scale = alt.Scale(type="log") if logy else alt.Scale(zero=False)
        box = alt.Chart(df).mark_boxplot(extent="min-max", opacity=0.5).encode(
            y=alt.Y("condition:N", sort=order, title="", axis=alt.Axis(labelLimit=320)),
            x=alt.X(f"{metric}:Q", scale=scale),
            color=alt.Color("referência:N", scale=alt.Scale(domain=["referência", "condição"],
                                                             range=[w.SERIES[1], w.SERIES[0]]),
                            legend=alt.Legend(title=None)))
        pts = alt.Chart(df).mark_circle(size=22, opacity=0.6, color="#2c3e50").encode(
            y=alt.Y("condition:N", sort=order), x=alt.X(f"{metric}:Q", scale=scale),
            yOffset=alt.YOffset("jitter:Q"), tooltip=["condition", "seed", alt.Tooltip(f"{metric}:Q", format=".4g")],
        ).transform_calculate(jitter="random()")
        st.altair_chart((box + pts).properties(height=max(220, 34 * len(order))), width="stretch")

        grid = viz.capacity_grid(rows, metric)
        if not grid.empty:
            st.markdown("#### Mapa de capacidade: largura da camada x amostras por cliente (mediana)")
            heat = alt.Chart(grid).mark_rect().encode(
                x=alt.X("n:O", title="amostras por cliente (n)"), y=alt.Y("h:O", title="neurônios ocultos (h)", sort="descending"),
                color=alt.Color(f"{metric}:Q", scale=alt.Scale(scheme="reds")),
                tooltip=["h", "n", alt.Tooltip(f"{metric}:Q", format=".3f")])
            text = alt.Chart(grid).mark_text(fontSize=11).encode(
                x="n:O", y=alt.Y("h:O", sort="descending"), text=alt.Text(f"{metric}:Q", format=".2f"))
            st.altair_chart((heat + text).properties(height=220), width="stretch")
            st.caption("O modelo e o tamanho usados em [12] correspondem a h = 10, n = 50.")
        curves = viz.dp_curves(rows, metric)
        if not curves.empty:
            st.markdown("#### Ruído de DP x forma de observação")
            band = alt.Chart(curves).mark_area(opacity=0.15).encode(
                x=alt.X("sigma:Q", scale=alt.Scale(type="log"), title="sigma (convenção absoluta)"),
                y="q1:Q", y2="q3:Q", color="forma:N")
            line = alt.Chart(curves).mark_line(point=True).encode(
                x=alt.X("sigma:Q", scale=alt.Scale(type="log")), y=alt.Y("mediana:Q", title=metric),
                color=alt.Color("forma:N", title="observação"),
                tooltip=["forma", "sigma", alt.Tooltip("mediana:Q", format=".4g")])
            st.altair_chart((band + line).properties(height=280), width="stretch")
        with st.expander("Resumo por condição (mediana, média, desvio, quartis)"):
            st.dataframe(data["summary"], width="stretch")
        if not data["stats"].empty:
            alvo = next(iter(refs)) if len(refs) == 1 else "a de cada condição, na coluna reference"
            with st.expander(f"Comparação com a referência ({alvo}): Wilcoxon pareado por semente, Holm; "
                             "Mann-Whitney nas colunas mw_*"):
                st.dataframe(data["stats"], width="stretch")

    sweep, sweep_stats = svc.load_sweep()
    if not sweep.empty:
        with st.expander("Varredura antiga de inversão de modelo (scripts/run_inversion_sweep.py)"):
            metric_sw = st.selectbox("Métrica", ["ssim", "psnr", "mse"], key="sw_metric")
            agg = sweep.groupby("noise_scale")[[f"{metric_sw}_loss", f"{metric_sw}_naive"]].median()
            st.line_chart(agg)
            if not sweep_stats.empty:
                st.dataframe(sweep_stats, width="stretch")


with tab_suite:
    if tab_suite.open:  # só a aba aberta é desenhada
        _render_suites()


# --------------------------------------------------------------------------- comparar
def _render_compare() -> None:
    runs = svc.list_runs()
    if runs.empty:
        st.info("Nenhuma execução registrada.")
    else:
        if "cmp_runs" in st.session_state:  # execuções apagadas saem da seleção guardada
            st.session_state["cmp_runs"] = [r for r in st.session_state["cmp_runs"] if r in set(runs["run"])]
        picked = st.multiselect("Execuções a comparar", runs["run"].tolist(), key="cmp_runs",
                                help="vazio: a tabela mostra todas; escolhidas: tabela e curvas só delas")
        table = runs[runs["run"].isin(picked)] if picked else runs
        table = table.dropna(axis=1, how="all")  # colunas de ataques que nenhuma execução usou
        st.dataframe(table, width="stretch", hide_index=True, column_config=w.sci_columns(table))
        st.caption("Cada ataque declara as métricas que aparecem aqui (highlights, no registro). *_control é o "
                   "mesmo ataque sem o sinal do cliente-alvo: compare sempre com ele. SSIM vai de 0 a 1; AUC de "
                   "0,5 é o acaso.")
        if picked:
            curves = []
            for name in picked:
                rr = w.load_run(name)["rounds"]
                if not rr.empty and "test_accuracy" in rr:
                    curves.append(rr[["round", "test_accuracy"]].assign(**{"execução": name}))
            if curves:
                cdf = pd.concat(curves)
                st.altair_chart(alt.Chart(cdf).mark_line(strokeWidth=2).encode(
                    x=alt.X("round:Q", title="rodada"), y=alt.Y("test_accuracy:Q", title="acurácia",
                                                                 scale=alt.Scale(zero=False)),
                    color=alt.Color("execução:N", legend=alt.Legend(title=None, labelLimit=360)),
                    tooltip=["execução", "round", alt.Tooltip("test_accuracy:Q", format=".4f")],
                ).properties(height=280, title="Acurácia por rodada"), width="stretch")


with tab_cmp:
    if tab_cmp.open:  # só a aba aberta é desenhada
        _render_compare()


# --------------------------------------------------------------------------- guia
def _render_guide() -> None:
    sections = viz.guide_sections()
    titles = [t for t, _ in sections]
    _default_choice("guide_sec", titles, titles[0])
    pick = st.selectbox("Seção", titles, key="guide_sec")
    st.markdown(dict(sections)[pick])


with tab_guide:
    if tab_guide.open:  # só a aba aberta é desenhada
        _render_guide()


# --------------------------------------------------------------------------- referências
def _render_references() -> None:
    ref = ROOT / "docs" / "referencias.md"
    st.markdown(ref.read_text(encoding="utf-8") if ref.exists() else "docs/referencias.md ainda não existe.")


with tab_ref:
    if tab_ref.open:  # só a aba aberta é desenhada
        _render_references()

