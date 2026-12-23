"""Catálogo de componentes: ataques, defesas, modelos e conjuntos de dados que a plataforma sabe montar.

Cada componente se registra com um nome (o valor de `attack.name`, `defense.name`, `model.name` ou
`data.dataset` no YAML),
um rótulo e uma descrição para a interface, as referências de onde vem e a lista dos seus
parâmetros (chave no bloco do YAML, tipo, padrão, limites). O runner monta o componente pelo
nome; a interface desenha os campos a partir dos parâmetros; a validação de cada componente
roda junto com a validação geral da configuração. Nada disso depende de listas fixas.

Onde os componentes são registrados:
  - núcleo: attacks/catalogo.py (inversão de modelo loss-based e naive) e defenses/catalogo.py (ruído gaussiano,
    agregação segura e cifra homomórfica), models/catalogo.py e data/catalogo.py;
  - extensões: tudo o que estiver na pasta plugins/ da raiz do repositório, carregado sozinho em
    ordem alfabética. Uma extensão é um arquivo .py ou uma pasta com __init__.py; a pasta pode
    trazer também configs/ (configurações prontas), suites/ (suítes), tests/ e interface.py
    (painéis de tela). Apagar o arquivo ou a pasta remove a extensão por inteiro;
  - extensões de fora do repositório: caminhos ou módulos na variável de ambiente TCC_PLUGINS
    (separados por os.pathsep) ou na chave `plugins` do YAML.

Ligar e desligar sem apagar: set_enabled grava plugins/desativados.yaml (fora do git). Vale para
qualquer componente, do núcleo ou de extensão. Um componente desligado some das listas e não roda.

Combinações: um registro com `combines=("loss_based", "naive")` não é um ataque a mais, e sim o jeito
de medir vários sobre o mesmo modelo treinado (as suítes usam). Roda pelo nome no YAML, mas não
aparece nas listas, e só fica ligado enquanto todos os ataques que reúne estiverem.

Capacidades: um ataque pode oferecer um serviço a outros (`provides=("isolate_updates",)`). Quem
precisa pede ao catálogo (provider), e não a um módulo pelo nome; sem fornecedor, segue sem ele.

Contrato de um ataque (ver attacks/base.py): `build(bloco, ctx) -> Attack`, em que `bloco` é o
dicionário `attack` do YAML e `ctx` traz model_fn e a semente. Contrato de uma defesa:
`build(bloco, ctx) -> ClientDefense | DefenseParts`; um ClientDefense (defenses/base.py)
transforma o delta de cada cliente antes do envio, e DefenseParts permite também agregação
segura ou cifra homomórfica (é o que as defesas do núcleo usam), trocar o agregador ou transformar o
agregado antes de ele virar modelo global (ServerDefense). Contrato de um modelo:
`build(bloco, ctx) -> torch.nn.Module` que recebe [n, 784] e devolve [n, 10], só com parâmetros
treináveis no state_dict. Contrato de um conjunto de dados: `build(parâmetros, ctx) -> (x_treino,
y_treino, x_teste, y_teste)`, imagens 28x28 achatadas em [0, 1] e rótulos de 0 a 9.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

ROOT = Path(__file__).resolve().parents[1]
PLUGINS_DIR = ROOT / "plugins"
CORE_CONFIGS = ROOT / "experiments" / "configs"
CORE_SUITES = ROOT / "experiments" / "suites"
CORE = "núcleo"

PARAM_KINDS = ("int", "float", "bool", "choice", "multichoice", "text", "int_list")


@dataclass(frozen=True)
class Param:
    """Um parâmetro de componente, como aparece no YAML e na interface.

    key: caminho dentro do bloco do componente; pontos aninham ("dp.noise_scale" vira
    {"dp": {"noise_scale": ...}}). kind: int, float, bool, choice, multichoice, text ou int_list.
    default: o valor que o componente usa quando a chave está ausente (deve ser o mesmo do
    construtor). optional: valor vazio (None, 0, [], "") remove a chave do YAML.
    advanced: a interface mostra o campo num painel recolhido.
    """

    key: str
    label: str
    kind: str
    default: Any = None
    help: str = ""
    min: float | None = None
    max: float | None = None
    choices: tuple = ()
    optional: bool = False
    advanced: bool = False

    def __post_init__(self):
        if self.kind not in PARAM_KINDS:
            raise ValueError(f"tipo de parâmetro desconhecido: {self.kind} (use um de {PARAM_KINDS})")
        if self.kind in ("choice", "multichoice") and not self.choices:
            raise ValueError(f"parâmetro {self.key}: {self.kind} exige choices")


@dataclass
class BuildContext:
    """O que o runner entrega ao montar um componente."""

    seed: int = 0
    model_fn: Callable | None = None


@dataclass
class DefenseParts:
    """Peças de uma defesa: transformação no cliente, agregação segura, cifra homomórfica e, no
    servidor, outro agregador (federated/aggregation.py) ou transformação do agregado (ServerDefense)."""

    client: Any = None
    secure_agg: Any = None
    he_backend: Any = None
    aggregator: Any = None
    server: Any = None


@dataclass
class Component:
    kind: str  # "attack" | "defense" | "model" | "dataset"
    name: str
    label: str
    description: str
    build: Callable
    params: tuple = ()
    references: str = ""
    # validate(cfg inteiro) -> (erros, avisos); roda na interface antes de executar
    validate: Callable[[dict], tuple[list, list]] | None = None
    # summarize(resultados do ataque) -> uma linha para a saída da linha de comando
    summarize: Callable[[dict], str] | None = None
    origin: str = CORE
    # ataque: tem cliente-alvo (a interface mostra o campo e a validação confere o intervalo)
    uses_target: bool = True
    # defesa: o servidor só obtém o agregado (o diagrama e os avisos usam isto)
    hides_individual: bool = False
    # defesa: exige que o servidor não veja todos os deltas (server.observation = aggregate ou partial)
    requires_aggregate: bool = False
    # defesa: o que o cliente envia, para o diagrama do modelo de ameaça
    sends: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def is_core(self) -> bool:
        return self.origin == CORE

    @property
    def combines(self) -> tuple:
        """Ataques que este registro reúne numa execução só (vazio para um ataque de verdade)."""
        return tuple(self.extra.get("combines") or ())

    def param(self, key: str) -> Param | None:
        return next((p for p in self.params if p.key == key), None)

    def defaults(self) -> dict:
        """Bloco do YAML só com os padrões declarados (aninhado)."""
        out: dict = {}
        for p in self.params:
            if p.default is not None and not (p.optional and p.default in (0, [], "")):
                set_path(out, p.key, p.default)
        return out


_REGISTRY: dict[str, dict[str, Component]] = {"attack": {}, "defense": {}, "model": {}, "dataset": {}}
KIND_PT = {"attack": "ataque", "defense": "defesa", "model": "modelo", "dataset": "conjunto de dados"}
_LOADED = False
_LOADED_PLUGINS: list[str] = []
PLUGIN_ERRORS: dict[str, str] = {}


def get_path(node: dict, dotted: str, default=None):
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def set_path(node: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    for key in keys[:-1]:
        nxt = node.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            node[key] = nxt
        node = nxt
    node[keys[-1]] = value


def pop_path(node: dict, dotted: str) -> None:
    keys = dotted.split(".")
    parents = []
    for key in keys[:-1]:
        if not isinstance(node.get(key), dict):
            return
        parents.append((node, key))
        node = node[key]
    node.pop(keys[-1], None)
    for parent, key in reversed(parents):  # remove dicionários que ficaram vazios
        if not parent[key]:
            parent.pop(key)


def _origin_of(build: Callable) -> str:
    """'núcleo' ou 'extensão (caminho)', para a interface mostrar de onde vem."""
    mod = getattr(build, "__module__", "") or ""
    if mod.startswith(("attacks.", "defenses.", "models.", "data.")):
        return CORE
    parts = mod.split(".")
    top = sys.modules.get(".".join(parts[:2]) if parts[0] == "plugins" else parts[0])
    path = next(iter(getattr(top, "__path__", [])), None) or getattr(sys.modules.get(mod), "__file__", None)
    if path is None:
        return f"extensão ({mod})"
    path = Path(path).resolve()
    shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    return f"extensão ({shown.as_posix()})"


def _register(kind: str, name: str, replace: bool, **spec):
    if not name or name == "none":
        raise ValueError("nome de componente inválido (vazio ou 'none')")

    def deco(build):
        if name in _REGISTRY[kind] and not replace:
            prev = _REGISTRY[kind][name]
            raise ValueError(f"já existe {KIND_PT[kind]} '{name}' ({prev.origin}); use replace=True para substituir")
        comp = Component(kind=kind, name=name, build=build, origin=_origin_of(build), **spec)
        names = [p.key for p in comp.params]
        if len(names) != len(set(names)):
            raise ValueError(f"{kind} '{name}': parâmetros com chave repetida")
        _REGISTRY[kind][name] = comp
        return build

    return deco


def register_attack(name: str, *, label: str, description: str, params=(), references: str = "",
                    validate=None, summarize=None, uses_target: bool = True, replace: bool = False,
                    **extra):
    """Decorador: registra `build(bloco, ctx) -> Attack` sob `name`."""
    return _register("attack", name, replace, label=label, description=description,
                     params=tuple(params), references=references, validate=validate,
                     summarize=summarize, uses_target=uses_target, extra=extra)


def register_defense(name: str, *, label: str, description: str, params=(), references: str = "",
                     validate=None, hides_individual: bool = False, requires_aggregate: bool = False,
                     sends: str = "", replace: bool = False, **extra):
    """Decorador: registra `build(bloco, ctx) -> ClientDefense | DefenseParts` sob `name`."""
    return _register("defense", name, replace, label=label, description=description,
                     params=tuple(params), references=references, validate=validate,
                     hides_individual=hides_individual, requires_aggregate=requires_aggregate,
                     sends=sends, extra=extra)


def register_model(name: str, *, label: str, description: str, params=(), references: str = "",
                   validate=None, replace: bool = False, **extra):
    """Decorador: registra `build(bloco, ctx) -> torch.nn.Module` sob `name` (model.name no YAML)."""
    return _register("model", name, replace, label=label, description=description,
                     params=tuple(params), references=references, validate=validate, extra=extra)


def register_dataset(name: str, *, label: str, description: str, params=(), references: str = "",
                     validate=None, replace: bool = False, **extra):
    """Decorador: registra `build(parâmetros, ctx) -> (x_treino, y_treino, x_teste, y_teste)` sob `name`
    (data.dataset no YAML; os parâmetros ficam em data.dataset_params)."""
    return _register("dataset", name, replace, label=label, description=description,
                     params=tuple(params), references=references, validate=validate, extra=extra)


def unregister(kind: str, name: str) -> None:
    """Remove um componente (usado pelos testes)."""
    _REGISTRY[kind].pop(name, None)


def _is_package(path: Path) -> bool:
    return path.is_dir() and (path / "__init__.py").is_file()


def _plugin_refs() -> list[str]:
    """Extensões da pasta plugins/: arquivos .py e pastas com __init__.py, em ordem alfabética."""
    if not PLUGINS_DIR.is_dir():
        return []
    return [str(p) for p in sorted(PLUGINS_DIR.iterdir(), key=lambda p: p.stem)
            if not p.name.startswith(("_", ".")) and (p.suffix == ".py" or _is_package(p))]


def load_plugin(ref: str) -> None:
    """Importa uma extensão: arquivo .py, pasta com __init__.py ou nome de módulo importável."""
    if ref in _LOADED_PLUGINS:
        return
    path = Path(ref)
    path = path if path.is_absolute() else (Path.cwd() / path)
    is_file = path.suffix == ".py" and path.is_file()
    if path.parent == ROOT / "plugins" and (_is_package(path) or (is_file and "." not in path.stem)):
        # mesmo nome de um import comum: quem importar plugins.<nome> recebe este módulo, sem registrar de novo
        importlib.invalidate_caches()
        importlib.import_module(f"plugins.{path.stem if is_file else path.name}")
    elif _is_package(path) or ref.endswith(".py") or path.is_file():
        entry = path / "__init__.py" if path.is_dir() else path
        if not entry.is_file():
            raise FileNotFoundError(f"extensão não encontrada: {ref}")
        mod_name = f"tcc_plugin_{path.stem}"
        spec = importlib.util.spec_from_file_location(
            mod_name, entry, submodule_search_locations=[str(path)] if path.is_dir() else None)
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
    else:
        importlib.import_module(ref)
    _LOADED_PLUGINS.append(ref)


def load_plugins(refs=None) -> None:
    """Carrega extensões explícitas (lista do YAML). Erros sobem: a execução pediu a extensão."""
    ensure_loaded()
    for ref in refs or []:
        load_plugin(str(ref))


def ensure_loaded() -> None:
    """Registra o núcleo e carrega plugins/ e TCC_PLUGINS (uma vez por processo).

    Uma extensão com erro não derruba a plataforma: o erro fica em PLUGIN_ERRORS e a
    interface o mostra; os demais componentes continuam disponíveis.
    """
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    importlib.import_module("attacks.catalogo")
    importlib.import_module("defenses.catalogo")
    importlib.import_module("models.catalogo")
    importlib.import_module("data.catalogo")
    refs = _plugin_refs()
    refs += [r for r in os.environ.get("TCC_PLUGINS", "").split(os.pathsep) if r.strip()]
    for ref in refs:
        try:
            load_plugin(ref)
        except Exception as exc:  # noqa: BLE001  (registrado e mostrado, não silenciado)
            PLUGIN_ERRORS[ref] = f"{type(exc).__name__}: {exc}"


def rescan_plugins() -> list[str]:
    """Carrega extensões novas de plugins/ (as já carregadas ficam como estão). Devolve as novas.

    Mudar uma extensão já carregada exige reiniciar o processo (a interface): o módulo antigo
    continua registrado.
    """
    ensure_loaded()
    new = []
    for ref in _plugin_refs():
        if ref in _LOADED_PLUGINS or ref in PLUGIN_ERRORS:
            continue
        try:
            load_plugin(ref)
            new.append(ref)
        except Exception as exc:  # noqa: BLE001
            PLUGIN_ERRORS[ref] = f"{type(exc).__name__}: {exc}"
    return new


# --------------------------------------------------------------------------- ligar e desligar
_DISABLED_CACHE: tuple = (None, {})


def disabled_file() -> Path:
    """Arquivo com os componentes desligados (TCC_DESATIVADOS permite outro caminho: testes)."""
    return Path(os.environ.get("TCC_DESATIVADOS") or PLUGINS_DIR / "desativados.yaml")


def disabled() -> dict[str, list[str]]:
    """{"attack": [...], "defense": [...]} desligados. Relido só quando o arquivo muda."""
    global _DISABLED_CACHE
    path = disabled_file()
    try:
        st = path.stat()
        stamp = (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        return {}
    if _DISABLED_CACHE[0] != stamp:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        _DISABLED_CACHE = (stamp, {k: [str(n) for n in data.get(k) or []] for k in _REGISTRY})
    return _DISABLED_CACHE[1]


def is_enabled(kind: str, name: str) -> bool:
    return not _turned_off(kind, name)


def _turned_off(kind: str, name: str) -> list[str]:
    """O próprio componente ou, numa combinação, os ataques dela que estão desligados."""
    comp = _REGISTRY[kind].get(name)
    names = (name, *comp.combines) if comp is not None else (name,)
    return [n for n in names if n in disabled().get(kind, [])]


def set_enabled(kind: str, name: str, enabled: bool) -> None:
    """Liga ou desliga um componente (vale para a interface, a linha de comando e as suítes)."""
    ensure_loaded()
    if name not in _REGISTRY[kind]:
        raise ValueError(f"componente desconhecido: {name}")
    off = {k: list(disabled().get(k, [])) for k in _REGISTRY}
    if enabled:
        off[kind] = [n for n in off[kind] if n != name]
    elif name not in off[kind]:
        off[kind].append(name)
    path = disabled_file()
    if any(off.values()):
        path.write_text("# componentes desligados (gravado pela interface; ver experiments/catalog.py)\n"
                        + yaml.safe_dump(off, allow_unicode=True), encoding="utf-8")
    elif path.exists():
        path.unlink()


# --------------------------------------------------------------------------- consulta
def _listing(kind: str, include_disabled: bool) -> dict[str, Component]:
    """Núcleo na ordem de registro, depois as extensões na ordem em que foram carregadas."""
    ensure_loaded()
    comps = sorted(_REGISTRY[kind].values(), key=lambda c: not c.is_core)
    return {c.name: c for c in comps if not c.combines and (include_disabled or is_enabled(kind, c.name))}


def attacks(include_disabled: bool = False) -> dict[str, Component]:
    return _listing("attack", include_disabled)


def defenses(include_disabled: bool = False) -> dict[str, Component]:
    return _listing("defense", include_disabled)


def models(include_disabled: bool = False) -> dict[str, Component]:
    return _listing("model", include_disabled)


def datasets(include_disabled: bool = False) -> dict[str, Component]:
    return _listing("dataset", include_disabled)


def find(kind: str, name: str | None) -> Component | None:
    """Componente pelo nome, ligado ou não, combinações incluídas; None se não existe."""
    ensure_loaded()
    return _REGISTRY[kind].get(name)


def get(kind: str, name: str) -> Component:
    ensure_loaded()
    what = KIND_PT[kind]
    if name in _REGISTRY[kind]:
        off = _turned_off(kind, name)
        if off:
            raise ValueError(f"{what} {', '.join(off)} está desligado(a): religue em Ataques e defesas disponíveis, na "
                             f"interface, ou edite {disabled_file().name}")
        return _REGISTRY[kind][name]
    known = ", ".join(sorted(_listing(kind, False))) or "nenhum"
    raise ValueError(f"{what} desconhecido(a): {name} (registrados: {known})")


def provider(capability: str) -> Component | None:
    """Primeiro ataque ligado que oferece a capacidade (chave `provides` do registro), ou None."""
    return next((c for c in attacks().values() if capability in (c.extra.get("provides") or ())), None)


def interface_of(comp: Component | None):
    """Painéis do componente (chave `interface` do registro), importados só pela interface.

    "pacote.modulo" devolve o módulo; "pacote.modulo:OBJETO", um objeto dele com os mesmos ganchos
    (vários ataques com painéis parecidos no mesmo arquivo).
    """
    ref = comp.extra.get("interface") if comp is not None else None
    if not ref:
        return None
    module, _, obj = ref.partition(":")
    mod = importlib.import_module(module)
    return getattr(mod, obj) if obj else mod


def analysis_hooks(hook: str) -> list[Callable]:
    """Funções `hook` dos módulos de leitura dos ataques ligados (chave `analysis` do registro).

    Módulo sem Streamlit, usado pelos scripts. Ganchos: light_tables(run) -> {arquivo: tabela}, o que
    a cópia versionada guarda no lugar dos .npz pesados; figures(pasta das execuções, pasta das
    figuras) -> [arquivos], as figuras do ataque para o texto.
    """
    refs = dict.fromkeys(c.extra["analysis"] for c in attacks().values() if c.extra.get("analysis"))
    mods = [importlib.import_module(ref) for ref in refs]  # módulo comum a dois ataques: uma vez só
    return [getattr(m, hook) for m in mods if hasattr(m, hook)]


# --------------------------------------------------------------------------- configurações e suítes
def extension_dirs() -> list[Path]:
    """Pastas das extensões carregadas (as que podem trazer configs/ e suites/)."""
    ensure_loaded()
    return [Path(r) for r in _LOADED_PLUGINS if _is_package(Path(r))]


def _yaml_files(core: Path, sub: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for folder in (core, *(d / sub for d in extension_dirs())):
        for path in sorted(folder.glob("*.yaml")):
            out.setdefault(path.stem, path)  # nome repetido: vale o primeiro (núcleo antes)
    return out


def config_files() -> dict[str, Path]:
    """{nome: arquivo} das configurações prontas: experiments/configs/ e configs/ de cada extensão."""
    return _yaml_files(CORE_CONFIGS, "configs")


def suite_files() -> dict[str, Path]:
    """{nome: arquivo} das suítes: experiments/suites/ e suites/ de cada extensão."""
    return _yaml_files(CORE_SUITES, "suites")


def find_file(ref: str | Path, kind: str = "config") -> Path:
    """Arquivo de configuração ou suíte: aceita o caminho ou só o nome.

    O nome basta mesmo quando o caminho dado não existe mais: experiments/configs/x.yaml acha
    x.yaml dentro da extensão que o traz.
    """
    path = Path(ref)
    for cand in (path, ROOT / path):
        if cand.is_file():
            return cand
    files = config_files() if kind == "config" else suite_files()
    if path.stem in files:
        return files[path.stem]
    raise FileNotFoundError(f"{'configuração' if kind == 'config' else 'suíte'} não encontrada: {ref} "
                            f"(disponíveis: {', '.join(files)})")


# --------------------------------------------------------------------------- montagem
def build_attack(block: dict | None, ctx: BuildContext):
    name = (block or {}).get("name", "none")
    if name in (None, "none"):
        return None
    return get("attack", name).build(block, ctx)


def build_defense(block: dict | None, ctx: BuildContext) -> DefenseParts:
    name = (block or {}).get("name", "none")
    if name in (None, "none"):
        return DefenseParts()
    out = get("defense", name).build(block, ctx)
    if out is None:
        return DefenseParts()
    if isinstance(out, DefenseParts):
        if out.aggregator is not None and (out.secure_agg is not None or out.he_backend is not None):
            raise ValueError(f"defesa {name}: outro agregador precisa ver cada delta e não funciona com agregação "
                             "segura nem com cifra homomórfica")
        return out
    if not hasattr(out, "transform"):
        raise TypeError(f"defesa {name}: build deve devolver ClientDefense ou DefenseParts")
    return DefenseParts(client=out)


def validate(cfg: dict) -> tuple[list[str], list[str]]:
    """Validação própria do ataque e da defesa escolhidos (nome conhecido, alvo, regras do componente)."""
    errors: list[str] = []
    warnings: list[str] = []
    n = int((cfg.get("data") or {}).get("num_clients", 0) or 0)
    obs = (cfg.get("server") or {}).get("observation", "individual")
    for kind, block in (("defense", cfg.get("defense")), ("attack", cfg.get("attack"))):
        name = (block or {}).get("name", "none")
        if name in (None, "none"):
            continue
        try:
            comp = get(kind, name)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if kind == "attack" and comp.uses_target:
            t = block.get("target_client", 0)
            if t is not None and n and not 0 <= int(t) < n:
                errors.append(f"target_client {t} fora de 0..{n - 1}")
        if kind == "defense" and comp.requires_aggregate and obs == "individual":
            errors.append(f"{name} exige server.observation = aggregate")
        if kind == "defense" and comp.hides_individual and not comp.requires_aggregate \
                and obs == "individual":
            warnings.append(f"com {comp.label.lower()} o servidor só vê o agregado: observação "
                            "individual não tem efeito")
        if comp.validate is not None:
            e, w = comp.validate(cfg)
            errors += list(e)
            warnings += list(w)
    for kind, name in (("model", (cfg.get("model") or {}).get("name")),
                       ("dataset", (cfg.get("data") or {}).get("dataset"))):
        if name is None:
            continue
        try:
            comp = get(kind, name)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if comp.validate is not None:
            e, w = comp.validate(cfg)
            errors += list(e)
            warnings += list(w)
    return errors, warnings


def describe() -> list[dict]:
    """Tabela do catálogo (uma linha por componente), para a interface e a documentação."""
    rows = []
    for kind, comps in (("ataque", attacks(True)), ("defesa", defenses(True)), ("modelo", models(True)),
                        ("dados", datasets(True))):
        for comp in comps.values():
            rows.append({"tipo": kind, "nome": comp.name, "rótulo": comp.label, "origem": comp.origin,
                         "ligado": is_enabled(comp.kind, comp.name),
                         "parâmetros": ", ".join(p.key for p in comp.params),
                         "referências": comp.references, "descrição": comp.description})
    return rows
