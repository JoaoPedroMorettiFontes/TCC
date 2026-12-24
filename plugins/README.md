# Extensões: ataques, defesas, modelos e conjuntos de dados

O núcleo da plataforma traz dois ataques de inversão de modelo (o loss-based e o naive, em `attacks/`)
e as defesas (`defenses/`). Tudo o mais é extensão e mora aqui. O que acompanha a plataforma:

| Extensão | Tipo | O que faz |
| --- | --- | --- |
| `contribution_isolation/` | ataque | isola o delta de cada cliente a partir dos agregados de várias rodadas (So et al. [14]) e oferece esse delta aos outros ataques |
| `gradient_inversion/` | ataque | reconstrói amostras de treino a partir do delta (Phong et al. [7], Zhu et al. [4], Geiping et al. [5]), com o módulo de impressão (Fowl et al. [18]) e a inferência de pertencimento (Yeom et al. [23]) |
| `poda_delta.py` | defesa | zera as menores coordenadas do delta (esparsificação avaliada por Zhu et al. [4]) |
| `inferencia_rotulos.py` | ataque | estima as contagens de rótulos do cliente pelo delta do viés da saída (Geng et al. [44], Dimitrov et al. [45]) |

Os números entre colchetes seguem `docs/referencias.md`.

## Ligar, desligar, remover

- **Desligar:** na interface, painel "Ataques e defesas disponíveis" da aba Configurar e
  executar. A escolha fica em `plugins/desativados.yaml`; vale também para os componentes do
  núcleo. Um componente desligado some dos seletores, e o runner recusa uma configuração que o use.
- **Remover:** apague o arquivo ou a pasta. As configurações, suítes, testes e painéis da
  extensão vão junto. O núcleo não importa nada daqui.
- **Dependência entre extensões:** a inversão de gradientes e o regime `aggregate` do
  loss-based e do naive usam o isolamento quando o servidor só vê agregados. Sem `contribution_isolation/`, esses
  casos são recusados com o motivo; os demais continuam valendo.

## Como uma extensão é carregada

Todo arquivo `.py` e toda pasta com `__init__.py` daqui são carregados quando a plataforma
inicia (linha de comando, suítes, interface e adaptador do Flower). Cada um registra um ou mais
componentes no catálogo (`experiments/catalog.py`). A partir daí o componente:

- vale no YAML (`attack: {name: ...}`, `defense: {name: ...}`, `model: {name: ...}` ou
  `data: {dataset: ...}`);
- aparece nos seletores da aba Configurar e executar, com os campos dos parâmetros que declarou;
- passa pela mesma validação, registro de resultados e suítes que os do núcleo.

Nenhum arquivo da plataforma precisa mudar. Arquivos e pastas cujo nome começa com `_` são ignorados
(rascunhos). Um arquivo com erro não derruba a plataforma: o erro aparece na interface, na lista
de componentes, e os demais continuam disponíveis.

Outras formas de carregar uma extensão:

- chave `plugins` do YAML, com caminhos de arquivo ou nomes de módulo importáveis:
  `plugins: [minhas_ext/ataque.py]`;
- variável de ambiente `TCC_PLUGINS`, com caminhos separados por `;` (Windows) ou `:` (Linux).

## Defesa mínima

Uma defesa de cliente transforma o delta antes do envio. `transform` recebe o vetor achatado,
o cliente e a rodada, e devolve o vetor transformado e um dicionário de metadados (o tempo em
`defense_time_s` entra nas medições de custo).

```python
import numpy as np
from defenses.base import ClientDefense
from experiments.catalog import Param, register_defense


class Quantizacao(ClientDefense):
    name = "quantizacao"

    def __init__(self, niveis):
        self.niveis = niveis

    def transform(self, vector, client_id, round_idx):
        v = np.asarray(vector, dtype=np.float64)
        escala = np.abs(v).max() or 1.0
        q = np.round(v / escala * self.niveis) / self.niveis * escala
        return q, {}


@register_defense(
    "quantizacao",
    label="Quantização do delta",
    description="Arredonda cada coordenada do delta para um de poucos níveis.",
    params=(Param("niveis", "Níveis", "int", 8, min=1, max=1024),),
)
def build(cfg, ctx):
    return Quantizacao(cfg.get("niveis", 8))
```

Defesas que mudam o protocolo devolvem `DefenseParts` em vez de um `ClientDefense`: agregação segura
e cifra (ver `defenses/catalogo.py`) ou as duas formas da próxima seção.

## Defesa no servidor

`DefenseParts(server=...)` transforma o agregado antes de ele entrar no modelo global. Quem aplica é o
próprio servidor, então o que ele observou na rodada não muda: esta defesa vale contra quem só recebe
o modelo global. Para trocar a média ponderada por outra regra (mediana, por exemplo), use
`DefenseParts(aggregator=...)` com um `Aggregator` de `federated/aggregation.py`; ela precisa ver cada
delta e por isso não combina com agregação segura nem com cifra.

```python
import numpy as np
from defenses.base import ServerDefense
from experiments.catalog import DefenseParts, Param, register_defense


class RuidoNoModelo(ServerDefense):
    name = "ruido_no_modelo"

    def __init__(self, sigma, seed):
        self.sigma, self.rng = sigma, np.random.default_rng(seed)

    def transform_aggregate(self, vector, round_idx):
        return vector + self.rng.normal(0.0, self.sigma, size=vector.shape), {}


@register_defense(
    "ruido_no_modelo",
    label="Ruído no modelo global",
    description="O servidor soma ruído gaussiano ao agregado antes de atualizar o modelo global.",
    params=(Param("sigma", "Desvio do ruído", "float", 0.01, min=0.0, max=5.0),),
)
def build(cfg, ctx):
    return DefenseParts(server=RuidoNoModelo(cfg.get("sigma", 0.01), ctx.seed))
```

## Ataque mínimo

Um ataque é o servidor curioso. Ele recebe, rodada a rodada, só o que o servidor vê
(`RoundObservation`: agregado ou deltas individuais, pesos FedAvg, composição do grupo, estado
global) e, no fim, ataca e se mede contra a verdade.

```python
import numpy as np
from attacks.base import Attack
from experiments.catalog import Param, register_attack


class NormaDoAgregado(Attack):
    name = "norma_agregado"

    def __init__(self):
        self.normas = []

    def prepare(self, run):
        # run.training (o servidor prescreve), run.test_data, run.public_data;
        # run.client_data é a verdade: usar só para medir em finalize
        pass

    def observe(self, obs):
        if obs.aggregate_vector is not None:
            self.normas.append(float(np.linalg.norm(obs.aggregate_vector)))

    def finalize(self, ground_truth):
        return {"attack": self.name, "norma_media": float(np.mean(self.normas))}


@register_attack(
    "norma_agregado",
    label="Norma do agregado",
    description="Registra a norma do agregado em cada rodada.",
    uses_target=False,
)
def build(cfg, ctx):
    return NormaDoAgregado()
```

Capacidades opcionais do servidor ativo: `propose_participants` (escolher quem participa,
com `server.active_composition`) e `manipulate_state` (adulterar o modelo enviado, com
`server.model_manipulation`). Declare-as no registro (`proposes_participants=True`,
`manipulates_model=True`) para a validação não avisar que não têm efeito. Para ataques sobre o
delta de um cliente, `attacks.common.UpdateCollector` já guarda o delta visto em claro ou o
estima pelo isolamento multi-rodada.

O que `finalize` devolve vai para `summary.json` e para as suítes (toda chave numérica vira
coluna; um par `x` e `x_control` aparece lado a lado na interface). O dicionário
`self.artifacts` (vetores numpy) é gravado em `attack_artifacts.npz`; vetores de 784 valores
viram imagens na aba Resultados.

O ataque não precisa tratar o acesso do servidor caso a caso. `known_updates(obs)`, de
`attacks/common.py`, devolve os deltas que o servidor tem naquela rodada, vistos em claro ou obtidos por
subtração quando ele vê todos menos um (`server.observation: partial`). A rodada do ataque
(`attack.attack_round`) vale para qualquer ataque: depois dela, `observe` deixa de ser chamado.

## Ataque com imagens

Para o ataque aparecer **lado a lado** (imagem real, reconstrução e controle) na aba Resultados, basta
chamar `self.compare` em `finalize`. A interface desenha o painel sozinha; não é preciso escrever tela.

```python
import numpy as np
from attacks.base import Attack
from attacks.common import known_updates
from experiments.catalog import Param, register_attack


class MediaDoDelta(Attack):
    """Mostra as linhas da primeira camada do delta que mais mudaram, como imagens."""

    name = "media_do_delta"

    def __init__(self, alvo):
        self.alvo, self.soma, self.etapas = alvo, 0.0, []

    def prepare(self, run):
        self.fotos = run.client_data[self.alvo][0]  # verdade: só para medir e mostrar

    def observe(self, obs):
        delta = known_updates(obs).get(self.alvo)
        if delta is not None:
            self.soma = self.soma + delta
            self.etapas.append(self.imagens())

    def imagens(self, k=4):
        w = self.soma[: len(self.soma) // 784 * 784].reshape(-1, 784)
        w = np.abs(w[np.argsort(-np.linalg.norm(w, axis=1))[:k]])
        return w / np.maximum(w.max(axis=1, keepdims=True), 1e-12)

    def finalize(self, ground_truth):
        if not self.etapas:
            return {"attack": self.name, "error": "o servidor nunca obteve o delta do alvo"}
        k = min(4, len(self.fotos), len(self.etapas[-1]))
        self.compare(
            "media", self.etapas[-1][:k], title="Média do delta",
            real=self.fotos[:k],                                  # opcional
            frames=np.stack([e[:k] for e in self.etapas]),        # opcional: cria o controle deslizante
            steps=np.arange(1, len(self.etapas) + 1),
            labels=[f"neurônio {i + 1}" for i in range(k)],
        )
        return {"attack": self.name, "rodadas_vistas": len(self.etapas)}


@register_attack(
    "media_do_delta",
    label="Média do delta",
    description="Desenha as linhas da primeira camada do delta médio do alvo.",
    params=(Param("target_client", "Cliente-alvo", "int", 0, min=0, max=999),),
)
def build(cfg, ctx):
    return MediaDoDelta(cfg.get("target_client", 0))
```

Os campos aceitos (`control`, `scores`, `note`, nomes das linhas) estão em `attacks/visual.py`. Para
mostrar imagens **durante** a execução, na aba Ao vivo, emita
`progress.emit("comparison", group="nome", it=i, recon=progress.encode_images(imagens))`, de
`experiments/progress.py`.

## Modelo mínimo

`build` devolve um `torch.nn.Module` que recebe `[n, 784]` e devolve `[n, 10]`. O `state_dict` precisa ter
só parâmetros treináveis, porque é ele que o cliente envia (sem BatchNorm). A plataforma confere os
dois pontos, fixa a semente da inicialização e desenha a rede na prévia.

```python
from torch import nn
from experiments.catalog import Param, register_model


@register_model(
    "mlp_gelu",
    label="MLP com GELU",
    description="Uma camada oculta com ativação GELU.",
    params=(Param("largura", "Neurônios da camada oculta", "int", 32, min=1, max=1024),),
)
def build(cfg, ctx):
    n = cfg.get("largura", 32)
    return nn.Sequential(nn.Linear(784, n), nn.GELU(), nn.Linear(n, 10))
```

## Conjunto de dados mínimo

`build` devolve `(x_treino, y_treino, x_teste, y_teste)`: imagens 28x28 achatadas, com pixels de 0 a 1, e
rótulos de 0 a 9. Os parâmetros ficam em `data.dataset_params`. Esse formato é fixo: os modelos do
núcleo, as métricas e a interface contam com ele.

```python
import numpy as np
from experiments.catalog import Param, register_dataset


@register_dataset(
    "formas",
    label="Faixas sintéticas",
    description="Dez classes: uma faixa horizontal em alturas diferentes, com ruído.",
    params=(Param("ruido", "Ruído", "float", 0.1, min=0.0, max=1.0),),
)
def build(params, ctx):
    rng = np.random.default_rng(0)

    def gera(n):
        y = rng.integers(0, 10, n)
        x = rng.uniform(0, params.get("ruido", 0.1), (n, 28, 28))
        x[np.arange(n), 4 + 2 * y] = 1.0
        return x.reshape(n, 784).astype(np.float32), y

    return *gera(2000), *gera(500)
```

Com `classes=("faixa 1", "faixa 2", ...)` no registro, os desenhos do loss-based e do naive aparecem com o nome da classe no
lugar de "classe 0", "classe 1".

## Parâmetros

`Param(chave, rótulo, tipo, padrão, ...)`. Tipos: `int`, `float`, `bool`, `choice`,
`multichoice` (com `choices`), `text` e `int_list`. Pontos na chave aninham o YAML
(`"dp.noise_scale"`). `optional=True`: valor vazio (0, lista vazia) tira a chave do YAML.
`advanced=True`: o campo vai para o painel recolhido. O padrão declarado deve ser o mesmo que
o código usa quando a chave falta (o teste `tests/test_catalog.py` confere isso em todos os
componentes registrados).

Validação própria: `validate=funcao`, com `funcao(cfg) -> (erros, avisos)`, recebe a
configuração inteira e roda antes de executar.

## Extensão em pasta

Quando um arquivo não basta, use uma pasta:

```
plugins/meu_ataque/
  __init__.py     registro no catálogo (register_attack ou register_defense)
  attack.py       o ataque (importe com `from .attack import ...`)
  interface.py    opcional: painéis próprios na interface
  analysis.py     opcional: tabelas leves e figuras do relatório, sem Streamlit
  configs/*.yaml  opcional: aparecem na lista de configurações prontas
  suites/*.yaml   opcional: valem em run_suite.py, run_queue.py e reproduzir_tudo.py
  tests/test_*.py opcional: rodam com o pytest da plataforma
```

Configurações e suítes são achadas pelo nome do arquivo, então evite repetir nomes que já
existam.

## Painéis próprios (opcional)

Sem nada disto, a interface já mostra as métricas do ataque (cada `x` ao lado de `x_control`),
as chaves citadas em `highlights` primeiro e as imagens de `attack_artifacts.npz`. Para ir além,
registre `interface=f"{__name__}.interface"`, um módulo com qualquer subconjunto dos nomes abaixo. Se dois
ataques dividem o mesmo código de painel, aponte para um objeto de cada um, com `"modulo:OBJETO"` (o
loss-based e o naive fazem isso):

| Nome no módulo | O que faz |
| --- | --- |
| `SHOWCASES` | lista de cenários para a aba Início |
| `render_showcase(spec, runs) -> str` | desenha um desses cenários e devolve a frase de resultado |
| `render_home()` | seção própria na aba Início |
| `render_results(run)` | painel na aba Resultados |
| `comparisons(run) -> list` | o painel lado a lado, para quem já grava as imagens com nomes próprios em vez de chamar `self.compare` |
| `render_live(state)` | painel na aba Ao vivo, na etapa final do ataque |
| `render_live_rounds(state)` | painel na aba Ao vivo, durante as rodadas, quando o servidor só vê agregados |
| `findings(facts, attack, rounds, artifacts) -> list` | frases para o quadro Diagnóstico |

E `analysis=f"{__name__}.analysis"`, um módulo sem Streamlit com qualquer subconjunto de
`light_tables(run) -> {nome: DataFrame}` (tabelas que vão para a cópia congelada da execução) e
`figures(out_root, fig_dir) -> [caminhos]` (figuras geradas pelos scripts). O módulo
`attacks/model_inversion/interface.py` serve de modelo, com as assinaturas completas.

Outros campos do registro: `short` (nome curto do diagrama), `highlights` (métricas em destaque),
`summarize` (linha de resumo no terminal), `provides` (capacidade oferecida a outras extensões;
hoje existe `isolate_updates`) e `combines` (nomes de ataques que este registro roda juntos sobre o
mesmo modelo, para suítes; não aparece na interface e fica desligado se um deles estiver).

## Configurações usadas por ataques sobre um cliente

`attacks/catalogo.py` exporta os campos que se repetem (`TARGET`, `CONTROLS`, `REGIME`), para o
mesmo parâmetro ter o mesmo nome e o mesmo texto em todas as extensões.
