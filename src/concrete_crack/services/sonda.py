"""O serviço da sonda de passos (Sprint 3c, commit 10.3b, A80).

Roda as cinco corridas da A80, item 2, sempre com redes novas e os mesmos
lotes, os primeiros da época 1 da primeira seed, com o mesmo aumento do
treino:

- R1, R2 e R3 na precisão da GPU, com o modo determinístico; a R3 exporta o
  estado no passo da retomada e continua numa rede nova (passo 10e,
  decisão 3);
- R4 na precisão da GPU, sem o modo;
- R5 em float32, com o modo.

Em cada passo, o relógio separa a leitura (ler os tiles e montar o lote) do
passo de treino; os passos de aquecimento ficam fora. Depois das corridas, uma
validação inteira é cronometrada em leitura, previsão e métricas (passo 10e,
decisão 4). O serviço só mede: as decisões ficam no domínio (``sonda.py``).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..domain.lotes_treino import lotes_da_epoca
from ..domain.sonda import FLOAT32, Corrida
from ..domain.tiles_treino import aumentos_do_lote, montar_lote
from ..domain.validacao_epoca import contagens_por_limiar
from ..ports.sonda import FabricaSonda
from ..ports.treino import FotosValidacao, LeitorTiles

EPOCA_DA_SONDA = 1


@dataclass(frozen=True, slots=True)
class ConfiguracaoSonda:
    """Os parâmetros da sonda, todos de ``REGRAS`` no comando.

    Attributes:
        seed: A primeira seed de ``seeds_treino`` (A80, item 1).
        precisao_gpu: A precisão da GPU (``precisao_por_gpu``).
        passos_aquecimento: Passos iniciais fora da medição.
        passos_medidos: Passos medidos.
        passo_retomada: Passo em que a R3 troca de rede.
        tamanho_lote: Tiles por lote.
        razao_vazios: Vazios por tile com fissura.
        proposito_lotes: Propósito da semente dos lotes.
        proposito_aumento: Propósito da semente do aumento.
        orientacoes: Orientações do aumento.
        faixa_brilho: Faixa do brilho do aumento.
        faixa_contraste: Faixa do contraste do aumento.
        limiares: Limiares da validação.
    """

    seed: int
    precisao_gpu: str
    passos_aquecimento: int
    passos_medidos: int
    passo_retomada: int
    tamanho_lote: int
    razao_vazios: float
    proposito_lotes: int
    proposito_aumento: int
    orientacoes: tuple[int, ...]
    faixa_brilho: tuple[float, float]
    faixa_contraste: tuple[float, float]
    limiares: tuple[float, ...]

    @property
    def passos_totais(self) -> int:
        """Aquecimento mais medidos."""
        return self.passos_aquecimento + self.passos_medidos


@dataclass(frozen=True, slots=True)
class ValidacaoCronometrada:
    """Uma validação inteira, em três partes.

    Attributes:
        segundos_leitura: Ler e conferir as fotos.
        segundos_previsao: O segmentador.
        segundos_metricas: As contagens por limiar.
    """

    segundos_leitura: float
    segundos_previsao: float
    segundos_metricas: float

    @property
    def segundos_total(self) -> float:
        """A soma das três partes."""
        return self.segundos_leitura + self.segundos_previsao + self.segundos_metricas


@dataclass(frozen=True, slots=True)
class ResultadoSonda:
    """As medições da parte 1 numa GPU.

    Attributes:
        corridas: As cinco corridas, de "R1" a "R5".
        validacao: A validação cronometrada.
    """

    corridas: dict[str, Corrida]
    validacao: ValidacaoCronometrada


def lotes_da_sonda(
    config: ConfiguracaoSonda, com_fissura: Sequence[str], vazios: Sequence[str]
) -> list[tuple[str, ...]]:
    """Os primeiros lotes da época 1, os mesmos em todas as corridas.

    Raises:
        ValueError: Se a época tiver menos lotes que a corrida.
    """
    lotes = lotes_da_epoca(
        com_fissura,
        vazios,
        config.razao_vazios,
        config.tamanho_lote,
        config.seed,
        EPOCA_DA_SONDA,
        config.proposito_lotes,
    )
    if len(lotes) < config.passos_totais:
        raise ValueError(
            f"A época tem {len(lotes)} lotes, e a corrida pede {config.passos_totais}."
        )
    return [tuple(ids) for ids in lotes[: config.passos_totais]]


def correr(
    fabrica: FabricaSonda,
    leitor: LeitorTiles,
    config: ConfiguracaoSonda,
    lotes: Sequence[Sequence[str]],
    relogio: Callable[[], float],
    precisao: str,
    deterministico: bool,
    retomar_em: int | None = None,
) -> Corrida:
    """Roda uma corrida numa rede nova e a mede.

    Args:
        fabrica: Quem cria as redes.
        leitor: Quem lê os tiles.
        config: Os parâmetros da sonda.
        lotes: Os lotes da sonda, na ordem.
        relogio: Segundos monotônicos.
        precisao: A precisão da corrida.
        deterministico: Se o modo determinístico fica ligado.
        retomar_em: O passo em que a corrida troca de rede; None não troca.

    Returns:
        A corrida, só com os passos medidos.
    """
    executor = fabrica.executor(precisao, deterministico)
    executor.zerar_pico_memoria()
    leituras: list[float] = []
    gpus: list[float] = []
    nao_finitos = 0
    for numero, ids in enumerate(lotes):
        if numero == retomar_em:
            estado = executor.exportar_estado()
            executor.liberar()
            executor = fabrica.executor(precisao, deterministico)
            executor.importar_estado(estado)
        inicio = relogio()
        aumentos = aumentos_do_lote(
            config.seed,
            EPOCA_DA_SONDA,
            numero,
            len(ids),
            config.proposito_aumento,
            config.orientacoes,
            config.faixa_brilho,
            config.faixa_contraste,
        )
        imagens, mascaras = montar_lote(leitor.ler_lote(ids), aumentos)
        lido = relogio()
        passo, _ = executor.treinar(imagens, mascaras, numero)
        fim = relogio()
        if not passo.finito:
            nao_finitos += 1
        if numero >= config.passos_aquecimento:
            leituras.append(lido - inicio)
            gpus.append(fim - lido)
    corrida = Corrida(
        precisao=precisao,
        deterministico=deterministico,
        segundos_leitura=tuple(leituras),
        segundos_gpu=tuple(gpus),
        pico_memoria_bytes=executor.pico_memoria_bytes(),
        passos_nao_finitos=nao_finitos,
        hash_pesos=executor.hash_pesos(),
    )
    executor.liberar()
    return corrida


def cronometrar_validacao(
    fabrica: FabricaSonda,
    fotos: FotosValidacao,
    precisao: str,
    limiares: Sequence[float],
    relogio: Callable[[], float],
) -> ValidacaoCronometrada:
    """Uma validação inteira, como a de cada época, em três partes."""
    segmentador = fabrica.segmentador(precisao)
    leitura = previsao = metricas = 0.0
    percurso = iter(fotos)
    while True:
        inicio = relogio()
        try:
            imagem, gabarito = next(percurso)
        except StopIteration:
            break
        lido = relogio()
        mapa = segmentador.mapear(imagem)
        previsto = relogio()
        contagens_por_limiar(mapa, gabarito, limiares)
        fim = relogio()
        leitura += lido - inicio
        previsao += previsto - lido
        metricas += fim - previsto
    return ValidacaoCronometrada(leitura, previsao, metricas)


def sondar(
    fabrica: FabricaSonda,
    leitor: LeitorTiles,
    fotos: FotosValidacao,
    config: ConfiguracaoSonda,
    com_fissura: Sequence[str],
    vazios: Sequence[str],
    relogio: Callable[[], float],
) -> ResultadoSonda:
    """Roda as cinco corridas da A80 e a validação cronometrada, nessa ordem."""
    lotes = lotes_da_sonda(config, com_fissura, vazios)
    gpu = config.precisao_gpu
    planos = {
        "R1": (gpu, True, None),
        "R2": (gpu, True, None),
        "R3": (gpu, True, config.passo_retomada),
        "R4": (gpu, False, None),
        "R5": (FLOAT32, True, None),
    }
    corridas = {
        nome: correr(fabrica, leitor, config, lotes, relogio, *plano)
        for nome, plano in planos.items()
    }
    validacao = cronometrar_validacao(fabrica, fotos, gpu, config.limiares, relogio)
    return ResultadoSonda(corridas, validacao)
