"""O serviço de treino: uma sessão, do início ou da retomada (Sprint 3b, peça 9).

Orquestra as peças 1 a 8 na ordem fixa, só por meio dos ports. No início:
confere a configuração contra a cópia das regras no plano do registro, passa
de "planejado" a "em execução" e retoma do ``last`` (cortando o registro) ou
começa da época 1. Em cada época: lotes (A72), aumento pela coordenada (A73,
A76), passos (A74 a A76), pesos finitos (A79, regra 5), estatísticas,
validação (A77, item 3), candidatos, linha do registro, o ``last`` e, por
último, a exclusão dos candidatos que nenhum ``last`` guardado ainda cita
(A88). Uma época com pesos não finitos ou sem nenhum passo finito leva o
registro a "falhou", sem a linha e sem ``last``. Ao fim da última época, o
registro fica "em execução" com todas as linhas: o "concluído" vem da escolha
final, no computador local (A77, item 4). Com ``ate_epoca``, a sessão para
depois do ``last`` daquela época, como "pausado", e o registro continua "em
execução"; repetir o mesmo limite depois de uma queda leva ao mesmo ponto
(passo 10c, decisão 1). Uma sessão que continua um registro "em execução"
precisa do mesmo commit e da mesma precisão, exista ou não um ``last``, e
sempre deixa o evento de retomada (A88).
"""

import dataclasses
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import partial

from ..domain import registro_execucao as rx
from ..domain.cabecalho_execucao import Ambiente, Plano, RegistroExecucao
from ..domain.candidatos import Candidato, atualizar_candidatos
from ..domain.estatisticas_epoca import linha_da_epoca, resumir_passos
from ..domain.lotes_treino import lotes_da_epoca
from ..domain.tiles_treino import aumentos_do_lote, montar_lote
from ..domain.validacao_epoca import contagens_por_limiar, resumir_validacao
from ..ports.segmentador import Segmentador
from ..ports.treino import (
    Antecipador,
    ArmazemCheckpoints,
    ExecutorPassos,
    FotosValidacao,
    GravadorRegistro,
    LeitorTiles,
    Retomada,
)

COMPLETO = "completo"
PAUSADO = "pausado"
FALHOU = "falhou"


@dataclass(frozen=True, slots=True)
class ConfiguracaoTreino:
    """Os parâmetros do treino, montados a partir de ``REGRAS`` pelo comando.

    Attributes:
        n_epocas: ``n_epocas``.
        tamanho_lote: ``tamanho_lote``.
        razao_vazios: ``razao_vazios_por_fissura``.
        proposito_lotes: Código "lotes" de ``propositos_semente``.
        proposito_aumento: Código "aumento" de ``propositos_semente``.
        orientacoes: ``orientacoes_aumento``.
        faixa_brilho: ``faixa_brilho``.
        faixa_contraste: ``faixa_contraste``.
        limiares: ``limiares_frangi``.
        n_candidatos: ``n_candidatos_checkpoint``.
        copias_last: ``copias_last``; dela sai a espera para apagar um
            candidato (A88).
        passos_por_epoca: Lotes por época, os da ``ProgramacaoTaxa``.
        gpu: A GPU desta sessão, para o evento de retomada.
    """

    n_epocas: int
    tamanho_lote: int
    razao_vazios: float
    proposito_lotes: int
    proposito_aumento: int
    orientacoes: int
    faixa_brilho: tuple[float, float]
    faixa_contraste: tuple[float, float]
    limiares: tuple[float, ...]
    n_candidatos: int
    copias_last: int
    passos_por_epoca: int
    gpu: str


_CAMPOS_DAS_REGRAS = {
    "n_epocas": "n_epocas",
    "tamanho_lote": "tamanho_lote",
    "razao_vazios": "razao_vazios_por_fissura",
    "orientacoes": "orientacoes_aumento",
    "faixa_brilho": "faixa_brilho",
    "faixa_contraste": "faixa_contraste",
    "limiares": "limiares_frangi",
    "n_candidatos": "n_candidatos_checkpoint",
    "copias_last": "copias_last",
}


def _como_no_json(valor: object) -> object:
    return list(valor) if isinstance(valor, tuple) else valor


def conferir_configuracao(config: ConfiguracaoTreino, plano: Plano) -> None:
    """Exige que a configuração seja a da cópia das regras do plano.

    Raises:
        ValueError: Com a lista dos campos que diferem.
    """
    regras = plano.regras
    diferentes = [
        campo
        for campo, nome in _CAMPOS_DAS_REGRAS.items()
        if _como_no_json(getattr(config, campo)) != _como_no_json(regras[nome])
    ]
    propositos = {str(n): int(c) for n, c in regras["propositos_semente"]}
    if config.proposito_lotes != propositos["lotes"]:
        diferentes.append("proposito_lotes")
    if config.proposito_aumento != propositos["aumento"]:
        diferentes.append("proposito_aumento")
    if diferentes:
        raise ValueError(
            "A configuração não é a das regras do plano: " + ", ".join(diferentes) + "."
        )


class AntecipadorSequencial:
    """O antecipador mais simples: um item por vez, sem nada adiante."""

    def mapear(self, funcao: Callable, itens: Iterable) -> Iterator:
        """Os resultados de ``funcao`` sobre ``itens``, um a um, na ordem."""
        return map(funcao, itens)


@dataclass(frozen=True, slots=True)
class PortasTreino:
    """Os ports e os relógios que a sessão usa.

    Attributes:
        executor: Treina os lotes.
        leitor: Lê os tiles.
        segmentador: O ``SegmentadorUNet`` da validação (sobreposição 0).
        fotos: As fotos de validação.
        armazem: Os checkpoints.
        gravador: O registro.
        relogio: Segundos monotônicos, para as durações.
        agora: Data e hora ISO 8601 com fuso, para o evento de retomada.
        antecipador: Prepara os lotes, na ordem; o padrão é sequencial, e o
            Colab usa leitores em paralelo (passo 10p).
    """

    executor: ExecutorPassos
    leitor: LeitorTiles
    segmentador: Segmentador
    fotos: FotosValidacao
    armazem: ArmazemCheckpoints
    gravador: GravadorRegistro
    relogio: Callable[[], float]
    agora: Callable[[], str]
    antecipador: Antecipador = field(default_factory=AntecipadorSequencial)


@dataclass(frozen=True, slots=True)
class ResultadoSessao:
    """Como a sessão terminou.

    Attributes:
        situacao: "completo" (todas as épocas; falta a escolha final),
            "pausado" (parou no limite da sessão, retomável) ou "falhou".
        registro: O registro como ficou gravado.
        epocas_nesta_sessao: Quantas épocas esta sessão treinou.
    """

    situacao: str
    registro: RegistroExecucao
    epocas_nesta_sessao: int


def preparar_lote(
    leitor: LeitorTiles,
    config: ConfiguracaoTreino,
    seed: int,
    epoca: int,
    item: tuple[int, Sequence[str]],
) -> tuple:
    """Lê os tiles de um lote, aplica o aumento pela coordenada e monta o lote.

    Pura em relação à ordem: o aumento depende só de (seed, época, lote,
    posição), e não de quando o lote é preparado (A76). Por isso o
    antecipador pode preparar lotes adiante, em paralelo, sem mudar um bit.
    """
    numero, ids = item
    aumentos = aumentos_do_lote(
        seed,
        epoca,
        numero,
        len(ids),
        config.proposito_aumento,
        config.orientacoes,
        config.faixa_brilho,
        config.faixa_contraste,
    )
    return montar_lote(leitor.ler_lote(ids), aumentos)


def _conferir_sessao(gravado: Ambiente, atual: Ambiente) -> None:
    """Recusa continuar um treino com outro commit ou outra precisão (A88).

    O ``last`` já confere isso quando existe (A77); aqui a conferência é com o
    registro, para valer também quando a queda veio antes do primeiro ``last``.

    Raises:
        ValueError: Com o que difere, gravado e atual.
    """
    diferencas = []
    if gravado.commit != atual.commit:
        diferencas.append(
            f"o commit do registro é {gravado.commit[:12]} e o atual é "
            f"{atual.commit[:12]}"
        )
    if gravado.precisao != atual.precisao:
        diferencas.append(
            f"a precisão do registro é {gravado.precisao} e a atual é {atual.precisao}"
        )
    if diferencas:
        raise ValueError(
            "A sessão foi recusada: "
            + "; ".join(diferencas)
            + ". Volte ao código e à GPU do treino, ou comece um treino novo."
        )


def _iniciar(
    registro: RegistroExecucao,
    ambiente: Ambiente,
    config: ConfiguracaoTreino,
    portas: PortasTreino,
) -> tuple[RegistroExecucao, int, int, tuple[Candidato, ...]]:
    """Põe o registro em execução e decide de onde a sessão começa."""
    andamento = registro.andamento
    continua = andamento.status == rx.EM_EXECUCAO
    if andamento.status == rx.PLANEJADO:
        registro = dataclasses.replace(
            registro,
            andamento=rx.mudar_status(andamento, rx.EM_EXECUCAO, config.n_epocas),
            ambiente=ambiente,
        )
    elif continua:
        _conferir_sessao(registro.ambiente, ambiente)
    else:
        raise ValueError(f"Um registro {andamento.status} não volta a treinar.")
    retomada = portas.armazem.retomar()
    andamento = registro.andamento
    if retomada is None:
        if continua:
            andamento = rx.retomar(andamento, 0, portas.agora(), config.gpu)
        return dataclasses.replace(registro, andamento=andamento), 1, 0, ()
    if retomada.passo != retomada.epoca * config.passos_por_epoca:
        raise ValueError("O passo do last não corresponde à época dele.")
    andamento = rx.retomar(andamento, retomada.epoca, portas.agora(), config.gpu)
    return (
        dataclasses.replace(registro, andamento=andamento),
        retomada.epoca + 1,
        retomada.passo,
        retomada.candidatos,
    )


def _falhar(
    registro: RegistroExecucao, motivo: str, n_epocas: int, gravador: GravadorRegistro
) -> RegistroExecucao:
    registro = dataclasses.replace(
        registro,
        andamento=rx.mudar_status(registro.andamento, rx.FALHOU, n_epocas),
        motivo=motivo,
    )
    gravador.gravar(registro)
    return registro


def treinar(
    registro: RegistroExecucao,
    ambiente: Ambiente,
    config: ConfiguracaoTreino,
    com_fissura: Sequence[str],
    vazios: Sequence[str],
    portas: PortasTreino,
    ate_epoca: int | None = None,
) -> ResultadoSessao:
    """Roda uma sessão de treino até o fim, até o limite ou até uma falha prevista.

    Args:
        registro: O registro lido ("planejado" ou "em execução").
        ambiente: O ambiente desta sessão; vai ao registro se ele estiver
            planejado.
        config: Os parâmetros do treino.
        com_fissura: Os tiles do treino com fissura.
        vazios: Os tiles do treino vazios.
        portas: Os ports e os relógios.
        ate_epoca: A última época desta sessão; None vai até o fim.

    Returns:
        Como a sessão terminou e o registro gravado.

    Raises:
        ValueError: Se a configuração não for a das regras do plano, o
            registro estiver num status final, o limite estiver fora das
            épocas ou já tiver sido alcançado pelo ``last``, ou uma época não
            tiver o número de lotes da programação. Também se o registro
            estiver "em execução" com outro commit ou outra precisão.
    """
    conferir_configuracao(config, registro.plano)
    ultima = config.n_epocas if ate_epoca is None else ate_epoca
    if not 1 <= ultima <= config.n_epocas:
        raise ValueError(
            f"O limite de época deve estar entre 1 e {config.n_epocas}, não {ultima}."
        )
    registro, primeira, passo_global, candidatos = _iniciar(
        registro, ambiente, config, portas
    )
    if primeira > ultima:
        raise ValueError(
            f"O last já está na época {primeira - 1}; o limite {ultima} não "
            "tem o que treinar. Use um limite maior, ou nenhum."
        )
    portas.gravador.gravar(registro)
    treinadas = 0
    # os que saíram do top, à espera de que nenhum last guardado os cite (A88)
    espera: deque[Candidato | None] = deque()
    for epoca in range(primeira, ultima + 1):
        lotes = lotes_da_epoca(
            com_fissura,
            vazios,
            config.razao_vazios,
            config.tamanho_lote,
            registro.plano.seed,
            epoca,
            config.proposito_lotes,
        )
        if len(lotes) != config.passos_por_epoca:
            raise ValueError(
                f"A época {epoca} tem {len(lotes)} lotes, e a programação "
                f"{config.passos_por_epoca}."
            )
        portas.executor.zerar_pico_memoria()
        inicio = portas.relogio()
        passos = []
        etas = (0.0, 0.0)
        preparar = partial(
            preparar_lote, portas.leitor, config, registro.plano.seed, epoca
        )
        for imagens, mascaras in portas.antecipador.mapear(preparar, enumerate(lotes)):
            passo, etas = portas.executor.treinar(imagens, mascaras, passo_global)
            passos.append(passo)
            passo_global += 1
        fim_treino = portas.relogio()
        if not portas.executor.pesos_finitos():
            motivo = f"Pesos não finitos no fim da época {epoca} (A79, regra 5)."
            registro = _falhar(registro, motivo, config.n_epocas, portas.gravador)
            return ResultadoSessao(FALHOU, registro, treinadas)
        if not any(passo.finito for passo in passos):
            motivo = f"Nenhum passo de perda finita na época {epoca}."
            registro = _falhar(registro, motivo, config.n_epocas, portas.gravador)
            return ResultadoSessao(FALHOU, registro, treinadas)
        estatisticas = resumir_passos(passos)
        contagens = [
            contagens_por_limiar(
                portas.segmentador.mapear(imagem), gabarito, config.limiares
            )
            for imagem, gabarito in portas.fotos
        ]
        validacao = resumir_validacao(contagens, config.limiares)
        fim_validacao = portas.relogio()
        novo = Candidato(epoca=epoca, dice=validacao.dice, limiar=validacao.limiar)
        atualizacao = atualizar_candidatos(candidatos, novo, config.n_candidatos)
        if atualizacao.entrou:
            portas.armazem.gravar_candidato(novo)
        candidatos = atualizacao.candidatos
        linha = linha_da_epoca(
            epoca=epoca,
            passo_global=passo_global,
            etas=etas,
            estatisticas=estatisticas,
            validacao=validacao,
            pico_memoria_bytes=portas.executor.pico_memoria_bytes(),
            segundos=(fim_treino - inicio, fim_validacao - fim_treino),
            entrou_candidatos=atualizacao.entrou,
        )
        registro = dataclasses.replace(
            registro,
            andamento=rx.acrescentar_epoca(registro.andamento, linha, config.n_epocas),
        )
        portas.gravador.gravar(registro)
        portas.armazem.gravar_last(Retomada(epoca, passo_global, candidatos))
        espera.append(atualizacao.saiu)
        if len(espera) >= config.copias_last:
            liberado = espera.popleft()
            if liberado is not None:
                portas.armazem.apagar_candidato(liberado.epoca)
        treinadas += 1
    situacao = COMPLETO if ultima == config.n_epocas else PAUSADO
    return ResultadoSessao(situacao, registro, treinadas)
