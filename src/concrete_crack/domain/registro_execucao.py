"""Andamento do registro de uma execução de treino, conforme a A79.

Funções puras, sem disco: o ciclo de vida (planejado, em execução e um dos
três finais), a linha de cada época, o corte na retomada e as curvas que as
regras de leitura recebem. O cabeçalho e a gravação em JSON ficam na
infraestrutura.

No fim de cada época, a linha entra no registro antes de o ``last`` ser
gravado (A77). Assim, o registro nunca fica atrás do ``last``: na retomada,
as linhas de época maior que a do ``last`` são cortadas, porque a época vai
ser refeita, e o corte fica documentado num evento de retomada.
"""

import math
from dataclasses import dataclass, fields

PLANEJADO = "planejado"
EM_EXECUCAO = "em execução"
CONCLUIDO = "concluído"
FALHOU = "falhou"
ABANDONADO = "abandonado"

TRANSICOES: dict[str, frozenset[str]] = {
    PLANEJADO: frozenset({EM_EXECUCAO, ABANDONADO}),
    EM_EXECUCAO: frozenset({CONCLUIDO, FALHOU, ABANDONADO}),
    CONCLUIDO: frozenset(),
    FALHOU: frozenset(),
    ABANDONADO: frozenset(),
}


@dataclass(frozen=True, slots=True)
class LinhaEpoca:
    """Os números de uma época (A79, item 2).

    Attributes:
        epoca: Época, contada a partir de 1.
        passo: Passo global acumulado no fim da época.
        eta_decoder: η do decoder e da cabeça no último passo da época.
        eta_encoder: η do encoder no último passo da época.
        perda_bce: Média da parte BCE da perda nos lotes da época.
        perda_dice: Média da parte Dice da perda nos lotes da época.
        perda_total: Média da soma das duas; é a P(e) das regras.
        dice_validacao: Dice de validação no melhor limiar da grade; D(e).
        limiar: O limiar em que esse Dice foi obtido.
        precisao_validacao: Precisão dos pixels nesse limiar.
        recall_validacao: Recall dos pixels nesse limiar.
        passos_nao_finitos: Passos com perda não finita fora dos pulados
            pelo GradScaler (regra 5).
        passos_pulados_escalador: Passos pulados pelo GradScaler.
        pico_memoria_bytes: Pico de memória da GPU na época.
        segundos_treino: Duração do treino da época.
        segundos_validacao: Duração da validação da época.
        entrou_candidatos: Se a época entrou no top de candidatos.
    """

    epoca: int
    passo: int
    eta_decoder: float
    eta_encoder: float
    perda_bce: float
    perda_dice: float
    perda_total: float
    dice_validacao: float
    limiar: float
    precisao_validacao: float
    recall_validacao: float
    passos_nao_finitos: int
    passos_pulados_escalador: int
    pico_memoria_bytes: int
    segundos_treino: float
    segundos_validacao: float
    entrou_candidatos: bool

    def __post_init__(self) -> None:
        """Recusa números fora do domínio de cada campo."""
        for campo in fields(self):
            valor = getattr(self, campo.name)
            if isinstance(valor, float) and not math.isfinite(valor):
                raise ValueError(f"O campo {campo.name} deve ser finito.")
        if self.epoca < 1:
            raise ValueError("As épocas são contadas a partir de 1.")
        if min(self.passo, self.passos_nao_finitos, self.passos_pulados_escalador) < 0:
            raise ValueError("Passos e contagens não podem ser negativos.")
        if (
            min(self.pico_memoria_bytes, self.segundos_treino, self.segundos_validacao)
            < 0
        ):
            raise ValueError("Memória e tempos não podem ser negativos.")
        if min(self.eta_decoder, self.eta_encoder) < 0:
            raise ValueError("As taxas não podem ser negativas.")
        if min(self.perda_bce, self.perda_dice, self.perda_total) <= 0:
            raise ValueError("As perdas devem ser positivas.")
        for nome in ("dice_validacao", "precisao_validacao", "recall_validacao"):
            if not 0 <= getattr(self, nome) <= 1:
                raise ValueError(f"O campo {nome} deve estar em [0, 1].")
        if not 0 < self.limiar < 1:
            raise ValueError("O limiar deve estar em (0, 1).")


@dataclass(frozen=True, slots=True)
class EventoRetomada:
    """Uma retomada, para o registro não esconder a queda.

    Attributes:
        da_epoca: Última época concluída no ``last`` usado.
        linhas_cortadas: Linhas de época posterior que foram cortadas.
        momento: Data e hora da retomada (ISO 8601), informada por quem chama.
        gpu: A GPU da sessão que retomou.
    """

    da_epoca: int
    linhas_cortadas: int
    momento: str
    gpu: str


@dataclass(frozen=True, slots=True)
class Andamento:
    """A parte do registro que muda durante a execução.

    Attributes:
        status: Um dos cinco status do ciclo de vida.
        epocas: As linhas, uma por época, em ordem.
        retomadas: Os eventos de retomada, em ordem.
    """

    status: str = PLANEJADO
    epocas: tuple[LinhaEpoca, ...] = ()
    retomadas: tuple[EventoRetomada, ...] = ()


def mudar_status(andamento: Andamento, novo: str, n_epocas: int) -> Andamento:
    """Avança o ciclo de vida, sem pular nem voltar.

    Args:
        andamento: O andamento atual.
        novo: O status seguinte.
        n_epocas: Épocas do treino (``REGRAS.n_epocas``).

    Returns:
        O andamento com o status novo.

    Raises:
        ValueError: Se a transição não for permitida, ou se "concluído" vier
            antes de todas as épocas.
    """
    if novo not in TRANSICOES.get(andamento.status, frozenset()):
        raise ValueError(f"O status não pode passar de {andamento.status} para {novo}.")
    if novo == CONCLUIDO and len(andamento.epocas) != n_epocas:
        raise ValueError(
            f"Só se conclui com as {n_epocas} épocas; há {len(andamento.epocas)}."
        )
    return Andamento(novo, andamento.epocas, andamento.retomadas)


def acrescentar_epoca(
    andamento: Andamento, linha: LinhaEpoca, n_epocas: int
) -> Andamento:
    """Acrescenta a linha da época seguinte à última registrada.

    Args:
        andamento: O andamento atual, em execução.
        linha: A linha da época que acabou.
        n_epocas: Épocas do treino.

    Returns:
        O andamento com a linha nova.

    Raises:
        ValueError: Se o status não for "em execução", a época não for a
            seguinte, passar do número de épocas ou o passo não crescer.
    """
    if andamento.status != EM_EXECUCAO:
        raise ValueError("Só se acrescentam épocas em execução.")
    esperada = len(andamento.epocas) + 1
    if linha.epoca != esperada:
        raise ValueError(f"A próxima época é a {esperada}; veio a {linha.epoca}.")
    if linha.epoca > n_epocas:
        raise ValueError(f"O treino tem {n_epocas} épocas.")
    if andamento.epocas and linha.passo <= andamento.epocas[-1].passo:
        raise ValueError("O passo acumulado deve crescer a cada época.")
    return Andamento(andamento.status, (*andamento.epocas, linha), andamento.retomadas)


def retomar(andamento: Andamento, epoca_last: int, momento: str, gpu: str) -> Andamento:
    """Corta as linhas posteriores ao ``last`` e registra a retomada.

    Args:
        andamento: O andamento lido do registro, em execução.
        epoca_last: A época do ``last`` usado na retomada.
        momento: Data e hora da retomada (ISO 8601).
        gpu: A GPU da sessão que retomou.

    Returns:
        O andamento cortado, com o evento novo.

    Raises:
        ValueError: Se o status não for "em execução", ou se o registro tiver
            menos épocas que o ``last``, o que só acontece se a ordem do fim
            da época (registro antes do ``last``) tiver sido violada.
    """
    if andamento.status != EM_EXECUCAO:
        raise ValueError("Só se retoma uma execução em andamento.")
    if not 0 <= epoca_last <= len(andamento.epocas):
        raise ValueError(
            f"O last é da época {epoca_last}, mas o registro tem "
            f"{len(andamento.epocas)}: o registro deveria estar à frente do last."
        )
    evento = EventoRetomada(
        da_epoca=epoca_last,
        linhas_cortadas=len(andamento.epocas) - epoca_last,
        momento=momento,
        gpu=gpu,
    )
    return Andamento(
        andamento.status,
        andamento.epocas[:epoca_last],
        (*andamento.retomadas, evento),
    )


def curvas(andamento: Andamento) -> tuple[list[float], list[float], list[int]]:
    """As curvas na forma que ``ler_seed`` recebe.

    Returns:
        D(e), P(e) (a perda total) e os passos não finitos, uma entrada por
        época, em ordem.
    """
    linhas = andamento.epocas
    return (
        [linha.dice_validacao for linha in linhas],
        [linha.perda_total for linha in linhas],
        [linha.passos_nao_finitos for linha in linhas],
    )
