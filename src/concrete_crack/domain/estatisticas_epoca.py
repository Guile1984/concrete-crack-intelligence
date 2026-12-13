"""Estatísticas do treino de uma época e a linha do registro (A79, item 2).

Funções puras, sem disco e sem torch. O laço de treino anota cada passo (as
duas partes da perda e se o GradScaler o pulou); no fim da época, as perdas
viram a média dos lotes, como a A79 pré-registra (cada lote pesa igual,
inclusive o último, menor), só sobre os passos de perda finita. Um passo de
perda não finita é pulado pelo laço e contado à parte (regra 5); um passo
pulado pelo GradScaler teve perda finita (o estouro foi nos gradientes) e
entra nas médias, contado também à parte.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .registro_execucao import LinhaEpoca
from .validacao_epoca import ValidacaoEpoca


@dataclass(frozen=True, slots=True)
class Passo:
    """O que aconteceu num passo de treino.

    Attributes:
        perda_bce: Parte BCE da perda do lote; pode ser não finita.
        perda_dice: Parte Dice da perda do lote; pode ser não finita.
        pulado_escalador: Se o GradScaler pulou o passo (só na T4).
    """

    perda_bce: float
    perda_dice: float
    pulado_escalador: bool

    @property
    def finito(self) -> bool:
        """Se as duas partes da perda são finitas."""
        return math.isfinite(self.perda_bce) and math.isfinite(self.perda_dice)

    def __post_init__(self) -> None:
        """Recusa um passo não finito marcado como pulado pelo GradScaler."""
        if self.pulado_escalador and not self.finito:
            raise ValueError(
                "Um passo de perda não finita é pulado pelo laço antes do "
                "GradScaler; não pode ser contado como pulado por ele."
            )


@dataclass(frozen=True, slots=True)
class EstatisticasEpoca:
    """As perdas médias e as contagens de uma época de treino.

    Attributes:
        perda_bce: Média dos lotes da parte BCE, nos passos finitos.
        perda_dice: Média dos lotes da parte Dice, nos passos finitos.
        perda_total: Média dos lotes da soma das duas, nos passos finitos.
        passos: Quantos passos a época teve.
        passos_nao_finitos: Passos de perda não finita (pulados pelo laço).
        passos_pulados_escalador: Passos pulados pelo GradScaler.
    """

    perda_bce: float
    perda_dice: float
    perda_total: float
    passos: int
    passos_nao_finitos: int
    passos_pulados_escalador: int


def resumir_passos(passos: Sequence[Passo]) -> EstatisticasEpoca:
    """Resume os passos de uma época.

    Args:
        passos: Os passos da época, em ordem.

    Returns:
        As médias dos lotes nos passos finitos e as contagens.

    Raises:
        ValueError: Se a época não tiver passos, ou nenhum passo finito.
    """
    if not passos:
        raise ValueError("A época não teve passos.")
    finitos = [passo for passo in passos if passo.finito]
    if not finitos:
        raise ValueError("Nenhum passo da época teve perda finita.")
    n = len(finitos)
    return EstatisticasEpoca(
        perda_bce=math.fsum(p.perda_bce for p in finitos) / n,
        perda_dice=math.fsum(p.perda_dice for p in finitos) / n,
        perda_total=math.fsum(p.perda_bce + p.perda_dice for p in finitos) / n,
        passos=len(passos),
        passos_nao_finitos=len(passos) - n,
        passos_pulados_escalador=sum(p.pulado_escalador for p in finitos),
    )


def linha_da_epoca(
    epoca: int,
    passo_global: int,
    etas: tuple[float, float],
    estatisticas: EstatisticasEpoca,
    validacao: ValidacaoEpoca,
    pico_memoria_bytes: int,
    segundos: tuple[float, float],
    entrou_candidatos: bool,
) -> LinhaEpoca:
    """Junta o treino e a validação de uma época na linha do registro.

    Args:
        epoca: A época, contada a partir de 1.
        passo_global: Passo global acumulado no fim da época.
        etas: (η do decoder, η do encoder) no último passo da época.
        estatisticas: As estatísticas do treino da época.
        validacao: A validação da época.
        pico_memoria_bytes: Pico de memória da GPU na época.
        segundos: (duração do treino, duração da validação).
        entrou_candidatos: Se a época entrou no top de candidatos.

    Returns:
        A linha, validada pela ``LinhaEpoca``.
    """
    return LinhaEpoca(
        epoca=epoca,
        passo=passo_global,
        eta_decoder=etas[0],
        eta_encoder=etas[1],
        perda_bce=estatisticas.perda_bce,
        perda_dice=estatisticas.perda_dice,
        perda_total=estatisticas.perda_total,
        dice_validacao=validacao.dice,
        limiar=validacao.limiar,
        precisao_validacao=validacao.precisao,
        recall_validacao=validacao.recall,
        passos_nao_finitos=estatisticas.passos_nao_finitos,
        passos_pulados_escalador=estatisticas.passos_pulados_escalador,
        pico_memoria_bytes=pico_memoria_bytes,
        segundos_treino=segundos[0],
        segundos_validacao=segundos[1],
        entrou_candidatos=entrou_candidatos,
    )
