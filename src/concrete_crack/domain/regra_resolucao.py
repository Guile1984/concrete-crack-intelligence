"""A regra de decisão do experimento de resolução (A97).

Funções puras, sem disco. A entrada são as diferenças médias da rede reduzida
menos a nativa, com os intervalos do bootstrap pareado por grupo. A reduzida só
substitui a nativa se cumprir as três condições; em qualquer outro caso fica a
nativa, com o primeiro rótulo que couber.
"""

from dataclasses import dataclass

from .bootstrap import Intervalo

SUBSTITUI = "a reduzida substitui a nativa, por enquanto"
NATIVA_MELHOR = "a nativa é melhor"
SEM_DIFERENCA = "sem diferença relevante"
INCONCLUSIVO = "inconclusivo"


@dataclass(frozen=True, slots=True)
class Veredito:
    """As três condições da A97 e o que elas decidem.

    Attributes:
        ganho: Se o ganho médio de clDice chega ao mínimo.
        acima_de_zero: Se o intervalo do ganho fica inteiro acima de zero.
        dice_preservado: Se o limite inferior da diferença de Dice fica acima
            da perda máxima.
        rotulo: O que se escreve no relatório.
    """

    ganho: bool
    acima_de_zero: bool
    dice_preservado: bool
    rotulo: str

    @property
    def substitui(self) -> bool:
        """Se a reduzida substitui a nativa: as três condições juntas."""
        return self.ganho and self.acima_de_zero and self.dice_preservado

    @property
    def so_o_dice_falhou(self) -> bool:
        """Se o traçado melhorou e só a condição do Dice não foi cumprida."""
        return self.ganho and self.acima_de_zero and not self.dice_preservado


def julgar(
    cldice: Intervalo, dice: Intervalo, ganho_minimo: float, perda_maxima: float
) -> Veredito:
    """Aplica a regra da A97 às duas diferenças.

    Args:
        cldice: Diferença de clDice, reduzida menos nativa.
        dice: Diferença de Dice, nas mesmas previsões.
        ganho_minimo: ``REGRAS.ganho_minimo_cldice``.
        perda_maxima: ``REGRAS.perda_maxima_dice``, em valor absoluto.
    """
    ganho = cldice.estimativa >= ganho_minimo
    acima_de_zero = cldice.inferior > 0
    dice_preservado = dice.inferior > -perda_maxima
    if ganho and acima_de_zero and dice_preservado:
        rotulo = SUBSTITUI
    elif cldice.superior < 0:
        rotulo = NATIVA_MELHOR
    elif -ganho_minimo <= cldice.inferior and cldice.superior <= ganho_minimo:
        rotulo = SEM_DIFERENCA
    else:
        rotulo = INCONCLUSIVO
    return Veredito(ganho, acima_de_zero, dice_preservado, rotulo)
