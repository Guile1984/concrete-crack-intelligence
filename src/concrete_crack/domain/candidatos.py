"""Candidatos a checkpoint e escolha final, conforme a A77 (itens 3 e 4).

Funções puras, sem disco e sem torch. No fim de cada época, o treino informa o
Dice de validação e o limiar em que ele foi obtido; ``atualizar_candidatos``
diz se a época entra no top e qual candidato antigo sai, para a infraestrutura
gravar um arquivo e apagar outro. Depois do treino, ``escolher_final`` recebe
o clDice de cada finalista e escolhe o vencedor.

Os empates são comparados com igualdade exata, sem folga: uma ordenação com
tolerância não é transitiva (a empata com b, b empata com c, e a não empata
com c), e a ordem passaria a depender da chegada das épocas. As épocas são
contadas a partir de 1 e chegam em ordem crescente.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Candidato:
    """Uma época guardada como candidata.

    Attributes:
        epoca: Época, contada a partir de 1.
        dice: Dice de validação da época, no melhor limiar.
        limiar: O limiar da grade em que o Dice foi obtido.
    """

    epoca: int
    dice: float
    limiar: float


@dataclass(frozen=True, slots=True)
class AtualizacaoCandidatos:
    """O resultado de oferecer uma época ao top.

    Attributes:
        candidatos: O top depois da época, do melhor para o pior.
        entrou: Se a época nova entrou no top.
        saiu: O candidato antigo que deixou o top (o arquivo a apagar), ou
            None se nenhum saiu.
    """

    candidatos: tuple[Candidato, ...]
    entrou: bool
    saiu: Candidato | None


@dataclass(frozen=True, slots=True)
class Finalista:
    """Um candidato com o clDice medido na escolha final.

    Attributes:
        candidato: O candidato.
        cldice: clDice de validação no melhor limiar da grade, sem limpeza.
        dice_previsao: O Dice refeito com a sobreposição da previsão, no
            limiar do candidato (A78, item 2; A90). None nos registros do S1,
            anteriores a ele.
        limiar_cldice: O limiar em que o ``cldice`` foi medido (A90); None
            nos registros do S1.
    """

    candidato: Candidato
    cldice: float
    dice_previsao: float | None = None
    limiar_cldice: float | None = None

    def __post_init__(self) -> None:
        """Exige os dois campos da A90 juntos, e válidos."""
        if (self.dice_previsao is None) != (self.limiar_cldice is None):
            raise ValueError("O Dice refeito e o limiar do clDice vêm juntos (A90).")
        if self.dice_previsao is not None:
            _conferir_fracao(self.dice_previsao, "Dice refeito")
        if self.limiar_cldice is not None:
            _conferir_fracao(self.limiar_cldice, "limiar do clDice")

    @property
    def completo(self) -> bool:
        """Se traz os campos da A90."""
        return self.dice_previsao is not None

    @property
    def dice_comparavel(self) -> float:
        """O Dice medido como o clDice; sem ele (S1), o da época."""
        if self.dice_previsao is None:
            return self.candidato.dice
        return self.dice_previsao


@dataclass(frozen=True, slots=True)
class EscolhaFinal:
    """O vencedor e as duas ordens, para o registro.

    Attributes:
        vencedor: O finalista escolhido.
        ordem_cldice: Épocas dos finalistas na ordem da escolha (clDice, Dice
            e época mais cedo).
        ordem_dice: Épocas dos finalistas na ordem do Dice (e época mais
            cedo).
        ordem_difere: Se as duas ordens são diferentes; vai ao registro.
    """

    vencedor: Finalista
    ordem_cldice: tuple[int, ...]
    ordem_dice: tuple[int, ...]
    ordem_difere: bool


def chave_dice(candidato: Candidato) -> tuple[float, int]:
    """Ordem do top: maior Dice primeiro; empate, a época mais cedo."""
    return (-candidato.dice, candidato.epoca)


def _conferir_fracao(valor: float, nome: str) -> None:
    """Recusa um valor que não seja um número finito em [0, 1]."""
    if not math.isfinite(valor) or not 0 <= valor <= 1:
        raise ValueError(f"O {nome} deve ser um número em [0, 1]; veio {valor}.")


def atualizar_candidatos(
    candidatos: Sequence[Candidato], novo: Candidato, n_candidatos: int
) -> AtualizacaoCandidatos:
    """Oferece a época nova ao top e diz o que entra e o que sai.

    Args:
        candidatos: O top atual, do melhor para o pior.
        novo: A época que acabou.
        n_candidatos: Tamanho do top (``REGRAS.n_candidatos_checkpoint``).

    Returns:
        O top atualizado, se a época entrou e qual candidato antigo saiu.

    Raises:
        ValueError: Se o tamanho do top não for positivo, o top atual for
            maior que ele, a época não for posterior a todas as do top, ou o
            Dice ou o limiar forem inválidos.
    """
    if n_candidatos < 1:
        raise ValueError("O número de candidatos deve ser positivo.")
    if len(candidatos) > n_candidatos:
        raise ValueError("O top atual tem mais candidatos que o permitido.")
    if novo.epoca < 1:
        raise ValueError("As épocas são contadas a partir de 1.")
    if any(c.epoca >= novo.epoca for c in candidatos):
        raise ValueError(f"A época {novo.epoca} deve ser posterior a todas as do top.")
    _conferir_fracao(novo.dice, "Dice")
    if not 0 < novo.limiar < 1:
        raise ValueError(f"O limiar deve estar em (0, 1); veio {novo.limiar}.")
    todos = sorted((*candidatos, novo), key=chave_dice)
    mantidos = tuple(todos[:n_candidatos])
    entrou = novo in mantidos
    fora = todos[n_candidatos:]
    saiu = fora[0] if fora and fora[0] is not novo else None
    return AtualizacaoCandidatos(mantidos, entrou, saiu)


def escolher_final(finalistas: Sequence[Finalista]) -> EscolhaFinal:
    """Escolhe o checkpoint final pelo clDice, com os desempates da A77.

    Vence o maior clDice; empate: o maior Dice; depois, a época mais cedo. O
    Dice é o refeito com a sobreposição da previsão (A78, item 2; A90); nos
    registros do S1, que não o têm, é o da época.

    Args:
        finalistas: Os candidatos com o clDice de cada um.

    Returns:
        O vencedor, as duas ordens e se elas diferem.

    Raises:
        ValueError: Se não houver finalistas, houver épocas repetidas, ou
            algum clDice for inválido; ou se só parte dos finalistas tiver o
            Dice refeito, porque as medidas não se comparam.
    """
    if not finalistas:
        raise ValueError("A escolha final precisa de pelo menos um finalista.")
    epocas = [f.candidato.epoca for f in finalistas]
    if len(set(epocas)) != len(epocas):
        raise ValueError("Os finalistas devem ter épocas diferentes.")
    if len({f.completo for f in finalistas}) != 1:
        raise ValueError("Ou todos os finalistas têm o Dice refeito, ou nenhum.")
    for finalista in finalistas:
        _conferir_fracao(finalista.cldice, "clDice")
    por_cldice = sorted(
        finalistas,
        key=lambda f: (-f.cldice, -f.dice_comparavel, f.candidato.epoca),
    )
    por_dice = sorted(finalistas, key=lambda f: (-f.dice_comparavel, f.candidato.epoca))
    ordem_cldice = tuple(f.candidato.epoca for f in por_cldice)
    ordem_dice = tuple(f.candidato.epoca for f in por_dice)
    return EscolhaFinal(
        vencedor=por_cldice[0],
        ordem_cldice=ordem_cldice,
        ordem_dice=ordem_dice,
        ordem_difere=ordem_cldice != ordem_dice,
    )
