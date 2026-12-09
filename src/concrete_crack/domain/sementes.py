"""Sementes por coordenada, conforme a A76.

Funções puras, sem disco. Cada coisa sorteada no treino (os lotes de uma
época, o aumento de um tile, os pesos iniciais) ganha um gerador próprio,
criado a partir das suas coordenadas, e não de um gerador compartilhado que
passa de mão em mão. Assim, mexer numa parte não muda os sorteios de outra, os
processos de leitura não influem, e uma retomada recalcula os sorteios.

O código do propósito vai sempre no fim da tupla e nunca é zero: o NumPy
completa a semente com zeros até um tamanho fixo, e um zero no fim faria duas
tuplas diferentes darem o mesmo gerador (5, (5, 0) e (5, 0, 0), por exemplo).
"""

import numpy as np

MAXIMO_SEMENTE = 2**32 - 1


def tupla_da_semente(seed: int, proposito: int, *coordenadas: int) -> tuple[int, ...]:
    """Monta a tupla (seed, coordenadas..., propósito).

    Args:
        seed: Semente do treino, de 1 a 2³² − 1.
        proposito: Código do propósito do sorteio, pelo menos 1
            (``REGRAS.propositos_semente``).
        *coordenadas: Onde o sorteio acontece (época, lote, posição...),
            inteiros não negativos.

    Returns:
        A tupla, com o propósito no fim.

    Raises:
        ValueError: Se a semente estiver fora de 1 a 2³² − 1, o propósito for
            menor que 1 ou alguma coordenada for negativa.
    """
    if not 0 < seed <= MAXIMO_SEMENTE:
        raise ValueError("A semente deve estar de 1 a 2³² − 1.")
    if proposito < 1:
        raise ValueError(
            "O código do propósito deve ser >= 1: um zero no fim da tupla "
            "colidiria com o enchimento de zeros do NumPy."
        )
    if any(coordenada < 0 for coordenada in coordenadas):
        raise ValueError("As coordenadas da semente não podem ser negativas.")
    return (seed, *coordenadas, proposito)


def gerador_por_coordenada(
    seed: int, proposito: int, *coordenadas: int
) -> np.random.Generator:
    """Cria o gerador do NumPy de um sorteio, a partir das suas coordenadas.

    Args:
        seed: Semente do treino.
        proposito: Código do propósito do sorteio.
        *coordenadas: Onde o sorteio acontece.

    Returns:
        Um gerador novo; as mesmas coordenadas dão sempre os mesmos sorteios.
    """
    return np.random.default_rng(tupla_da_semente(seed, proposito, *coordenadas))


def semente_inteira(seed: int, proposito: int, *coordenadas: int) -> int:
    """Deriva um inteiro de 32 bits das coordenadas, para ``torch.manual_seed``.

    Args:
        seed: Semente do treino.
        proposito: Código do propósito do sorteio.
        *coordenadas: Onde o sorteio acontece.

    Returns:
        Um inteiro de 0 a 2³² − 1, sempre o mesmo para as mesmas coordenadas.
    """
    tupla = tupla_da_semente(seed, proposito, *coordenadas)
    return int(np.random.SeedSequence(tupla).generate_state(1)[0])
