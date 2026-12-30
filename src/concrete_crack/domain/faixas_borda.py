"""O erro da rede por distância até uma borda (passo 15f; A104).

Funções puras, sem disco. Duas distâncias: até a borda da foto, onde falta
contexto à rede, e até a borda do tile que melhor vê o pixel, que denunciaria
as emendas da remontagem. A distância do primeiro pixel é 0.

O esqueleto é calculado na foto inteira e só depois separado por faixa: cortar
a máscara antes criaria pontas que não existem. Por isso uma faixa pode ter
traçado do gabarito achado pela previsão sem ter nenhum pixel do esqueleto
dela, o que as contagens da foto inteira (``ContagensEsqueleto``) não admitem.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .bootstrap import INFERIOR, Intervalo, decidir
from .metricas import Contagens
from .tiles import inicios


@dataclass(frozen=True, slots=True)
class Faixa:
    """Um intervalo de distâncias, em pixels.

    Attributes:
        nome: O nome nos relatórios.
        minimo: A menor distância que entra.
        maximo: A primeira distância que já não entra; None não tem limite.
    """

    nome: str
    minimo: int
    maximo: int | None

    def __post_init__(self) -> None:
        """Recusa um intervalo vazio ou negativo."""
        if self.minimo < 0 or (self.maximo is not None and self.maximo <= self.minimo):
            raise ValueError(f"A faixa {self.nome} é vazia ou negativa.")

    def pixels(self, distancia: np.ndarray) -> np.ndarray:
        """A máscara dos pixels cuja distância cai na faixa."""
        dentro = distancia >= self.minimo
        return dentro if self.maximo is None else dentro & (distancia < self.maximo)


@dataclass(frozen=True, slots=True)
class ContagensFaixa:
    """O que uma foto tem dentro de uma faixa.

    Attributes:
        pixels: VP, FP, FN e VN da faixa.
        n_p: Pixels do esqueleto da previsão dentro do gabarito.
        d_p: Pixels do esqueleto da previsão.
        n_s: Pixels do esqueleto do gabarito dentro da previsão.
        d_s: Pixels do esqueleto do gabarito.
    """

    pixels: Contagens
    n_p: int
    d_p: int
    n_s: int
    d_s: int

    @property
    def cldice(self) -> float | None:
        """O clDice da faixa; None se faltar o esqueleto que o definiria.

        Sem esqueleto do gabarito, não há o que achar. Sem esqueleto da
        previsão, vale 0 se nada foi achado e fica indefinido se a previsão
        cobre o traçado, mas o esqueleto dela passa em outra faixa.
        """
        if self.d_s == 0 or (self.d_p == 0 and self.n_s > 0):
            return None
        if self.n_p == 0 or self.n_s == 0:
            return 0.0
        return 2 * self.n_p * self.n_s / (self.n_p * self.d_s + self.n_s * self.d_p)


def distancia_a_borda(altura: int, largura: int) -> np.ndarray:
    """A distância de cada pixel até a borda mais próxima da foto."""
    y, x = np.arange(altura), np.arange(largura)
    return np.minimum.outer(np.minimum(y, y[::-1]), np.minimum(x, x[::-1]))


def _melhor_no_eixo(comprimento: int, lado: int, passo: int) -> np.ndarray:
    posicao = np.arange(comprimento)
    melhor = np.full(comprimento, -1)
    for inicio in inicios(comprimento, lado, passo):
        ate_a_borda = np.minimum(posicao - inicio, inicio + lado - 1 - posicao)
        melhor = np.maximum(melhor, ate_a_borda)
    return melhor


def distancia_ao_melhor_tile(
    altura: int, largura: int, lado: int, passo: int
) -> np.ndarray:
    """A distância de cada pixel até a borda do tile em que ele fica mais dentro.

    A grade é o produto das posições dos dois eixos, então o melhor tile é o
    melhor em cada eixo.

    Args:
        altura: Altura da foto.
        largura: Largura da foto.
        lado: Lado do tile.
        passo: Distância entre tiles vizinhos na previsão.
    """
    return np.minimum.outer(
        _melhor_no_eixo(altura, lado, passo), _melhor_no_eixo(largura, lado, passo)
    )


def contar_na_faixa(
    previsao: np.ndarray,
    gabarito: np.ndarray,
    esqueleto_previsao: np.ndarray,
    esqueleto_gabarito: np.ndarray,
    dentro: np.ndarray,
) -> ContagensFaixa:
    """Conta pixels e esqueletos só nos pixels de uma faixa.

    Args:
        previsao: Máscara prevista da foto inteira.
        gabarito: Máscara do gabarito da foto inteira.
        esqueleto_previsao: Esqueleto da previsão inteira.
        esqueleto_gabarito: Esqueleto do gabarito inteiro.
        dentro: Os pixels da faixa.
    """

    def total(*mascaras: np.ndarray) -> int:
        return int(np.count_nonzero(np.logical_and.reduce((dentro, *mascaras))))

    previstos, reais, vp = total(previsao), total(gabarito), total(previsao, gabarito)
    area = int(np.count_nonzero(dentro))
    return ContagensFaixa(
        Contagens(vp, previstos - vp, reais - vp, area - previstos - reais + vp),
        total(esqueleto_previsao, gabarito),
        total(esqueleto_previsao),
        total(esqueleto_gabarito, previsao),
        total(esqueleto_gabarito),
    )


def queda_relevante(intervalos: Sequence[Intervalo], minima: float) -> bool:
    """A regra de leitura da A104: a queda tem de valer em todas as seeds.

    Args:
        intervalos: Por seed, o clDice da faixa menos o da referência.
        minima: A menor queda média que conta, positiva.

    Raises:
        ValueError: Se não houver intervalos.
    """
    if not intervalos:
        raise ValueError("A leitura precisa de pelo menos uma seed.")
    return all(i.estimativa <= -minima and decidir(i) == INFERIOR for i in intervalos)
