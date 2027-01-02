"""O limiar e a limpeza únicos da configuração final (passo 17a; A101 e A111).

Funções puras, sem disco. Cada combinação é um limiar e um tamanho mínimo de
componente, na ordem da grade do Frangi: limiar crescente e, dentro dele,
limpeza crescente. Vence a de maior média, entre as seeds, do clDice médio por
foto; o empate exato fica com a primeira, que é a de menor limiar e, nele, a de
menor limpeza.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .agregacao import ImagemAvaliada
from .metricas import contar, contar_esqueletos, esqueleto
from .posprocessamento import binarizar, conferir_mapa, remover_componentes_pequenos


@dataclass(frozen=True, slots=True, order=True)
class Combinacao:
    """Um limiar e uma limpeza.

    Attributes:
        limiar: O pixel é fissura com score maior ou igual a ele.
        tamanho_minimo: Componentes com menos pixels que isso são apagados; 0
            desliga a limpeza.
    """

    limiar: float
    tamanho_minimo: int


@dataclass(frozen=True, slots=True)
class EscolhaDoPar:
    """A combinação vencedora.

    Attributes:
        indice: A posição dela na grade.
        combinacao: O limiar e a limpeza.
        cldice_medio: A média, entre as seeds, do clDice médio por foto.
    """

    indice: int
    combinacao: Combinacao
    cldice_medio: float


def montar_combinacoes(
    limiares: Sequence[float], tamanhos: Sequence[int]
) -> tuple[Combinacao, ...]:
    """A grade, com o limiar por fora e a limpeza por dentro.

    Raises:
        ValueError: Se uma das listas estiver vazia ou fora de ordem crescente.
    """
    for nome, valores in (("limiares", limiares), ("tamanhos", tamanhos)):
        crescente = all(a < b for a, b in itertools.pairwise(valores))
        if not valores or not crescente:
            raise ValueError(f"Os {nome} devem existir e estar em ordem crescente.")
    return tuple(Combinacao(*par) for par in itertools.product(limiares, tamanhos))


def avaliar_combinacoes(
    foto: str,
    mapa: np.ndarray,
    gabarito: np.ndarray,
    combinacoes: Sequence[Combinacao],
    metodo_esqueleto: str,
    conectividade: int,
) -> tuple[ImagemAvaliada, ...]:
    """Mede uma foto em cada combinação: limiar, limpeza e só então as contagens.

    Args:
        foto: O nome da foto.
        mapa: O mapa de scores, na resolução nativa.
        gabarito: A máscara booleana, do mesmo formato.
        combinacoes: As combinações, com as de mesmo limiar em sequência.
        metodo_esqueleto: ``REGRAS.metodo_esqueleto``.
        conectividade: ``REGRAS.conectividade_componentes``.

    Returns:
        As contagens de cada combinação, na ordem dada.

    Raises:
        ValueError: Se o mapa não cumprir o contrato do ``Segmentador``.
    """
    conferir_mapa(mapa, gabarito.shape)
    esqueleto_gabarito = esqueleto(gabarito, metodo_esqueleto)
    avaliadas: list[ImagemAvaliada] = []
    for limiar, grupo in itertools.groupby(combinacoes, key=lambda c: c.limiar):
        marcada = binarizar(mapa, limiar)
        feitas: dict[int, ImagemAvaliada] = {}
        for combinacao in grupo:
            previsao = remover_componentes_pequenos(
                marcada, combinacao.tamanho_minimo, conectividade
            )
            # A limpeza só apaga: com a mesma quantidade, a máscara é a mesma.
            pixels = int(np.count_nonzero(previsao))
            if pixels not in feitas:
                feitas[pixels] = ImagemAvaliada(
                    foto,
                    contar(previsao, gabarito),
                    contar_esqueletos(
                        previsao,
                        gabarito,
                        esqueleto(previsao, metodo_esqueleto),
                        esqueleto_gabarito,
                    ),
                )
            avaliadas.append(feitas[pixels])
    return tuple(avaliadas)


def escolher_par(
    cldice_por_seed: Sequence[Sequence[float]], combinacoes: Sequence[Combinacao]
) -> EscolhaDoPar:
    """Escolhe um único par para todas as seeds (A101, item 5).

    Args:
        cldice_por_seed: Para cada seed, o clDice médio por foto de cada
            combinação, na ordem da grade.
        combinacoes: A grade.

    Raises:
        ValueError: Sem seeds, sem combinações, com uma seed de outro tamanho
            ou com uma média não finita.
    """
    if not cldice_por_seed or not combinacoes:
        raise ValueError("A escolha precisa de pelo menos uma seed e uma combinação.")
    for valores in cldice_por_seed:
        if len(valores) != len(combinacoes):
            raise ValueError("Cada seed deve ter uma nota por combinação.")
        if not all(math.isfinite(v) for v in valores):
            raise ValueError("Há uma nota não finita.")
    n_seeds = len(cldice_por_seed)
    medias = [
        math.fsum(notas) / n_seeds for notas in zip(*cldice_por_seed, strict=True)
    ]
    indice = max(range(len(medias)), key=lambda i: (medias[i], -i))
    return EscolhaDoPar(indice, combinacoes[indice], medias[indice])


@dataclass(frozen=True, slots=True)
class RedeCongelada:
    """Uma das redes da configuração final.

    Attributes:
        experiment_id: O treino.
        seed: A seed do treino.
        epoca: A época vencedora da escolha final.
        sha256: O SHA-256 do arquivo dos pesos.
    """

    experiment_id: str
    seed: int
    epoca: int
    sha256: str


@dataclass(frozen=True, slots=True)
class ConfiguracaoFinal:
    """Tudo o que o teste da 4e vai usar, fixado antes dele.

    Attributes:
        escala: O fator de redução da foto; 1 é a nativa.
        limiar: O limiar único das redes.
        tamanho_minimo: A limpeza única das redes, em pixels.
        conectividade: A vizinhança dos componentes.
        sobreposicao: A fração de sobreposição dos tiles na previsão.
        precisao: O tipo numérico da previsão.
        hash_regras: O hash das regras com que a escolha foi feita.
        sha256_selecao: O SHA-256 do relatório da escolha.
        redes: As redes, na ordem das seeds.
    """

    escala: int
    limiar: float
    tamanho_minimo: int
    conectividade: int
    sobreposicao: float
    precisao: str
    hash_regras: str
    sha256_selecao: str
    redes: tuple[RedeCongelada, ...]

    def __post_init__(self) -> None:
        """Recusa uma configuração impossível ou com redes repetidas."""
        if self.escala < 1 or not 0 < self.limiar < 1 or self.tamanho_minimo < 0:
            raise ValueError("A escala, o limiar ou a limpeza não são válidos.")
        if not self.redes:
            raise ValueError("A configuração precisa de pelo menos uma rede.")
        for campo in ("experiment_id", "seed", "sha256"):
            if len({getattr(r, campo) for r in self.redes}) != len(self.redes):
                raise ValueError(f"Há redes com o mesmo {campo}.")
