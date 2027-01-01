"""Medição descritiva dos tiles e da sobrevivência das fissuras (A52, item 8).

Funções puras sobre máscaras booleanas, sem disco. A fissura de cada tile é
contada na escala nativa; a sobrevivência é medida pela ida e volta: reduzir a
máscara, aplicar uma regra de volta ao binário e ampliar de novo, repetindo
cada pixel reduzido num bloco de fator x fator, para comparar com o original
na resolução nativa (A52, item 5).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .pixels import recortar, somar_blocos

MAIORIA = "maioria"
QUALQUER = "qualquer"


def fissura_por_tile(
    mascara: np.ndarray, xs: Sequence[int], ys: Sequence[int], lado: int
) -> list[int]:
    """Conta os pixels de fissura de cada tile da grade, em ordem de leitura.

    Args:
        mascara: Máscara booleana na escala nativa.
        xs: Posições das colunas da grade.
        ys: Posições das linhas da grade.
        lado: Lado do tile.

    Returns:
        A contagem de cada tile, linha a linha.
    """
    return [int(recortar(mascara, x, y, lado).sum()) for y in ys for x in xs]


def binarizar_contagem(contagem: np.ndarray, fator: int, regra: str) -> np.ndarray:
    """Traz de volta ao binário a contagem de fissura de cada bloco (A99).

    Args:
        contagem: Pixels de fissura de cada bloco, de 0 a fator².
        fator: Lado do bloco, em pixels nativos.
        regra: ``"maioria"`` (pelo menos metade do bloco é fissura) ou
            ``"qualquer"`` (pelo menos um pixel do bloco é fissura).

    Raises:
        ValueError: Se a regra for desconhecida.
    """
    if regra == MAIORIA:
        return 2 * contagem.astype(np.int64) >= fator * fator
    if regra == QUALQUER:
        return contagem >= 1
    raise ValueError(f"Regra desconhecida: {regra!r}.")


def reduzir_mascara(mascara: np.ndarray, fator: int, regra: str) -> np.ndarray:
    """Reduz a máscara e a traz de volta ao binário pela regra.

    Args:
        mascara: Máscara booleana na escala nativa.
        fator: Fator de redução.
        regra: Como em ``binarizar_contagem``.

    Returns:
        Máscara booleana com altura e largura divididas pelo fator.

    Raises:
        ValueError: Se a regra for desconhecida, a máscara não for booleana ou
            o fator for inválido.
    """
    if mascara.dtype != np.bool_:
        raise ValueError("A máscara deve ser booleana.")
    return binarizar_contagem(somar_blocos(mascara, fator), fator, regra)


def ida_e_volta(mascara: np.ndarray, fator: int, regra: str) -> np.ndarray:
    """Reduz a máscara, aplica a regra e a amplia repetindo cada pixel (A56).

    Numa máscara binária e com fator 2, repetir dá o mesmo que ampliar pela
    interpolação bilinear e aplicar o limiar 0,5, porque o próprio pixel pesa
    0,5625 na média (A98).

    Args:
        mascara: Máscara booleana na escala nativa.
        fator: Fator de redução.
        regra: A regra de ``reduzir_mascara``.

    Returns:
        Máscara booleana do mesmo tamanho da original.

    Raises:
        ValueError: Como em ``reduzir_mascara``.
    """
    reduzida = reduzir_mascara(mascara, fator, regra)
    return np.repeat(np.repeat(reduzida, fator, axis=0), fator, axis=1)


def escolher_regra(cldice_medio: Mapping[str, float], ganho_minimo: float) -> str:
    """A regra da máscara reduzida, pelo critério da A98 (item 3).

    Args:
        cldice_medio: clDice médio da ida e volta com cada regra.
        ganho_minimo: Quanto a "qualquer" tem de ganhar para substituir a
            "maioria", que altera menos a largura.

    Returns:
        ``"qualquer"`` se o ganho for pelo menos o mínimo; senão, ``"maioria"``.

    Raises:
        KeyError: Se faltar uma das duas regras.
    """
    ganho = cldice_medio[QUALQUER] - cldice_medio[MAIORIA]
    return QUALQUER if ganho >= ganho_minimo else MAIORIA


@dataclass(frozen=True, slots=True)
class Sobrevivencia:
    """A comparação de uma máscara com a sua ida e volta.

    Attributes:
        fissura: Pixels de fissura da máscara original.
        preservados: Pixels de fissura que continuam marcados na volta.
        a_mais: Pixels de fundo que passaram a ser marcados na volta.
    """

    fissura: int
    preservados: int
    a_mais: int


def comparar(original: np.ndarray, volta: np.ndarray) -> Sobrevivencia:
    """Compara a máscara original com a máscara depois da ida e volta.

    Args:
        original: Máscara booleana original.
        volta: Máscara booleana depois da ida e volta, do mesmo tamanho.

    Returns:
        As contagens de fissura, preservados e pixels a mais.

    Raises:
        ValueError: Se as duas máscaras tiverem tamanhos diferentes.
    """
    if original.shape != volta.shape:
        raise ValueError("As máscaras têm tamanhos diferentes.")
    return Sobrevivencia(
        fissura=int(original.sum()),
        preservados=int((original & volta).sum()),
        a_mais=int((volta & ~original).sum()),
    )


def quartis(valores: Sequence[float]) -> tuple[float, float, float]:
    """Calcula 1º quartil, mediana e 3º quartil, com interpolação linear.

    Args:
        valores: Os valores, não vazios.

    Returns:
        (1º quartil, mediana, 3º quartil).

    Raises:
        ValueError: Se não houver valores.
    """
    if not valores:
        raise ValueError("Não há valores para os quartis.")
    q1, mediana, q3 = np.quantile(np.asarray(valores, dtype=float), (0.25, 0.5, 0.75))
    return float(q1), float(mediana), float(q3)
