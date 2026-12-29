"""Ampliação bilinear de um mapa para uma escala maior (A98, item 4).

A rede da escala reduzida devolve um mapa de scores menor que a foto. O mapa é
ampliado com transição gradual entre os pixels, e só depois recebe o limiar:
repetir cada pixel num bloco criaria bordas em escada, que dão espinhos ao
esqueleto do clDice. Os centros dos pixels ficam alinhados com os da redução
por média de blocos, e na borda vale o pixel mais próximo. Função pura.
"""

import numpy as np


def _vizinhos(n: int, fator: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Os dois vizinhos de cada posição ampliada e o peso do segundo."""
    centro = (np.arange(n * fator) + 0.5) / fator - 0.5
    antes = np.floor(centro).astype(np.int64)
    peso = (centro - antes).astype(np.float32)
    return np.clip(antes, 0, n - 1), np.clip(antes + 1, 0, n - 1), peso


def ampliar_bilinear(mapa: np.ndarray, fator: int) -> np.ndarray:
    """Amplia um mapa pela interpolação bilinear.

    Args:
        mapa: Mapa (altura, largura) de números reais.
        fator: Quantas vezes cada lado cresce.

    Returns:
        O mapa float32 com altura e largura multiplicadas pelo fator.

    Raises:
        ValueError: Se o mapa não tiver 2 dimensões, não for de ponto
            flutuante, ou se o fator for menor que 1.
    """
    if mapa.ndim != 2 or not np.issubdtype(mapa.dtype, np.floating):
        raise ValueError("O mapa deve ter 2 dimensões e números reais.")
    if fator < 1:
        raise ValueError("O fator deve ser >= 1.")
    mapa = mapa.astype(np.float32)
    antes, depois, peso = _vizinhos(mapa.shape[0], fator)
    linhas = mapa[antes] * (1 - peso)[:, None] + mapa[depois] * peso[:, None]
    antes, depois, peso = _vizinhos(mapa.shape[1], fator)
    return linhas[:, antes] * (1 - peso) + linhas[:, depois] * peso
