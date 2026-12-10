"""Remontagem dos mapas dos tiles numa foto inteira, conforme a A78.

Funções puras, sem disco e sem torch. Onde tiles vizinhos se sobrepõem, o
mapa final é a média ponderada das probabilidades, com um peso gaussiano que
vale 1 no centro do tile e cai para as bordas, onde a rede vê menos contexto
(metade do campo receptivo cai fora do tile). O peso tem um piso, para nenhum
pixel ficar com soma de pesos zero. Como a média tem pesos positivos, o mapa
remontado fica sempre em [0, 1].
"""

import numpy as np

from .tiles import Tile


def peso_gaussiano(lado: int, fracao_sigma: float, peso_minimo: float) -> np.ndarray:
    """Calcula o mapa de pesos de um tile.

    O peso é o produto de duas gaussianas, uma por eixo, centradas no meio do
    tile, com desvio-padrão de ``fracao_sigma`` × ``lado``; o mapa é dividido
    pelo seu máximo (vale 1 no centro) e cortado por baixo em ``peso_minimo``.

    Args:
        lado: Lado do tile, em pixels.
        fracao_sigma: Desvio-padrão como fração do lado
            (``REGRAS.sigma_peso_tile``).
        peso_minimo: Piso do peso (``REGRAS.peso_minimo_tile``).

    Returns:
        Uma matriz ``lado`` × ``lado`` em float32, simétrica, com máximo 1.

    Raises:
        ValueError: Se o lado ou o σ não forem positivos, ou se o peso mínimo
            estiver fora de (0, 1).
    """
    if lado < 1 or fracao_sigma <= 0:
        raise ValueError("O lado e o σ do peso devem ser positivos.")
    if not 0 < peso_minimo < 1:
        raise ValueError("O peso mínimo deve estar em (0, 1).")
    sigma = fracao_sigma * lado
    distancias = np.arange(lado, dtype=np.float64) - (lado - 1) / 2
    eixo = np.exp(-(distancias**2) / (2 * sigma**2))
    pesos = np.outer(eixo, eixo)
    pesos /= pesos.max()
    return np.maximum(pesos, peso_minimo).astype(np.float32)


class RemontagemPonderada:
    """Acumula os mapas dos tiles de uma foto e devolve a média ponderada.

    Os tiles podem chegar em qualquer ordem e em lotes; o resultado só depende
    de quais tiles foram somados.
    """

    def __init__(self, largura: int, altura: int, pesos: np.ndarray) -> None:
        """Prepara os acumuladores de uma foto.

        Args:
            largura: Largura da foto, em pixels.
            altura: Altura da foto, em pixels.
            pesos: O mapa de pesos de um tile (``peso_gaussiano``).

        Raises:
            ValueError: Se a foto não tiver tamanho positivo, ou se os pesos
                não forem uma matriz quadrada positiva.
        """
        if largura < 1 or altura < 1:
            raise ValueError("A foto precisa ter largura e altura positivas.")
        if pesos.ndim != 2 or pesos.shape[0] != pesos.shape[1] or pesos.min() <= 0:
            raise ValueError("Os pesos devem ser uma matriz quadrada positiva.")
        self._pesos = pesos.astype(np.float32)
        self._soma = np.zeros((altura, largura), dtype=np.float32)
        self._peso_total = np.zeros((altura, largura), dtype=np.float32)

    def somar(self, tile: Tile, mapa: np.ndarray) -> None:
        """Acrescenta a previsão de um tile.

        Args:
            tile: Onde o tile fica na foto.
            mapa: Probabilidades do tile, ``lado`` × ``lado``, em [0, 1].

        Raises:
            ValueError: Se o tile não casar com os pesos, sair da foto, ou o
                mapa tiver outro formato ou valores fora de [0, 1].
        """
        lado = self._pesos.shape[0]
        altura, largura = self._soma.shape
        if tile.lado != lado or mapa.shape != (lado, lado):
            raise ValueError("O tile e o mapa devem ter o lado dos pesos.")
        if (
            tile.x < 0
            or tile.y < 0
            or tile.x + lado > largura
            or tile.y + lado > altura
        ):
            raise ValueError("O tile sai da foto.")
        if not np.isfinite(mapa).all() or mapa.min() < 0 or mapa.max() > 1:
            raise ValueError("O mapa do tile deve ter probabilidades em [0, 1].")
        recorte = (slice(tile.y, tile.y + lado), slice(tile.x, tile.x + lado))
        self._soma[recorte] += self._pesos * mapa.astype(np.float32)
        self._peso_total[recorte] += self._pesos

    def resultado(self) -> np.ndarray:
        """Devolve o mapa remontado.

        Returns:
            O mapa da foto, altura × largura, em float32 e em [0, 1].

        Raises:
            ValueError: Se algum pixel não tiver sido coberto por nenhum tile.
        """
        if (self._peso_total <= 0).any():
            raise ValueError("Os tiles somados não cobrem a foto inteira.")
        return np.clip(self._soma / self._peso_total, 0.0, 1.0)
