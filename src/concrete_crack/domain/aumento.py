"""Aumento de dados de um tile do treino, conforme a A73.

Funções puras, sem disco e sem torch. Primeiro a geometria, nas 8 orientações
exatas (rotações de 90°, com e sem espelho), aplicada à imagem e à máscara; depois
a cor, só na imagem: brilho (multiplica) e, em seguida, contraste em torno da
média em cinza do tile, com corte em [0, 1] depois de cada um. O sorteio dos
parâmetros é separado da aplicação, para que a aplicação possa ser testada com
valores escolhidos à mão.
"""

from dataclasses import dataclass

import numpy as np

PESOS_CINZA = np.array([0.299, 0.587, 0.114])


@dataclass(frozen=True, slots=True)
class Aumento:
    """Os parâmetros sorteados para um uso de um tile.

    Attributes:
        orientacao: De 0 a 7: rotação de 90° × (orientacao % 4), no sentido
            anti-horário, seguida de espelho horizontal se orientacao >= 4.
        brilho: Fator b que multiplica a imagem.
        contraste: Fator c do contraste em torno da média em cinza do tile.
    """

    orientacao: int
    brilho: float
    contraste: float

    def __post_init__(self) -> None:
        """Recusa orientação fora de 0 a 7 e fatores não positivos."""
        if not 0 <= self.orientacao <= 7:
            raise ValueError("A orientação deve estar entre 0 e 7.")
        if self.brilho <= 0 or self.contraste <= 0:
            raise ValueError("Os fatores de brilho e contraste devem ser positivos.")


def sortear_aumento(
    gerador: np.random.Generator,
    orientacoes: int,
    faixa_brilho: tuple[float, float],
    faixa_contraste: tuple[float, float],
) -> Aumento:
    """Sorteia os parâmetros de um uso de um tile, sempre na mesma ordem.

    Args:
        gerador: Gerador de números aleatórios do treino.
        orientacoes: Quantas orientações sortear, com a mesma chance
            (``REGRAS.orientacoes_aumento``).
        faixa_brilho: Faixa uniforme do brilho (``REGRAS.faixa_brilho``).
        faixa_contraste: Faixa uniforme do contraste
            (``REGRAS.faixa_contraste``).

    Returns:
        Os parâmetros: orientação, depois brilho, depois contraste.
    """
    orientacao = int(gerador.integers(orientacoes))
    brilho = float(gerador.uniform(*faixa_brilho))
    contraste = float(gerador.uniform(*faixa_contraste))
    return Aumento(orientacao, brilho, contraste)


def orientar(matriz: np.ndarray, orientacao: int) -> np.ndarray:
    """Aplica uma das 8 orientações exatas aos dois primeiros eixos.

    Args:
        matriz: Imagem (H, W, 3) ou máscara (H, W).
        orientacao: De 0 a 7, como em :class:`Aumento`.

    Returns:
        A matriz reorientada; os pixels só trocam de lugar.
    """
    girada = np.rot90(matriz, k=orientacao % 4, axes=(0, 1))
    return np.flip(girada, axis=1) if orientacao >= 4 else girada


def ajustar_cor(imagem: np.ndarray, brilho: float, contraste: float) -> np.ndarray:
    """Aplica o brilho e depois o contraste, com corte em [0, 1] após cada um.

    Args:
        imagem: Imagem RGB (H, W, 3) em [0, 1].
        brilho: Fator b; x' = b·x.
        contraste: Fator c; x' = m + c·(x − m), com m a média em cinza do tile.

    Returns:
        A nova imagem; os 3 canais recebem os mesmos fatores.
    """
    clara = np.clip(imagem * brilho, 0.0, 1.0)
    media = float((clara @ PESOS_CINZA).mean())
    return np.clip(media + contraste * (clara - media), 0.0, 1.0)


def aplicar_aumento(
    imagem: np.ndarray, mascara: np.ndarray, aumento: Aumento
) -> tuple[np.ndarray, np.ndarray]:
    """Aplica a geometria à imagem e à máscara, e depois a cor só à imagem.

    Args:
        imagem: Imagem RGB (H, W, 3), em ponto flutuante, com valores em [0, 1].
        mascara: Máscara booleana (H, W).
        aumento: Os parâmetros sorteados.

    Returns:
        A imagem e a máscara aumentadas.

    Raises:
        ValueError: Se os formatos não casarem, a máscara não for booleana ou
            a imagem não estiver em [0, 1].
    """
    if imagem.ndim != 3 or imagem.shape[2] != 3:
        raise ValueError(f"A imagem deve ser (H, W, 3); veio {imagem.shape}.")
    if mascara.dtype != np.bool_ or mascara.shape != imagem.shape[:2]:
        raise ValueError("A máscara deve ser booleana e do tamanho da imagem.")
    if imagem.min() < 0 or imagem.max() > 1:
        raise ValueError("A imagem deve ter valores em [0, 1].")
    imagem = orientar(imagem, aumento.orientacao)
    mascara = orientar(mascara, aumento.orientacao)
    return ajustar_cor(imagem, aumento.brilho, aumento.contraste), mascara
