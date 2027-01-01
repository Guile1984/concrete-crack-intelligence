"""Recall e alarme falso por tile, a triagem do DISCOVERY (A103, itens 2 a 4).

Funções puras, sem disco. A foto é cortada nos tiles da A52, sem sobreposição e
na resolução nativa; um tile é positivo com um mínimo de pixels de fissura, com
o mesmo critério no gabarito e na previsão. Os tiles com fissura abaixo do
mínimo no gabarito ficam fora das duas contas. Nada aqui decide.
"""

from dataclasses import dataclass

import numpy as np

from .tiles import grade


@dataclass(frozen=True, slots=True)
class ContagensTiles:
    """Os tiles de uma foto, ou de várias somadas.

    Attributes:
        positivos: Tiles com o mínimo de fissura no gabarito.
        achados: Positivos em que a previsão também chega ao mínimo.
        vazios: Tiles sem nenhum pixel de fissura no gabarito.
        alarmes: Vazios em que a previsão chega ao mínimo.
        fora: Tiles com fissura abaixo do mínimo no gabarito.
    """

    positivos: int
    achados: int
    vazios: int
    alarmes: int
    fora: int

    def __post_init__(self) -> None:
        """Recusa contagens que se contradizem."""
        if not 0 <= self.achados <= self.positivos:
            raise ValueError("Os achados devem estar entre 0 e os positivos.")
        if not 0 <= self.alarmes <= self.vazios or self.fora < 0:
            raise ValueError("Os alarmes devem estar entre 0 e os vazios.")

    @property
    def recall(self) -> float | None:
        """Achados sobre positivos; None sem tiles positivos."""
        return self.achados / self.positivos if self.positivos else None

    @property
    def alarme_falso(self) -> float | None:
        """Alarmes sobre vazios; None sem tiles vazios."""
        return self.alarmes / self.vazios if self.vazios else None


def contar_tiles(
    previsao: np.ndarray, gabarito: np.ndarray, lado: int, minimo: int
) -> ContagensTiles:
    """Classifica os tiles de uma foto pelo gabarito e pela previsão.

    Args:
        previsao: Máscara booleana prevista, na resolução nativa.
        gabarito: Máscara booleana do gabarito, do mesmo formato.
        lado: ``REGRAS.lado_tile_nativo``.
        minimo: ``REGRAS.minimo_pixels_tile``.

    Raises:
        ValueError: Se as máscaras não forem booleanas do mesmo formato, ou a
            foto for menor que o tile.
    """
    if previsao.dtype != np.bool_ or gabarito.dtype != np.bool_:
        raise ValueError("As máscaras devem ser booleanas.")
    if previsao.shape != gabarito.shape:
        raise ValueError(f"Formatos diferentes: {previsao.shape} e {gabarito.shape}.")
    altura, largura = gabarito.shape
    positivos = achados = vazios = alarmes = fora = 0
    for tile in grade(largura, altura, lado):
        corte = np.s_[tile.y : tile.y + lado, tile.x : tile.x + lado]
        reais = int(np.count_nonzero(gabarito[corte]))
        prevista = int(np.count_nonzero(previsao[corte])) >= minimo
        if reais >= minimo:
            positivos += 1
            achados += prevista
        elif reais == 0:
            vazios += 1
            alarmes += prevista
        else:
            fora += 1
    return ContagensTiles(positivos, achados, vazios, alarmes, fora)
