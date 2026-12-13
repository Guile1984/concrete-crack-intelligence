"""Leitura dos tiles do treino gravados pelo comando ``tiles`` (A52, item 7).

Os tiles nativos ficam em ``<pasta dos tiles>/escala_1/<nome>/<x>_<y>_foto.png``
e ``..._mascara.png``, gerados em cada sessão e conferidos por hash antes do
treino. A máscara nativa só tem 0 (fundo) e 255 (fissura); qualquer outro
valor é recusado. Sem torch: devolve arrays do NumPy.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..domain.tiles_treino import MAXIMO_UINT8, ler_id
from .imagens import ler_cinza, ler_rgb

PASTA_ESCALA_NATIVA = "escala_1"


def caminhos_do_tile(pasta_tiles: Path, id_tile: str) -> tuple[Path, Path]:
    """Os arquivos da foto e da máscara de um tile nativo."""
    nome, x, y = ler_id(id_tile)
    base = pasta_tiles / PASTA_ESCALA_NATIVA / nome
    return base / f"{x}_{y}_foto.png", base / f"{x}_{y}_mascara.png"


def _ler_mascara(caminho: Path) -> np.ndarray:
    """Lê a máscara nativa como booleana, recusando valores fora de 0 e 255."""
    mascara = ler_cinza(caminho, 1)
    if not np.isin(mascara, (0, MAXIMO_UINT8)).all():
        raise ValueError(f"A máscara {caminho.name} tem valores fora de 0 e 255.")
    return mascara == MAXIMO_UINT8


def ler_tile(pasta_tiles: Path, id_tile: str) -> tuple[np.ndarray, np.ndarray]:
    """Lê a imagem RGB uint8 e a máscara booleana de um tile.

    Raises:
        FileNotFoundError: Se faltar algum dos dois arquivos.
        ValueError: Se a máscara tiver valores fora de 0 e 255, ou outro
            formato que a imagem.
    """
    arquivo_foto, arquivo_mascara = caminhos_do_tile(pasta_tiles, id_tile)
    imagem = ler_rgb(arquivo_foto, 1)
    mascara = _ler_mascara(arquivo_mascara)
    if mascara.shape != imagem.shape[:2]:
        raise ValueError(
            f"O tile {id_tile} tem máscara e imagem de formatos diferentes."
        )
    return imagem, mascara


def classificar_tiles(pasta_tiles: Path, ids: Sequence[str]) -> dict[str, bool]:
    """Diz, para cada tile, se a máscara tem pelo menos 1 pixel de fissura.

    Só as máscaras são lidas.

    Raises:
        FileNotFoundError: Se faltar alguma máscara.
        ValueError: Se alguma máscara tiver valores fora de 0 e 255.
    """
    return {
        id_tile: bool(_ler_mascara(caminhos_do_tile(pasta_tiles, id_tile)[1]).any())
        for id_tile in ids
    }


def ler_lote(
    pasta_tiles: Path, ids: Sequence[str]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Lê os tiles de um lote, na ordem dos identificadores."""
    return [ler_tile(pasta_tiles, id_tile) for id_tile in ids]
