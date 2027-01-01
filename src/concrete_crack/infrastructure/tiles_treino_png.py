"""Leitura dos tiles do treino gravados pelo comando ``tiles`` (A52, item 7).

Os tiles ficam em ``<pasta dos tiles>/escala_<fator>/<nome>/<x>_<y>_foto.png`` e
``..._mascara.png``, gerados em cada sessão e conferidos por hash antes do
treino. A máscara nativa só tem 0 (fundo) e 255 (fissura); a reduzida guarda a
contagem de pixels de fissura de cada bloco, de 0 a fator² (A54), e volta ao
binário pela regra da A99. Qualquer outro valor é recusado. Sem torch: devolve
arrays do NumPy.

O identificador de um tile é sempre o da posição nativa, nas duas escalas: o
tile reduzido que cobre o mesmo pedaço da foto fica na posição dividida pelo
fator (A52). Assim, os lotes e os aumentos, sorteados sobre os identificadores,
são os mesmos nas duas redes (A106).
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..domain.sobrevivencia import MAIORIA, binarizar_contagem
from ..domain.tiles_treino import FATOR_NATIVO, MAXIMO_UINT8, ler_id
from .imagens import ler_cinza, ler_rgb


def caminhos_do_tile(
    pasta_tiles: Path, id_tile: str, fator: int = FATOR_NATIVO
) -> tuple[Path, Path]:
    """Os arquivos da foto e da máscara de um tile numa escala.

    Raises:
        ValueError: Se a posição nativa não for divisível pelo fator.
    """
    nome, x, y = ler_id(id_tile)
    if x % fator or y % fator:
        raise ValueError(f"O tile {id_tile} não tem par exato na escala {fator}.")
    x, y = x // fator, y // fator
    base = pasta_tiles / f"escala_{fator}" / nome
    return base / f"{x}_{y}_foto.png", base / f"{x}_{y}_mascara.png"


def _ler_contagem(caminho: Path, fator: int) -> np.ndarray:
    """Lê quantos pixels nativos de fissura cada pixel da máscara representa.

    Raises:
        ValueError: Se a máscara nativa tiver valores fora de 0 e 255, ou a
            reduzida tiver uma contagem maior que fator².
    """
    mascara = ler_cinza(caminho, 1)
    if fator == FATOR_NATIVO:
        if not np.isin(mascara, (0, MAXIMO_UINT8)).all():
            raise ValueError(f"A máscara {caminho.name} tem valores fora de 0 e 255.")
        return mascara // MAXIMO_UINT8
    if mascara.max() > fator * fator:
        raise ValueError(
            f"A máscara {caminho.name} tem contagens acima de {fator * fator}."
        )
    return mascara


def ler_tile(
    pasta_tiles: Path,
    id_tile: str,
    fator: int = FATOR_NATIVO,
    regra_mascara: str = MAIORIA,
) -> tuple[np.ndarray, np.ndarray]:
    """Lê a imagem RGB uint8 e a máscara booleana de um tile.

    Args:
        pasta_tiles: A pasta dos tiles da fonte.
        id_tile: O identificador do tile, pela posição nativa.
        fator: O fator de redução da escala.
        regra_mascara: ``REGRAS.regra_mascara_reduzida``; na escala nativa, as
            duas regras dão a própria máscara.

    Raises:
        FileNotFoundError: Se faltar algum dos dois arquivos.
        ValueError: Se a máscara tiver valores inválidos na escala, ou outro
            formato que a imagem.
    """
    arquivo_foto, arquivo_mascara = caminhos_do_tile(pasta_tiles, id_tile, fator)
    imagem = ler_rgb(arquivo_foto, 1)
    contagem = _ler_contagem(arquivo_mascara, fator)
    mascara = binarizar_contagem(contagem, fator, regra_mascara)
    if mascara.shape != imagem.shape[:2]:
        raise ValueError(
            f"O tile {id_tile} tem máscara e imagem de formatos diferentes."
        )
    return imagem, mascara


def classificar_tiles(
    pasta_tiles: Path, ids: Sequence[str], fator: int = FATOR_NATIVO
) -> dict[str, bool]:
    """Diz, para cada tile, se ele tem pelo menos 1 pixel nativo de fissura.

    Só as máscaras são lidas. Na escala reduzida, vale a contagem, e não a
    máscara já binarizada: assim, a classificação é a mesma nas duas escalas
    (A106). Um tile com fissura pode ficar com a máscara reduzida vazia.

    Raises:
        FileNotFoundError: Se faltar alguma máscara.
        ValueError: Se alguma máscara tiver valores inválidos na escala.
    """
    return {
        id_tile: bool(
            _ler_contagem(caminhos_do_tile(pasta_tiles, id_tile, fator)[1], fator).any()
        )
        for id_tile in ids
    }


def ler_lote(
    pasta_tiles: Path,
    ids: Sequence[str],
    fator: int = FATOR_NATIVO,
    regra_mascara: str = MAIORIA,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Lê os tiles de um lote, na ordem dos identificadores."""
    return [ler_tile(pasta_tiles, id_tile, fator, regra_mascara) for id_tile in ids]
