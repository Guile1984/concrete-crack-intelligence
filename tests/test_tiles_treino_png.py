"""Testes da leitura dos tiles do treino em PNG (A52, item 7; A72, item 5).

Sem torch: rodam na job core. Os tiles de teste são gravados pela mesma
``gravar_png`` que o comando ``tiles`` usa, numa pasta temporária, no formato
``escala_1/<nome>/<x>_<y>_foto.png`` e ``..._mascara.png``.
"""

from pathlib import Path

import numpy as np
import pytest

from concrete_crack.infrastructure.imagens import gravar_png
from concrete_crack.infrastructure.tiles_treino_png import (
    caminhos_do_tile,
    classificar_tiles,
    ler_lote,
    ler_tile,
)


def gravar_tile(pasta: Path, id_tile: str, valor: int, pixels_fissura: int) -> None:
    arquivo_foto, arquivo_mascara = caminhos_do_tile(pasta, id_tile)
    gravar_png(arquivo_foto, np.full((8, 8, 3), valor, dtype=np.uint8))
    mascara = np.zeros((8, 8), dtype=np.uint8)
    mascara.flat[:pixels_fissura] = 255
    gravar_png(arquivo_mascara, mascara)


def test_caminhos_seguem_o_formato_do_comando_tiles(tmp_path: Path) -> None:
    foto, mascara = caminhos_do_tile(tmp_path, "IMG_0412/1024_2048")
    assert foto == tmp_path / "escala_1" / "IMG_0412" / "1024_2048_foto.png"
    assert mascara == tmp_path / "escala_1" / "IMG_0412" / "1024_2048_mascara.png"


def test_tile_lido_volta_como_foi_gravado(tmp_path: Path) -> None:
    gravar_tile(tmp_path, "IMG_1/0_0", valor=77, pixels_fissura=3)
    imagem, mascara = ler_tile(tmp_path, "IMG_1/0_0")
    assert imagem.dtype == np.uint8
    assert imagem.shape == (8, 8, 3)
    assert (imagem == 77).all()
    assert mascara.dtype == np.bool_
    assert mascara.sum() == 3


def test_classificacao_um_pixel_de_fissura_basta(tmp_path: Path) -> None:
    for id_tile, pixels in (("IMG_1/0_0", 0), ("IMG_1/8_0", 1), ("IMG_2/0_0", 64)):
        gravar_tile(tmp_path, id_tile, valor=10, pixels_fissura=pixels)
    assert classificar_tiles(tmp_path, ["IMG_1/0_0", "IMG_1/8_0", "IMG_2/0_0"]) == {
        "IMG_1/0_0": False,
        "IMG_1/8_0": True,
        "IMG_2/0_0": True,
    }


def test_lote_vem_na_ordem_dos_identificadores(tmp_path: Path) -> None:
    gravar_tile(tmp_path, "IMG_1/0_0", valor=10, pixels_fissura=0)
    gravar_tile(tmp_path, "IMG_1/8_0", valor=20, pixels_fissura=0)
    lote = ler_lote(tmp_path, ["IMG_1/8_0", "IMG_1/0_0"])
    assert [int(imagem[0, 0, 0]) for imagem, _ in lote] == [20, 10]


def test_mascara_com_valor_fora_de_0_e_255_e_recusada(tmp_path: Path) -> None:
    gravar_tile(tmp_path, "IMG_1/0_0", valor=10, pixels_fissura=0)
    _, arquivo_mascara = caminhos_do_tile(tmp_path, "IMG_1/0_0")
    gravar_png(arquivo_mascara, np.full((8, 8), 128, dtype=np.uint8))
    with pytest.raises(ValueError, match="fora de 0 e 255"):
        ler_tile(tmp_path, "IMG_1/0_0")
    with pytest.raises(ValueError, match="fora de 0 e 255"):
        classificar_tiles(tmp_path, ["IMG_1/0_0"])


def test_tile_faltando_e_recusado(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ler_tile(tmp_path, "IMG_9/0_0")
