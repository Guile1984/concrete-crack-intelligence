"""Testes do recall e do alarme falso por tile (passo 16d; A103).

Puros: rodam na job core. A foto de 30 × 20 px tem 6 tiles de 10 px, e o mínimo
é de 5 pixels de fissura.
"""

import numpy as np
import pytest

from concrete_crack.domain.triagem_tiles import ContagensTiles, contar_tiles


def foto(**tiles: int) -> np.ndarray:
    """Liga n pixels no tile ``t<linha><coluna>``."""
    mascara = np.zeros((20, 30), dtype=bool)
    for nome, n in tiles.items():
        y, x = 10 * int(nome[1]), 10 * int(nome[2])
        mascara[y, x : x + n] = True
    return mascara


def test_cada_tile_cai_na_sua_conta() -> None:
    gabarito = foto(t00=5, t01=9, t02=4)
    previsao = foto(t00=5, t01=4, t02=9, t10=5, t11=4)
    contagens = contar_tiles(previsao, gabarito, 10, 5)
    assert contagens == ContagensTiles(
        positivos=2, achados=1, vazios=3, alarmes=1, fora=1
    )
    assert contagens.recall == 0.5 and contagens.alarme_falso == pytest.approx(1 / 3)


def test_sem_tiles_de_um_tipo_a_nota_e_indefinida() -> None:
    vazio, cheio = np.zeros((10, 10), dtype=bool), np.ones((10, 10), dtype=bool)
    assert contar_tiles(vazio, vazio, 10, 5).recall is None
    assert contar_tiles(cheio, cheio, 10, 5).alarme_falso is None


def test_foto_que_nao_divide_certo_tem_o_ultimo_tile_na_borda() -> None:
    gabarito = np.zeros((10, 25), dtype=bool)
    gabarito[0, 15:20] = True  # no segundo tile e no último, que se sobrepõem
    assert contar_tiles(gabarito, gabarito, 10, 5) == ContagensTiles(2, 2, 1, 0, 0)


def test_mascaras_invalidas_sao_recusadas() -> None:
    boa = np.zeros((10, 10), dtype=bool)
    with pytest.raises(ValueError, match="booleanas"):
        contar_tiles(boa.astype(np.uint8), boa, 10, 5)
    with pytest.raises(ValueError, match="Formatos"):
        contar_tiles(boa[:, :9], boa, 10, 5)


@pytest.mark.parametrize(
    "numeros", [(1, 2, 0, 0, 0), (0, 0, 1, 2, 0), (0, 0, 0, 0, -1)]
)
def test_contagens_que_se_contradizem_sao_recusadas(numeros: tuple) -> None:
    with pytest.raises(ValueError):
        ContagensTiles(*numeros)
