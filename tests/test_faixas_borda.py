"""Testes do erro por distância até uma borda, no domínio (passo 15f; A104)."""

import numpy as np
import pytest

from concrete_crack.domain.bootstrap import Intervalo
from concrete_crack.domain.faixas_borda import (
    ContagensFaixa,
    Faixa,
    contar_na_faixa,
    distancia_a_borda,
    distancia_ao_melhor_tile,
    queda_relevante,
)
from concrete_crack.domain.metricas import Contagens
from concrete_crack.domain.tiles import grade


def test_distancia_a_borda_da_foto() -> None:
    assert distancia_a_borda(5, 6).tolist() == [
        [0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 0],
        [0, 1, 2, 2, 1, 0],
        [0, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0],
    ]


@pytest.mark.parametrize(
    ("altura", "largura", "passo"), [(40, 53, 8), (33, 40, 8), (40, 32, 16)]
)
def test_distancia_ao_melhor_tile_igual_a_forca_bruta(
    altura: int, largura: int, passo: int
) -> None:
    esperado = np.full((altura, largura), -1)
    for t in grade(largura, altura, 16, passo):
        recorte = esperado[t.y : t.y + 16, t.x : t.x + 16]
        np.maximum(recorte, distancia_a_borda(16, 16), out=recorte)
    obtido = distancia_ao_melhor_tile(altura, largura, 16, passo)
    assert np.array_equal(obtido, esperado)


@pytest.mark.parametrize(("altura", "largura"), [(3024, 4032), (3264, 2448)])
def test_no_interior_todo_pixel_fica_a_128_ou_mais_num_tile(
    altura: int, largura: int
) -> None:
    interior = distancia_a_borda(altura, largura) >= 256
    tile = distancia_ao_melhor_tile(altura, largura, 512, 256)
    assert tile[interior].min() == 128 and tile[interior].max() == 255


def test_faixa_inclui_o_minimo_e_exclui_o_maximo() -> None:
    distancia = np.arange(6)
    assert Faixa("a", 2, 4).pixels(distancia).tolist() == [0, 0, 1, 1, 0, 0]
    assert Faixa("b", 4, None).pixels(distancia).tolist() == [0, 0, 0, 0, 1, 1]


@pytest.mark.parametrize(("minimo", "maximo"), [(4, 4), (4, 3), (-1, 3)])
def test_faixa_vazia_ou_negativa_e_recusada(minimo: int, maximo: int) -> None:
    with pytest.raises(ValueError, match="vazia ou negativa"):
        Faixa("x", minimo, maximo)


def test_contagens_so_dentro_da_faixa() -> None:
    previsao = np.zeros((3, 6), dtype=bool)
    gabarito = np.zeros((3, 6), dtype=bool)
    previsao[1, 1:5] = True
    gabarito[1, 2:6] = True
    da_previsao, do_gabarito = previsao.copy(), gabarito.copy()
    da_previsao[1, 3] = do_gabarito[1, 4] = False
    dentro = np.zeros((3, 6), dtype=bool)
    dentro[:, 3:] = True
    obtido = contar_na_faixa(previsao, gabarito, da_previsao, do_gabarito, dentro)
    assert obtido == ContagensFaixa(Contagens(2, 0, 1, 6), 1, 1, 1, 2)
    assert obtido.cldice == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("contagens", "esperado"),
    [
        ((0, 4, 0, 0), None),
        ((0, 0, 0, 5), 0.0),
        ((0, 0, 3, 5), None),
        ((0, 4, 3, 5), 0.0),
        ((4, 4, 5, 5), 1.0),
    ],
)
def test_cldice_nos_casos_limite(contagens: tuple, esperado: float | None) -> None:
    assert ContagensFaixa(Contagens(0, 0, 0, 0), *contagens).cldice == esperado


CLARA = Intervalo(-0.03, -0.05, -0.01)


@pytest.mark.parametrize(
    ("terceira", "esperado"),
    [
        (CLARA, True),
        (Intervalo(-0.02, -0.03, -0.01), True),
        (Intervalo(-0.019, -0.03, -0.01), False),
        (Intervalo(-0.03, -0.07, 0.0), False),
        (Intervalo(0.03, 0.01, 0.05), False),
    ],
)
def test_queda_relevante_exige_as_tres_seeds(
    terceira: Intervalo, esperado: bool
) -> None:
    assert queda_relevante([CLARA, CLARA, terceira], 0.02) is esperado


def test_queda_sem_seeds_e_recusada() -> None:
    with pytest.raises(ValueError, match="pelo menos uma seed"):
        queda_relevante([], 0.02)
