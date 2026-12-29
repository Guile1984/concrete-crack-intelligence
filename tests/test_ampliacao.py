"""Testes da ampliação bilinear (passo 15b; A98, item 4)."""

import numpy as np
import pytest

from concrete_crack.domain.ampliacao import ampliar_bilinear


def test_uma_linha_conferida_a_mao() -> None:
    """Pesos 3/4 e 1/4 entre vizinhos; na borda, o próprio pixel."""
    mapa = np.array([[0.0, 1.0, 0.0]])
    esperado = [0.0, 0.25, 0.75, 0.75, 0.25, 0.0]
    assert ampliar_bilinear(mapa, 2).tolist() == [esperado, esperado]


def test_um_pixel_aceso_vira_uma_mancha_simetrica() -> None:
    mapa = np.zeros((3, 3))
    mapa[1, 1] = 1.0
    volta = ampliar_bilinear(mapa, 2)
    assert volta.shape == (6, 6) and volta.dtype == np.float32
    assert volta[2, 2] == 0.5625 and volta[1, 1] == 0.0625
    assert np.array_equal(volta, volta[::-1]) and np.array_equal(volta, volta.T)


def test_constante_e_fator_1_nao_mudam() -> None:
    assert np.all(ampliar_bilinear(np.full((4, 5), 0.3), 3) == np.float32(0.3))
    mapa = np.random.default_rng(1).random((4, 5), dtype=np.float32)
    assert np.array_equal(ampliar_bilinear(mapa, 1), mapa)


def test_altura_e_largura_diferentes() -> None:
    mapa = np.arange(6, dtype=float).reshape(2, 3)
    volta = ampliar_bilinear(mapa, 2)
    assert volta.shape == (4, 6)
    assert volta[0].tolist() == [0.0, 0.25, 0.75, 1.25, 1.75, 2.0]
    assert volta[:, 0].tolist() == [0.0, 0.75, 2.25, 3.0]


@pytest.mark.parametrize(
    ("mapa", "fator", "trecho"),
    [
        (np.zeros((2, 2, 1)), 2, "2 dimensões"),
        (np.zeros((2, 2), dtype=bool), 2, "números reais"),
        (np.zeros((2, 2)), 0, "fator"),
    ],
)
def test_entradas_invalidas(mapa: np.ndarray, fator: int, trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        ampliar_bilinear(mapa, fator)


@pytest.mark.torch
@pytest.mark.parametrize("fator", [2, 3])
def test_igual_ao_interpolate_do_torch(fator: int) -> None:
    import torch

    mapa = np.random.default_rng(2).random((7, 9), dtype=np.float32)
    do_torch = torch.nn.functional.interpolate(
        torch.from_numpy(mapa)[None, None],
        scale_factor=fator,
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()
    assert ampliar_bilinear(mapa, fator) == pytest.approx(do_torch, abs=1e-6)
