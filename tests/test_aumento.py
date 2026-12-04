"""Testes do aumento de dados de um tile (A73), com as contas da lição 3.7."""

import numpy as np
import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.aumento import (
    Aumento,
    aplicar_aumento,
    orientar,
    sortear_aumento,
)


def cinza(valores: np.ndarray) -> np.ndarray:
    """Imagem com os 3 canais iguais, para a média em cinza ser a do valor."""
    return np.repeat(valores[..., None], 3, axis=2).astype(np.float64)


def test_rotacao_de_90_leva_a_coluna_da_esquerda_para_a_linha_de_baixo() -> None:
    mascara = np.zeros((3, 3), dtype=bool)
    mascara[:, 0] = True
    esperado = np.zeros((3, 3), dtype=bool)
    esperado[2, :] = True
    assert np.array_equal(orientar(mascara, 1), esperado)


def test_orientacao_4_e_o_espelho_sem_rotacao() -> None:
    matriz = np.arange(6).reshape(2, 3)
    assert np.array_equal(orientar(matriz, 4), matriz[:, ::-1])


def test_as_8_orientacoes_sao_distintas_e_conservam_a_fissura() -> None:
    mascara = np.zeros((5, 5), dtype=bool)
    mascara[0, 0:3] = True
    mascara[1, 0] = True
    resultados = [orientar(mascara, k) for k in range(8)]
    assert len({r.tobytes() for r in resultados}) == 8
    assert all(r.sum() == 4 for r in resultados)


def test_imagem_e_mascara_giram_juntas() -> None:
    gerador = np.random.default_rng(0)
    mascara = gerador.random((6, 6)) > 0.7
    imagem = cinza(mascara.astype(np.float64))
    for k in range(8):
        nova_imagem, nova_mascara = aplicar_aumento(imagem, mascara, Aumento(k, 1, 1))
        assert np.array_equal(nova_imagem[..., 0] == 1.0, nova_mascara)


def test_brilho_multiplica_e_mantem_a_razao_fissura_fundo() -> None:
    imagem = cinza(np.array([[0.10, 0.60]]))
    mascara = np.array([[True, False]])
    nova, _ = aplicar_aumento(imagem, mascara, Aumento(0, 0.8, 1.0))
    assert nova[0, :, 0] == pytest.approx([0.08, 0.48], abs=1e-12)
    assert nova[0, 0, 0] / nova[0, 1, 0] == pytest.approx(0.10 / 0.60, abs=1e-12)


def test_contraste_multiplica_a_diferenca_fissura_fundo_por_c() -> None:
    imagem = cinza(np.array([[0.10, 0.60]]))
    mascara = np.array([[True, False]])
    nova, _ = aplicar_aumento(imagem, mascara, Aumento(0, 1.0, 0.8))
    assert nova[0, :, 0] == pytest.approx([0.15, 0.55], abs=1e-12)
    assert nova[0, 1, 0] - nova[0, 0, 0] == pytest.approx(0.40, abs=1e-12)


def test_brilho_que_passa_de_1_e_cortado() -> None:
    imagem = cinza(np.array([[0.90, 0.50]]))
    nova, _ = aplicar_aumento(imagem, np.zeros((1, 2), bool), Aumento(0, 1.2, 1.0))
    assert nova[0, :, 0] == pytest.approx([1.0, 0.60], abs=1e-12)


def test_sem_mudanca_devolve_a_mesma_imagem_e_a_mesma_mascara() -> None:
    gerador = np.random.default_rng(1)
    imagem = gerador.random((4, 4, 3))
    mascara = gerador.random((4, 4)) > 0.5
    nova_imagem, nova_mascara = aplicar_aumento(imagem, mascara, Aumento(0, 1, 1))
    assert np.allclose(nova_imagem, imagem, atol=1e-12)
    assert np.array_equal(nova_mascara, mascara)


def test_sorteio_fica_nas_faixas_e_se_repete_com_a_mesma_seed() -> None:
    def sortear(seed: int) -> list[Aumento]:
        gerador = np.random.default_rng(seed)
        return [
            sortear_aumento(
                gerador,
                REGRAS.orientacoes_aumento,
                REGRAS.faixa_brilho,
                REGRAS.faixa_contraste,
            )
            for _ in range(100)
        ]

    primeiros = sortear(5)
    assert primeiros == sortear(5)
    assert all(0.8 <= a.brilho <= 1.2 and 0.8 <= a.contraste <= 1.2 for a in primeiros)


def test_as_8_orientacoes_saem_com_a_mesma_chance() -> None:
    gerador = np.random.default_rng(2)
    contagem = np.bincount(
        [
            sortear_aumento(
                gerador,
                REGRAS.orientacoes_aumento,
                REGRAS.faixa_brilho,
                REGRAS.faixa_contraste,
            ).orientacao
            for _ in range(8000)
        ],
        minlength=8,
    )
    assert len(contagem) == 8
    assert contagem.min() > 900 and contagem.max() < 1100


@pytest.mark.parametrize(
    ("imagem", "mascara", "trecho"),
    [
        (np.zeros((4, 4)), np.zeros((4, 4), bool), "H, W, 3"),
        (np.zeros((4, 4, 3)), np.zeros((4, 4)), "booleana"),
        (np.zeros((4, 4, 3)), np.zeros((4, 5), bool), "booleana"),
        (np.full((4, 4, 3), 2.0), np.zeros((4, 4), bool), "0, 1"),
    ],
)
def test_entradas_invalidas_sao_recusadas(
    imagem: np.ndarray, mascara: np.ndarray, trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        aplicar_aumento(imagem, mascara, Aumento(0, 1, 1))


@pytest.mark.parametrize(
    ("orientacao", "brilho", "contraste"), [(8, 1, 1), (-1, 1, 1), (0, 0, 1)]
)
def test_parametros_invalidos_sao_recusados(
    orientacao: int, brilho: float, contraste: float
) -> None:
    with pytest.raises(ValueError):
        Aumento(orientacao, brilho, contraste)
