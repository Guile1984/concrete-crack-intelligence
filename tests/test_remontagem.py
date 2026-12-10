"""Testes da remontagem ponderada dos tiles (A78), sem torch e sem os dados."""

import json
from pathlib import Path

import numpy as np
import pytest

from concrete_crack.config.caminhos import caminho_indice_tiles
from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.remontagem import RemontagemPonderada, peso_gaussiano
from concrete_crack.domain.tiles import Tile, grade

RAIZ = Path(__file__).resolve().parents[1]
LADO = REGRAS.lado_tile_nativo
PESOS = peso_gaussiano(LADO, REGRAS.sigma_peso_tile, REGRAS.peso_minimo_tile)


def passo(sobreposicao: float) -> int:
    return int(LADO * (1 - sobreposicao))


def test_tiles_da_validacao_com_e_sem_sobreposicao() -> None:
    """Os números da A78: 3.260 tiles sem sobreposição e 11.157 com 50%."""
    indice = json.loads(caminho_indice_tiles(RAIZ).read_text(encoding="utf-8"))
    fotos = [f for f in indice["fotos"] if f["conjunto"] == "validacao"]
    assert len(fotos) == 69

    def contar(sobreposicao: float) -> int:
        return sum(
            len(grade(f["largura"], f["altura"], LADO, passo(sobreposicao)))
            for f in fotos
        )

    assert contar(REGRAS.sobreposicao_validacao_epoca) == 3_260
    assert contar(REGRAS.sobreposicao_previsao) == 11_157


def test_peso_vale_1_no_centro_e_o_piso_nas_bordas() -> None:
    meio = LADO // 2
    assert PESOS.shape == (LADO, LADO) and PESOS.dtype == np.float32
    assert PESOS.max() == 1.0
    assert PESOS[meio - 1, meio - 1] == PESOS[meio, meio] == 1.0
    assert PESOS[0, 0] == PESOS[0, meio] == np.float32(REGRAS.peso_minimo_tile)


def test_peso_e_simetrico_e_cai_do_centro_para_a_borda() -> None:
    assert np.array_equal(PESOS, PESOS.T)
    assert np.array_equal(PESOS, PESOS[::-1, ::-1])
    linha = PESOS[LADO // 2, LADO // 2 :]
    assert (np.diff(linha) <= 0).all()


def test_um_sigma_do_centro_o_peso_e_cerca_de_0_61() -> None:
    # σ = 0,125 x 512 = 64 px; exp(-1/2) ≈ 0,6065 a uma distância de 1 σ
    eixo = PESOS[LADO // 2]
    distancias = np.arange(LADO) - (LADO - 1) / 2
    perto_de_sigma = np.argmin(np.abs(distancias - 64))
    assert eixo[perto_de_sigma] == pytest.approx(np.exp(-0.5), abs=0.01)


def test_mapas_constantes_remontam_a_mesma_constante() -> None:
    remontagem = RemontagemPonderada(1000, 700, PESOS)
    for tile in grade(1000, 700, LADO, passo(0.5)):
        remontagem.somar(tile, np.full((LADO, LADO), 0.3, dtype=np.float32))
    mapa = remontagem.resultado()
    assert mapa.shape == (700, 1000) and mapa.dtype == np.float32
    assert np.allclose(mapa, 0.3, atol=1e-6)


def test_na_sobreposicao_manda_o_tile_que_ve_o_pixel_pelo_centro() -> None:
    """O exemplo do passo 2 da Lição 3.12, com dois tiles lado a lado.

    O tile A (0,9) cobre as colunas 0 a 511 e o B (0,3), as de 256 a 767. Na
    coluna 256, o pixel está no centro de A e na borda de B: manda o A. Nas
    colunas 383 e 384, os pesos se espelham, e as duas somam 0,9 + 0,3.
    """
    remontagem = RemontagemPonderada(768, LADO, PESOS)
    remontagem.somar(Tile(0, 0, LADO), np.full((LADO, LADO), 0.9, dtype=np.float32))
    remontagem.somar(Tile(256, 0, LADO), np.full((LADO, LADO), 0.3, dtype=np.float32))
    mapa = remontagem.resultado()
    meio = LADO // 2
    assert mapa[meio, 256] == pytest.approx(0.9, abs=1e-3)
    assert mapa[meio, 511] == pytest.approx(0.3, abs=1e-3)
    assert mapa[meio, 383] + mapa[meio, 384] == pytest.approx(1.2, abs=1e-6)


def test_ordem_dos_tiles_nao_muda_o_resultado() -> None:
    gerador = np.random.default_rng(20261210)
    tiles = grade(900, 600, LADO, passo(0.5))
    mapas = [gerador.random((LADO, LADO), dtype=np.float32) for _ in tiles]
    resultados = []
    for ordem in (range(len(tiles)), reversed(range(len(tiles)))):
        remontagem = RemontagemPonderada(900, 600, PESOS)
        for i in ordem:
            remontagem.somar(tiles[i], mapas[i])
        resultados.append(remontagem.resultado())
    assert np.allclose(resultados[0], resultados[1], atol=1e-6)
    assert resultados[0].min() >= 0 and resultados[0].max() <= 1


def test_foto_sem_cobertura_completa_e_recusada() -> None:
    remontagem = RemontagemPonderada(768, LADO, PESOS)
    remontagem.somar(Tile(0, 0, LADO), np.zeros((LADO, LADO), dtype=np.float32))
    with pytest.raises(ValueError, match="não cobrem"):
        remontagem.resultado()


@pytest.mark.parametrize(
    ("tile", "mapa", "trecho"),
    [
        (Tile(0, 0, 256), np.zeros((256, 256)), "lado dos pesos"),
        (Tile(0, 0, LADO), np.zeros((LADO, 256)), "lado dos pesos"),
        (Tile(300, 0, LADO), np.zeros((LADO, LADO)), "sai da foto"),
        (Tile(0, 0, LADO), np.full((LADO, LADO), 1.5), "probabilidades"),
        (Tile(0, 0, LADO), np.full((LADO, LADO), np.nan), "probabilidades"),
    ],
)
def test_tile_ou_mapa_invalido_e_recusado(
    tile: Tile, mapa: np.ndarray, trecho: str
) -> None:
    remontagem = RemontagemPonderada(768, LADO, PESOS)
    with pytest.raises(ValueError, match=trecho):
        remontagem.somar(tile, mapa)


@pytest.mark.parametrize(
    ("argumentos", "trecho"),
    [((0, 0.125, 0.001), "positivos"), ((512, 0.125, 0.0), "peso mínimo")],
)
def test_peso_invalido_e_recusado(
    argumentos: tuple[int, float, float], trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        peso_gaussiano(*argumentos)
