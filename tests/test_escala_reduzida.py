"""Testes do treino na escala reduzida (Sprint 4b, passo 16a; A106).

Sem torch: rodam na job core. O que importa é que só a resolução mude entre a
rede reduzida e a do S1: os mesmos pedaços, na mesma ordem, com o mapa de volta
na resolução nativa.
"""

from pathlib import Path

import numpy as np
import pytest

from concrete_crack.config.caminhos import caminho_indice_tiles
from concrete_crack.config.regras import REGRAS, lado_do_tile
from concrete_crack.domain.ampliacao import ampliar_bilinear
from concrete_crack.domain.cabecalho_execucao import AmbienteEscolha
from concrete_crack.domain.pixels import recortar, reduzir_foto, somar_blocos
from concrete_crack.domain.preparacao import preparar_escalas
from concrete_crack.domain.sobrevivencia import reduzir_mascara
from concrete_crack.domain.tiles_treino import ids_do_treino, ler_id, nome_da_foto
from concrete_crack.infrastructure.imagens import gravar_png
from concrete_crack.infrastructure.indice_tiles_json import carregar_indice_tiles
from concrete_crack.infrastructure.segmentador_reduzido import SegmentadorReduzido
from concrete_crack.infrastructure.tiles_treino_png import (
    caminhos_do_tile,
    classificar_tiles,
    ler_lote,
    ler_tile,
)
from concrete_crack.presentation import treino
from test_treino_comando import montar_raiz, planejar_sem_referencia

RAIZ = Path(__file__).resolve().parents[1]
LADO = 16


def foto_e_mascara() -> tuple[np.ndarray, np.ndarray]:
    gerador = np.random.default_rng(5)
    foto = gerador.integers(0, 256, (2 * LADO, 3 * LADO, 3), dtype=np.uint8)
    mascara = gerador.random((2 * LADO, 3 * LADO)) < 0.4
    mascara[:, LADO : 2 * LADO] = False
    mascara[5, LADO + 3] = True
    mascara[:, 2 * LADO :] = False
    return foto, mascara


def gravar(pasta: Path) -> list[str]:
    """Os tiles das duas escalas de uma foto, gravados como o comando ``tiles``."""
    ids = []
    for imagens in preparar_escalas(*foto_e_mascara(), [1, 2]):
        f, lado = imagens.fator, LADO // imagens.fator
        for y in range(0, 2 * lado, lado):
            for x in range(0, 3 * lado, lado):
                base = pasta / f"escala_{f}" / "a"
                gravar_png(
                    base / f"{x}_{y}_foto.png", recortar(imagens.foto, x, y, lado)
                )
                gravar_png(
                    base / f"{x}_{y}_mascara.png", recortar(imagens.mascara, x, y, lado)
                )
                if f == 1:
                    ids.append(f"a/{x}_{y}")
    return ids


def test_tile_reduzido_e_o_mesmo_pedaco_da_foto(tmp_path: Path) -> None:
    ids = gravar(tmp_path)
    nativos = ler_lote(tmp_path, ids)
    reduzidos = ler_lote(tmp_path, ids, 2, "maioria")
    for (foto, mascara), (menor, mascara_menor) in zip(nativos, reduzidos, strict=True):
        assert menor.shape == (LADO // 2, LADO // 2, 3)
        assert np.array_equal(menor, reduzir_foto(foto, 2))
        assert mascara_menor.dtype == np.bool_
        assert np.array_equal(mascara_menor, reduzir_mascara(mascara, 2, "maioria"))


def test_a_regra_da_mascara_e_a_pedida(tmp_path: Path) -> None:
    (id_tile, *_) = gravar(tmp_path)
    _, maioria = ler_tile(tmp_path, id_tile, 2, "maioria")
    _, qualquer = ler_tile(tmp_path, id_tile, 2, "qualquer")
    assert qualquer.sum() > maioria.sum() > 0


def test_a_classificacao_e_a_mesma_nas_duas_escalas(tmp_path: Path) -> None:
    ids = gravar(tmp_path)
    nativa = classificar_tiles(tmp_path, ids)
    assert classificar_tiles(tmp_path, ids, 2) == nativa
    assert nativa["a/16_0"] and not nativa["a/32_0"]
    assert not ler_tile(tmp_path, "a/16_0", 2, "maioria")[1].any()


def test_contagem_impossivel_e_recusada(tmp_path: Path) -> None:
    gravar(tmp_path)
    _, arquivo = caminhos_do_tile(tmp_path, "a/0_0", 2)
    gravar_png(arquivo, np.full((LADO // 2, LADO // 2), 5, dtype=np.uint8))
    with pytest.raises(ValueError, match="contagens acima de 4"):
        ler_tile(tmp_path, "a/0_0", 2)
    with pytest.raises(ValueError, match="contagens acima de 4"):
        classificar_tiles(tmp_path, ["a/0_0"], 2)


def test_posicao_sem_par_exato_e_recusada(tmp_path: Path) -> None:
    assert caminhos_do_tile(tmp_path, "a/1936_512", 2)[0] == (
        tmp_path / "escala_2" / "a" / "968_256_foto.png"
    )
    with pytest.raises(ValueError, match="não tem par exato"):
        caminhos_do_tile(tmp_path, "a/17_0", 2)


def test_todo_tile_do_treino_tem_o_par_reduzido_no_indice() -> None:
    indice = carregar_indice_tiles(caminho_indice_tiles(RAIZ))
    reduzidos = {
        (nome_da_foto(foto.foto), x, y)
        for foto in indice.fotos
        if foto.conjunto == "treino"
        for grade in foto.grades
        if grade.fator == 2
        for y in grade.ys
        for x in grade.xs
    }
    pares = set()
    for id_tile in ids_do_treino(indice):
        nome, x, y = ler_id(id_tile)
        assert x % 2 == y % 2 == 0
        pares.add((nome, x // 2, y // 2))
    assert pares == reduzidos and len(pares) == treino.TILES_TREINO


class Interno:
    """Devolve o canal vermelho como score e guarda o que recebeu."""

    def mapear(self, imagem: np.ndarray) -> np.ndarray:
        self.recebida = imagem
        return imagem[..., 0].astype(np.float32) / 255


def test_segmentador_reduz_preve_e_amplia() -> None:
    foto, _ = foto_e_mascara()
    interno = Interno()
    mapa = SegmentadorReduzido(interno, 2).mapear(foto)
    assert np.array_equal(interno.recebida, reduzir_foto(foto, 2))
    assert mapa.shape == foto.shape[:2] and mapa.dtype == np.float32
    vermelho = reduzir_foto(foto, 2)[..., 0].astype(np.float32) / 255
    assert np.array_equal(mapa, ampliar_bilinear(vermelho, 2))


def test_segmentador_mantem_a_posicao_da_fissura() -> None:
    foto = np.zeros((64, 64, 3), dtype=np.uint8)
    foto[:, 20:30] = 255
    mapa = SegmentadorReduzido(Interno(), 2).mapear(foto)
    assert np.array_equal(mapa >= 0.5, foto[..., 0] == 255)


@pytest.mark.parametrize("fator", [1, 0])
def test_segmentador_recusa_fator_que_nao_reduz(fator: int) -> None:
    with pytest.raises(ValueError, match="pelo menos 2"):
        SegmentadorReduzido(Interno(), fator)


def test_segmentador_recusa_foto_que_o_fator_nao_divide() -> None:
    with pytest.raises(ValueError, match="não divide"):
        SegmentadorReduzido(Interno(), 2).mapear(np.zeros((9, 8, 3), dtype=np.uint8))


def test_lado_do_tile_cobre_a_mesma_area() -> None:
    assert lado_do_tile(REGRAS, 1) == 512
    assert lado_do_tile(REGRAS, 2) == 256
    with pytest.raises(ValueError, match="escala 4"):
        lado_do_tile(REGRAS, 4)


def test_a_chave_do_cache_separa_as_escalas(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    ambiente = AmbienteEscolha(
        "a" * 40, "b" * 40, "float32", 0.5, {"scikit-image": "0.26.0"}
    )
    chaves = {}
    for escala in (1, 2):
        plano = planejar_sem_referencia(
            raiz, f"e{escala}", 20261205, "h", "v", "r", escala
        ).plano
        chaves[escala] = treino.chave_do_cache(raiz, plano, ambiente)
    assert {k for k in chaves[1] if chaves[1][k] != chaves[2][k]} == {"escala", "lado"}
    assert (chaves[2]["escala"], chaves[2]["lado"]) == (2, 256)


def test_a_contagem_gravada_soma_os_pixels_nativos(tmp_path: Path) -> None:
    gravar(tmp_path)
    _, mascara = foto_e_mascara()
    reduzida = preparar_escalas(np.zeros((32, 48, 3), np.uint8), mascara, [2])[0]
    assert np.array_equal(reduzida.mascara, somar_blocos(mascara, 2))
