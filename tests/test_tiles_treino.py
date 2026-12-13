"""Testes dos tiles do treino, do índice ao lote aumentado (A72, A73, A76).

Funções puras: rodam na job core. O índice de teste tem três fotos pequenas,
duas do treino e uma da validação, com tiles de 4 px; os lotes usam tiles de
4 × 4 px com valores escolhidos à mão.
"""

import numpy as np
import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.aumento import Aumento, sortear_aumento
from concrete_crack.domain.divisao import TREINO, VALIDACAO
from concrete_crack.domain.indice_tiles import FotoIndexada, GradeFoto, IndiceTiles
from concrete_crack.domain.sementes import gerador_por_coordenada
from concrete_crack.domain.tiles_treino import (
    aumentos_do_lote,
    id_do_tile,
    ids_do_treino,
    ler_id,
    montar_lote,
    nome_da_foto,
    separar_por_fissura,
)

PROPOSITO = dict(REGRAS.propositos_semente)["aumento"]
SEED = REGRAS.seeds_treino[0]


def sortear(epoca: int, lote: int, n: int) -> tuple[Aumento, ...]:
    return aumentos_do_lote(
        SEED,
        epoca,
        lote,
        n,
        PROPOSITO,
        REGRAS.orientacoes_aumento,
        REGRAS.faixa_brilho,
        REGRAS.faixa_contraste,
    )


def foto(nome: str, conjunto: str, xs, ys) -> FotoIndexada:
    return FotoIndexada(
        foto=nome,
        conjunto=conjunto,
        largura=8,
        altura=8,
        grades=(GradeFoto(1, xs, ys), GradeFoto(2, (0,), (0,))),
    )


INDICE = IndiceTiles(
    fonte_id="ccsd",
    sha256_split="1" * 64,
    sha256_manifesto="2" * 64,
    escalas=((1, 4), (2, 2)),
    fotos=(
        foto("ccsd/a/IMG_1.jpg", TREINO, (0, 4), (0, 4)),
        foto("ccsd/a/IMG_2.jpg", VALIDACAO, (0, 4), (0, 4)),
        foto("ccsd/b/IMG_3.png", TREINO, (0,), (0, 4)),
    ),
)


def test_proposito_do_aumento_e_2() -> None:
    assert PROPOSITO == 2


def test_nome_e_identificador_do_tile() -> None:
    assert nome_da_foto("ccsd/imagens/IMG_0412.jpg") == "IMG_0412"
    assert nome_da_foto("sem_extensao") == "sem_extensao"
    assert id_do_tile("IMG_0412", 1024, 2048) == "IMG_0412/1024_2048"
    assert ler_id("IMG_0412/1024_2048") == ("IMG_0412", 1024, 2048)


@pytest.mark.parametrize("ruim", ["IMG/1024", "a/b/1_2", "IMG/1_-2", "IMG/x_2"])
def test_identificador_mal_formado_e_recusado(ruim: str) -> None:
    with pytest.raises(ValueError, match="nome/x_y"):
        ler_id(ruim)


def test_ids_do_treino_so_tem_tiles_nativos_do_treino_em_ordem_de_leitura() -> None:
    assert ids_do_treino(INDICE) == (
        "IMG_1/0_0",
        "IMG_1/4_0",
        "IMG_1/0_4",
        "IMG_1/4_4",
        "IMG_3/0_0",
        "IMG_3/0_4",
    )


def test_separar_por_fissura_mantem_a_ordem_e_exige_todos() -> None:
    ids = ids_do_treino(INDICE)
    tem = {i: i.endswith("_4") for i in ids}
    com, vazios = separar_por_fissura(ids, tem)
    assert com == ("IMG_1/0_4", "IMG_1/4_4", "IMG_3/0_4")
    assert vazios == ("IMG_1/0_0", "IMG_1/4_0", "IMG_3/0_0")
    with pytest.raises(ValueError, match="sem classificação"):
        separar_por_fissura(ids, {ids[0]: True})


def test_aumento_usa_a_coordenada_seed_epoca_lote_posicao_proposito() -> None:
    esperado = tuple(
        sortear_aumento(
            gerador_por_coordenada(SEED, PROPOSITO, 17, 302, posicao),
            REGRAS.orientacoes_aumento,
            REGRAS.faixa_brilho,
            REGRAS.faixa_contraste,
        )
        for posicao in range(8)
    )
    assert sortear(17, 302, 8) == esperado


def test_mesmo_lote_sorteado_de_novo_sai_igual_e_outro_lote_sai_diferente() -> None:
    assert sortear(3, 10, 8) == sortear(3, 10, 8)
    assert sortear(3, 10, 8) != sortear(3, 11, 8)
    assert sortear(3, 10, 8) != sortear(4, 10, 8)
    assert len(set(sortear(3, 10, 8))) == 8


@pytest.mark.parametrize(("epoca", "lote", "n"), [(0, 0, 8), (1, -1, 8), (1, 0, 0)])
def test_coordenadas_invalidas_sao_recusadas(epoca: int, lote: int, n: int) -> None:
    with pytest.raises(ValueError, match="Época desde 1"):
        sortear(epoca, lote, n)


def tile(valor: int, fissura_no_canto: bool) -> tuple[np.ndarray, np.ndarray]:
    imagem = np.full((4, 4, 3), valor, dtype=np.uint8)
    imagem[0, 3] = 255
    mascara = np.zeros((4, 4), dtype=bool)
    mascara[0, 3] = fissura_no_canto
    return imagem, mascara


def test_lote_sem_aumento_e_o_tile_dividido_por_255() -> None:
    neutro = Aumento(orientacao=0, brilho=1.0, contraste=1.0)
    imagens, mascaras = montar_lote([tile(51, True), tile(102, False)], [neutro] * 2)
    assert imagens.shape == (2, 3, 4, 4)
    assert mascaras.shape == (2, 1, 4, 4)
    assert imagens.dtype == mascaras.dtype == np.float32
    assert imagens[0, :, 1, 1] == pytest.approx([0.2, 0.2, 0.2])
    assert imagens[1, :, 0, 3] == pytest.approx([1.0, 1.0, 1.0])
    assert mascaras[0, 0, 0, 3] == 1.0
    assert mascaras[:, 0].sum() == 1.0


def test_orientacao_move_imagem_e_mascara_juntas() -> None:
    girar = Aumento(orientacao=1, brilho=1.0, contraste=1.0)
    imagens, mascaras = montar_lote([tile(51, True)], [girar])
    assert mascaras[0, 0, 0, 0] == 1.0
    assert imagens[0, :, 0, 0] == pytest.approx([1.0, 1.0, 1.0])


@pytest.mark.parametrize(
    "tiles",
    [
        [],
        [
            tile(51, True),
            (np.zeros((4, 4, 3), dtype=np.float32), np.zeros((4, 4), bool)),
        ],
        [tile(51, True), (np.zeros((2, 2, 3), dtype=np.uint8), np.zeros((2, 2), bool))],
    ],
)
def test_lote_invalido_e_recusado(tiles) -> None:
    neutro = Aumento(orientacao=0, brilho=1.0, contraste=1.0)
    with pytest.raises(ValueError):
        montar_lote(tiles, [neutro] * len(tiles) if tiles else [neutro])
