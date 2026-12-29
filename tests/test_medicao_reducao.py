"""Testes da continuidade na máscara reduzida (passo 15b; A98).

Sem torch: rodam na job core. A raiz é a do ``test_medicao_tiles``, com outras
máscaras de 768 × 1024: a 001 tem uma diagonal de 1 px deslocada da grade, que
a maioria apaga inteira (cada bloco tem 1 pixel de 4) e a qualquer conserva; a
002, uma faixa horizontal de 20 px alinhada com a grade, que as duas conservam
inteira, menos cantos; a 003 está no teste e não pode ser lida.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from concrete_crack.config.caminhos import caminho_split, pasta_dados_brutos
from concrete_crack.domain.ampliacao import ampliar_bilinear
from concrete_crack.domain.sobrevivencia import (
    escolher_regra,
    ida_e_volta,
    reduzir_mascara,
)
from concrete_crack.presentation import medicao_reducao as mr
from test_medicao_tiles import montar_raiz


def diagonal(deslocamento: int) -> np.ndarray:
    mascara = np.zeros((768, 1024), dtype=bool)
    i = np.arange(100, 400)
    mascara[i, i + deslocamento] = True
    return mascara


def faixa() -> np.ndarray:
    mascara = np.zeros((768, 1024), dtype=bool)
    mascara[300:320] = True
    return mascara


def raiz_com(tmp_path: Path, primeira: np.ndarray, segunda: np.ndarray) -> Path:
    raiz = montar_raiz(tmp_path)
    pasta = pasta_dados_brutos(raiz, "ccsd") / "BW"
    for nome, mascara in (("001", primeira), ("002", segunda)):
        cinza = mascara.astype(np.uint8) * 255
        Image.fromarray(cinza).save(pasta / f"{nome}.jpg", "PNG")
    (pasta / "003.jpg").write_bytes(b"nao e uma imagem")
    return raiz


def test_blocos_com_1_a_4_pixels_nas_duas_regras() -> None:
    mascara = np.zeros((2, 10), dtype=bool)
    mascara[0, 2] = True
    mascara[:, 4] = True
    mascara[:, 6] = mascara[0, 7] = True
    mascara[:, 8:] = True
    assert reduzir_mascara(mascara, 2, "maioria").tolist() == [
        [False, False, True, True, True]
    ]
    assert reduzir_mascara(mascara, 2, "qualquer").tolist() == [
        [False, True, True, True, True]
    ]


def test_diagonal_deslocada_some_so_na_maioria() -> None:
    assert ida_e_volta(diagonal(0), 2, "maioria").any()
    assert not ida_e_volta(diagonal(1), 2, "maioria").any()
    assert ida_e_volta(diagonal(1), 2, "qualquer").any()


def test_no_fator_2_a_bilinear_com_limiar_meio_da_o_mesmo_que_repetir() -> None:
    for semente in range(5):
        acaso = np.random.default_rng(semente).random((40, 60))
        for regra in ("maioria", "qualquer"):
            for corte in (0.1, 0.5, 0.9):
                mascara = acaso < corte
                reduzida = reduzir_mascara(mascara, 2, regra).astype(np.float32)
                bilinear = ampliar_bilinear(reduzida, 2) >= 0.5
                assert np.array_equal(bilinear, ida_e_volta(mascara, 2, regra))


def test_faixa_larga_alinhada_volta_igual() -> None:
    for regra in ("maioria", "qualquer"):
        assert np.array_equal(ida_e_volta(faixa(), 2, regra), faixa())


@pytest.mark.parametrize(
    ("maioria", "qualquer", "escolhida"),
    [
        (0.9, 0.904, "maioria"),
        (0.5, 0.505, "qualquer"),
        (0.9, 0.95, "qualquer"),
        (0.95, 0.9, "maioria"),
        (0.9, 0.9, "maioria"),
    ],
)
def test_criterio_da_a98(maioria: float, qualquer: float, escolhida: str) -> None:
    medias = {"maioria": maioria, "qualquer": qualquer}
    assert escolher_regra(medias, 0.005) == escolhida


def test_mede_so_o_treino_com_as_duas_regras(tmp_path: Path) -> None:
    medicao = mr.medir_reducao(raiz_com(tmp_path, diagonal(1), faixa()), "ccsd")
    fina, larga = medicao.linhas
    assert (fina.foto, larga.foto) == ("rgb/001.JPG", "rgb/002.JPG")
    assert fina.cldice["maioria"] == fina.dice["maioria"] == 0.0
    assert fina.cldice["qualquer"] > 0.5
    assert larga.cldice == larga.dice == {"maioria": 1.0, "qualquer": 1.0}
    assert medicao.cldice_medio["maioria"] == 0.5
    assert medicao.dice_medio["maioria"] == 0.5
    assert medicao.escolhida == "qualquer"


def test_quem_decide_e_o_cldice_e_nao_o_dice(tmp_path: Path) -> None:
    """Uma diagonal fina que a maioria apaga, e uma larga que a outra engorda."""
    y, x = np.mgrid[:768, :1024]
    mascara = np.zeros((768, 1024), dtype=bool)
    i = np.arange(100, 180)
    mascara[i, i + 1] = True
    mascara |= (np.abs(y - x + 400) < 10) & (y > 20) & (y < 360)
    medicao = mr.medir_reducao(raiz_com(tmp_path, mascara, mascara), "ccsd")
    assert medicao.dice_medio["maioria"] > medicao.dice_medio["qualquer"] + 0.05
    assert medicao.cldice_medio["qualquer"] > medicao.cldice_medio["maioria"] + 0.05
    assert medicao.escolhida == "qualquer"


def test_empate_fica_com_a_maioria_e_mascara_vazia_nao_conta(tmp_path: Path) -> None:
    vazia = np.zeros((768, 1024), dtype=bool)
    medicao = mr.medir_reducao(raiz_com(tmp_path, vazia, faixa()), "ccsd")
    assert [linha.foto for linha in medicao.linhas] == ["rgb/002.JPG"]
    assert medicao.escolhida == "maioria"
    vazias = raiz_com(tmp_path / "b", vazia, vazia)
    with pytest.raises(ValueError, match="Não há fissura"):
        mr.medir_reducao(vazias, "ccsd")


def test_main_grava_e_repete_igual(tmp_path: Path, capsys) -> None:
    raiz = raiz_com(tmp_path, diagonal(1), faixa())
    assert mr.main(["--raiz", str(raiz), "ccsd"]) == 0
    saida = capsys.readouterr()
    assert "2/2 máscaras" in saida.err
    assert "Regra escolhida: qualquer" in saida.out
    caminho = mr.caminho_continuidade(raiz)
    antes = caminho.read_bytes()
    dados = json.loads(antes)
    assert dados["conjunto"] == "treino" and len(dados["linhas"]) == 2
    assert dados["escolhida"] == "qualquer"
    assert dados["ganho_minimo_cldice"] == 0.005
    assert mr.main(["--raiz", str(raiz), "ccsd"]) == 0
    assert caminho.read_bytes() == antes


def test_divisao_alterada_e_recusada(tmp_path: Path, capsys) -> None:
    raiz = raiz_com(tmp_path, diagonal(1), faixa())
    with caminho_split(raiz).open("a", encoding="utf-8") as f:
        f.write(" ")
    assert mr.main(["--raiz", str(raiz), "ccsd"]) == 2
    assert "divisão mudou" in capsys.readouterr().err
    assert not mr.caminho_continuidade(raiz).exists()
