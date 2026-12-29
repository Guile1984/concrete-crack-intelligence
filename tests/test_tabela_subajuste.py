"""Testes das notas por foto do teste de subajuste (passo 14d; A96).

Sem torch: rodam na job core. O teste de brinquedo é o do
``test_analise_erros_paineis``, com 3 fotos "do treino": com a fábrica boa,
Dice 1 em todas; com a ruim, 2/3. A tabela só lê o cache que ele deixou.
"""

import json
from pathlib import Path

import pytest

from concrete_crack.presentation import analise_erros as ae
from test_analise_erros_paineis import fotos_do_treino, raiz_com_selecao
from test_treino_ler_s1 import Fabrica, FabricaRuim

RAIZ_REAL = Path(__file__).resolve().parents[1]


def raiz_medida(tmp_path: Path, fabrica=None) -> Path:
    raiz = raiz_com_selecao(tmp_path)
    resultado, nomes, vencedor = ae.medir_subajuste(
        raiz, fabrica=fabrica or Fabrica(), fotos=fotos_do_treino()
    )
    ae.gravar_subajuste(resultado, nomes, vencedor, ae.caminho_subajuste(raiz))
    return raiz


def editar(raiz: Path, **campos: object) -> None:
    caminho = ae.caminho_subajuste(raiz)
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    dados.update(campos)
    caminho.write_text(json.dumps(dados), encoding="utf-8")


def test_uma_linha_por_foto_na_ordem_do_teste(tmp_path: Path) -> None:
    vencedor, linhas = ae.linhas_do_subajuste(raiz_medida(tmp_path, FabricaRuim()))
    assert vencedor.experiment_id == "s1_seed20261206"
    assert [lf.foto for lf in linhas] == ["rgb/300.jpg", "rgb/301.jpg", "rgb/302.jpg"]
    assert [lf.dice for lf in linhas] == pytest.approx([2 / 3] * 3)
    assert [(lf.precisao, lf.recall) for lf in linhas] == [(0.5, 1.0)] * 3


def test_main_grava_a_tabela_e_nao_muda_o_subajuste(tmp_path: Path, capsys) -> None:
    raiz = raiz_medida(tmp_path)
    antes = ae.caminho_subajuste(raiz).read_bytes()
    assert ae.main(["--raiz", str(raiz), "tabela-subajuste"]) == 0
    saida = capsys.readouterr().out
    assert "3 fotos do treino; as notas refazem as médias" in saida
    assert "  rgb/300.jpg: 1.0000" in saida
    dados = json.loads(ae.caminho_tabela_subajuste(raiz).read_text(encoding="utf-8"))
    assert list(dados) == ["formato", "experiment_id", "epoca", "limiar", "linhas"]
    assert len(dados["linhas"]) == 3
    assert ae.caminho_subajuste(raiz).read_bytes() == antes


@pytest.mark.parametrize(
    ("campos", "trecho"),
    [
        ({"dice_medio": 0.9999}, "não refaz o subajuste gravado: dice_medio"),
        ({"cldice_medio": 0.9}, "não refaz o subajuste gravado: cldice_medio"),
        ({"n_fotos": 4}, "não refaz o subajuste gravado: n_fotos"),
        ({"epoca": 28}, "outro vencedor"),
        ({"limiar": 0.55}, "outro vencedor"),
        ({"experiment_id": "s1_seed20261205"}, "outro vencedor"),
    ],
)
def test_subajuste_que_nao_bate_com_o_cache_e_recusado(
    tmp_path: Path, campos: dict, trecho: str
) -> None:
    raiz = raiz_medida(tmp_path)
    editar(raiz, **campos)
    with pytest.raises(ValueError, match=trecho):
        ae.linhas_do_subajuste(raiz)


def test_foto_que_falta_no_cache_e_recusada(tmp_path: Path) -> None:
    raiz = raiz_medida(tmp_path)
    (arquivo,) = (raiz / "data").rglob("cache_subajuste/*/rgb__301.jpg.json")
    arquivo.unlink()
    with pytest.raises(FileNotFoundError, match="rgb/301.jpg"):
        ae.linhas_do_subajuste(raiz)


def test_tabela_real_refaz_as_medias_do_subajuste_real() -> None:
    """Só com arquivos do Git, sem os caches."""
    tabela = json.loads(
        ae.caminho_tabela_subajuste(RAIZ_REAL).read_text(encoding="utf-8")
    )
    subajuste = json.loads(ae.caminho_subajuste(RAIZ_REAL).read_text(encoding="utf-8"))
    linhas = tabela["linhas"]
    assert [lf["foto"] for lf in linhas] == subajuste["fotos"]
    assert len(linhas) == 69
    for metrica in ("dice", "cldice"):
        media = sum(lf[metrica] for lf in linhas) / len(linhas)
        assert media == pytest.approx(subajuste[f"{metrica}_medio"], abs=1e-12)
    for nome in ("experiment_id", "epoca", "limiar"):
        assert tabela[nome] == subajuste[nome]
