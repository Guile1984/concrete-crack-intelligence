"""Testes do comando tabela da análise de erros (passo 12b; A84, A84a).

Sem torch: rodam na job core. As 3 seeds passam de verdade pelo ``escolher``
com as fábricas de brinquedo do ``test_treino_ler_s1`` e 2 fotos de 9 × 9
pixels. Contas à mão no limiar do S1 (0,45, o dos candidatos de brinquedo):
a fábrica boa (fissura a 0,9, risco a 0,3) acerta tudo; a ruim (fissura a
0,5, risco a 0,9) marca a fissura e o risco, com precisão 7/14 = 0,5, recall
1, Dice 2 × 7 / 21 = 2/3 e clDice 2/3; a vazia (fissura a 0,3, risco 0) não
marca nada: precisão indefinida, recall, Dice e clDice 0. O melhor limiar do
clDice é 0,35 na boa, 0,05 na ruim e na vazia (o primeiro da grade com o
maior valor).
"""

from pathlib import Path

import pytest

from concrete_crack.presentation.analise_erros import (
    caminho_tabela_rede,
    gravar_tabela_rede,
    ler_tabela_rede,
    main,
    media_cldice,
    tabelas_da_rede,
)
from concrete_crack.presentation.treino import pasta_cache_escolha
from test_treino_escolher import FOTOS_NOMES, Segmentador
from test_treino_ler_s1 import Fabrica, FabricaRuim, raiz_com_s1


class FabricaVazia(Fabrica):
    def segmentador(self, candidato) -> Segmentador:
        return Segmentador(0.3, 0.0)


def test_tabela_por_foto_das_tres_seeds(tmp_path: Path) -> None:
    raiz = raiz_com_s1(tmp_path, [Fabrica(), FabricaRuim(), FabricaVazia()])
    boa, ruim, vazia = tabelas_da_rede(raiz, FOTOS_NOMES)
    assert [t.experiment_id for t in (boa, ruim, vazia)] == [
        "s1_seed20261205",
        "s1_seed20261206",
        "s1_seed20261207",
    ]
    assert (boa.epoca, ruim.epoca) == (29, 30)
    assert boa.limiar_s1 == ruim.limiar_s1 == vazia.limiar_s1 == 0.45
    assert (boa.limiar_cldice, ruim.limiar_cldice, vazia.limiar_cldice) == (
        0.35,
        0.05,
        0.05,
    )
    assert [lf.foto for lf in boa.no_limiar_s1] == list(FOTOS_NOMES)
    um = boa.no_limiar_s1[0]
    assert (um.precisao, um.recall, um.dice, um.cldice) == (1.0, 1.0, 1.0, 1.0)
    dois = ruim.no_limiar_s1[0]
    assert dois.precisao == 0.5 and dois.recall == 1.0
    assert dois.dice == pytest.approx(2 / 3) and dois.cldice == pytest.approx(2 / 3)
    tres = vazia.no_limiar_s1[0]
    assert tres.precisao is None
    assert (tres.recall, tres.dice, tres.cldice) == (0.0, 0.0, 0.0)


def test_media_no_melhor_limiar_reproduz_o_registro(tmp_path: Path) -> None:
    raiz = raiz_com_s1(tmp_path, [Fabrica(), FabricaRuim(), FabricaVazia()])
    for tabela in tabelas_da_rede(raiz, FOTOS_NOMES):
        assert media_cldice(tabela.no_limiar_cldice) == pytest.approx(
            tabela.cldice_final
        )


def test_ida_e_volta_do_json_com_null(tmp_path: Path) -> None:
    raiz = raiz_com_s1(tmp_path, [Fabrica(), FabricaRuim(), FabricaVazia()])
    tabelas = tabelas_da_rede(raiz, FOTOS_NOMES)
    destino = caminho_tabela_rede(raiz)
    gravar_tabela_rede(tabelas, destino)
    assert destino == raiz / "reports" / "s1_erros" / "tabela_rede.json"
    assert '"precisao": null' in destino.read_text(encoding="utf-8")
    assert ler_tabela_rede(destino) == tabelas


def test_foto_sem_cache_e_recusada(tmp_path: Path) -> None:
    raiz = raiz_com_s1(tmp_path, [Fabrica()] * 3)
    cache = pasta_cache_escolha(raiz, "s1_seed20261206") / "e29" / "rgb__019.jpg.json"
    cache.unlink()
    with pytest.raises(FileNotFoundError, match="rgb/019.jpg do candidato e29"):
        tabelas_da_rede(raiz, FOTOS_NOMES)


def test_formato_desconhecido_e_recusado(tmp_path: Path) -> None:
    caminho = tmp_path / "tabela_rede.json"
    caminho.write_text('{"formato": 2, "seeds": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="Formato inesperado"):
        ler_tabela_rede(caminho)


def test_main_sem_o_cache_das_fotos_do_split_devolve_2(tmp_path: Path, capsys) -> None:
    raiz = raiz_com_s1(tmp_path, [Fabrica()] * 3)
    assert main(["--raiz", str(raiz), "tabela"]) == 2
    assert "Falta no cache" in capsys.readouterr().err
