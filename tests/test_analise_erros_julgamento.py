"""Testes dos comandos julgar, corrigir e resultado (passo 12e; A84, A84c).

Sem torch: rodam na job core. Partem da raiz de brinquedo do
``test_analise_erros_paineis``: 3 seeds com a fábrica boa, 2 fotos, a seleção
gravada (as duas fotos em todos os grupos, porque os grupos têm 5) e os
painéis gerados. O subajuste usa 3 fotos de brinquedo "do treino".
"""

import json
from pathlib import Path

import pytest

from concrete_crack.config.regras_analise_erros import REGRAS_ERROS
from concrete_crack.domain.amostragem import embaralhar_por_hash
from concrete_crack.infrastructure.registro_categorias_json import (
    gravar_registro_categorias,
    ler_registro_categorias,
)
from concrete_crack.presentation.analise_erros import (
    caminho_julgamento,
    caminho_leitura,
    caminho_selecao,
    caminho_subajuste,
    caminho_tabela_rede,
    gerar_paineis,
    gravar_subajuste,
    gravar_tabela_rede,
    leitura_do_julgamento,
    main,
    medir_subajuste,
    pasta_cega,
    pasta_paineis,
    preparar_paineis_cegos,
    registro_do_julgamento,
    tabelas_da_rede,
)
from test_analise_erros_paineis import fotos_do_treino, raiz_com_selecao
from test_treino_escolher import FOTOS_NOMES, fotos
from test_treino_ler_s1 import Fabrica

HORA = "2026-12-21T18:00:00-03:00"


def raiz_pronta(tmp_path: Path) -> Path:
    raiz = raiz_com_selecao(tmp_path)
    gravar_tabela_rede(tabelas_da_rede(raiz, FOTOS_NOMES), caminho_tabela_rede(raiz))
    gerar_paineis(raiz, fabrica=Fabrica(), fotos=fotos())
    resultado, nomes, vencedor = medir_subajuste(
        raiz, fabrica=Fabrica(), fotos=fotos_do_treino()
    )
    gravar_subajuste(resultado, nomes, vencedor, caminho_subajuste(raiz))
    return raiz


def julgar_tudo(raiz: Path, categorias: tuple[str, ...]) -> None:
    registro = registro_do_julgamento(raiz)
    for foto in registro.ordem:
        registro = registro.julgar(foto, categorias, HORA)
    gravar_registro_categorias(registro, caminho_julgamento(raiz))


def test_registro_novo_na_ordem_cega(tmp_path: Path) -> None:
    raiz = raiz_pronta(tmp_path)
    registro = registro_do_julgamento(raiz)
    assert registro.ordem == embaralhar_por_hash(FOTOS_NOMES, 20261221)
    assert registro.categorias_validas == REGRAS_ERROS.categorias
    assert registro.julgamentos == ()


def test_julgamento_de_outra_selecao_e_recusado(tmp_path: Path) -> None:
    raiz = raiz_pronta(tmp_path)
    gravar_registro_categorias(registro_do_julgamento(raiz), caminho_julgamento(raiz))
    selecao = caminho_selecao(raiz)
    selecao.write_text(selecao.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="outra seleção"):
        registro_do_julgamento(raiz)


def test_paineis_cegos_numerados_pela_ordem_cega(tmp_path: Path) -> None:
    raiz = raiz_pronta(tmp_path)
    registro = registro_do_julgamento(raiz)
    copias = preparar_paineis_cegos(raiz, registro)
    assert [c.name for c in copias] == ["01.jpg", "02.jpg"]
    assert all(c.parent == pasta_cega(raiz) for c in copias)
    posicao_na_selecao = {"rgb/001.jpg": "01", "rgb/019.jpg": "02"}
    for copia, foto in zip(copias, registro.ordem, strict=True):
        original = pasta_paineis(raiz) / (
            f"{posicao_na_selecao[foto]}_{foto.replace('/', '__')}.jpg"
        )
        assert copia.read_bytes() == original.read_bytes()


def test_painel_que_falta_e_recusado(tmp_path: Path) -> None:
    raiz = raiz_com_selecao(tmp_path)
    with pytest.raises(FileNotFoundError, match="rode o paineis"):
        preparar_paineis_cegos(raiz, registro_do_julgamento(raiz))


def test_resultado_com_julgamento_incompleto_e_recusado(tmp_path: Path) -> None:
    raiz = raiz_pronta(tmp_path)
    registro = registro_do_julgamento(raiz)
    registro = registro.julgar(registro.ordem[0], ("fissura fina",), HORA)
    gravar_registro_categorias(registro, caminho_julgamento(raiz))
    with pytest.raises(ValueError, match="Faltam 1 fotos"):
        leitura_do_julgamento(raiz)


def test_resultado_aplica_as_regras(tmp_path: Path) -> None:
    raiz = raiz_pronta(tmp_path)
    julgar_tudo(raiz, ("fissura fina", "possível erro do gabarito"))
    leitura = leitura_do_julgamento(raiz)
    assert leitura.contagem["fissura fina"] == 2
    assert leitura.fina_no_menor_recall == 2
    # recall 1 nas duas fotos: o grupo não fica abaixo do geral menos 0,05
    assert leitura.recall_grupo == 1.0 and leitura.recall_geral == 1.0
    assert not leitura.peso_classe_entra
    assert not leitura.resnet34_entra
    assert leitura.achados_fp == ()
    assert leitura.erro_do_gabarito == 2


def test_subajuste_de_outro_vencedor_e_recusado(tmp_path: Path) -> None:
    raiz = raiz_pronta(tmp_path)
    julgar_tudo(raiz, ("sem erro relevante",))
    caminho = caminho_subajuste(raiz)
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    dados["epoca"] = 1
    caminho.write_text(json.dumps(dados), encoding="utf-8")
    with pytest.raises(ValueError, match="não é do vencedor"):
        leitura_do_julgamento(raiz)


def test_main_corrigir_e_resultado(tmp_path: Path, capsys) -> None:
    raiz = raiz_pronta(tmp_path)
    julgar_tudo(raiz, ("sem erro relevante",))
    argv = ["--raiz", str(raiz), "corrigir", "rgb/019.jpg", "1", "3"]
    assert main([*argv, "--motivo", "revi o zoom"]) == 0
    registro = ler_registro_categorias(caminho_julgamento(raiz))
    assert registro.categorias_de("rgb/019.jpg") == (
        "fissura fina",
        "trecho interrompido",
    )
    assert registro.correcoes[0].motivo == "revi o zoom"
    assert main(["--raiz", str(raiz), "resultado"]) == 0
    saida = capsys.readouterr().out
    assert "Peso maior da classe fissura: não entra" in saida
    assert "ResNet-34: não entra (subajuste)" in saida
    assert "Resolução: entra (sempre)" in saida
    assert caminho_leitura(raiz).exists()


def test_main_resultado_sem_julgamento_devolve_2(tmp_path: Path, capsys) -> None:
    raiz = raiz_pronta(tmp_path)
    assert main(["--raiz", str(raiz), "resultado"]) == 2
    assert "Erro" in capsys.readouterr().err
