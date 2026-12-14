"""Testes do subcomando abandonar (passo 10c, decisão 2; A79, item 1).

Sem torch: rodam na job core. Usam a raiz temporária e os registros de
brinquedo do ``test_treino_comando``.
"""

import dataclasses
from pathlib import Path

import pytest

from concrete_crack.domain import registro_execucao as rx
from concrete_crack.infrastructure.registro_execucao_json import ler_registro
from concrete_crack.presentation.treino import (
    abandonar,
    caminho_registro_execucao,
    main,
    pasta_do_treino,
)
from test_treino_comando import (
    AMBIENTE,
    ID,
    em_execucao_no_drive,
    montar_raiz,
    planejar_padrao,
)

MOTIVO = "Sonda: só as épocas da medição (A80)."


def test_abandonar_do_planejado_grava_a_versao_final(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    planejado = planejar_padrao(raiz)
    abandonar(raiz, ID, MOTIVO)
    lido = ler_registro(caminho_registro_execucao(raiz, ID))
    assert lido.andamento.status == rx.ABANDONADO
    assert lido.motivo == MOTIVO
    assert lido.plano == planejado.plano
    assert lido.ambiente is None


def test_abandonar_da_copia_do_drive_leva_as_epocas_e_o_ambiente(
    tmp_path: Path,
) -> None:
    raiz = montar_raiz(tmp_path)
    copia = em_execucao_no_drive(
        planejar_padrao(raiz), pasta_do_treino(tmp_path / "drive", ID)
    )
    abandonar(raiz, ID, MOTIVO, copia)
    lido = ler_registro(caminho_registro_execucao(raiz, ID))
    assert lido.andamento.status == rx.ABANDONADO
    assert lido.ambiente == AMBIENTE
    assert lido.motivo == MOTIVO


def test_copia_de_outro_plano_e_recusada_sem_gravar(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    registro = planejar_padrao(raiz)
    plano = dataclasses.replace(registro.plano, hipotese="Outra hipótese.")
    copia = em_execucao_no_drive(
        dataclasses.replace(registro, plano=plano),
        pasta_do_treino(tmp_path / "drive", ID),
    )
    destino = caminho_registro_execucao(raiz, ID)
    antes = destino.read_bytes()
    with pytest.raises(ValueError, match="outro plano"):
        abandonar(raiz, ID, MOTIVO, copia)
    assert destino.read_bytes() == antes


def test_registro_ja_encerrado_nao_se_reabre(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    planejar_padrao(raiz)
    abandonar(raiz, ID, MOTIVO)
    with pytest.raises(ValueError, match="não se reabre"):
        abandonar(raiz, ID, "De novo.")


def test_motivo_vazio_e_recusado(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    planejar_padrao(raiz)
    with pytest.raises(ValueError, match="motivo"):
        abandonar(raiz, ID, "  ")
    status = ler_registro(caminho_registro_execucao(raiz, ID)).andamento.status
    assert status == rx.PLANEJADO


def test_main_abandona_e_depois_recusa(tmp_path: Path, capsys) -> None:
    raiz = montar_raiz(tmp_path)
    planejar_padrao(raiz)
    argv = ["--raiz", str(raiz), "abandonar", ID, "--motivo", MOTIVO]
    assert main(argv) == 0
    assert "commit e o push" in capsys.readouterr().out
    assert main(argv) == 2
    assert "não se reabre" in capsys.readouterr().err
