"""Testes do manifesto do ambiente de treino (passo 10l, decisão 4; A81).

Sem torch: rodam na job core. Usam as sondas reais commitadas em
``experiments/``, copiadas para uma raiz temporária, e decisões de brinquedo
quando é preciso uma contrariedade.
"""

import dataclasses
import json
from pathlib import Path

import pytest

from concrete_crack.infrastructure.ambiente_treino_json import (
    AmbienteTreino,
    gravar_ambiente,
    ler_ambiente,
)
from concrete_crack.infrastructure.arquivos import sha256_do_arquivo
from concrete_crack.presentation.treino import (
    ambiente_escolhido,
    caminho_ambiente_treino,
    caminho_sonda_commitada,
    conferir_ambiente,
    decidir_sonda,
    gravar_ambiente_escolhido,
    main,
)
from test_sonda_decidir import SALDO, montar_raiz

RUNTIME = "release-colab-external-images_20261027-060057_RC00"
AMBIENTE = AmbienteTreino("L4", RUNTIME, {"L4": "a" * 64, "T4": "b" * 64})


def test_gravar_e_ler_devolve_o_mesmo_ambiente(tmp_path: Path) -> None:
    destino = tmp_path / "ambiente_treino.json"
    gravar_ambiente(AMBIENTE, destino)
    assert ler_ambiente(destino) == AMBIENTE
    assert json.loads(destino.read_text(encoding="utf-8"))["formato"] == 1


def test_ambiente_existente_nao_e_sobrescrito(tmp_path: Path) -> None:
    destino = tmp_path / "ambiente_treino.json"
    gravar_ambiente(AMBIENTE, destino)
    antes = destino.read_bytes()
    with pytest.raises(FileExistsError, match="sonda nova"):
        gravar_ambiente(dataclasses.replace(AMBIENTE, gpu="T4"), destino)
    assert destino.read_bytes() == antes


@pytest.mark.parametrize(
    "trocas",
    [{"gpu": ""}, {"runtime_colab": ""}, {"sha256_sondas": {"T4": "b" * 64}}],
)
def test_ambiente_incompleto_e_recusado(trocas) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(AMBIENTE, **trocas)


def test_sondas_reais_gravam_a_l4_com_a_runtime_e_os_hashes(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    destino = gravar_ambiente_escolhido(raiz, decidir_sonda(raiz, SALDO))
    ambiente = ler_ambiente(destino)
    assert ambiente.gpu == "L4" and ambiente.runtime_colab == RUNTIME
    assert ambiente.sha256_sondas == {
        gpu: sha256_do_arquivo(caminho_sonda_commitada(raiz, gpu))
        for gpu in ("L4", "T4")
    }
    assert ambiente.sha256_sondas["T4"].startswith("55015e6c")
    assert ambiente.sha256_sondas["L4"].startswith("fc627088")


def test_decisao_que_contraria_as_regras_nao_grava(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    decisao = dataclasses.replace(
        decidir_sonda(raiz, SALDO), contrariedades=("o pico de memória passa",)
    )
    with pytest.raises(ValueError, match="pré-registro"):
        gravar_ambiente_escolhido(raiz, decisao)
    assert not caminho_ambiente_treino(raiz).exists()


def test_rodar_aceita_a_gpu_e_a_runtime_escolhidas() -> None:
    conferir_ambiente(AMBIENTE, "L4", RUNTIME)


def test_rodar_recusa_outra_gpu() -> None:
    with pytest.raises(ValueError, match="escolheu a L4"):
        conferir_ambiente(AMBIENTE, "T4", RUNTIME)


def test_rodar_recusa_outra_runtime() -> None:
    with pytest.raises(ValueError, match="versão fixa"):
        conferir_ambiente(AMBIENTE, "L4", "release-colab_mais_recente")


def test_sem_manifesto_o_rodar_diz_o_que_fazer(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="sonda-decidir --gravar"):
        ambiente_escolhido(tmp_path)


def test_main_grava_uma_vez_e_recusa_a_segunda(tmp_path: Path, capsys) -> None:
    raiz = montar_raiz(tmp_path)
    argv = ["--raiz", str(raiz), "sonda-decidir", "--saldo", "191.72", "--gravar"]
    assert main(argv) == 0
    assert "Ambiente gravado" in capsys.readouterr().out
    assert ambiente_escolhido(raiz).gpu == "L4"
    assert main(argv) == 2
    assert "já existe" in capsys.readouterr().err
