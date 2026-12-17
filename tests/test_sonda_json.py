"""Testes do JSON da sonda (A80, commit 10.3b; passo 10e, decisão 5).

Sem torch: rodam na job core. O registro é de brinquedo, com as cinco
corridas da L4 de ``test_sonda.py``.
"""

import dataclasses
import json
from pathlib import Path

import pytest

from concrete_crack.infrastructure.sonda_json import (
    RegistroSonda,
    gravar_sonda,
    ler_sonda,
)
from test_sonda import medicao_l4


def registro() -> RegistroSonda:
    medicao = medicao_l4()
    return RegistroSonda(
        gpu="L4",
        nome_gpu="NVIDIA L4",
        memoria_total_bytes=medicao.memoria_total_bytes,
        taxa_unidades_hora=2.17,
        unidades_antes=199.4,
        commit="a" * 40,
        hash_regras="b" * 64,
        runtime_colab="release-colab_teste",
        versoes={"python": "3.12.0", "torch": "2.9.0"},
        inicio="2026-12-17T17:30:00+00:00",
        segundos_tiles=1200.0,
        tiles_regenerados=True,
        segundos_classificacao=40.0,
        segundos_validacao_leitura=20.0,
        segundos_validacao_previsao=90.0,
        segundos_validacao_metricas=10.0,
        corridas=dict(medicao.corridas),
    )


def test_gravar_e_ler_devolve_o_mesmo_registro(tmp_path: Path) -> None:
    destino = tmp_path / "sonda" / "sonda_l4.json"
    gravar_sonda(registro(), destino)
    lido = ler_sonda(destino)
    assert lido == registro()
    assert lido.medicao() == medicao_l4()


def test_json_so_tem_medicoes(tmp_path: Path) -> None:
    destino = tmp_path / "sonda_l4.json"
    gravar_sonda(registro(), destino)
    conteudo = json.loads(destino.read_text(encoding="utf-8"))
    assert conteudo["formato"] == 1
    assert len(conteudo["corridas"]["R1"]["segundos_gpu"]) == 50
    assert not {"precisao", "deterministico", "gpu_escolhida"} & set(conteudo)


def test_validacao_soma_as_tres_partes() -> None:
    assert registro().segundos_validacao == 120.0
    assert registro().medicao().segundos_validacao == 120.0


def test_sonda_existente_nao_e_sobrescrita(tmp_path: Path) -> None:
    destino = tmp_path / "sonda_l4.json"
    gravar_sonda(registro(), destino)
    antes = destino.read_bytes()
    with pytest.raises(FileExistsError, match="apague-a"):
        gravar_sonda(dataclasses.replace(registro(), unidades_antes=150.0), destino)
    assert destino.read_bytes() == antes


def test_outro_formato_e_recusado(tmp_path: Path) -> None:
    destino = tmp_path / "sonda_l4.json"
    gravar_sonda(registro(), destino)
    conteudo = json.loads(destino.read_text(encoding="utf-8"))
    conteudo["formato"] = 2
    destino.write_text(json.dumps(conteudo), encoding="utf-8")
    with pytest.raises(ValueError, match="formato 1"):
        ler_sonda(destino)


@pytest.mark.parametrize(
    "trocas",
    [
        {"segundos_validacao_previsao": -1.0},
        {"unidades_antes": float("nan")},
        {"taxa_unidades_hora": 0.0},
        {"corridas": {}},
    ],
)
def test_registro_invalido_e_recusado(trocas) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(registro(), **trocas)
