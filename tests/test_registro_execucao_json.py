"""Testes da gravação e da leitura do registro em JSON (A79).

Sem torch: rodam na job core. Os registros vêm dos mesmos construtores do
``tests/test_cabecalho_execucao.py``; as edições à mão são feitas no texto
do arquivo, como alguém faria num editor.
"""

import dataclasses
import json
from pathlib import Path

import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain import registro_execucao as rx
from concrete_crack.infrastructure.registro_execucao_json import (
    gravar_registro,
    ler_registro,
    registro_em_dict,
)
from test_cabecalho_execucao import registro

N = REGRAS.n_epocas
NOME = "s1_unet_base_seed20261205.json"


@pytest.mark.parametrize(
    "criar",
    [
        lambda: registro(rx.PLANEJADO),
        lambda: registro(rx.EM_EXECUCAO, 5, com_ambiente=True),
        lambda: registro(rx.CONCLUIDO, N, com_ambiente=True, com_resultado=True),
    ],
)
def test_gravar_e_ler_devolve_o_mesmo_registro(tmp_path: Path, criar) -> None:
    original = criar()
    gravar_registro(original, tmp_path / NOME)
    lido = ler_registro(tmp_path / NOME)
    assert registro_em_dict(lido) == json.loads(json.dumps(registro_em_dict(original)))


def test_json_tem_as_duas_duracoes_e_o_status(tmp_path: Path) -> None:
    concluido = registro(rx.CONCLUIDO, N, com_ambiente=True, com_resultado=True)
    gravar_registro(concluido, tmp_path / NOME)
    conteudo = json.loads((tmp_path / NOME).read_text(encoding="utf-8"))
    assert conteudo["status"] == "concluído"
    assert conteudo["duracoes"] == {"epocas_s": N * 430.0, "parede_s": 14400.0}
    assert len(conteudo["plano"]["regras"]) == len(dataclasses.fields(REGRAS))


def test_nome_diferente_do_experiment_id_e_recusado(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="deve se chamar"):
        gravar_registro(registro(rx.PLANEJADO), tmp_path / "outro_nome.json")


def editar(caminho: Path, mudar) -> None:
    conteudo = json.loads(caminho.read_text(encoding="utf-8"))
    mudar(conteudo)
    caminho.write_text(json.dumps(conteudo, ensure_ascii=False), encoding="utf-8")


@pytest.mark.parametrize(
    ("mudar", "trecho"),
    [
        (lambda c: c["plano"]["regras"].update(n_epocas=40), "editado à mão"),
        (lambda c: c.update(status="concluído"), "Concluído exige"),
        (lambda c: c["duracoes"].update(epocas_s=1.0), "durações"),
        (lambda c: c["resultado"].update(melhor_epoca=24), "escolha final"),
    ],
)
def test_registro_editado_a_mao_e_recusado_na_leitura(
    tmp_path: Path, mudar, trecho: str
) -> None:
    concluido = registro(rx.CONCLUIDO, N, com_ambiente=True, com_resultado=True)
    if trecho == "Concluído exige":
        concluido = registro(rx.EM_EXECUCAO, 5, com_ambiente=True)
    gravar_registro(concluido, tmp_path / NOME)
    editar(tmp_path / NOME, mudar)
    with pytest.raises(ValueError, match=trecho):
        ler_registro(tmp_path / NOME)


def test_registro_incompleto_nao_e_gravado(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exige-se o ambiente"):
        gravar_registro(registro(rx.EM_EXECUCAO, 5), tmp_path / NOME)
    assert not (tmp_path / NOME).exists()
