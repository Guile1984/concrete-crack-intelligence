"""Trava do manifesto real dos mapas da rede (passo 15d-3; A102).

Puros: rodam na job core, só sobre arquivos versionados; os mapas (9,9 GB)
ficam fora do Git. O SHA-256 acusa qualquer byte alterado; os outros testes
conferem que os mapas são dos vencedores do S1, nas fotos de validação, e que
foram feitos com o código do commit ``54ed0c8``.
"""

import json
from pathlib import Path

import pytest

from concrete_crack.config.caminhos import caminho_manifesto_mapas_s1, caminho_split
from concrete_crack.infrastructure.arquivos import sha256_do_arquivo
from concrete_crack.presentation.analise_erros import vencedor_do_registro
from concrete_crack.presentation.treino import ler_s1

RAIZ = Path(__file__).resolve().parents[1]
ARQUIVO = caminho_manifesto_mapas_s1(RAIZ)
SHA256 = "cb77b03de436f93f0c83eefd9153555fbc6681ce83f6efb545e779fdcdc3fa50"
ARVORE_SRC_54ED0C8 = "7e3286b06aacc5c136ef7945a600f7f0b4ab669f"
CABECALHO_NPY = 128


@pytest.fixture(scope="module")
def dados() -> dict:
    return json.loads(ARQUIVO.read_text(encoding="utf-8"))


def test_o_manifesto_nao_mudou() -> None:
    assert sha256_do_arquivo(ARQUIVO) == SHA256


def test_mapas_sao_dos_vencedores_do_s1(dados: dict) -> None:
    vencedores = [vencedor_do_registro(registro) for registro in ler_s1(RAIZ)[0]]
    assert [
        (v["experiment_id"], v["epoca"], v["sha256_candidato"])
        for v in dados["vencedores"]
    ] == [
        (v.experiment_id, v.candidato.epoca, v.shas[v.candidato.epoca])
        for v in vencedores
    ]


def test_mapas_sao_das_69_fotos_de_validacao_e_de_nenhuma_outra(dados: dict) -> None:
    validacao = json.loads(caminho_split(RAIZ).read_text(encoding="utf-8"))["validacao"]
    assert len(validacao) == 69
    for vencedor in dados["vencedores"]:
        assert [mapa["foto"] for mapa in vencedor["mapas"]] == validacao


def test_mapas_em_float32_e_todos_diferentes(dados: dict) -> None:
    mapas = [mapa for v in dados["vencedores"] for mapa in v["mapas"]]
    assert len({mapa["sha256"] for mapa in mapas}) == 207
    for mapa in mapas:
        pixels = mapa["altura"] * mapa["largura"]
        assert mapa["tamanho"] == pixels * 4 + CABECALHO_NPY


def test_mapas_foram_feitos_como_a_escolha_final(dados: dict) -> None:
    assert dados["conjunto"] == "validacao"
    assert dados["arvore_src"] == ARVORE_SRC_54ED0C8
    assert (dados["precisao"], dados["sobreposicao"]) == ("float32", 0.5)
    assert dados["versoes"]["torch"] == "2.11.0+cpu"
    assert dados["versoes"]["scikit-image"] == "0.26.0"
