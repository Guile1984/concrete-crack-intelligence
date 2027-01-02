"""Trava da medição real da máscara reduzida (passo 15b; A98 e A99).

Puros: rodam na job core, só sobre arquivos versionados. O SHA-256 acusa
qualquer byte alterado; os outros testes refazem, a partir das 320 linhas, as
médias e a escolha escritas no NOTES.md. Mudar o arquivo exige editar este
teste e registrar o motivo numa decisão datada.
"""

import json
from pathlib import Path

import pytest

from concrete_crack.config.caminhos import caminho_split
from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.sobrevivencia import escolher_regra
from concrete_crack.infrastructure.arquivos import sha256_do_arquivo
from concrete_crack.presentation.comparar_resolucao import caminho_comparacao
from concrete_crack.presentation.medicao_reducao import (
    GANHO_MINIMO_CLDICE,
    caminho_continuidade,
)

RAIZ = Path(__file__).resolve().parents[1]
ARQUIVO = caminho_continuidade(RAIZ)
SHA256 = "25da7bafc75eaba2bf185fd3417dc1ea86542493e9d45273314159b6b0839f97"
NOMES = ("maioria", "qualquer")


@pytest.fixture(scope="module")
def dados() -> dict:
    return json.loads(ARQUIVO.read_text(encoding="utf-8"))


def medias(dados: dict, metrica: str) -> dict[str, float]:
    linhas = dados["linhas"]
    return {
        nome: sum(linha[metrica][nome] for linha in linhas) / len(linhas)
        for nome in NOMES
    }


def test_o_arquivo_nao_mudou_e_a_pasta_so_tem_os_dois_relatorios() -> None:
    assert sha256_do_arquivo(ARQUIVO) == SHA256
    esperados = {ARQUIVO.name, caminho_comparacao(RAIZ).name}
    assert {p.name for p in ARQUIVO.parent.iterdir()} == esperados


def test_mediu_as_320_fotos_do_treino_e_nenhuma_outra(dados: dict) -> None:
    divisao = json.loads(caminho_split(RAIZ).read_text(encoding="utf-8"))
    assert [linha["foto"] for linha in dados["linhas"]] == divisao["treino"]
    assert len(dados["linhas"]) == 320
    assert dados["sha256_split"] == sha256_do_arquivo(caminho_split(RAIZ))


def test_mediu_com_as_regras_do_projeto(dados: dict) -> None:
    assert dados["fator"] == REGRAS.fator_escala_reduzida == 2
    assert dados["limiar_binarizacao"] == REGRAS.limiar_binarizacao
    assert dados["metodo_esqueleto"] == REGRAS.metodo_esqueleto
    assert dados["ganho_minimo_cldice"] == GANHO_MINIMO_CLDICE


def test_medias_refeitas_das_linhas_sao_as_da_a99(dados: dict) -> None:
    cldice, dice = medias(dados, "cldice"), medias(dados, "dice")
    assert cldice == pytest.approx(dados["cldice_medio"], abs=1e-12)
    assert dice == pytest.approx(dados["dice_medio"], abs=1e-12)
    assert [round(cldice[nome], 4) for nome in NOMES] == [0.9991, 0.9992]
    assert [round(dice[nome], 4) for nome in NOMES] == [0.9805, 0.9732]
    assert round(cldice["qualquer"] - cldice["maioria"], 6) == 0.000152


def test_o_criterio_da_a98_escolhe_a_maioria(dados: dict) -> None:
    escolhida = escolher_regra(medias(dados, "cldice"), GANHO_MINIMO_CLDICE)
    assert escolhida == dados["escolhida"] == "maioria"


def test_placar_por_foto_da_a99(dados: dict) -> None:
    def vitorias_da_qualquer(metrica: str) -> int:
        return sum(x[metrica]["qualquer"] > x[metrica]["maioria"] for x in linhas)

    linhas = dados["linhas"]
    assert vitorias_da_qualquer("cldice") == 210
    assert vitorias_da_qualquer("dice") == 0
    pior = min(linhas, key=lambda x: x["cldice"]["maioria"])
    assert pior["foto"] == "rgb/093.jpg"
    assert round(pior["cldice"]["maioria"], 4) == 0.9978
