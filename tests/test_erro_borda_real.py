"""Trava da medição real do erro perto das bordas (passo 15f; A104 e A104a).

Puros: rodam na job core, só sobre arquivos versionados. As comparações, os
intervalos e as leituras são refeitos das contagens por foto e faixa; a última
comparação, contra a faixa vizinha, é exploratória e não estava na A104.
"""

import json
from pathlib import Path

import pytest

from concrete_crack.config.caminhos import caminho_grupos, caminho_split
from concrete_crack.domain.faixas_borda import ContagensFaixa
from concrete_crack.domain.metricas import Contagens
from concrete_crack.infrastructure.arquivos import sha256_do_arquivo
from concrete_crack.infrastructure.registro_grupos_json import carregar_registro_grupos
from concrete_crack.presentation import erro_borda as eb

RAIZ = Path(__file__).resolve().parents[1]
ARQUIVO = eb.caminho_erro_borda(RAIZ)
SHA256 = "2447a13d749b2e8034633ec631341cbbe2b12f70654c44f326444d246b3cf40f"


@pytest.fixture(scope="module")
def dados() -> dict:
    return json.loads(ARQUIVO.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def contagens(dados: dict) -> dict[str, list]:
    return {
        treino: [
            {
                nome: ContagensFaixa(Contagens(*numeros[:4]), *numeros[4:])
                for nome, numeros in por_faixa.items()
            }
            for por_faixa in seed["fotos"].values()
        ]
        for treino, seed in dados["seeds"].items()
    }


def fotos(dados: dict) -> list[str]:
    return list(dados["seeds"]["s1_seed20261205"]["fotos"])


def test_o_arquivo_nao_mudou() -> None:
    assert sha256_do_arquivo(ARQUIVO) == SHA256


def test_mediu_as_69_fotos_de_validacao(dados: dict) -> None:
    validacao = json.loads(caminho_split(RAIZ).read_text(encoding="utf-8"))["validacao"]
    for seed in dados["seeds"].values():
        assert list(seed["fotos"]) == validacao


def test_o_relatorio_e_refeito_das_contagens(dados: dict, contagens: dict) -> None:
    refeito = eb.analisar(RAIZ, contagens, fotos(dados))
    assert json.loads(json.dumps(refeito)) == dados


def test_leituras_da_a104a(dados: dict) -> None:
    assert not any(dados["queda_relevante"].values())
    por_seed = [seed["comparacoes"] for seed in dados["seeds"].values()]
    primeira, *_, tile = zip(*por_seed, strict=True)
    assert [round(c["intervalo"]["estimativa"], 4) for c in primeira] == [
        -0.0244,
        -0.0220,
        -0.0226,
    ]
    assert all(0 < c["intervalo"]["superior"] < 0.003 for c in primeira)
    assert all(abs(c["intervalo"]["estimativa"]) < 0.005 for c in tile)
    assert all(c["n_fotos"] == 69 for seed in por_seed for c in seed)


def test_comparacao_exploratoria_com_a_faixa_vizinha(
    dados: dict, contagens: dict
) -> None:
    registro = carregar_registro_grupos(caminho_grupos(RAIZ, "ccsd"))
    grupo_de = {foto: grupo[0] for grupo in registro.grupos for foto in grupo}
    grupos = [grupo_de[foto] for foto in fotos(dados)]
    medidas = [
        eb.comparar(por_foto, grupos, "0 a 64", "64 a 128").intervalo
        for por_foto in contagens.values()
    ]
    assert [round(i.estimativa, 4) for i in medidas] == [-0.0381, -0.0463, -0.0403]
    assert max(i.superior for i in medidas) == pytest.approx(-0.0161, abs=5e-5)
