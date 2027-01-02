"""Trava do julgamento das manchas da beirada e dos vãos (passo 16f; A110).

Puros: rodam na job core, só sobre arquivos versionados. Quem julgou foi o Gui;
aqui se confere que as manchas seguem a regra aprovada antes, que a leitura
decorre das respostas e que os números do NOTES.md são os do arquivo. Mudar uma
resposta exige guardar a anterior e registrar o motivo numa decisão datada.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from concrete_crack.config.caminhos import caminho_split
from concrete_crack.infrastructure.arquivos import sha256_do_arquivo

RAIZ = Path(__file__).resolve().parents[1]
ARQUIVO = RAIZ / "reports" / "bordas" / "inspecao_beirada.json"
SHA256 = "37a4070231e3c8e589dabfcad6d7fcd53944631eb2b14c646d30ef1a3cc2e3fd"
NATIVA, REDUZIDA = "s1_seed20261205", "e1_escala2_seed20261205"


@pytest.fixture(scope="module")
def dados() -> dict:
    return json.loads(ARQUIVO.read_text(encoding="utf-8"))


def test_o_arquivo_nao_mudou() -> None:
    assert sha256_do_arquivo(ARQUIVO) == SHA256


def test_as_manchas_seguem_a_regra(dados: dict) -> None:
    regra, manchas = dados["regra"], dados["manchas"]
    validacao = json.loads(caminho_split(RAIZ).read_text(encoding="utf-8"))["validacao"]
    assert set(regra["fotos"]) <= set(validacao)
    assert [m["numero"] for m in manchas] == [1, 2, 3, 4, 5]
    por_foto = Counter(m["foto"] for m in manchas)
    assert por_foto == {"rgb/274.jpg": 2, "rgb/526.JPG": 2, "rgb/563.JPG": 1}
    assert set(por_foto) < set(regra["fotos"])
    assert max(por_foto.values()) <= regra["maximo_por_foto"]
    for m in manchas:
        topo, esquerda, base, direita = m["caixa"]
        distancia = min(
            topo, esquerda, m["altura_foto"] - 1 - base, m["largura_foto"] - 1 - direita
        )
        assert 0 <= distancia < regra["faixa_px"]
        assert m["area_px"] >= regra["minimo_px"]


def test_a_leitura_decorre_das_respostas(dados: dict) -> None:
    respostas = Counter(m["resposta"] for m in dados["manchas"])
    assert set(respostas) <= set(dados["regra"]["respostas"])
    assert respostas == {"não": 5}
    assert dados["leitura"] == dados["regra"]["leitura"]["não"]
    assert all(m["respostas_anteriores"] == [] for m in dados["manchas"])


def test_a_divergencia_declarada_fica_ao_lado_do_julgamento(dados: dict) -> None:
    divergentes = [m["numero"] for m in dados["manchas"] if m["divergencia_do_claude"]]
    assert divergentes == [1, 2, 5]
    assert all(19 <= m["tons_mais_escura"] <= 35 for m in dados["manchas"])


def test_a_reduzida_tambem_preenche_os_vaos(dados: dict) -> None:
    parcelas = {}
    for vao in dados["vaos"]:
        nativa, reduzida = vao["redes"][NATIVA], vao["redes"][REDUZIDA]
        assert (nativa["limiar"], reduzida["limiar"]) == (0.85, 0.55)
        parcelas[vao["foto"]] = [
            round(rede["marca_da_mancha_px"] / vao["mancha_px"], 3)
            for rede in (nativa, reduzida)
        ]
        campo = "so_a_rede_no_recorte_px"
        assert reduzida[campo] > nativa[campo]
    assert parcelas == {"rgb/479.JPG": [0.953, 0.999], "rgb/546.JPG": [0.967, 1.0]}
