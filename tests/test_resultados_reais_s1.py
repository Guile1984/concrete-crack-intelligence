"""Trava dos resultados reais do S1 e da 3e (passo 13c-2; A83 a A89).

Puros: rodam na job core, sobre os arquivos versionados. O SHA-256 acusa
qualquer byte alterado; os outros testes refazem, a partir desses arquivos,
os números e as escolhas escritos no NOTES.md. Mudar um arquivo daqui exige
editar este teste e registrar o motivo numa decisão datada.
"""

import dataclasses
import json
from pathlib import Path

import pytest

from concrete_crack.config.caminhos import caminho_split
from concrete_crack.config.regras_analise_erros import REGRAS_ERROS
from concrete_crack.domain.amostragem import amostrar_por_hash, embaralhar_por_hash
from concrete_crack.infrastructure.arquivos import sha256_do_arquivo
from concrete_crack.infrastructure.registro_categorias_json import (
    ler_registro_categorias,
)
from concrete_crack.infrastructure.registro_divisao_json import (
    carregar_registro_divisao,
)
from concrete_crack.presentation.analise_erros import (
    caminho_julgamento,
    caminho_leitura,
    caminho_selecao,
    caminho_subajuste,
    caminho_tabela_frangi,
    caminho_tabela_rede,
    leitura_do_julgamento,
    ler_selecao,
    ler_tabela_frangi,
    ler_tabela_rede,
    media_cldice,
    selecao_s1,
)
from concrete_crack.presentation.treino import cldice_final, ler_s1

RAIZ = Path(__file__).resolve().parents[1]

SHA256 = {
    "experiments/s1_seed20261205.json": (
        "652ded17687014d59e9992a9047d2345cf22e0de2b17bfe0dbb20f0c787a665e"
    ),
    "experiments/s1_seed20261206.json": (
        "1b57dc2a68721e068b0b1ceb2ab6bb1a442d911b9e814c141ef9dea09172584f"
    ),
    "experiments/s1_seed20261207.json": (
        "e219f2b4661ca13013c6fa838f4a58f34508e0f167d99901bf64dff858377ed3"
    ),
    "reports/s1_erros/julgamento.json": (
        "f0a4b953b6c8fe0f368d4aec682aa82603fc77806b2adfa2a5b1cef41c96b4f2"
    ),
    "reports/s1_erros/leitura.json": (
        "1e741384e1c76217e291f96c66d879706c2b454454dd18d00057c3dec05985a4"
    ),
    "reports/s1_erros/selecao.json": (
        "894e63cd6db90dc78c8986e69027cf2af7291eae054111a95fc5ce7caca4fe29"
    ),
    "reports/s1_erros/subajuste.json": (
        "39a201d93eee87ae986af13a4575a850acb2123d491ff6ed401dcc6877dc699f"
    ),
    "reports/s1_erros/tabela_frangi.json": (
        "7972a503c17f89cce413772f1e80ef090441effd7fb4f1bde517bbe081a99379"
    ),
    "reports/s1_erros/tabela_rede.json": (
        "5633200fb0c5e9186b8746ecaed182e898f5ec60255de8fcc24d8190b60a101a"
    ),
    "reports/s1_erros/tabela_subajuste.json": (
        "e776bd1e70bd5897d6dff30ec7f6b837dbf5fe17514b5ea076a21f6a56acb362"
    ),
}
MEIA_UNIDADE = 5e-5  # os números do NOTES têm 4 casas


def quatro_casas(valor: float):
    return pytest.approx(valor, abs=MEIA_UNIDADE)


@pytest.mark.parametrize("nome", sorted(SHA256))
def test_arquivo_de_resultado_nao_mudou(nome: str) -> None:
    assert sha256_do_arquivo(RAIZ / nome) == SHA256[nome]


def test_nenhum_arquivo_da_3e_fica_fora_da_trava() -> None:
    pasta = RAIZ / "reports" / "s1_erros"
    presentes = {f"reports/s1_erros/{p.name}" for p in pasta.glob("*.json")}
    assert presentes == {n for n in SHA256 if n.startswith("reports/")}


def test_cldice_final_media_e_amplitude_da_a83() -> None:
    registros, leitura = ler_s1(RAIZ)
    finais = [cldice_final(r) for r in registros]
    assert finais == [
        quatro_casas(0.9442),
        quatro_casas(0.9445),
        quatro_casas(0.9439),
    ]
    assert leitura.cldice_medio == quatro_casas(0.9442)
    assert leitura.amplitude_cldice == quatro_casas(0.0006)
    assert not leitura.instavel and not leitura.nao_supera_frangi


def test_limiares_e_cldice_no_limiar_do_s1_da_a86() -> None:
    tabelas = ler_tabela_rede(caminho_tabela_rede(RAIZ))
    assert [(t.limiar_s1, t.limiar_cldice) for t in tabelas] == [
        (0.55, 0.85),
        (0.55, 0.95),
        (0.55, 0.85),
    ]
    assert [media_cldice(t.no_limiar_cldice) for t in tabelas] == [
        pytest.approx(t.cldice_final, abs=1e-12) for t in tabelas
    ]
    assert [media_cldice(t.no_limiar_s1) for t in tabelas] == [
        quatro_casas(0.9430),
        quatro_casas(0.9420),
        quatro_casas(0.9434),
    ]


def test_placar_por_seed_contra_o_frangi_da_a86() -> None:
    """69, 68 e 69 no limiar do S1: a frase "69 de 69" da A85 não vale."""
    frangi = ler_tabela_frangi(caminho_tabela_frangi(RAIZ))
    assert media_cldice(frangi.linhas) == quatro_casas(0.7958)
    do_frangi = {linha.foto: linha.cldice for linha in frangi.linhas}
    tabelas = ler_tabela_rede(caminho_tabela_rede(RAIZ))

    def placar(linhas) -> int:
        assert {linha.foto for linha in linhas} == set(do_frangi)
        return sum(linha.cldice > do_frangi[linha.foto] for linha in linhas)

    assert len(do_frangi) == 69
    assert [placar(t.no_limiar_s1) for t in tabelas] == [69, 68, 69]
    assert [placar(t.no_limiar_cldice) for t in tabelas] == [69, 69, 69]


def test_selecao_refeita_das_tabelas() -> None:
    refeita = selecao_s1(
        ler_tabela_rede(caminho_tabela_rede(RAIZ)),
        ler_tabela_frangi(caminho_tabela_frangi(RAIZ)),
    )
    gravada = ler_selecao(caminho_selecao(RAIZ))
    assert refeita == gravada
    assert gravada.experiment_id == "s1_seed20261205"
    assert len(gravada.fotos) == 20


def test_ordem_cega_refeita_da_semente() -> None:
    fotos = [f.foto for f in ler_selecao(caminho_selecao(RAIZ)).fotos]
    registro = ler_registro_categorias(caminho_julgamento(RAIZ))
    refeita = embaralhar_por_hash(fotos, REGRAS_ERROS.seed_ordem_julgamento)
    assert refeita == registro.ordem
    assert refeita[:3] == ("rgb/439.JPG", "rgb/114.jpg", "rgb/358.JPG")


def test_leitura_refeita_do_julgamento_e_decisoes_da_a85() -> None:
    leitura = leitura_do_julgamento(RAIZ)
    gravada = json.loads(caminho_leitura(RAIZ).read_text(encoding="utf-8"))
    assert json.loads(json.dumps(dataclasses.asdict(leitura))) == gravada
    assert leitura.recall_grupo == quatro_casas(0.6560)
    assert leitura.recall_geral == quatro_casas(0.9038)
    assert not leitura.peso_classe_entra and not leitura.resnet34_entra


def test_subajuste_mediu_as_fotos_do_treino_sorteadas() -> None:
    dados = json.loads(caminho_subajuste(RAIZ).read_text(encoding="utf-8"))
    divisao = carregar_registro_divisao(caminho_split(RAIZ)).divisao
    sorteadas = amostrar_por_hash(
        divisao.treino, REGRAS_ERROS.n_fotos_treino, REGRAS_ERROS.seed_amostra_treino
    )
    assert dados["fotos"] == list(sorteadas)
    assert not set(dados["fotos"]) & (set(divisao.validacao) | set(divisao.teste))
    assert dados["dice_medio"] == quatro_casas(0.9146)
