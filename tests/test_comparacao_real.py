"""Trava do resultado real do experimento de resolução (passo 16e; A109).

Puros: rodam na job core, só sobre arquivos versionados; os mapas (3,3 GB) ficam
fora do Git. O relatório inteiro, com o veredito, é refeito das contagens por
foto. Os achados exploratórios, vistos depois do resultado, estão no fim.
"""

import json
import statistics
from pathlib import Path

import pytest

from concrete_crack.config.caminhos import (
    caminho_grupos,
    caminho_manifesto_mapas,
    caminho_manifesto_mapas_s1,
    caminho_split,
)
from concrete_crack.domain.agregacao import ImagemAvaliada
from concrete_crack.domain.escolha_final import MedidaCandidato
from concrete_crack.domain.metricas import (
    Contagens,
    ContagensEsqueleto,
    cldice_de_contagens,
    dice,
)
from concrete_crack.domain.tolerancia import ContagensTolerancia
from concrete_crack.domain.triagem_tiles import ContagensTiles
from concrete_crack.infrastructure.arquivos import sha256_do_arquivo
from concrete_crack.infrastructure.registro_execucao_json import ler_registro
from concrete_crack.infrastructure.registro_grupos_json import carregar_registro_grupos
from concrete_crack.presentation import comparar_resolucao as cr
from concrete_crack.presentation.analise_erros import vencedor_do_registro
from concrete_crack.presentation.treino import caminho_registro_execucao

RAIZ = Path(__file__).resolve().parents[1]
E1, S1 = "e1_escala2_seed20261205", "s1_seed20261205"
ARQUIVO = cr.caminho_comparacao(RAIZ)
MANIFESTO = caminho_manifesto_mapas(RAIZ, E1)
SHA256 = "c4555ac0b79dcb482f9991230e4f44c5fd196039f0d1234e93637b82f5395348"
SHA256_MANIFESTO = "f0cdb60761f653b31af0a06f8fb8cdf99b799e6f493e8ba5f38a1467c3a161f0"
ARVORE_SRC_E3B3136 = "9a58641f901574ebcbdcf5d10fc0ff3ecaae2984"


@pytest.fixture(scope="module")
def dados() -> dict:
    return json.loads(ARQUIVO.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def lados(dados: dict) -> tuple[cr.Lado, cr.Lado]:
    """As duas redes, remontadas das contagens do relatório."""

    def montar(lado: dict) -> cr.Lado:
        registro = ler_registro(caminho_registro_execucao(RAIZ, lado["experiment_id"]))
        fotos = lado["fotos"]
        return cr.Lado(
            lado["experiment_id"],
            MedidaCandidato(
                candidato=vencedor_do_registro(registro).candidato,
                cldice_por_limiar=tuple(lado["cldice_por_limiar"]),
                indice_limiar=dados["limiares"].index(lado["limiar"]),
                limiar=lado["limiar"],
                dice_por_limiar=tuple(lado["dice_por_limiar"]),
            ),
            tuple(
                ImagemAvaliada(
                    foto,
                    Contagens(*n["pixels"]),
                    ContagensEsqueleto(*n["esqueletos"]),
                )
                for foto, n in fotos.items()
            ),
            tuple(ContagensTolerancia(*n["tolerancia"]) for n in fotos.values()),
            tuple(ContagensTiles(*n["tiles"]) for n in fotos.values()),
            lado["sha256_manifesto_mapas"],
        )

    return montar(dados["candidata"]), montar(dados["referencia"])


def arredondar(intervalo: dict) -> list[float]:
    return [round(intervalo[n], 4) for n in ("estimativa", "inferior", "superior")]


def test_os_arquivos_nao_mudaram() -> None:
    assert sha256_do_arquivo(ARQUIVO) == SHA256
    assert sha256_do_arquivo(MANIFESTO) == SHA256_MANIFESTO


def test_mapas_sao_do_vencedor_da_reduzida_na_validacao() -> None:
    manifesto = json.loads(MANIFESTO.read_text(encoding="utf-8"))
    vencedor = vencedor_do_registro(ler_registro(caminho_registro_execucao(RAIZ, E1)))
    (unico,) = manifesto["vencedores"]
    assert (unico["experiment_id"], unico["epoca"]) == (E1, 30)
    assert vencedor.candidato.epoca == 30
    assert unico["sha256_candidato"] == vencedor.shas[30]
    validacao = json.loads(caminho_split(RAIZ).read_text(encoding="utf-8"))["validacao"]
    assert [mapa["foto"] for mapa in unico["mapas"]] == validacao
    assert len({mapa["sha256"] for mapa in unico["mapas"]}) == 69
    assert manifesto["arvore_src"] == ARVORE_SRC_E3B3136


def test_comparou_os_mapas_dos_dois_manifestos(dados: dict) -> None:
    candidata, referencia = dados["candidata"], dados["referencia"]
    assert not dados["ensaio"]
    assert candidata["sha256_manifesto_mapas"] == sha256_do_arquivo(MANIFESTO)
    assert referencia["sha256_manifesto_mapas"] == sha256_do_arquivo(
        caminho_manifesto_mapas_s1(RAIZ)
    )
    assert list(candidata["fotos"]) == list(referencia["fotos"])


def test_o_relatorio_e_refeito_das_contagens(dados: dict, lados: tuple) -> None:
    assert json.loads(json.dumps(cr.analisar(RAIZ, *lados, False))) == dados


def test_cada_rede_usou_o_limiar_de_maior_cldice(dados: dict) -> None:
    for nome, limiar in (("candidata", 0.55), ("referencia", 0.85)):
        lado = dados[nome]
        por_limiar = lado["cldice_por_limiar"]
        assert lado["cldice"] == max(por_limiar)
        assert dados["limiares"][por_limiar.index(lado["cldice"])] == lado["limiar"]
        assert lado["limiar"] == limiar


def test_veredito_da_a109(dados: dict) -> None:
    assert arredondar(dados["diferencas"]["cldice"]) == [-0.0020, -0.0074, 0.0035]
    assert arredondar(dados["diferencas"]["dice"]) == [-0.0030, -0.0096, 0.0050]
    assert not any(dados["condicoes"].values())
    assert dados["rotulo"] == "inconclusivo" and not dados["substitui"]
    # Nem a ponta de cima do intervalo chega ao ganho mínimo da A97.
    assert dados["diferencas"]["cldice"]["superior"] < dados["ganho_minimo_cldice"]


def test_achados_exploratorios(dados: dict, lados: tuple) -> None:
    """Vistos depois do resultado: são pista, e não prova (A109, item 4)."""
    registro = carregar_registro_grupos(caminho_grupos(RAIZ, "ccsd"))
    grupo_de = {foto: grupo[0] for grupo in registro.grupos for foto in grupo}
    fotos = list(dados["candidata"]["fotos"])
    grupos = [grupo_de[foto] for foto in fotos]
    reduzida, nativa = lados

    def medir(nota, indices: list[int]) -> list[float]:
        intervalo = cr.diferenca(
            [nota(reduzida, i) for i in indices],
            [nota(nativa, i) for i in indices],
            [grupos[i] for i in indices],
        )
        return [
            round(v, 4)
            for v in (intervalo.estimativa, intervalo.inferior, intervalo.superior)
        ]

    def alarme(lado: cr.Lado, i: int) -> float | None:
        return lado.tiles[i].alarme_falso

    def nota_dice(lado: cr.Lado, i: int) -> float | None:
        return dice(lado.avaliadas[i].pixels)

    def nota_cldice(lado: cr.Lado, i: int) -> float | None:
        return cldice_de_contagens(lado.avaliadas[i].esqueletos)

    todas = list(range(len(fotos)))
    assert medir(alarme, todas) == [-0.0065, -0.0118, -0.0015]
    assert [sum(t.alarmes for t in lado.tiles) for lado in lados] == [28, 43]
    assert [sum(t.achados for t in lado.tiles) for lado in lados] == [891, 892]

    # Largura média da fissura: pixels do gabarito sobre pixels do esqueleto dele.
    larguras = [
        (a.pixels.vp + a.pixels.fn) / a.esqueletos.d_s for a in nativa.avaliadas
    ]
    corte = statistics.median(larguras)
    assert corte == pytest.approx(24.2, abs=0.05)
    finas = [i for i in todas if larguras[i] <= corte]
    largas = [i for i in todas if larguras[i] > corte]
    assert (len(finas), len(largas)) == (35, 34)
    assert medir(nota_dice, finas) == [-0.0063, -0.0092, -0.0038]
    assert medir(nota_dice, largas) == [0.0005, -0.0130, 0.0162]
    assert medir(nota_cldice, finas) == [-0.0014, -0.0046, 0.0016]
    assert medir(nota_cldice, largas) == [-0.0026, -0.0134, 0.0081]
