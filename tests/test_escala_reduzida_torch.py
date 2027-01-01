"""A escala do plano chega à rede, à leitura e à escolha (passo 16a; A106).

Roda na job dl (marcador torch). O risco que estes testes cobrem é o de um
plano reduzido treinar na escala nativa em silêncio: o ``rodar`` e o
``escolher`` são chamados de verdade, com as peças caras trocadas por outras
que só anotam o que receberam.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.ampliacao import ampliar_bilinear
from concrete_crack.domain.pixels import reduzir_foto
from concrete_crack.presentation import treino
from concrete_crack.presentation.analise_erros import fabrica_na_cpu
from test_escolha_torch import CANDIDATO, fabrica_com_candidato
from test_sessao_torch import IDENTIDADE, SEED, pesos  # noqa: F401
from test_treino_comando import montar_raiz, planejar_sem_referencia
from test_treino_escolher import AMBIENTE_ESCOLHA, fotos

pytestmark = pytest.mark.torch


class Parou(Exception):
    """Interrompe o comando depois do ponto que interessa."""


@pytest.mark.parametrize(("escala", "lado"), [(1, 512), (2, 256)])
def test_montagem_da_sessao_segue_a_escala(
    tmp_path: Path,
    pesos,  # noqa: F811
    escala: int,
    lado: int,
) -> None:
    from concrete_crack.infrastructure.segmentador_reduzido import SegmentadorReduzido
    from concrete_crack.infrastructure.sessao_torch import montar_adaptadores

    adaptadores = montar_adaptadores(
        REGRAS,
        SEED,
        1056,
        "float32",
        "cpu",
        *pesos,
        IDENTIDADE,
        tmp_path / "checkpoints",
        tmp_path / "teste.json",
        escala,
    )
    segmentador = adaptadores.segmentador
    if escala == 2:
        assert isinstance(segmentador, SegmentadorReduzido) and segmentador.fator == 2
        segmentador = segmentador.interno
    assert segmentador.modelo is adaptadores.modelo
    assert (segmentador.lado, segmentador.passo) == (lado, lado)


def test_candidato_reduzido_preve_na_resolucao_nativa(tmp_path: Path) -> None:
    from concrete_crack.infrastructure.escolha_torch import FabricaCandidatosTorch

    _, guarda = fabrica_com_candidato(tmp_path)
    reduzida = FabricaCandidatosTorch(guarda, REGRAS, lado=64, escala=2)
    nativa = FabricaCandidatosTorch(guarda, REGRAS, lado=64)
    imagem = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    mapa = reduzida.segmentador(CANDIDATO).mapear(imagem)
    assert mapa.shape == (256, 256)
    menor = nativa.segmentador(CANDIDATO).mapear(reduzir_foto(imagem, 2))
    assert np.array_equal(mapa, ampliar_bilinear(menor, 2))
    assert FabricaCandidatosTorch(guarda, REGRAS, escala=2).lado == 256


@pytest.mark.parametrize("escala", [1, 2])
def test_rodar_leva_a_escala_do_plano_a_todas_as_pecas(
    tmp_path: Path, monkeypatch, escala: int
) -> None:
    from concrete_crack.infrastructure import sessao_torch

    raiz = montar_raiz(tmp_path)
    registro = planejar_sem_referencia(raiz, "r1", SEED, "h", "v", "r", escala)
    visto = {}

    def montar(*argumentos):
        visto["montagem"] = argumentos[-1]
        return SimpleNamespace(executor=0, segmentador=0, armazem=0, gravador=0)

    def tiles(_, pedida):
        visto["tiles"] = pedida
        com = tuple(f"a/{i}_0" for i in range(treino.COM_FISSURA))
        return com, tuple(f"b/{i}_0" for i in range(treino.VAZIOS))

    def treinar(_, __, ___, ____, _____, portas, ______):
        visto["leitor"] = (portas.leitor.fator, portas.leitor.regra_mascara)
        raise Parou

    for nome, valor in {
        "ligar_determinismo": lambda *_: None,
        "nome_da_gpu": lambda: "NVIDIA L4",
        "montar_adaptadores": montar,
        "versoes_torch": lambda: {"torch": "2.11.0"},
    }.items():
        monkeypatch.setattr(sessao_torch, nome, valor)
    for nome, valor in {
        "commit_atual": lambda _: "a" * 40,
        "registro_da_sessao": lambda *_: registro,
        "conferir_ambiente": lambda *_: None,
        "ambiente_escolhido": lambda _: None,
        "conferir_tiles": lambda *_: 0,
        "tiles_do_treino": tiles,
        "fotos_da_validacao": lambda _: ["foto"] * treino.FOTOS_VALIDACAO,
        "FotosValidacaoBrutas": lambda *_: None,
        "pesos_do_encoder": lambda _: (Path("pesos"), "a" * 64),
        "treinar": treinar,
    }.items():
        monkeypatch.setattr(treino, nome, valor)
    monkeypatch.setenv("COLAB_RELEASE_TAG", "2026.10")
    with pytest.raises(Parou):
        treino.rodar(raiz, "r1", tmp_path, 100.0)
    assert visto == {
        "montagem": escala,
        "tiles": escala,
        "leitor": (escala, "maioria"),
    }


@pytest.mark.parametrize("escala", [1, 2])
def test_escolher_leva_a_escala_do_plano_a_fabrica(
    tmp_path: Path, monkeypatch, escala: int
) -> None:
    from concrete_crack.infrastructure import escolha_torch

    raiz = montar_raiz(tmp_path)
    plano = planejar_sem_referencia(raiz, "r1", SEED, "h", "v", "r", escala).plano
    registro = SimpleNamespace(plano=plano, andamento=SimpleNamespace(epocas=()))
    visto = {}

    def fabrica(_, regras, **opcoes):
        visto.update(opcoes)
        raise Parou

    monkeypatch.setattr(escolha_torch, "FabricaCandidatosTorch", fabrica)
    monkeypatch.setattr(treino, "registro_para_escolha", lambda *_: registro)
    monkeypatch.setattr(treino, "candidatos_do_registro", lambda *_: (CANDIDATO,))
    with pytest.raises(Parou):
        treino.escolher(
            raiz, "r1", tmp_path, 1.0, fotos=fotos(), ambiente=AMBIENTE_ESCOLHA
        )
    assert visto == {"escala": escala}


@pytest.mark.parametrize(("escala", "lado"), [(1, 512), (2, 256)])
def test_a_fabrica_da_regravacao_usa_a_escala_do_plano(
    tmp_path: Path, escala: int, lado: int
) -> None:
    """É por ela que o ``mapas_rede --treino`` prevê (A108)."""
    fabrica = fabrica_na_cpu(tmp_path, "e1", escala)
    assert (fabrica.escala, fabrica.lado) == (escala, lado)
