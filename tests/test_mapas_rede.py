"""Testes da gravação dos mapas da rede (passo 15d-2; A101, item 3).

Sem torch: rodam na job core. As 3 seeds e as 2 fotos de 9 × 9 pixels são as do
``test_treino_ler_s1``: a fábrica boa (fissura a 0,9, risco a 0,3) reproduz o
cache, e a ruim (fissura a 0,5, risco a 0,9) não. Aqui os segmentadores
devolvem ``float32``, como a U-Net.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from concrete_crack.config.caminhos import (
    caminho_manifesto_mapas_s1,
    caminho_split,
    pasta_mapas_rede,
)
from concrete_crack.infrastructure.arquivos import sha256_do_arquivo
from concrete_crack.presentation import mapas_rede as mr
from concrete_crack.presentation import treino
from test_treino_escolher import AMBIENTE_ESCOLHA, FOTOS_NOMES, fotos
from test_treino_ler_s1 import Fabrica, FabricaRuim, raiz_com_s1

SEEDS = ["s1_seed20261205", "s1_seed20261206", "s1_seed20261207"]


class Em32:
    """Uma fábrica com os mapas em ``float32`` e a conta das previsões."""

    def __init__(self, fabrica) -> None:
        self.fabrica, self.previstas = fabrica, 0

    def sha256(self, epoca: int) -> str:
        return self.fabrica.sha256(epoca)

    def segmentador(self, candidato):
        self.interno = self.fabrica.segmentador(candidato)
        return self

    def mapear(self, imagem: np.ndarray) -> np.ndarray:
        self.previstas += 1
        return self.interno.mapear(imagem).astype(np.float32)


def raiz_s1(tmp_path: Path) -> Path:
    return raiz_com_s1(tmp_path, [Fabrica()] * 3)


def gravar(raiz: Path, fabrica=None, **trocas):
    argumentos = {
        "ambiente": AMBIENTE_ESCOLHA,
        "fabrica": fabrica or Em32(Fabrica()),
        "fotos": fotos(),
    }
    return mr.gravar_mapas_do_s1(raiz, **{**argumentos, **trocas})


def arquivos(raiz: Path) -> list[Path]:
    return sorted(pasta_mapas_rede(raiz).rglob("*.npy"))


def test_grava_os_mapas_das_3_seeds_e_o_manifesto(tmp_path: Path) -> None:
    raiz = raiz_s1(tmp_path)
    linhas: list[str] = []
    destino, conjuntos = gravar(raiz, mostrar=linhas.append)
    assert len(arquivos(raiz)) == 6 and len(linhas) == 6
    assert all("conferida e gravada" in linha for linha in linhas)
    mapa = np.load(arquivos(raiz)[0])
    assert mapa.dtype == np.float32 and mapa.shape == (9, 9)
    assert mapa[4, 4] == np.float32(0.9) and mapa[4, 1] == np.float32(0.3)
    dados = json.loads(destino.read_text(encoding="utf-8"))
    assert destino == caminho_manifesto_mapas_s1(raiz)
    assert dados["conjunto"] == "validacao" and dados["precisao"] == "float32"
    assert dados["arvore_src"] == AMBIENTE_ESCOLHA.arvore_src
    assert [v["experiment_id"] for v in dados["vencedores"]] == SEEDS
    for vencedor, conjunto in zip(dados["vencedores"], conjuntos, strict=True):
        epoca = conjunto.vencedor.candidato.epoca
        assert vencedor["epoca"] == epoca
        assert vencedor["sha256_candidato"] == f"{epoca:02d}" * 32
        assert [m["foto"] for m in vencedor["mapas"]] == list(FOTOS_NOMES)
        pasta = pasta_mapas_rede(raiz) / vencedor["experiment_id"] / f"e{epoca:02d}"
        for item in vencedor["mapas"]:
            arquivo = pasta / (item["foto"].replace("/", "__") + ".npy")
            assert sha256_do_arquivo(arquivo) == item["sha256"]
            assert arquivo.stat().st_size == item["tamanho"]


def test_rodar_de_novo_nao_preve_nada_e_da_o_mesmo_manifesto(tmp_path: Path) -> None:
    raiz = raiz_s1(tmp_path)
    antes = gravar(raiz)[0].read_bytes()
    fabrica, linhas = Em32(Fabrica()), []
    destino, _ = gravar(raiz, fabrica, mostrar=linhas.append)
    assert fabrica.previstas == 0
    assert all("já gravada" in linha for linha in linhas)
    assert destino.read_bytes() == antes


@pytest.mark.parametrize("estrago", ["byte", "tamanho", "recibo", "mapa"])
def test_so_o_mapa_estragado_e_refeito(tmp_path: Path, estrago: str) -> None:
    raiz = raiz_s1(tmp_path)
    antes = gravar(raiz)[0].read_bytes()
    alvo = arquivos(raiz)[3]
    if estrago == "byte":
        dados = bytearray(alvo.read_bytes())
        dados[-1] ^= 1
        alvo.write_bytes(bytes(dados))
    elif estrago == "tamanho":
        alvo.write_bytes(alvo.read_bytes()[:-1])
    elif estrago == "recibo":
        alvo.with_suffix(".json").unlink()
    else:
        alvo.unlink()
    fabrica = Em32(Fabrica())
    destino, _ = gravar(raiz, fabrica)
    assert fabrica.previstas == 1
    assert destino.read_bytes() == antes


def test_previsao_que_nao_refaz_o_cache_nao_grava_nada(tmp_path: Path) -> None:
    raiz = raiz_s1(tmp_path)
    with pytest.raises(ValueError, match="não reproduz o cache"):
        gravar(raiz, Em32(FabricaRuim()))
    assert not arquivos(raiz)
    assert not caminho_manifesto_mapas_s1(raiz).exists()


def test_um_pixel_diferente_num_so_limiar_e_recusado(tmp_path: Path) -> None:
    class UmPixel(Em32):
        def mapear(self, imagem: np.ndarray) -> np.ndarray:
            mapa = super().mapear(imagem)
            mapa[8, 8] = 0.06
            return mapa

    raiz = raiz_s1(tmp_path)
    with pytest.raises(ValueError, match="não reproduz o cache"):
        gravar(raiz, UmPixel(Fabrica()))
    assert not arquivos(raiz)


def test_mapa_em_float64_e_recusado(tmp_path: Path) -> None:
    raiz = raiz_s1(tmp_path)
    with pytest.raises(ValueError, match="float32"):
        gravar(raiz, Fabrica())
    assert not arquivos(raiz)


@pytest.mark.parametrize(
    ("troca", "trecho"),
    [
        ({"arvore_src": "b" * 40}, "arvore_src"),
        ({"versoes": {"scikit-image": "0.27.0"}}, "versoes.scikit-image"),
    ],
)
def test_nao_mistura_mapas_de_codigos_diferentes(
    tmp_path: Path, troca: dict, trecho: str
) -> None:
    raiz = raiz_s1(tmp_path)
    antes = gravar(raiz)[0].read_bytes()
    outro = dataclasses.replace(AMBIENTE_ESCOLHA, **troca)
    with pytest.raises(ValueError, match=f"outra previsão: .*{trecho}"):
        gravar(raiz, ambiente=outro)
    assert len(arquivos(raiz)) == 6
    assert caminho_manifesto_mapas_s1(raiz).read_bytes() == antes


def test_checkpoint_que_nao_e_o_do_registro_e_recusado(tmp_path: Path) -> None:
    class OutroArquivo(Em32):
        def sha256(self, epoca: int) -> str:
            return "f" * 64

    raiz = raiz_s1(tmp_path)
    with pytest.raises(ValueError, match="não é o do registro"):
        gravar(raiz, OutroArquivo(Fabrica()))


def test_foto_fora_do_cache_e_recusada(tmp_path: Path) -> None:
    raiz = raiz_s1(tmp_path)
    outra = [("rgb/300.jpg", fotos()[0][1])]
    with pytest.raises(FileNotFoundError, match="rgb/300.jpg"):
        gravar(raiz, fotos=outra)


@pytest.fixture
def raiz_do_main(tmp_path: Path, monkeypatch) -> Path:
    raiz = raiz_s1(tmp_path)
    monkeypatch.setattr(mr, "ambiente_da_escolha", lambda _: AMBIENTE_ESCOLHA)
    monkeypatch.setattr(mr, "fabrica_na_cpu", lambda *_: Em32(Fabrica()))
    return raiz


def test_main_le_so_a_validacao(raiz_do_main: Path, monkeypatch, capsys) -> None:
    pedidas = []

    def medir(_, nomes):
        pedidas.append(tuple(nomes))
        return fotos()

    monkeypatch.setattr(treino, "fotos_para_medir", medir)
    assert mr.main(["--raiz", str(raiz_do_main)]) == 0
    saida = capsys.readouterr().out
    assert "6 mapas de 3 vencedores" in saida
    divisao = json.loads(caminho_split(raiz_do_main).read_text(encoding="utf-8"))
    assert pedidas == [tuple(divisao["validacao"])]


def test_main_interrompido_continua_depois(
    raiz_do_main: Path, monkeypatch, capsys
) -> None:
    def parar():
        raise KeyboardInterrupt

    primeira, segunda = fotos()
    monkeypatch.setattr(
        mr, "fotos_da_escolha", lambda _: [primeira, (segunda[0], parar)]
    )
    assert mr.main(["--raiz", str(raiz_do_main)]) == 130
    assert "rode de novo" in capsys.readouterr().err
    assert len(arquivos(raiz_do_main)) == 1
    assert not caminho_manifesto_mapas_s1(raiz_do_main).exists()
    monkeypatch.setattr(mr, "fotos_da_escolha", lambda _: fotos())
    assert mr.main(["--raiz", str(raiz_do_main)]) == 0
    assert "1/2 rgb/001.jpg: já gravada" in capsys.readouterr().out


def test_main_sem_os_registros_devolve_2(tmp_path: Path, capsys) -> None:
    assert mr.main(["--raiz", str(tmp_path)]) == 2
    assert "Erro" in capsys.readouterr().err
