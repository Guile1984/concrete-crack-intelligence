"""Testes do comando do erro por distância até as bordas (passo 15f; A104).

Sem torch: rodam na job core. Duas fotos de 1.100 × 1.100 pixels, maiores que
dois tiles, com uma fissura vertical de 5 px que atravessa a foto. A rede de
brinquedo acha tudo, menos as 32 primeiras linhas: um quarto da fissura da
faixa de 0 a 64 px (32 das 128 linhas) e nada das outras.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import test_treino_ler_s1 as s1
from concrete_crack.config.caminhos import (
    caminho_grupos,
    caminho_manifesto_mapas_s1,
    pasta_mapas_rede,
)
from concrete_crack.domain.metricas import Contagens
from concrete_crack.presentation import erro_borda as eb
from concrete_crack.presentation import mapas_rede
from test_treino_escolher import AMBIENTE_ESCOLHA, FOTOS_NOMES

RAIZ_REAL = Path(__file__).resolve().parents[1]
LADO = 1100
PERDIDAS = 32


def grandes() -> list:
    gabarito = np.zeros((LADO, LADO), dtype=bool)
    gabarito[:, 548:553] = True

    def carregar():
        return np.zeros((LADO, LADO, 3), dtype=np.uint8), gabarito

    return [(nome, carregar) for nome in FOTOS_NOMES]


class Rede(s1.Fabrica):
    def segmentador(self, candidato):
        return self

    def mapear(self, imagem: np.ndarray) -> np.ndarray:
        mapa = np.zeros(imagem.shape[:2], dtype=np.float32)
        mapa[PERDIDAS:, 548:553] = 0.9
        return mapa


@pytest.fixture(scope="module")
def raiz_pronta(tmp_path_factory) -> Path:
    pasta = tmp_path_factory.mktemp("borda")
    with pytest.MonkeyPatch.context() as troca:
        troca.setattr(s1, "fotos", grandes)
        raiz = s1.raiz_com_s1(pasta, [Rede()] * 3)
    mapas_rede.gravar_mapas_do_s1(raiz, AMBIENTE_ESCOLHA, Rede(), grandes())
    shutil.copyfile(caminho_grupos(RAIZ_REAL, "ccsd"), caminho_grupos(raiz, "ccsd"))
    return raiz


@pytest.fixture
def raiz(raiz_pronta: Path, tmp_path: Path, monkeypatch) -> Path:
    copia = tmp_path / "projeto"
    shutil.copytree(raiz_pronta, copia)
    monkeypatch.setattr(eb, "fotos_da_escolha", lambda _: grandes())
    return copia


def test_main_mede_grava_e_repete_igual(raiz: Path, capsys) -> None:
    assert eb.main(["--raiz", str(raiz)]) == 0
    saida = capsys.readouterr()
    assert "2/2 rgb/019.jpg" in saida.err
    assert "Queda relevante em 0 a 64: sim" in saida.out
    assert "Queda relevante em 64 a 128: não" in saida.out
    assert "Queda relevante em tile 128 a 160: não" in saida.out
    antes = eb.caminho_erro_borda(raiz).read_bytes()
    dados = json.loads(antes)
    assert list(dados["seeds"]) == [f"s1_seed2026120{n}" for n in (5, 6, 7)]
    assert dados["queda_minima_cldice"] == 0.02
    seed = dados["seeds"]["s1_seed20261206"]
    fora, meio, perto, tile = seed["comparacoes"]
    assert [c["n_fotos"] for c in seed["comparacoes"]] == [2] * 4
    assert seed["medias"]["0 a 64"]["recall"] == pytest.approx(0.75)
    assert seed["medias"]["0 a 64"]["precisao"] == 1.0
    assert fora["cldice"] == pytest.approx(2 * 0.75 / 1.75, abs=0.02)
    assert fora["cldice_referencia"] == 1.0
    assert fora["intervalo"]["superior"] < -0.1
    for c in (meio, perto, tile):
        assert c["cldice"] == 1.0 and c["intervalo"]["estimativa"] == 0.0
    assert eb.main(["--raiz", str(raiz)]) == 0
    assert eb.caminho_erro_borda(raiz).read_bytes() == antes


def test_as_quatro_faixas_cobrem_a_foto_sem_repetir() -> None:
    faixas = eb.mascaras_das_faixas(LADO, 900)
    soma = sum(faixas[f.nome].astype(int) for f in eb.FAIXAS_FOTO)
    assert (soma == 1).all()
    interior = faixas["interior"]
    perto, centro = faixas["tile 128 a 160"], faixas["tile 192 ou mais"]
    assert perto.any() and centro.any() and not (perto & centro).any()
    assert not ((perto | centro) & ~interior).any()


def test_mapa_que_nao_e_o_do_manifesto_e_recusado(raiz: Path, capsys) -> None:
    alvo = sorted(pasta_mapas_rede(raiz).rglob("*.npy"))[-1]
    dados = bytearray(alvo.read_bytes())
    dados[-1] ^= 1
    alvo.write_bytes(bytes(dados))
    assert eb.main(["--raiz", str(raiz)]) == 2
    assert "não é o do manifesto" in capsys.readouterr().err
    assert not eb.caminho_erro_borda(raiz).exists()


@pytest.mark.parametrize(("grupo", "indice"), [("pixels", 0), ("esqueletos", 2)])
def test_faixas_que_nao_somam_o_cache_sao_recusadas(
    raiz: Path, capsys, grupo: str, indice: int
) -> None:
    alvos = list((raiz / "data").rglob("s1_seed20261207/cache_escolha/*/*001.jpg.json"))
    assert len(alvos) == 3
    for alvo in alvos:
        dados = json.loads(alvo.read_text(encoding="utf-8"))
        dados["limiares"][4][grupo][indice] -= 1  # o 0,45, o do vencedor
        alvo.write_text(json.dumps(dados), encoding="utf-8")
    assert eb.main(["--raiz", str(raiz)]) == 2
    assert "não somam o cache" in capsys.readouterr().err


def test_manifesto_ausente_ou_de_outras_fotos_e_recusado(
    raiz: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(eb, "fotos_da_escolha", lambda _: grandes()[:1])
    assert eb.main(["--raiz", str(raiz)]) == 2
    assert "não tem os mapas" in capsys.readouterr().err
    caminho_manifesto_mapas_s1(raiz).unlink()
    assert eb.main(["--raiz", str(raiz)]) == 2


def contagens(cldice_faixa: float | None, cldice_interior: float | None) -> dict:
    def uma(valor: float | None):
        if valor is None:
            return eb.ContagensFaixa(Contagens(0, 0, 0, 1), 0, 0, 0, 0)
        n = round(valor * 100)
        return eb.ContagensFaixa(Contagens(1, 0, 0, 1), n, 100, n, 100)

    return {"0 a 64": uma(cldice_faixa), "interior": uma(cldice_interior)}


def test_compara_so_as_fotos_com_fissura_nas_duas_faixas() -> None:
    fotos = [
        contagens(0.5, 0.9),
        contagens(0.7, 0.8),
        contagens(None, 0.1),
        contagens(0.2, None),
    ]
    c = eb.comparar(fotos, ["a", "b", "c", "d"], "0 a 64", "interior")
    assert c.n_fotos == 2
    assert c.cldice == pytest.approx(0.6)
    assert c.cldice_referencia == pytest.approx(0.85)
    assert c.intervalo.estimativa == pytest.approx(-0.25)
    assert c.intervalo.inferior == pytest.approx(-0.4)
    with pytest.raises(ValueError, match="Nenhuma foto"):
        eb.comparar(fotos[2:], ["c", "d"], "0 a 64", "interior")


def test_fotos_do_mesmo_grupo_sao_sorteadas_juntas() -> None:
    fotos = [contagens(0.5, 0.9), contagens(0.7, 0.8)]
    c = eb.comparar(fotos, ["a", "a"], "0 a 64", "interior")
    assert c.intervalo.inferior == c.intervalo.superior == pytest.approx(-0.25)
