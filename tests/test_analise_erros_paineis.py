"""Testes dos comandos paineis e subajuste da análise de erros (passo 12d).

Sem torch: rodam na job core. As 3 seeds passam pelo ``escolher`` com a
fábrica boa do ``test_treino_ler_s1`` (fissura a 0,9, risco a 0,3) e as 2
fotos de 9 × 9 pixels; as três empatam no clDice final (1), e a mediana pelo
nome é a 20261206. Os painéis usam a mesma fábrica (a previsão reproduz o
cache) ou a ruim (fissura a 0,5, risco a 0,9: não reproduz). O subajuste usa
fotos de brinquedo "do treino" com nomes próprios: com a fábrica boa, Dice 1;
com a ruim, Dice 2 × 7 / 21 = 2/3, abaixo de 0,90.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from concrete_crack.domain.grade import ConfiguracaoFrangi
from concrete_crack.infrastructure.imagens import gravar_jpeg
from concrete_crack.presentation.analise_erros import (
    LARGURA_SEPARADOR,
    TabelaFrangi,
    caminho_selecao,
    caminho_subajuste,
    gerar_paineis,
    gravar_selecao,
    gravar_subajuste,
    main,
    medir_subajuste,
    nome_do_painel,
    pasta_paineis,
    selecao_s1,
    tabelas_da_rede,
)
from test_treino_escolher import FOTOS_NOMES, fotos
from test_treino_ler_s1 import Fabrica, FabricaRuim, raiz_com_s1


class FabricaContada(Fabrica):
    def __init__(self) -> None:
        self.montados = 0

    def segmentador(self, candidato):
        self.montados += 1
        return super().segmentador(candidato)


def raiz_com_selecao(tmp_path: Path) -> Path:
    raiz = raiz_com_s1(tmp_path, [Fabrica()] * 3)
    tabelas = tabelas_da_rede(raiz, FOTOS_NOMES)
    frangi = TabelaFrangi(
        141, ConfiguracaoFrangi((2.0,), 0.0, 0.75, 0), 0.5, tabelas[0].no_limiar_s1
    )
    gravar_selecao(selecao_s1(tabelas, frangi), caminho_selecao(raiz))
    return raiz


def fotos_do_treino() -> list:
    _, carregar = fotos()[0]
    return [(f"rgb/{n}.jpg", carregar) for n in ("300", "301", "302")]


def test_nome_do_painel() -> None:
    assert nome_do_painel(3, "rgb/479.JPG") == "03_rgb__479.JPG.jpg"


def test_paineis_conferidos_e_gravados(tmp_path: Path) -> None:
    raiz = raiz_com_selecao(tmp_path)
    linhas: list[str] = []
    caminhos = gerar_paineis(
        raiz, fabrica=Fabrica(), fotos=fotos(), mostrar=linhas.append
    )
    assert [c.name for c in caminhos] == ["01_rgb__001.jpg.jpg", "02_rgb__019.jpg.jpg"]
    assert all(c.parent == pasta_paineis(raiz) for c in caminhos)
    with Image.open(caminhos[0]) as painel:
        assert painel.size == (9 * 2 + LARGURA_SEPARADOR, 9)
        pixels = np.asarray(painel)
    # a fissura da coluna 4 sai verde no quadro direito (JPEG tolera desvio)
    r, g, b = pixels[4, 9 + LARGURA_SEPARADOR + 4].astype(int)
    assert g > 150 and r < 80 and b < 80
    assert all("conferida e gravada" in linha for linha in linhas)


def test_painel_existente_nao_e_refeito(tmp_path: Path) -> None:
    raiz = raiz_com_selecao(tmp_path)
    gerar_paineis(raiz, fabrica=Fabrica(), fotos=fotos())
    fabrica = FabricaContada()
    linhas: list[str] = []
    gerar_paineis(raiz, fabrica=fabrica, fotos=fotos(), mostrar=linhas.append)
    assert fabrica.montados == 0
    assert all(linha.endswith("já existe") for linha in linhas)


def test_previsao_que_nao_reproduz_o_cache_e_recusada(tmp_path: Path) -> None:
    raiz = raiz_com_selecao(tmp_path)
    with pytest.raises(ValueError, match="não reproduz o cache"):
        gerar_paineis(raiz, fabrica=FabricaRuim(), fotos=fotos())
    assert not pasta_paineis(raiz).exists() or not any(pasta_paineis(raiz).iterdir())


def test_subajuste_com_a_fabrica_boa(tmp_path: Path) -> None:
    raiz = raiz_com_selecao(tmp_path)
    resultado, nomes, vencedor = medir_subajuste(
        raiz, fabrica=Fabrica(), fotos=fotos_do_treino()
    )
    assert vencedor.experiment_id == "s1_seed20261206"
    assert nomes == ["rgb/300.jpg", "rgb/301.jpg", "rgb/302.jpg"]
    assert resultado.n_fotos == 3 and resultado.dice_medio == 1.0
    assert not resultado.subajuste


def test_subajuste_com_a_fabrica_ruim(tmp_path: Path) -> None:
    raiz = raiz_com_selecao(tmp_path)
    resultado, _, _ = medir_subajuste(
        raiz, fabrica=FabricaRuim(), fotos=fotos_do_treino()
    )
    assert resultado.dice_medio == pytest.approx(2 / 3)
    assert resultado.subajuste


def test_subajuste_retoma_do_cache(tmp_path: Path) -> None:
    raiz = raiz_com_selecao(tmp_path)
    medir_subajuste(raiz, fabrica=Fabrica(), fotos=fotos_do_treino())
    fabrica = FabricaContada()
    resultado, _, _ = medir_subajuste(raiz, fabrica=fabrica, fotos=fotos_do_treino())
    assert fabrica.montados == 0 and resultado.dice_medio == 1.0


def test_gravar_subajuste(tmp_path: Path) -> None:
    raiz = raiz_com_selecao(tmp_path)
    resultado, nomes, vencedor = medir_subajuste(
        raiz, fabrica=Fabrica(), fotos=fotos_do_treino()
    )
    destino = caminho_subajuste(raiz)
    gravar_subajuste(resultado, nomes, vencedor, destino)
    dados = json.loads(destino.read_text(encoding="utf-8"))
    assert dados["experiment_id"] == "s1_seed20261206"
    assert dados["seed_amostra"] == 20261220
    assert dados["dice_medio"] == 1.0 and dados["subajuste"] is False
    assert dados["fotos"] == nomes


@pytest.mark.parametrize("subcomando", ["paineis", "subajuste"])
def test_main_sem_a_selecao_devolve_2(tmp_path: Path, capsys, subcomando: str) -> None:
    assert main(["--raiz", str(tmp_path), subcomando]) == 2
    assert "Erro" in capsys.readouterr().err


def test_gravar_jpeg_guarda_a_cor_de_um_pixel(tmp_path: Path) -> None:
    imagem = np.full((8, 8, 3), 60, dtype=np.uint8)
    imagem[4, 4] = (0, 200, 0)
    destino = tmp_path / "um.jpg"
    gravar_jpeg(destino, imagem, 95)
    with Image.open(destino) as lida:
        r, g, b = np.asarray(lida)[4, 4].astype(int)
    assert g > 170 and r < 40 and b < 40


@pytest.mark.parametrize(
    ("imagem", "qualidade", "trecho"),
    [
        (np.zeros((4, 4), dtype=np.uint8), 95, "RGB uint8"),
        (np.zeros((4, 4, 3), dtype=np.uint8), 100, "entre 1 e 95"),
    ],
)
def test_gravar_jpeg_recusa(
    tmp_path: Path, imagem, qualidade: int, trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        gravar_jpeg(tmp_path / "x.jpg", imagem, qualidade)
