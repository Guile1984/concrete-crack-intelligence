"""As regras da 3e com exemplos em que a regra errada dá outra resposta (A89).

A revisão da Sprint 3 trocou 8 regras do código, uma por vez, e os testes
passaram: nos exemplos de 2 fotos, a resposta certa e a errada coincidiam.
Aqui a regra do peso tem as 4 combinações das duas condições, e as outras
partem da seleção real, com 20 fotos e grupos de 5. Sem torch: job core.
"""

import json
import shutil
from pathlib import Path

import pytest

from concrete_crack.config.caminhos import caminho_split
from concrete_crack.config.regras_analise_erros import REGRAS_ERROS
from concrete_crack.domain.analise_erros import (
    MENOR_RECALL,
    FotoSelecionada,
    LinhaFoto,
    ler_erros,
)
from concrete_crack.infrastructure.registro_categorias_json import (
    gravar_registro_categorias,
)
from concrete_crack.infrastructure.registro_divisao_json import (
    carregar_registro_divisao,
)
from concrete_crack.presentation import analise_erros as ae
from test_analise_erros_paineis import fotos_do_treino, raiz_com_selecao
from test_treino_ler_s1 import Fabrica

RAIZ = Path(__file__).resolve().parents[1]
HORA = "2026-12-25T19:30:00-03:00"
FINA = "fissura fina"
GABARITO = "possível erro do gabarito"
MANCHA = "mancha, umidade ou eflorescência"


@pytest.mark.parametrize(
    ("recall_do_grupo", "fotos_com_fina", "entra"),
    [(0.5, 3, True), (0.5, 2, False), (0.9, 3, False), (0.9, 2, False)],
)
def test_peso_da_classe_exige_as_duas_condicoes(
    recall_do_grupo: float, fotos_com_fina: int, entra: bool
) -> None:
    """5 fotos no grupo e 5 fora, com recall 0,9: o geral é 0,7 ou 0,9."""
    grupo = [f"g{i}" for i in range(5)]
    linhas = [LinhaFoto(f, 0.9, recall_do_grupo, 0.9, 0.9) for f in grupo]
    linhas += [LinhaFoto(f"x{i}", 0.9, 0.9, 0.9, 0.9) for i in range(5)]
    leitura = ler_erros(
        [FotoSelecionada(f, (MENOR_RECALL,)) for f in grupo],
        {f: (FINA,) if i < fotos_com_fina else () for i, f in enumerate(grupo)},
        linhas,
        False,
        REGRAS_ERROS.categorias,
        FINA,
        (),
        GABARITO,
        REGRAS_ERROS.fotos_minimas_categoria,
        REGRAS_ERROS.margem_recall,
    )
    assert leitura.fina_no_menor_recall == fotos_com_fina
    assert leitura.peso_classe_entra is entra


def raiz_julgada(tmp_path: Path, categorias: tuple[str, ...]) -> Path:
    """Os arquivos reais da 3e, com as 20 fotos julgadas todas iguais."""
    shutil.copytree(RAIZ / "reports" / "s1_erros", tmp_path / "reports" / "s1_erros")
    caminho = ae.caminho_julgamento(tmp_path)
    caminho.unlink()
    registro = ae.registro_do_julgamento(tmp_path)
    for foto in registro.ordem:
        registro = registro.julgar(foto, categorias, HORA)
    gravar_registro_categorias(registro, caminho)
    return tmp_path


@pytest.mark.parametrize("subajuste", [True, False])
def test_resnet34_segue_o_teste_de_subajuste(tmp_path: Path, subajuste: bool) -> None:
    raiz = raiz_julgada(tmp_path, ("sem erro relevante",))
    caminho = ae.caminho_subajuste(raiz)
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    dados["subajuste"] = subajuste
    caminho.write_text(json.dumps(dados), encoding="utf-8")
    assert ae.leitura_do_julgamento(raiz).resnet34_entra is subajuste


def test_erro_do_gabarito_e_contado_a_parte_e_nao_vira_achado(tmp_path: Path) -> None:
    raiz = raiz_julgada(tmp_path, (MANCHA, GABARITO))
    leitura = ae.leitura_do_julgamento(raiz)
    assert leitura.achados_fp == (MANCHA,)
    assert leitura.erro_do_gabarito == 20


def test_fina_nas_20_fotos_reais_faria_o_peso_entrar(tmp_path: Path) -> None:
    """No S1 real, a condição do recall vale; faltou a das categorias (A85)."""
    leitura = ae.leitura_do_julgamento(raiz_julgada(tmp_path, (FINA,)))
    assert leitura.fina_no_menor_recall == 5
    assert leitura.peso_classe_entra


def test_subajuste_pede_as_fotos_do_treino(tmp_path: Path, monkeypatch) -> None:
    """A validação também tem 69 fotos: medir nela rodaria sem erro."""
    raiz = raiz_com_selecao(tmp_path)
    destino = caminho_split(raiz)
    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(caminho_split(RAIZ), destino)
    pedidas: list[str] = []

    def fotos_falsas(_raiz: Path, nomes) -> list:
        pedidas.extend(nomes)
        return fotos_do_treino()

    monkeypatch.setattr(ae, "fotos_para_medir", fotos_falsas)
    ae.medir_subajuste(raiz, fabrica=Fabrica())
    divisao = carregar_registro_divisao(destino).divisao
    assert len(pedidas) == REGRAS_ERROS.n_fotos_treino
    assert set(pedidas) <= set(divisao.treino)


def test_cada_categoria_no_seu_grupo() -> None:
    """A lista inteira não basta: o grupo decide o que pode virar achado."""
    r = REGRAS_ERROS
    assert r.categorias_fn == (
        FINA,
        "baixo contraste",
        "trecho interrompido",
        "junto à borda da foto",
    )
    assert r.categorias_fp == (
        "junta, aresta ou borda de forma",
        MANCHA,
        "textura, agregado ou poro",
        "sombra ou iluminação",
        GABARITO,
    )
    assert r.categorias_largura == ("previsão mais larga", "previsão mais fina")
    assert r.categorias_outras == ("sem erro relevante", "outro")
