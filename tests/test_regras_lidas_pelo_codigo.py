"""Todo campo das regras é lido pelo código ou está numa lista com o motivo (A94).

Sem torch: rodam na job core. Um campo que entra no hash e no registro, e que
o código não lê, faria o registro descrever um treino que não aconteceu. O
teste percorre a árvore sintática de ``src/``, fora de ``config/``, e conta
como leitura só o acesso a um objeto de regras (``REGRAS.campo``,
``regras.campo``): um módulo ou um atributo de outro objeto com o mesmo nome
não conta. Ele garante que alguém lê o campo, e não que o use certo.
"""

import ast
import dataclasses
from pathlib import Path

import pytest

from concrete_crack.config.regras import REGRAS

RAIZ = Path(__file__).resolve().parents[1] / "src" / "concrete_crack"
OBJETOS_DE_REGRAS = {"REGRAS", "REGRAS_V1", "regras", "_regras"}

# Campo não lido -> um valor diferente, que as próprias regras recusam.
RECUSADOS: dict[str, object] = {
    "metrica_candidatos_checkpoint": "cldice",
    "metrica_escolha_checkpoint": "dice",
    "lotes_estratificados": False,
    "tamanho_minimo_selecao_s1": 100,
    "encoder_unet": "resnet34",
    "agregacao_dice": "tile",
    "otimizador": "sgd",
    "programacao_taxa": "constante",
    # O plano o lê da cópia das regras, e não do objeto (A105).
    "escalas_treino": (1,),
    # Conferidos contra outro campo, que o código lê.
    "fator_reducao_unet": 16,
    "n_seeds_por_configuracao": 2,
    "teto_custo_usd": 10.0,
    "preco_100_unidades_usd": 20.0,
}

# Campo não lido -> por que ele pode mudar sem ser recusado.
SEM_CODIGO: dict[str, str] = {
    "metrica_decisao": "o código da comparação no teste é da Sprint 4e",
    "avaliacoes_teste_por_conjunto": "o selo do teste nasce antes da Sprint 4e",
    "unidades_bootstrap": "o bootstrap da comparação é da Sprint 4e",
    "limiares_rede": "a leitura dos vencedores na grade nova é da Sprint 4b",
    "tamanhos_minimos_rede": "a limpeza da rede é da Sprint 4d",
    "regra_mascara_reduzida": "o treino na escala reduzida é da Sprint 4b",
    "perda_maxima_dice": "a decisão da resolução é da Sprint 4b",
    "tolerancia_f1": "o cálculo nasce antes da leitura da 4b (A103)",
    "minimo_pixels_tile": "o cálculo nasce antes da leitura da 4b (A103)",
    "proporcao_relevante_mascaras": "calibrou a inspeção das máscaras, encerrada",
    "epocas_sonda": "a sonda está encerrada; o limite foi digitado no comando",
}


def campos_lidos(codigo: str) -> set[str]:
    """Os atributos lidos de um objeto de regras num trecho de código."""
    lidos = set()
    for no in ast.walk(ast.parse(codigo)):
        if not isinstance(no, ast.Attribute):
            continue
        dono = no.value
        nome = (
            dono.id
            if isinstance(dono, ast.Name)
            else dono.attr
            if isinstance(dono, ast.Attribute)
            else None
        )
        if nome in OBJETOS_DE_REGRAS:
            lidos.add(no.attr)
    return lidos


def campos_nao_lidos() -> set[str]:
    lidos: set[str] = set()
    for arquivo in RAIZ.rglob("*.py"):
        if arquivo.relative_to(RAIZ).parts[0] != "config":
            lidos |= campos_lidos(arquivo.read_text(encoding="utf-8"))
    return {campo.name for campo in dataclasses.fields(REGRAS)} - lidos


def test_todo_campo_e_lido_ou_esta_na_lista_com_o_motivo() -> None:
    assert not set(RECUSADOS) & set(SEM_CODIGO)
    assert all(motivo.strip() for motivo in SEM_CODIGO.values())
    nao_lidos = campos_nao_lidos()
    listados = set(RECUSADOS) | set(SEM_CODIGO)
    assert not nao_lidos - listados, "campos que o código não lê e ninguém explicou"
    assert not listados - nao_lidos, "campos da lista que o código já lê"


@pytest.mark.parametrize(("campo", "valor"), RECUSADOS.items())
def test_valor_que_o_codigo_nao_segue_e_recusado(campo: str, valor: object) -> None:
    assert getattr(REGRAS, campo) != valor
    with pytest.raises(ValueError):
        dataclasses.replace(REGRAS, **{campo: valor})


@pytest.mark.parametrize(
    ("campo", "valor"),
    [
        ("metrica_candidatos_checkpoint", "cldice"),
        ("metrica_escolha_checkpoint", "dice"),
        ("lotes_estratificados", False),
        ("lotes_estratificados", 1),
        ("tamanho_minimo_selecao_s1", 100),
    ],
)
def test_recusa_diz_o_campo_e_o_que_o_codigo_faz(campo: str, valor: object) -> None:
    trecho = rf"^{campo} = {valor!r} não está implementado; só vale .*\(A7[27]\)"
    with pytest.raises(ValueError, match=trecho):
        dataclasses.replace(REGRAS, **{campo: valor})


def test_so_conta_a_leitura_de_um_objeto_de_regras() -> None:
    codigo = (
        "from ..domain.programacao_taxa import taxa\n"
        "a = REGRAS.n_epocas + regras.tamanho_lote + self._regras.peso_bce\n"
        "b = config.copias_last + x.programacao_taxa\n"
        "c = 'REGRAS.otimizador'  # REGRAS.betas_adam\n"
    )
    assert campos_lidos(codigo) == {"n_epocas", "tamanho_lote", "peso_bce"}
