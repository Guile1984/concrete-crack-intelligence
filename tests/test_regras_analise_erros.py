"""Trava dos valores pré-registrados da 3e (A84, A84a, A84c).

Puros: rodam na job core. Mudar um valor aqui exige uma decisão datada no
NOTES.md, como nas regras do projeto.
"""

import dataclasses

import pytest

from concrete_crack.config.regras_analise_erros import (
    REGRAS_ERROS,
    RegrasAnaliseErros,
)


def test_valores_da_a84() -> None:
    r = REGRAS_ERROS
    assert r.tamanho_grupo == 5
    assert r.seed_amostra_treino == 20261220
    assert r.n_fotos_treino == 69
    assert r.dice_minimo_treino == 0.90
    assert r.fotos_minimas_categoria == 3
    assert r.margem_recall == 0.05
    assert r.seed_ordem_julgamento == 20261221


def test_categorias_da_a84_na_ordem() -> None:
    assert REGRAS_ERROS.categorias == (
        "fissura fina",
        "baixo contraste",
        "trecho interrompido",
        "junto à borda da foto",
        "junta, aresta ou borda de forma",
        "mancha, umidade ou eflorescência",
        "textura, agregado ou poro",
        "sombra ou iluminação",
        "possível erro do gabarito",
        "previsão mais larga",
        "previsão mais fina",
        "sem erro relevante",
        "outro",
    )


def test_regras_sao_imutaveis() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        REGRAS_ERROS.tamanho_grupo = 6  # type: ignore[misc]


@pytest.mark.parametrize(
    ("campos", "trecho"),
    [
        ({"fotos_minimas_categoria": 6}, "caber num grupo"),
        ({"fotos_minimas_categoria": 0}, "caber num grupo"),
        ({"dice_minimo_treino": 1.0}, "em \\(0, 1\\)"),
        ({"margem_recall": 0.0}, "em \\(0, 1\\)"),
        ({"categorias_outras": ("fissura fina",)}, "repetir"),
    ],
)
def test_valores_incoerentes_sao_recusados(campos: dict, trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        RegrasAnaliseErros(**campos)
