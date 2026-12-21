"""Testes do registro do julgamento por categorias e da leitura (A84, A84c).

Puros: rodam na job core. As categorias de brinquedo são 5, com as duas de
controle; a leitura usa uma seleção de 6 fotos, com os grupos de menor recall
e de menor precisão, e contas de recall conferidas à mão.
"""

import pytest

from concrete_crack.domain.amostragem import embaralhar_por_hash
from concrete_crack.domain.analise_erros import (
    MENOR_PRECISAO,
    MENOR_RECALL,
    PIORES_CLDICE,
    FotoSelecionada,
    LinhaFoto,
    ler_erros,
)
from concrete_crack.domain.registro_categorias import (
    OUTRO,
    SEM_ERRO_RELEVANTE,
    RegistroCategorias,
)

VALIDAS = ("fina", "contraste", "junta", SEM_ERRO_RELEVANTE, OUTRO)
SHA = "a" * 64
HORA = "2026-12-21T18:00:00-03:00"


def registro(ordem=("x", "y", "z")) -> RegistroCategorias:
    return RegistroCategorias(SHA, VALIDAS, tuple(ordem))


def test_embaralhar_por_hash_nao_depende_da_ordem_de_entrada() -> None:
    nomes = ["rgb/001.jpg", "rgb/019.jpg", "rgb/217.jpg", "rgb/479.JPG"]
    ordem = embaralhar_por_hash(nomes, 20261221)
    assert sorted(ordem) == sorted(nomes)
    assert embaralhar_por_hash(list(reversed(nomes)), 20261221) == ordem
    assert embaralhar_por_hash(nomes, 1) != ordem or len(nomes) < 2


def test_embaralhar_recusa_repetidos() -> None:
    with pytest.raises(ValueError, match="repetidos"):
        embaralhar_por_hash(["a", "a"], 1)


def test_julgar_guarda_na_ordem_da_lista_e_segue_a_ordem_cega() -> None:
    r = registro().julgar("x", ("junta", "fina"), HORA)
    assert r.categorias_de("x") == ("fina", "junta")
    assert r.proxima == "y" and r.pendentes == ("y", "z")
    assert not r.completo


@pytest.mark.parametrize(
    ("categorias", "observacao", "trecho"),
    [
        ((), "", "pelo menos uma"),
        (("fina", "fina"), "", "repetir"),
        (("rachadura",), "", "fora da lista"),
        ((SEM_ERRO_RELEVANTE, "fina"), "", "não se combina"),
        ((OUTRO,), "  ", "exige uma observação"),
    ],
)
def test_respostas_invalidas_sao_recusadas(categorias, observacao, trecho) -> None:
    with pytest.raises(ValueError, match=trecho):
        registro().julgar("x", categorias, HORA, observacao)


def test_outro_com_observacao_e_aceito() -> None:
    r = registro().julgar("x", (OUTRO,), HORA, "reflexo de água")
    assert r.julgamentos[0].observacao == "reflexo de água"


def test_foto_fora_da_selecao_ou_ja_julgada_e_recusada() -> None:
    r = registro().julgar("x", ("fina",), HORA)
    with pytest.raises(ValueError, match="não está na seleção"):
        r.julgar("w", ("fina",), HORA)
    with pytest.raises(ValueError, match="use uma correção"):
        r.julgar("x", ("junta",), HORA)


def test_corrigir_guarda_a_resposta_anterior() -> None:
    r = registro().julgar("x", ("fina",), HORA).corrigir("x", ("junta",), "revi", HORA)
    assert r.categorias_de("x") == ("junta",)
    assert r.correcoes[0].de == ("fina",) and r.correcoes[0].para == ("junta",)


def test_corrigir_sem_motivo_ou_sem_mudanca_e_recusado() -> None:
    r = registro().julgar("x", ("fina",), HORA)
    with pytest.raises(ValueError, match="motivo"):
        r.corrigir("x", ("junta",), " ", HORA)
    with pytest.raises(ValueError, match="mudar"):
        r.corrigir("x", ("fina",), "nada", HORA)
    with pytest.raises(ValueError, match="ainda não foi julgada"):
        r.corrigir("y", ("fina",), "revi", HORA)


def test_registro_incoerente_e_recusado() -> None:
    with pytest.raises(ValueError, match="sha256"):
        RegistroCategorias("x", VALIDAS, ("a",))
    with pytest.raises(ValueError, match="controle"):
        RegistroCategorias(SHA, ("fina",), ("a",))
    with pytest.raises(ValueError, match="sem repetição"):
        RegistroCategorias(SHA, VALIDAS, ("a", "a"))


def selecionada(foto: str, *grupos: str) -> FotoSelecionada:
    return FotoSelecionada(foto, tuple(grupos))


SELECAO = [
    selecionada("a", MENOR_RECALL),
    selecionada("b", MENOR_RECALL),
    selecionada("c", MENOR_RECALL, MENOR_PRECISAO),
    selecionada("d", MENOR_PRECISAO),
    selecionada("e", MENOR_PRECISAO),
    selecionada("f", PIORES_CLDICE),
]
# recall: a 0,4; b 0,5; c None (0 no grupo, fora da média geral); d, e, f, g 0,9;
# geral = (0,4 + 0,5 + 0,9 × 4) / 6 = 0,75; grupo = (0,4 + 0,5 + 0) / 3 = 0,30
RECALL = {"a": 0.4, "b": 0.5, "c": None, "d": 0.9, "e": 0.9, "f": 0.9, "g": 0.9}
LINHAS = [LinhaFoto(f, 0.9, r, 0.9, 0.9) for f, r in RECALL.items()]


def ler(categorias_de, subajuste=False, minimo=2):
    return ler_erros(
        SELECAO,
        categorias_de,
        LINHAS,
        subajuste,
        VALIDAS,
        "fina",
        ("junta",),
        "contraste",
        minimo,
        0.05,
    )


def test_leitura_com_fissura_fina_sistematica() -> None:
    categorias = {
        "a": ("fina",),
        "b": ("fina",),
        "c": ("junta",),
        "d": ("junta",),
        "e": (SEM_ERRO_RELEVANTE,),
        "f": ("contraste",),
    }
    leitura = ler(categorias)
    assert leitura.fina_no_menor_recall == 2
    assert leitura.recall_grupo == pytest.approx((0.4 + 0.5 + 0.0) / 3)
    assert leitura.recall_geral == pytest.approx((0.4 + 0.5 + 0.9 * 4) / 6)
    assert leitura.peso_classe_entra
    assert leitura.achados_fp == ("junta",)
    assert leitura.contagem["fina"] == 2 and leitura.contagem[SEM_ERRO_RELEVANTE] == 1
    assert leitura.erro_do_gabarito == 1
    assert not leitura.resnet34_entra


def test_leitura_sem_fina_sistematica_e_com_subajuste() -> None:
    categorias = {f.foto: (SEM_ERRO_RELEVANTE,) for f in SELECAO}
    leitura = ler(categorias, subajuste=True)
    assert leitura.fina_no_menor_recall == 0
    assert not leitura.peso_classe_entra
    assert leitura.resnet34_entra
    assert leitura.achados_fp == ()


def test_leitura_com_foto_sem_julgamento_e_recusada() -> None:
    with pytest.raises(ValueError, match="sem julgamento: f"):
        ler({f.foto: ("fina",) for f in SELECAO[:-1]})
