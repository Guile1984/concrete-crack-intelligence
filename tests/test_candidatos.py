"""Testes dos candidatos a checkpoint e da escolha final (A77, itens 3 e 4).

Funções puras: rodam na job core, sem torch. O treino ilustrativo tem seis
épocas, com Dice 0,60, 0,70, 0,65, 0,72, 0,65 e 0,71; a época 5 empata com a
3, que é a terceira do top quando ela chega.
"""

import math
import random

import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.candidatos import (
    Candidato,
    Finalista,
    atualizar_candidatos,
    escolher_final,
)

N = REGRAS.n_candidatos_checkpoint
DICES = (0.60, 0.70, 0.65, 0.72, 0.65, 0.71)


def candidato(epoca: int, dice: float) -> Candidato:
    return Candidato(epoca=epoca, dice=dice, limiar=0.45)


def treinar(dices, n: int = N):
    """Oferece as épocas em ordem e devolve cada atualização."""
    top: tuple[Candidato, ...] = ()
    passos = []
    for epoca, dice in enumerate(dices, start=1):
        passo = atualizar_candidatos(top, candidato(epoca, dice), n)
        top = passo.candidatos
        passos.append(passo)
    return passos


def epocas(candidatos) -> list[int]:
    return [c.epoca for c in candidatos]


def test_regras_guardam_tres_candidatos() -> None:
    assert N == 3


def test_tres_primeiras_epocas_entram_em_ordem_de_dice() -> None:
    passos = treinar(DICES[:3])
    assert all(p.entrou and p.saiu is None for p in passos)
    assert epocas(passos[-1].candidatos) == [2, 3, 1]


def test_epoca_melhor_entra_e_a_pior_sai() -> None:
    passo = treinar(DICES[:4])[-1]
    assert passo.entrou
    assert passo.saiu == candidato(1, 0.60)
    assert epocas(passo.candidatos) == [4, 2, 3]


def test_empate_com_o_terceiro_mantem_a_epoca_mais_cedo() -> None:
    passo = treinar(DICES[:5])[-1]
    assert not passo.entrou
    assert passo.saiu is None
    assert epocas(passo.candidatos) == [4, 2, 3]


def test_treino_ilustrativo_termina_com_o_top_esperado() -> None:
    passo = treinar(DICES)[-1]
    assert passo.entrou
    assert passo.saiu == candidato(3, 0.65)
    assert epocas(passo.candidatos) == [4, 6, 2]


def test_empate_dentro_do_top_poe_a_epoca_mais_cedo_na_frente() -> None:
    passo = treinar((0.70, 0.80, 0.70))[-1]
    assert epocas(passo.candidatos) == [2, 1, 3]


@pytest.mark.parametrize("semente", range(20))
def test_top_incremental_e_o_mesmo_de_ordenar_tudo_no_fim(semente: int) -> None:
    """30 épocas com Dice de duas casas, para forçar empates."""
    gerador = random.Random(semente)
    dices = [round(gerador.uniform(0.5, 0.8), 2) for _ in range(30)]
    todos = [candidato(e, d) for e, d in enumerate(dices, start=1)]
    esperado = sorted(todos, key=lambda c: (-c.dice, c.epoca))[:N]
    assert list(treinar(dices)[-1].candidatos) == esperado


def test_cada_epoca_que_sai_tinha_entrado_antes() -> None:
    entraram: set[int] = set()
    for passo in treinar(DICES):
        if passo.saiu is not None:
            assert passo.saiu.epoca in entraram
        entraram |= set(epocas(passo.candidatos))


@pytest.mark.parametrize(
    ("top", "novo", "n", "trecho"),
    [
        ((), candidato(1, 0.5), 0, "positivo"),
        ((candidato(1, 0.5), candidato(2, 0.6)), candidato(3, 0.7), 1, "mais"),
        ((), candidato(0, 0.5), 3, "a partir de 1"),
        ((candidato(2, 0.5),), candidato(2, 0.6), 3, "posterior"),
        ((candidato(3, 0.5),), candidato(2, 0.6), 3, "posterior"),
        ((), candidato(1, 1.5), 3, "Dice"),
        ((), candidato(1, math.nan), 3, "Dice"),
        ((), Candidato(epoca=1, dice=0.5, limiar=1.0), 3, "limiar"),
    ],
)
def test_entradas_invalidas_sao_recusadas(top, novo, n: int, trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        atualizar_candidatos(top, novo, n)


def finalistas(*trios) -> list[Finalista]:
    return [Finalista(candidato(e, d), cl) for e, d, cl in trios]


def test_vence_o_maior_cldice_e_a_ordem_diferente_vai_ao_registro() -> None:
    escolha = escolher_final(
        finalistas((4, 0.72, 0.61), (6, 0.71, 0.64), (2, 0.70, 0.62))
    )
    assert escolha.vencedor.candidato.epoca == 6
    assert escolha.ordem_cldice == (6, 2, 4)
    assert escolha.ordem_dice == (4, 6, 2)
    assert escolha.ordem_difere


def test_empate_no_cldice_vence_o_maior_dice() -> None:
    escolha = escolher_final(
        finalistas((6, 0.71, 0.64), (4, 0.72, 0.64), (2, 0.70, 0.60))
    )
    assert escolha.vencedor.candidato.epoca == 4
    assert escolha.ordem_cldice == (4, 6, 2)
    assert not escolha.ordem_difere


def test_empate_no_cldice_e_no_dice_vence_a_epoca_mais_cedo() -> None:
    escolha = escolher_final(finalistas((5, 0.65, 0.60), (3, 0.65, 0.60)))
    assert escolha.vencedor.candidato.epoca == 3
    assert escolha.ordem_dice == (3, 5)
    assert not escolha.ordem_difere


@pytest.mark.parametrize(
    ("lista", "trecho"),
    [
        ([], "pelo menos um"),
        (finalistas((4, 0.72, 0.6), (4, 0.70, 0.5)), "épocas diferentes"),
        (finalistas((4, 0.72, -0.1)), "clDice"),
    ],
)
def test_finalistas_invalidos_sao_recusados(lista, trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        escolher_final(lista)
