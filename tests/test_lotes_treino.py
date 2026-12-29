"""Testes dos lotes de uma época do treino (A72), sem torch e sem disco."""

import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.lotes_treino import lotes_da_epoca
from concrete_crack.domain.sementes import gerador_por_coordenada

LOTES = dict(REGRAS.propositos_semente)["lotes"]
FISSURA = [f"f{i:02d}" for i in range(9)]
VAZIOS = [f"v{i:02d}" for i in range(25)]


def lotes(epoca: int = 1, tamanho_lote: int = 4, seed: int = 7):
    return lotes_da_epoca(
        FISSURA,
        VAZIOS,
        REGRAS.razao_vazios_por_fissura,
        tamanho_lote,
        seed,
        epoca,
        LOTES,
    )


def test_todo_tile_com_fissura_entra_uma_vez_por_epoca() -> None:
    usados = [tile for lote in lotes() for tile in lote if tile.startswith("f")]
    assert sorted(usados) == FISSURA


def test_vazios_sorteados_sem_repeticao_na_razao_pre_registrada() -> None:
    usados = [tile for lote in lotes() for tile in lote if tile.startswith("v")]
    assert len(usados) == len(set(usados)) == 9
    assert set(usados) <= set(VAZIOS)


def test_cada_lote_e_meio_a_meio_e_o_ultimo_e_menor() -> None:
    formatos = [
        (sum(t.startswith("f") for t in lote), sum(t.startswith("v") for t in lote))
        for lote in lotes()
    ]
    assert formatos == [(2, 2), (2, 2), (2, 2), (2, 2), (1, 1)]


def test_mesma_seed_e_epoca_dao_os_mesmos_lotes() -> None:
    assert lotes(epoca=3) == lotes(epoca=3)


def test_outra_epoca_sorteia_outros_vazios() -> None:
    vazios = [
        {t for lote in lotes(epoca=e) for t in lote if t.startswith("v")}
        for e in (1, 2)
    ]
    assert vazios[0] != vazios[1]


def test_resultado_nao_depende_da_ordem_de_entrada() -> None:
    invertidos = lotes_da_epoca(
        FISSURA[::-1], VAZIOS[::-1], REGRAS.razao_vazios_por_fissura, 4, 7, 1, LOTES
    )
    assert invertidos == lotes()


def test_lotes_do_treino_real_com_lote_de_8() -> None:
    fissura = [f"f{i}" for i in range(4223)]
    vazios = [f"v{i}" for i in range(10955)]
    resultado = lotes_da_epoca(
        fissura, vazios, REGRAS.razao_vazios_por_fissura, 8, 123, 1, LOTES
    )
    assert len(resultado) == 1056
    assert sum(len(lote) for lote in resultado) == 8446
    assert len(resultado[-1]) == 6


@pytest.mark.parametrize(
    ("com_fissura", "vazios", "tamanho_lote", "trecho"),
    [
        ([], VAZIOS, 4, "precisa de tiles"),
        (FISSURA, [], 4, "precisa de tiles"),
        (["f00", "f00"], VAZIOS, 4, "repetir"),
        (FISSURA, ["f00", *VAZIOS], 4, "duas listas"),
        (FISSURA, VAZIOS, 3, "não se divide"),
        (FISSURA, VAZIOS[:5], 4, "Faltam vazios"),
    ],
)
def test_entradas_invalidas_sao_recusadas(
    com_fissura: list[str], vazios: list[str], tamanho_lote: int, trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        lotes_da_epoca(
            com_fissura,
            vazios,
            REGRAS.razao_vazios_por_fissura,
            tamanho_lote,
            7,
            1,
            LOTES,
        )


@pytest.mark.parametrize("epoca", [0, -1])
def test_epoca_antes_da_primeira_e_recusada(epoca: int) -> None:
    with pytest.raises(ValueError, match=f"é a 1, e não a {epoca}"):
        lotes(epoca=epoca)


def test_sorteio_usa_a_coordenada_seed_epoca_e_proposito() -> None:
    ordem = gerador_por_coordenada(7, LOTES, 3).permutation(len(FISSURA))
    assert lotes(epoca=3)[0][:2] == tuple(FISSURA[j] for j in ordem[:2])
