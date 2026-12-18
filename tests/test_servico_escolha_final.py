"""Testes do serviço da escolha final com dublês (passo 11a, decisão 2).

Sem torch: rodam na job core. O segmentador de brinquedo devolve um mapa fixo
por foto e candidato; o cache é um dicionário; as contagens servem para
provar que uma foto guardada não é refeita e que a rede de um candidato só é
montada se faltar alguma foto dele.
"""

import numpy as np
import pytest

from concrete_crack.domain.candidatos import Candidato
from concrete_crack.services.escolha_final import medir_finalistas

LIMIARES = (0.25, 0.5, 0.75)
CANDIDATOS = (Candidato(4, 0.7, 0.45), Candidato(2, 0.6, 0.45))


def gabarito() -> np.ndarray:
    mascara = np.zeros((9, 9), dtype=bool)
    mascara[1:8, 4] = True
    return mascara


class Segmentador:
    def __init__(self, valor_risco: float) -> None:
        self.valor_risco = valor_risco

    def mapear(self, imagem: np.ndarray) -> np.ndarray:
        mapa = np.zeros(imagem.shape[:2])
        mapa[1:8, 4] = 0.9
        mapa[1:8, 1] = self.valor_risco
        return mapa


class Fabrica:
    """Época 4: risco a 0,3 (só o limiar 0,25 o vê); época 2: risco a 0,6."""

    def __init__(self) -> None:
        self.montados: list[int] = []

    def segmentador(self, candidato: Candidato) -> Segmentador:
        self.montados.append(candidato.epoca)
        return Segmentador(0.3 if candidato.epoca == 4 else 0.6)


class Cache:
    def __init__(self) -> None:
        self.dados: dict = {}

    def ler(self, epoca, foto):
        return self.dados.get((epoca, foto))

    def gravar(self, epoca, foto, avaliadas) -> None:
        self.dados[(epoca, foto)] = avaliadas


class Fotos:
    def __init__(self, nomes) -> None:
        self.carregadas: list[str] = []
        self.itens = [(nome, self._carregador(nome)) for nome in nomes]

    def _carregador(self, nome):
        def carregar():
            self.carregadas.append(nome)
            return np.zeros((9, 9, 3), dtype=np.uint8), gabarito()

        return carregar


def medir(fabrica, cache, fotos, progresso=None):
    return medir_finalistas(
        CANDIDATOS, fotos.itens, fabrica, cache, LIMIARES, "zhang", progresso
    )


def test_primeira_execucao_mede_tudo_e_guarda() -> None:
    fabrica, cache, fotos = Fabrica(), Cache(), Fotos(["a", "b"])
    medidas = medir(fabrica, cache, fotos)
    assert fabrica.montados == [4, 2]
    assert fotos.carregadas == ["a", "b", "a", "b"]
    assert set(cache.dados) == {(4, "a"), (4, "b"), (2, "a"), (2, "b")}
    epoca_4, epoca_2 = medidas
    assert epoca_4.cldice_por_limiar[0] == pytest.approx(2 / 3)
    assert epoca_4.limiar == 0.5 and epoca_4.cldice == 1.0
    assert epoca_2.cldice_por_limiar[:2] == pytest.approx((2 / 3, 2 / 3))
    assert epoca_2.limiar == 0.75 and epoca_2.cldice == 1.0


def test_segunda_execucao_so_le_o_cache() -> None:
    cache = Cache()
    primeira = medir(Fabrica(), cache, Fotos(["a", "b"]))
    fabrica, fotos = Fabrica(), Fotos(["a", "b"])
    segunda = medir(fabrica, cache, fotos)
    assert fabrica.montados == []
    assert fotos.carregadas == []
    assert segunda == primeira


def test_cache_pela_metade_refaz_so_o_que_falta() -> None:
    cache = Cache()
    medir(Fabrica(), cache, Fotos(["a", "b"]))
    del cache.dados[(2, "b")]
    fabrica, fotos = Fabrica(), Fotos(["a", "b"])
    medir(fabrica, cache, fotos)
    assert fabrica.montados == [2]
    assert fotos.carregadas == ["b"]


def test_progresso_diz_a_foto_e_a_origem() -> None:
    cache = Cache()
    medir(Fabrica(), cache, Fotos(["a"]))
    chamadas = []
    medir(Fabrica(), cache, Fotos(["a", "b"]), lambda *a: chamadas.append(a))
    assert chamadas == [
        (4, 1, 2, True),
        (4, 2, 2, False),
        (2, 1, 2, True),
        (2, 2, 2, False),
    ]


def test_cache_de_outra_foto_e_recusado() -> None:
    cache = Cache()
    medir(Fabrica(), cache, Fotos(["a", "b"]))
    cache.dados[(4, "b")] = cache.dados[(4, "a")]
    with pytest.raises(ValueError, match="foto b não é desta foto"):
        medir(Fabrica(), cache, Fotos(["a", "b"]))


@pytest.mark.parametrize(
    ("candidatos", "nomes", "trecho"),
    [
        ((), ["a"], "candidatos e de fotos"),
        (CANDIDATOS, [], "candidatos e de fotos"),
        (CANDIDATOS, ["a", "a"], "uma única vez"),
    ],
)
def test_entradas_invalidas_sao_recusadas(candidatos, nomes, trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        medir_finalistas(
            candidatos, Fotos(nomes).itens, Fabrica(), Cache(), LIMIARES, "zhang"
        )
