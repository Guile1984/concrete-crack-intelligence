"""Testes da leitura antecipada em paralelo (passo 10p, decisões 1 e 3).

Sem torch: rodam na job core. As funções de teste dormem tempos que fazem as
threads terminarem fora de ordem, para provar que a entrega segue a ordem
dos itens. O treino com dublês do ``test_servico_treino`` tem de entregar ao
executor os mesmos lotes, byte a byte e na mesma ordem, com o antecipador
sequencial e com o em threads.
"""

import hashlib
import threading
import time

import numpy as np
import pytest

from concrete_crack.infrastructure.antecipador import AntecipadorThreads
from concrete_crack.services.treino import (
    AntecipadorSequencial,
    PortasTreino,
    treinar,
)
from test_servico_treino import (
    AMBIENTE,
    COM,
    VAZIOS,
    Armazem,
    Diario,
    Executor,
    Gravador,
    Leitor,
    Segmentador,
    configuracao,
    fotos,
    registro_planejado,
)


def lento_no_inicio(item: int) -> int:
    time.sleep(0.02 * (5 - item) if item < 5 else 0)
    return item * 10


def test_resultados_saem_na_ordem_dos_itens() -> None:
    antecipador = AntecipadorThreads(leitores=4)
    assert list(antecipador.mapear(lento_no_inicio, range(8))) == [
        x * 10 for x in range(8)
    ]


def test_sequencial_e_threads_dao_o_mesmo() -> None:
    sequencial = list(AntecipadorSequencial().mapear(lento_no_inicio, range(8)))
    paralelo = list(AntecipadorThreads(3).mapear(lento_no_inicio, range(8)))
    assert sequencial == paralelo


def test_nunca_passa_dos_adiantados() -> None:
    trava = threading.Lock()
    encomendados = {"agora": 0, "maximo": 0}

    def contar(item: int) -> int:
        with trava:
            encomendados["agora"] += 1
            encomendados["maximo"] = max(encomendados["maximo"], encomendados["agora"])
        time.sleep(0.005)
        return item

    antecipador = AntecipadorThreads(leitores=2, adiantados=3)
    for _ in antecipador.mapear(contar, range(20)):
        with trava:
            encomendados["agora"] -= 1
    assert encomendados["maximo"] <= 3


def test_erro_aparece_no_item_certo() -> None:
    def falha_no_3(item: int) -> int:
        if item == 3:
            raise OSError("tile 3 ilegível")
        return item

    recebidos = []
    with pytest.raises(OSError, match="tile 3"):
        for resultado in AntecipadorThreads(2).mapear(falha_no_3, range(10)):
            recebidos.append(resultado)
    assert recebidos == [0, 1, 2]


def test_parar_no_meio_nao_trava() -> None:
    feitos = []

    def registrar(item: int) -> int:
        feitos.append(item)
        return item

    for resultado in AntecipadorThreads(2, adiantados=2).mapear(registrar, range(100)):
        if resultado == 1:
            break
    assert len(feitos) <= 4


@pytest.mark.parametrize(("leitores", "adiantados"), [(0, None), (2, 0)])
def test_paralelismo_invalido_e_recusado(leitores, adiantados) -> None:
    with pytest.raises(ValueError, match="pelo menos 1"):
        AntecipadorThreads(leitores, adiantados)


class LeitorPorId(Leitor):
    """Cada tile tem um valor tirado do próprio id, e os lotes demoram desiguais."""

    def ler_lote(self, ids):
        time.sleep(0.004 * (sum(map(ord, ids[0])) % 3))
        return [
            (
                np.full((4, 4, 3), sum(map(ord, i)) % 200, dtype=np.uint8),
                np.eye(4, dtype=bool),
            )
            for i in ids
        ]


class ExecutorQueAnota(Executor):
    """Anota a impressão digital de cada lote que recebe, na ordem."""

    def __init__(self, diario) -> None:
        super().__init__(diario)
        self.impressoes: list[str] = []

    def treinar(self, imagens, mascaras, passo):
        self.impressoes.append(
            hashlib.sha256(imagens.tobytes() + mascaras.tobytes()).hexdigest()
        )
        return super().treinar(imagens, mascaras, passo)


def treinar_com(antecipador):
    diario = Diario()
    armazem, gravador = Armazem(diario), Gravador(diario)
    executor = ExecutorQueAnota(diario)
    resultado = treinar(
        registro_planejado(),
        AMBIENTE,
        configuracao(),
        COM,
        VAZIOS,
        PortasTreino(
            executor=executor,
            leitor=LeitorPorId(),
            segmentador=Segmentador(executor),
            fotos=fotos(),
            armazem=armazem,
            gravador=gravador,
            relogio=lambda: 0.0,
            agora=lambda: "2026-12-18T08:00:00-03:00",
            antecipador=antecipador,
        ),
    )
    return executor.impressoes, resultado, armazem


def test_treino_com_threads_recebe_os_mesmos_lotes_na_mesma_ordem() -> None:
    impressoes, resultado, armazem = treinar_com(AntecipadorSequencial())
    impressoes_p, resultado_p, armazem_p = treinar_com(AntecipadorThreads(3))
    assert len(impressoes) == 6 and len(set(impressoes)) == 6
    assert impressoes_p == impressoes
    assert resultado_p.registro.andamento.epocas == resultado.registro.andamento.epocas
    assert (armazem_p.last, armazem_p.candidatos) == (armazem.last, armazem.candidatos)
