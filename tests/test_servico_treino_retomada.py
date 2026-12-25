"""Testes da retomada do serviço de treino (A88; revisão da Sprint 3).

O treino de brinquedo tem 5 épocas com o Dice sempre crescente: a partir da
época 4, cada época nova tira uma antiga do top 3. É o caso que os testes de 3
épocas não cobriam: ali nenhum candidato sai do top. O ``DiscoFiel`` imita o
``GuardaCheckpoints``: guarda as últimas cópias do ``last`` e recusa retomar
se faltar um candidato do top dele.
"""

import dataclasses

import numpy as np
import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain import registro_execucao as rx
from concrete_crack.domain.cabecalho_execucao import RegistroExecucao
from concrete_crack.domain.identidade_execucao import hash_das_regras
from concrete_crack.domain.lotes_treino import lotes_da_epoca
from concrete_crack.ports.treino import Retomada
from concrete_crack.services.treino import COMPLETO, treinar
from test_servico_treino import (
    AMBIENTE,
    COM,
    LOTE,
    PASSOS_POR_EPOCA,
    VAZIOS,
    Diario,
    Gravador,
    Leitor,
    Segmentador,
    configuracao,
    portas,
    registro_planejado,
)

EPOCAS = 5


class SegmentadorCrescente(Segmentador):
    """Acerta mais da fissura a cada época: 50%, 60%, ..., 90%."""

    def mapear(self, imagem):
        epoca = self.executor.passos[-1] // PASSOS_POR_EPOCA + 1
        mapa = np.zeros(imagem.shape[:2], dtype=np.float32)
        mapa[0, : 4 + epoca] = 0.9
        return mapa


class LeitorQueAnota(Leitor):
    """Anota os identificadores de cada lote pedido."""

    def __init__(self) -> None:
        self.pedidos: list[tuple[str, ...]] = []

    def ler_lote(self, ids):
        self.pedidos.append(tuple(ids))
        return super().ler_lote(ids)


class DiscoFiel:
    """O "Drive": as últimas cópias do ``last`` e os arquivos dos candidatos."""

    def __init__(
        self, diario: Diario, cair_no_last: int | None = None, copias: int = 2
    ) -> None:
        self.diario = diario
        self.cair_no_last = cair_no_last
        self.copias = copias
        self.lasts: dict[int, Retomada] = {}
        self.candidatos: set[int] = set()

    def retomar(self) -> Retomada | None:
        self.diario.eventos.append("retoma")
        if not self.lasts:
            return None
        last = self.lasts[max(self.lasts)]
        top = {c.epoca for c in last.candidatos}
        if not top <= self.candidatos:
            raise RuntimeError(f"faltam os candidatos {top - self.candidatos}")
        self.candidatos &= top
        return last

    def gravar_last(self, retomada: Retomada) -> None:
        if retomada.epoca == self.cair_no_last:
            self.cair_no_last = None
            raise RuntimeError("queda do Colab ao gravar o last")
        self.diario.eventos.append(f"last {retomada.epoca}")
        self.lasts[retomada.epoca] = retomada
        while len(self.lasts) > self.copias:
            del self.lasts[min(self.lasts)]

    def gravar_candidato(self, candidato) -> None:
        self.candidatos.add(candidato.epoca)

    def apagar_candidato(self, epoca: int) -> None:
        self.diario.eventos.append(f"apaga {epoca}")
        self.candidatos.discard(epoca)

    def perder_o_last_mais_novo(self) -> None:
        """O Drive montado não chegou a receber a última gravação."""
        del self.lasts[max(self.lasts)]


def registro_de_5_epocas(copias: int = REGRAS.copias_last) -> RegistroExecucao:
    registro = registro_planejado()
    regras = {**registro.plano.regras, "n_epocas": EPOCAS, "copias_last": copias}
    plano = dataclasses.replace(
        registro.plano, regras=regras, hash_regras=hash_das_regras(regras)
    )
    return dataclasses.replace(registro, plano=plano)


def sessao(
    registro,
    disco: DiscoFiel,
    gravador: Gravador,
    ambiente=AMBIENTE,
    leitor=None,
):
    montadas = portas(disco.diario, disco, gravador)
    montadas = dataclasses.replace(
        montadas,
        segmentador=SegmentadorCrescente(montadas.executor),
        leitor=leitor or montadas.leitor,
    )
    config = configuracao(n_epocas=EPOCAS, copias_last=disco.copias)
    return treinar(registro, ambiente, config, COM, VAZIOS, montadas)


def cair(epoca: int) -> tuple[DiscoFiel, Gravador]:
    """Treina até a queda ao gravar o ``last`` da época dada."""
    diario = Diario()
    disco, gravador = DiscoFiel(diario, cair_no_last=epoca), Gravador(diario)
    with pytest.raises(RuntimeError, match="queda do Colab"):
        sessao(registro_de_5_epocas(), disco, gravador)
    return disco, gravador


def sem_queda():
    diario = Diario()
    disco, gravador = DiscoFiel(diario), Gravador(diario)
    return sessao(registro_de_5_epocas(), disco, gravador), disco


def conferir_igual_a_sem_queda(resultado, disco: DiscoFiel) -> None:
    referencia, disco_ref = sem_queda()
    assert resultado.situacao == COMPLETO
    assert resultado.registro.andamento.epocas == referencia.registro.andamento.epocas
    assert disco.lasts[EPOCAS] == disco_ref.lasts[EPOCAS]
    assert [c.epoca for c in disco.lasts[EPOCAS].candidatos] == [5, 4, 3]


@pytest.mark.parametrize("epoca", range(1, EPOCAS + 1))
def test_queda_ao_gravar_o_last_de_qualquer_epoca_e_retomavel(epoca: int) -> None:
    disco, gravador = cair(epoca)
    resultado = sessao(gravador.registro, disco, gravador)
    assert resultado.epocas_nesta_sessao == EPOCAS - epoca + 1
    conferir_igual_a_sem_queda(resultado, disco)


@pytest.mark.parametrize("epoca", range(2, EPOCAS + 1))
def test_queda_com_o_last_mais_novo_perdido_volta_ao_anterior(epoca: int) -> None:
    disco, gravador = cair(epoca)
    disco.perder_o_last_mais_novo()
    resultado = sessao(gravador.registro, disco, gravador)
    assert resultado.epocas_nesta_sessao == EPOCAS - epoca + 2
    conferir_igual_a_sem_queda(resultado, disco)


@pytest.mark.parametrize(
    ("copias", "esperado"),
    [
        (1, ["last 4", "apaga 1", "last 5", "apaga 2"]),
        (2, ["last 4", "last 5", "apaga 1"]),
        (3, ["last 4", "last 5"]),
    ],
)
def test_espera_para_apagar_sai_do_numero_de_copias(copias, esperado) -> None:
    diario = Diario()
    disco = DiscoFiel(diario, copias=copias)
    sessao(registro_de_5_epocas(copias), disco, Gravador(diario))
    eventos = [e for e in diario.eventos if e.startswith(("last", "apaga"))]
    assert eventos[:3] == ["last 1", "last 2", "last 3"]
    assert eventos[3:] == esperado


@pytest.mark.parametrize("epoca", [1, 3])
@pytest.mark.parametrize(
    ("mudanca", "trecho"),
    [
        ({"commit": "b" * 40}, "commit do registro é aaaaaaaaaaaa"),
        ({"precisao": "float16"}, "precisão do registro é float32"),
    ],
)
def test_sessao_de_outro_commit_ou_precisao_e_recusada_antes_de_tocar_em_algo(
    epoca: int, mudanca: dict, trecho: str
) -> None:
    disco, gravador = cair(epoca)
    antes = (gravador.registro, list(disco.diario.eventos))
    outro = dataclasses.replace(AMBIENTE, **mudanca)
    with pytest.raises(ValueError, match=trecho):
        sessao(gravador.registro, disco, gravador, ambiente=outro)
    assert (gravador.registro, disco.diario.eventos) == antes


def test_queda_antes_da_primeira_linha_deixa_o_evento_de_retomada() -> None:
    """O registro já dizia "em execução", mas nenhuma época tinha acabado."""
    diario = Diario()
    disco, gravador = DiscoFiel(diario), Gravador(diario)
    planejado = registro_de_5_epocas()
    em_execucao = dataclasses.replace(
        planejado,
        andamento=rx.mudar_status(planejado.andamento, rx.EM_EXECUCAO, EPOCAS),
        ambiente=AMBIENTE,
    )
    resultado = sessao(em_execucao, disco, gravador)
    assert resultado.registro.andamento.retomadas == (
        rx.EventoRetomada(0, 0, "2026-12-13T17:00:00-03:00", "CPU"),
    )
    conferir_igual_a_sem_queda(resultado, disco)


def test_treino_que_comeca_do_plano_nao_tem_evento_de_retomada() -> None:
    resultado, _ = sem_queda()
    assert resultado.registro.andamento.retomadas == ()


def test_cada_epoca_pede_os_lotes_dela_e_nao_os_da_primeira() -> None:
    diario = Diario()
    leitor = LeitorQueAnota()
    registro = registro_de_5_epocas()
    sessao(registro, DiscoFiel(diario), Gravador(diario), leitor=leitor)
    esperados = [
        lotes_da_epoca(
            COM,
            VAZIOS,
            REGRAS.razao_vazios_por_fissura,
            LOTE,
            registro.plano.seed,
            epoca,
            dict(REGRAS.propositos_semente)["lotes"],
        )
        for epoca in range(1, EPOCAS + 1)
    ]
    assert len({tuple(map(tuple, lotes)) for lotes in esperados}) > 1
    assert leitor.pedidos == [tuple(lote) for lotes in esperados for lote in lotes]
