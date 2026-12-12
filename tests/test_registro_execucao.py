"""Testes do andamento do registro de uma execução (A79, itens 1 e 2).

Funções puras: rodam na job core. As linhas de época são ilustrativas; a
curva de Dice do último teste é a do cenário de overfitting da Lição 3.13
(pico na época 13), a mesma do ``tests/test_leitura_curvas.py``.
"""

import dataclasses
import math

import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain import registro_execucao as rx
from concrete_crack.domain.leitura_curvas import ParametrosLeitura, ler_seed

N = REGRAS.n_epocas
PASSOS_POR_EPOCA = 1056

# fmt: off
OVERFITTING = [
    0.44, 0.515, 0.571, 0.613, 0.644, 0.668, 0.686, 0.699, 0.709, 0.717,
    0.723, 0.727, 0.728, 0.728, 0.727, 0.726, 0.724, 0.723, 0.721, 0.719,
    0.717, 0.714, 0.712, 0.71, 0.707, 0.705, 0.702, 0.7, 0.697, 0.695,
]
# fmt: on


def linha(epoca: int, dice: float = 0.7, perda: float = 0.5) -> rx.LinhaEpoca:
    return rx.LinhaEpoca(
        epoca=epoca,
        passo=PASSOS_POR_EPOCA * epoca,
        eta_decoder=1e-3,
        eta_encoder=1e-4,
        perda_bce=perda / 2,
        perda_dice=perda / 2,
        perda_total=perda,
        dice_validacao=dice,
        limiar=0.45,
        precisao_validacao=0.8,
        recall_validacao=0.6,
        passos_nao_finitos=0,
        passos_pulados_escalador=0,
        pico_memoria_bytes=6_000_000_000,
        segundos_treino=400.0,
        segundos_validacao=30.0,
        entrou_candidatos=False,
    )


def em_execucao(n_linhas: int = 0) -> rx.Andamento:
    andamento = rx.mudar_status(rx.Andamento(), rx.EM_EXECUCAO, N)
    for epoca in range(1, n_linhas + 1):
        andamento = rx.acrescentar_epoca(andamento, linha(epoca), N)
    return andamento


def test_andamento_nasce_planejado_e_vazio() -> None:
    assert rx.Andamento() == rx.Andamento(rx.PLANEJADO, (), ())


def test_ciclo_completo_ate_concluido() -> None:
    andamento = rx.mudar_status(em_execucao(N), rx.CONCLUIDO, N)
    assert andamento.status == rx.CONCLUIDO
    assert len(andamento.epocas) == N


@pytest.mark.parametrize(
    ("de", "para"),
    [
        (rx.PLANEJADO, rx.CONCLUIDO),
        (rx.PLANEJADO, rx.FALHOU),
        (rx.EM_EXECUCAO, rx.PLANEJADO),
        (rx.CONCLUIDO, rx.EM_EXECUCAO),
        (rx.FALHOU, rx.EM_EXECUCAO),
        (rx.ABANDONADO, rx.PLANEJADO),
    ],
)
def test_transicoes_que_pulam_ou_voltam_sao_recusadas(de: str, para: str) -> None:
    with pytest.raises(ValueError, match="não pode passar"):
        rx.mudar_status(rx.Andamento(status=de), para, N)


def test_concluir_antes_de_todas_as_epocas_e_recusado() -> None:
    with pytest.raises(ValueError, match="Só se conclui"):
        rx.mudar_status(em_execucao(N - 1), rx.CONCLUIDO, N)


def test_falhou_e_abandonado_nao_exigem_todas_as_epocas() -> None:
    assert rx.mudar_status(em_execucao(3), rx.FALHOU, N).status == rx.FALHOU
    assert rx.mudar_status(em_execucao(3), rx.ABANDONADO, N).status == rx.ABANDONADO


def test_epocas_entram_em_ordem() -> None:
    andamento = em_execucao(3)
    assert [x.epoca for x in andamento.epocas] == [1, 2, 3]


@pytest.mark.parametrize("epoca", [3, 5, 1])
def test_epoca_fora_da_sequencia_e_recusada(epoca: int) -> None:
    with pytest.raises(ValueError, match="A próxima época é a 4"):
        rx.acrescentar_epoca(em_execucao(3), linha(epoca), N)


def test_epoca_alem_do_treino_e_recusada() -> None:
    with pytest.raises(ValueError, match=f"O treino tem {N} épocas"):
        rx.acrescentar_epoca(em_execucao(N), linha(N + 1), N)


def test_passo_que_nao_cresce_e_recusado() -> None:
    repetido = dataclasses.replace(linha(4), passo=PASSOS_POR_EPOCA * 3)
    with pytest.raises(ValueError, match="passo acumulado"):
        rx.acrescentar_epoca(em_execucao(3), repetido, N)


def test_epoca_so_entra_em_execucao() -> None:
    with pytest.raises(ValueError, match="em execução"):
        rx.acrescentar_epoca(rx.Andamento(), linha(1), N)


def test_retomada_corta_a_epoca_que_vai_ser_refeita() -> None:
    retomado = rx.retomar(em_execucao(5), 4, "2026-12-12T19:40:00-03:00", "T4")
    assert [x.epoca for x in retomado.epocas] == [1, 2, 3, 4]
    assert retomado.retomadas == (
        rx.EventoRetomada(4, 1, "2026-12-12T19:40:00-03:00", "T4"),
    )
    refeito = rx.acrescentar_epoca(retomado, linha(5, dice=0.71), N)
    assert refeito.epocas[-1].dice_validacao == 0.71
    assert len(refeito.retomadas) == 1


def test_retomada_sem_linha_a_mais_nao_corta_nada() -> None:
    retomado = rx.retomar(em_execucao(5), 5, "2026-12-12T20:00:00-03:00", "L4")
    assert len(retomado.epocas) == 5
    assert retomado.retomadas[0].linhas_cortadas == 0


def test_registro_atras_do_last_e_recusado() -> None:
    with pytest.raises(ValueError, match="deveria estar à frente do last"):
        rx.retomar(em_execucao(5), 6, "2026-12-12T20:00:00-03:00", "L4")


def test_retomada_so_em_execucao() -> None:
    with pytest.raises(ValueError, match="em andamento"):
        rx.retomar(rx.Andamento(), 0, "2026-12-12T20:00:00-03:00", "L4")


@pytest.mark.parametrize(
    ("campo", "valor"),
    [
        ("epoca", 0),
        ("passo", -1),
        ("perda_total", 0.0),
        ("perda_bce", math.nan),
        ("dice_validacao", 1.2),
        ("recall_validacao", -0.1),
        ("limiar", 1.0),
        ("passos_pulados_escalador", -1),
        ("segundos_treino", math.inf),
        ("eta_encoder", -1e-4),
    ],
)
def test_linha_com_valor_fora_do_dominio_e_recusada(campo: str, valor) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(linha(1), **{campo: valor})


def test_curvas_alimentam_as_regras_de_leitura() -> None:
    andamento = rx.mudar_status(rx.Andamento(), rx.EM_EXECUCAO, N)
    for epoca, dice in enumerate(OVERFITTING, start=1):
        perda = 0.95 ** (epoca - 1)
        andamento = rx.acrescentar_epoca(andamento, linha(epoca, dice, perda), N)
    dice, perda, nao_finitos = rx.curvas(andamento)
    assert dice == OVERFITTING
    assert perda[0] == 1.0
    assert nao_finitos == [0] * N
    parametros = ParametrosLeitura(
        queda_minima=REGRAS.queda_minima_curva,
        distancia_minima_pico_fim=REGRAS.distancia_minima_pico_fim,
        epocas_pico_tardio=REGRAS.epocas_pico_tardio,
        janela_treino_curto=REGRAS.janela_treino_curto,
        janela_plato=REGRAS.janela_plato,
        queda_relativa_plato=REGRAS.queda_relativa_plato,
        cldice_referencia=REGRAS.cldice_frangi_sem_limpeza,
        amplitude_maxima=REGRAS.amplitude_maxima_seeds,
    )
    leitura = ler_seed(dice, perda, nao_finitos, parametros)
    assert leitura.epoca_pico == 13
    assert leitura.overfitting
