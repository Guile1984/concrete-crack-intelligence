"""Testes das regras de decisão da sonda (A80, commit 10.3a).

Puros: rodam na job core. Os tempos são constantes por passo, para que cada
mediana, média e custo possa ser conferido à mão. Os números são de
brinquedo, escolhidos para exercitar as regras, e não uma previsão do que a
sonda vai medir.
"""

import dataclasses

import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.registro_execucao import LinhaEpoca
from concrete_crack.domain.sonda import (
    Corrida,
    MedicaoSonda,
    avaliar_gpu,
    cabe_no_orcamento,
    corrida_da_configuracao,
    divergiu,
    escolher_gpu,
    segundos_medios_epoca,
    unidades_do_plano,
)

PASSOS = REGRAS.passos_sonda
GB = 1024**3


def corrida(
    leitura: float,
    gpu: float,
    precisao: str = "bfloat16",
    deterministico: bool = True,
    hash_pesos: str = "a" * 64,
    pico: int = 4 * GB,
    nao_finitos: int = 0,
) -> Corrida:
    return Corrida(
        precisao=precisao,
        deterministico=deterministico,
        segundos_leitura=(leitura,) * PASSOS,
        segundos_gpu=(gpu,) * PASSOS,
        pico_memoria_bytes=pico,
        passos_nao_finitos=nao_finitos,
        hash_pesos=hash_pesos,
    )


def medicao_l4(**trocas) -> MedicaoSonda:
    corridas = {
        "R1": corrida(0.02, 0.18),
        "R2": corrida(0.02, 0.18),
        "R3": corrida(0.02, 0.18),
        "R4": corrida(0.02, 0.16, deterministico=False, hash_pesos="b" * 64),
        "R5": corrida(0.02, 0.30, precisao="float32", hash_pesos="c" * 64),
    }
    corridas.update(trocas)
    return MedicaoSonda(
        gpu="L4",
        memoria_total_bytes=24 * GB,
        taxa_unidades_hora=2.17,
        segundos_tiles=1200.0,
        segundos_validacao=120.0,
        corridas=corridas,
    )


def avaliar(medicao: MedicaoSonda):
    return avaliar_gpu(
        medicao,
        passos_por_epoca=1056,
        n_epocas=REGRAS.n_epocas,
        treinos=REGRAS.treinos_previstos,
        ganho_minimo=REGRAS.ganho_minimo_precisao,
        fracao_maxima_memoria=REGRAS.fracao_maxima_memoria,
        fracao_maxima_leitura=REGRAS.fracao_maxima_leitura,
    )


# corridas


def test_corrida_soma_leitura_e_gpu_passo_a_passo() -> None:
    r1 = corrida(0.02, 0.18)
    assert r1.mediana_passo == pytest.approx(0.20)
    assert r1.media_passo == pytest.approx(0.20)
    assert r1.fracao_leitura == pytest.approx(0.10)


def test_mediana_ignora_um_passo_atrasado_e_a_media_nao() -> None:
    gpu = (0.18,) * (PASSOS - 1) + (5.18,)
    r1 = dataclasses.replace(corrida(0.02, 0.18), segundos_gpu=gpu)
    assert r1.mediana_passo == pytest.approx(0.20)
    assert r1.media_passo == pytest.approx(0.20 + 5.0 / PASSOS)


@pytest.mark.parametrize(
    "trocas",
    [
        {"segundos_gpu": (0.1,) * (PASSOS - 1)},
        {"segundos_leitura": (-0.1,) * PASSOS},
        {"segundos_gpu": (float("nan"),) * PASSOS},
        {"segundos_gpu": (0.1,)},
    ],
)
def test_tempos_invalidos_sao_recusados(trocas) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(corrida(0.02, 0.18), **trocas)


def test_medicao_exige_as_cinco_corridas_e_os_papeis_delas() -> None:
    corridas = dict(medicao_l4().corridas)
    del corridas["R3"]
    with pytest.raises(ValueError, match="R1, R2, R3, R4, R5"):
        dataclasses.replace(medicao_l4(), corridas=corridas)
    with pytest.raises(ValueError, match="R5 é em float32"):
        medicao_l4(R5=corrida(0.02, 0.30))
    with pytest.raises(ValueError, match="R4 sem"):
        medicao_l4(R4=corrida(0.02, 0.16))


# avaliação de uma GPU


def test_l4_de_brinquedo_mantem_modo_e_precisao_mista() -> None:
    avaliacao = avaliar(medicao_l4())
    assert avaliacao.deterministico and avaliacao.retomada_identica
    assert avaliacao.ganho_precisao == pytest.approx(0.32 / 0.20)
    assert avaliacao.precisao == "bfloat16"
    assert avaliacao.custo_modo == pytest.approx(0.20 / 0.18)
    assert avaliacao.memoria_ok and not avaliacao.leitura_paralela
    assert avaliacao.segundos_epoca == pytest.approx(1056 * 0.20 + 120)
    assert avaliacao.unidades_plano == pytest.approx(
        10 * (30 * 331.2 + 1200) / 3600 * 2.17
    )


def test_hash_diferente_na_r2_desliga_o_modo_e_usa_a_r4() -> None:
    avaliacao = avaliar(medicao_l4(R2=corrida(0.02, 0.18, hash_pesos="d" * 64)))
    assert not avaliacao.deterministico
    assert avaliacao.segundos_epoca == pytest.approx(1056 * 0.18 + 120)


def test_retomada_diferente_e_so_informativa() -> None:
    avaliacao = avaliar(medicao_l4(R3=corrida(0.02, 0.18, hash_pesos="e" * 64)))
    assert not avaliacao.retomada_identica
    assert avaliacao.deterministico and avaliacao.precisao == "bfloat16"


def test_ganho_abaixo_do_minimo_volta_ao_float32() -> None:
    r5 = corrida(0.02, 0.19, precisao="float32", hash_pesos="c" * 64)
    avaliacao = avaliar(medicao_l4(R5=r5))
    assert avaliacao.ganho_precisao == pytest.approx(1.05)
    assert avaliacao.precisao == "float32"
    assert avaliacao.segundos_epoca == pytest.approx(1056 * 0.21 + 120)


def test_passo_nao_finito_na_r1_volta_ao_float32_mesmo_com_ganho() -> None:
    avaliacao = avaliar(medicao_l4(R1=corrida(0.02, 0.18, nao_finitos=1)))
    assert avaliacao.ganho_precisao == pytest.approx(1.6)
    assert avaliacao.precisao == "float32"


def test_memoria_no_limite_cabe_e_acima_nao() -> None:
    no_limite = int(0.90 * 24 * GB)
    assert avaliar(medicao_l4(R1=corrida(0.02, 0.18, pico=no_limite))).memoria_ok
    acima = corrida(0.02, 0.18, pico=no_limite + 1)
    assert not avaliar(medicao_l4(R1=acima)).memoria_ok


def test_leitura_de_20_por_cento_liga_a_leitura_paralela() -> None:
    avaliacao = avaliar(medicao_l4(R1=corrida(0.04, 0.16)))
    assert avaliacao.leitura_paralela


def test_float32_sem_modo_usa_a_r5_conservadora() -> None:
    medicao = medicao_l4()
    assert corrida_da_configuracao(medicao, "float32", False) is medicao.corridas["R5"]


# custo, escolha e orçamento


def test_unidades_do_plano_com_uma_sessao_por_treino() -> None:
    assert unidades_do_plano(360.0, 1800.0, 2.0, 30, 10) == pytest.approx(
        10 * (30 * 360 + 1800) / 3600 * 2.0
    )


def test_mais_barata_vence_fora_do_empate() -> None:
    assert escolher_gpu({"L4": 120.0, "T4": 100.0}, "L4", 0.10) == "T4"


def test_diferenca_abaixo_do_empate_vai_para_a_preferida() -> None:
    assert escolher_gpu({"L4": 105.0, "T4": 100.0}, "L4", 0.10) == "L4"


def test_diferenca_exatamente_no_empate_nao_e_empate() -> None:
    assert escolher_gpu({"L4": 110.0, "T4": 100.0}, "L4", 0.10) == "T4"


def test_preferida_mais_barata_vence() -> None:
    assert escolher_gpu({"L4": 67.0, "T4": 120.0}, "L4", 0.10) == "L4"


def test_custos_invalidos_sao_recusados() -> None:
    with pytest.raises(ValueError, match="positivos"):
        escolher_gpu({"L4": 0.0, "T4": 100.0}, "L4", 0.10)


def test_orcamento_ate_160_cabe_e_acima_nao() -> None:
    assert cabe_no_orcamento(156.0, 4.0, 200.0, 0.80)
    assert not cabe_no_orcamento(156.5, 4.0, 200.0, 0.80)


# parte 2


def linha(epoca: int, perda: float, nao_finitos: int = 0) -> LinhaEpoca:
    return LinhaEpoca(
        epoca=epoca,
        passo=1056 * epoca,
        eta_decoder=1e-3,
        eta_encoder=1e-4,
        perda_bce=perda / 2,
        perda_dice=perda / 2,
        perda_total=perda,
        dice_validacao=0.5,
        limiar=0.45,
        precisao_validacao=0.5,
        recall_validacao=0.5,
        passos_nao_finitos=nao_finitos,
        passos_pulados_escalador=0,
        pico_memoria_bytes=0,
        segundos_treino=200.0 + epoca,
        segundos_validacao=100.0,
        entrou_candidatos=True,
    )


def test_perda_que_cai_nao_diverge() -> None:
    assert not divergiu([linha(1, 0.9), linha(2, 0.6)])


def test_perda_que_nao_cai_diverge() -> None:
    assert divergiu([linha(1, 0.9), linha(2, 0.9)])


def test_passo_nao_finito_diverge_mesmo_com_perda_caindo() -> None:
    assert divergiu([linha(1, 0.9, nao_finitos=1), linha(2, 0.6)])


def test_divergencia_exige_duas_epocas() -> None:
    with pytest.raises(ValueError, match="2 épocas"):
        divergiu([linha(1, 0.9)])


def test_tempo_medio_da_epoca_inclui_a_validacao() -> None:
    assert segundos_medios_epoca([linha(1, 0.9), linha(2, 0.6)]) == pytest.approx(
        (301.0 + 302.0) / 2
    )
