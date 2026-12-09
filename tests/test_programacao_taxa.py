"""Testes da programação da taxa (A74, A75), sem torch e sem disco."""

import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.programacao_taxa import ProgramacaoTaxa

PASSOS = 1056  # lotes de uma época do treino real com lote de 8 (A72)


@pytest.fixture(scope="module")
def programacao() -> ProgramacaoTaxa:
    """A programação pré-registrada, com as épocas do treino real."""
    return ProgramacaoTaxa(
        PASSOS,
        REGRAS.n_epocas,
        REGRAS.epocas_aquecimento,
        REGRAS.epocas_encoder_congelado,
        REGRAS.epocas_aquecimento_encoder,
    )


def test_treino_tem_31680_passos(programacao: ProgramacaoTaxa) -> None:
    assert programacao.total_passos == 31_680


def test_aquecimento_linear_do_decoder_na_epoca_1(
    programacao: ProgramacaoTaxa,
) -> None:
    assert programacao.fator_decoder(0) == 1 / PASSOS
    assert programacao.fator_decoder(527) == 0.5
    assert programacao.fator_decoder(PASSOS - 1) == 1.0


def test_cosseno_comeca_em_1_passa_por_meio_e_termina_perto_de_0(
    programacao: ProgramacaoTaxa,
) -> None:
    passos_cosseno = programacao.total_passos - PASSOS
    assert programacao.fator_decoder(PASSOS) == 1.0
    assert programacao.fator_decoder(PASSOS + passos_cosseno // 2) == pytest.approx(0.5)
    assert programacao.fator_decoder(programacao.total_passos - 1) < 1e-8


def test_cosseno_nunca_sobe(programacao: ProgramacaoTaxa) -> None:
    fatores = [
        programacao.fator_decoder(t) for t in range(PASSOS, programacao.total_passos)
    ]
    assert all(b <= a for a, b in zip(fatores, fatores[1:], strict=False))


def test_encoder_congelado_pela_taxa_na_epoca_1(programacao: ProgramacaoTaxa) -> None:
    assert all(programacao.fator_encoder(t) == 0.0 for t in range(PASSOS))


def test_rampa_propria_do_encoder_na_epoca_2(programacao: ProgramacaoTaxa) -> None:
    assert programacao.fator_encoder(PASSOS) == 1 / PASSOS
    assert programacao.fator_encoder(2 * PASSOS - 1) == pytest.approx(0.99707, abs=1e-5)


def test_encoder_igual_ao_decoder_da_epoca_3_em_diante(
    programacao: ProgramacaoTaxa,
) -> None:
    for passo in (2 * PASSOS, 16_368, programacao.total_passos - 1):
        assert programacao.fator_encoder(passo) == programacao.fator_decoder(passo)


def test_encoder_perde_cerca_de_6_7_por_cento_do_orcamento(
    programacao: ProgramacaoTaxa,
) -> None:
    """A conta da Lição 3.9: 14.785 contra 15.841, em unidades de η por passo."""
    passos = range(programacao.total_passos)
    decoder = sum(programacao.fator_decoder(t) for t in passos)
    encoder = sum(programacao.fator_encoder(t) for t in passos)
    assert decoder == pytest.approx(15_841.0)
    assert encoder == pytest.approx(14_785.26, abs=0.01)
    assert 1 - encoder / decoder == pytest.approx(0.0666, abs=1e-4)


def test_fatores_ficam_entre_0_e_1(programacao: ProgramacaoTaxa) -> None:
    for t in range(programacao.total_passos):
        assert 0 <= programacao.fator_encoder(t) <= programacao.fator_decoder(t) <= 1


@pytest.mark.parametrize("passo", [-1, 31_680])
def test_passo_fora_do_treino_e_recusado(
    programacao: ProgramacaoTaxa, passo: int
) -> None:
    with pytest.raises(ValueError, match="passo"):
        programacao.fator_decoder(passo)


@pytest.mark.parametrize(
    ("argumentos", "trecho"),
    [
        ((0, 30, 1, 1, 1), "passos e de épocas"),
        ((1056, 30, 30, 1, 1), "aquecimento deve"),
        ((1056, 30, 1, -1, 1), "encoder devem"),
        ((1056, 30, 1, 29, 1), "encoder devem"),
    ],
)
def test_programacao_invalida_e_recusada(
    argumentos: tuple[int, ...], trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        ProgramacaoTaxa(*argumentos)
