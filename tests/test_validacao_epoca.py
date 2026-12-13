"""Testes da validação do fim de cada época (A77, item 3; A79).

Funções puras: rodam na job core. O exemplo à mão tem três fotos de 1.000
pixels e três limiares: a foto A tem 100 pixels de fissura, a B tem 50 e a C
não tem fissura (entra só como alarme falso, fora das médias, A63).
"""

import numpy as np
import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.metricas import Contagens
from concrete_crack.domain.validacao_epoca import (
    contagens_por_limiar,
    resumir_validacao,
)

LIMIARES = (0.25, 0.5, 0.75)
TOTAL = 1000


def c(vp: int, fp: int, fn: int) -> Contagens:
    return Contagens(vp=vp, fp=fp, fn=fn, vn=TOTAL - vp - fp - fn)


def c2(vp: int, fp: int, fn: int, vn: int) -> Contagens:
    return Contagens(vp=vp, fp=fp, fn=fn, vn=vn)


FOTO_A = (c(90, 60, 10), c(80, 20, 20), c(50, 5, 50))
FOTO_B = (c(45, 55, 5), c(40, 0, 10), c(20, 0, 30))
FOTO_C = (c(0, 300, 0), c(0, 100, 0), c(0, 10, 0))


def test_grade_das_regras_tem_10_limiares_crescentes() -> None:
    limiares = REGRAS.limiares_frangi
    assert len(limiares) == 10
    assert list(limiares) == sorted(limiares)


def test_exemplo_a_mao_escolhe_o_limiar_do_meio() -> None:
    resultado = resumir_validacao([FOTO_A, FOTO_B, FOTO_C], LIMIARES)
    assert resultado.dice_por_limiar == pytest.approx(
        ((0.72 + 0.6) / 2, (0.8 + 80 / 90) / 2, (100 / 155 + 40 / 70) / 2)
    )
    assert resultado.limiar == 0.5
    assert resultado.dice == pytest.approx(0.844444, abs=1e-6)
    assert resultado.precisao == pytest.approx(0.9)
    assert resultado.recall == pytest.approx(0.8)
    assert resultado.n_fotos_com_fissura == 2


def test_foto_sem_fissura_nao_entra_nas_medias() -> None:
    sem_c = resumir_validacao([FOTO_A, FOTO_B], LIMIARES)
    com_c = resumir_validacao([FOTO_A, FOTO_B, FOTO_C], LIMIARES)
    assert sem_c == com_c


def test_empate_fica_com_o_primeiro_limiar_da_grade() -> None:
    igual = (c(80, 20, 20), c(80, 20, 20), c(50, 5, 50))
    resultado = resumir_validacao([igual], LIMIARES)
    assert resultado.dice_por_limiar[0] == resultado.dice_por_limiar[1]
    assert resultado.limiar == 0.25


def test_precisao_indefinida_sai_da_media() -> None:
    sem_previsao = (c(0, 0, 100), c(0, 0, 100), c(0, 0, 100))
    resultado = resumir_validacao([FOTO_B, sem_previsao], LIMIARES)
    assert resultado.limiar == 0.5
    assert resultado.precisao == pytest.approx(1.0)
    assert resultado.recall == pytest.approx((0.8 + 0.0) / 2)


def test_precisao_indefinida_em_todas_as_fotos_vale_zero() -> None:
    sem_previsao = (c(0, 0, 100), c(0, 0, 100), c(0, 0, 100))
    resultado = resumir_validacao([sem_previsao], LIMIARES)
    assert resultado.dice == 0.0
    assert resultado.precisao == 0.0
    assert resultado.limiar == 0.25


def test_contagens_de_um_mapa_usam_maior_ou_igual_e_nenhuma_limpeza() -> None:
    mapa = np.array([[0.25, 0.5, 0.9], [0.1, 0.75, 0.3]], dtype=np.float32)
    gabarito = np.array([[True, True, True], [False, False, False]])
    contagens = contagens_por_limiar(mapa, gabarito, LIMIARES)
    assert contagens == (c2(3, 2, 0, 1), c2(2, 1, 1, 2), c2(1, 1, 2, 2))


def test_mapa_fora_do_contrato_e_recusado() -> None:
    gabarito = np.zeros((2, 3), dtype=bool)
    with pytest.raises(ValueError, match="formato"):
        contagens_por_limiar(np.zeros((3, 2), dtype=np.float32), gabarito, LIMIARES)


@pytest.mark.parametrize(
    ("fotos", "limiares", "trecho"),
    [
        ([FOTO_A], (), "vazia"),
        ([FOTO_A], (0.5, 0.25, 0.75), "ordem crescente"),
        ([FOTO_A[:2]], LIMIARES, "uma contagem por limiar"),
        ([(c(90, 60, 10), c(80, 20, 21), c(50, 5, 50))], LIMIARES, "gabarito"),
        ([FOTO_C], LIMIARES, "pelo menos uma foto com fissura"),
    ],
)
def test_entradas_invalidas_sao_recusadas(fotos, limiares, trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        resumir_validacao(fotos, limiares)
