"""Testes do cabeçalho do registro e da completude por status (A79, 10.3).

Funções puras: rodam na job core. A cópia das regras é a de ``REGRAS`` como
ela fica depois de passar pelo JSON (tuplas viram listas). Os demais valores
são ilustrativos.
"""

import dataclasses
import json

import pytest

from concrete_crack.config.regras import REGRAS, REGRAS_V1
from concrete_crack.domain import cabecalho_execucao as cx
from concrete_crack.domain import registro_execucao as rx
from concrete_crack.domain.candidatos import Candidato, Finalista
from concrete_crack.domain.identidade_execucao import hash_das_regras

N = REGRAS.n_epocas


def regras_como_no_json() -> dict:
    return json.loads(json.dumps(dataclasses.asdict(REGRAS)))


def plano(**outros) -> cx.Plano:
    regras = regras_como_no_json()
    campos = {
        "experiment_id": "s1_unet_base_seed20261205",
        "hipotese": "A U-Net supera o Frangi em clDice de validação.",
        "variavel_alterada": "nenhuma (configuração de referência do S1)",
        "execucao_referencia": "frangi_ajuste_v1",
        "fonte_id": "ccsd",
        "versao_dataset": "nao declarada",
        "sha256_manifesto": "1" * 64,
        "sha256_split": "2" * 64,
        "seed": REGRAS.seeds_treino[0],
        "regras": regras,
        "hash_regras": hash_das_regras(regras),
    }
    campos.update(outros)
    return cx.Plano(**campos)


def ambiente(**outros) -> cx.Ambiente:
    campos = {
        "commit": "a" * 40,
        "alteracoes_nao_commitadas": False,
        "precisao": "bfloat16",
        "modo_deterministico": True,
        "gpu": "NVIDIA L4",
        "unidades_antes": 100.0,
        "versoes": {"python": "3.12", "torch": "2.11.0"},
        "runtime_colab": "2026.12",
        "inicio": "2026-12-20T09:00:00-03:00",
    }
    campos.update(outros)
    return cx.Ambiente(**campos)


FINALISTAS = (
    Finalista(Candidato(24, 0.72, 0.45), 0.81),
    Finalista(Candidato(27, 0.71, 0.55), 0.83),
    Finalista(Candidato(21, 0.70, 0.45), 0.80),
)


def resultado(**outros) -> cx.Resultado:
    campos = {
        "fim": "2026-12-20T13:00:00-03:00",
        "unidades_depois": 80.0,
        "melhor_epoca": 27,
        "limiar": 0.55,
        "finalistas": FINALISTAS,
        "ordem_difere": True,
        "hashes_checkpoints": {"candidato_e27.pt": "3" * 64},
        "observacoes": "",
    }
    campos.update(outros)
    return cx.Resultado(**campos)


def linha(epoca: int) -> rx.LinhaEpoca:
    return rx.LinhaEpoca(
        epoca, 1056 * epoca, 1e-3, 1e-4, 0.3, 0.2, 0.5, 0.7, 0.45, 0.8, 0.6,
        0, 0, 6_000_000_000, 400.0, 30.0, False,
    )  # fmt: skip


def andamento(status: str, n_linhas: int = 0) -> rx.Andamento:
    return rx.Andamento(status, tuple(linha(e) for e in range(1, n_linhas + 1)), ())


def test_versao_1_tem_126_campos_e_o_plano_aceita_a_copia_da_atual() -> None:
    assert len(dataclasses.asdict(REGRAS_V1)) == 126
    assert plano().seed == REGRAS.seeds_treino[0]


def test_copia_das_regras_editada_e_recusada() -> None:
    regras = regras_como_no_json()
    hash_original = hash_das_regras(regras)
    regras["n_epocas"] = 40
    with pytest.raises(ValueError, match="editado à mão"):
        plano(regras=regras, hash_regras=hash_original)


@pytest.mark.parametrize(
    ("campo", "valor", "trecho"),
    [
        ("experiment_id", "S1-UNet", "minúsculas"),
        ("hipotese", "  ", "hipotese"),
        ("sha256_split", "x" * 64, "split"),
        ("seed", 0, "seed"),
    ],
)
def test_plano_invalido_e_recusado(campo: str, valor, trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        plano(**{campo: valor})


@pytest.mark.parametrize(
    ("campo", "valor", "trecho"),
    [
        ("alteracoes_nao_commitadas", True, "não commitadas"),
        ("precisao", "float64", "precisão"),
        ("inicio", "2026-12-20T09:00:00", "fuso"),
        ("versoes", {}, "versões"),
    ],
)
def test_ambiente_invalido_e_recusado(campo: str, valor, trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        ambiente(**{campo: valor})


def test_resultado_e_o_da_escolha_final() -> None:
    assert resultado().melhor_epoca == 27


@pytest.mark.parametrize(
    "outros",
    [{"melhor_epoca": 24}, {"limiar": 0.45}, {"ordem_difere": False}],
)
def test_resultado_digitado_a_parte_e_recusado(outros: dict) -> None:
    with pytest.raises(ValueError, match="escolha final"):
        resultado(**outros)


def registro(status, n_linhas=0, com_ambiente=False, com_resultado=False, motivo=None):
    return cx.RegistroExecucao(
        plano=plano(),
        andamento=andamento(status, n_linhas),
        ambiente=ambiente() if com_ambiente else None,
        resultado=resultado() if com_resultado else None,
        motivo=motivo,
    )


@pytest.mark.parametrize(
    "registro_valido",
    [
        lambda: registro(rx.PLANEJADO),
        lambda: registro(rx.EM_EXECUCAO, 5, com_ambiente=True),
        lambda: registro(rx.CONCLUIDO, N, com_ambiente=True, com_resultado=True),
        lambda: registro(rx.FALHOU, 12, com_ambiente=True, motivo="pesos NaN"),
        lambda: registro(rx.ABANDONADO, motivo="hipótese já respondida"),
    ],
)
def test_cada_status_com_os_seus_blocos_passa(registro_valido) -> None:
    cx.conferir_completude(registro_valido())


@pytest.mark.parametrize(
    ("registro_invalido", "trecho"),
    [
        (lambda: registro(rx.PLANEJADO, com_ambiente=True), "só tem o plano"),
        (lambda: registro(rx.EM_EXECUCAO, 5), "exige-se o ambiente"),
        (lambda: registro(rx.CONCLUIDO, N, com_ambiente=True), "resultado"),
        (
            lambda: registro(rx.CONCLUIDO, N - 1, True, True),
            f"as {N} épocas",
        ),
        (lambda: registro(rx.FALHOU, 12, com_ambiente=True), "motivo"),
        (lambda: registro(rx.ABANDONADO), "motivo"),
        (lambda: registro(rx.ABANDONADO, motivo="   "), "motivo"),
    ],
)
def test_status_sem_os_seus_blocos_e_recusado(registro_invalido, trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        cx.conferir_completude(registro_invalido())


def test_duas_duracoes_calculadas() -> None:
    concluido = registro(rx.CONCLUIDO, N, com_ambiente=True, com_resultado=True)
    assert cx.duracao_epocas_s(concluido) == N * (400.0 + 30.0)
    assert cx.duracao_parede_s(concluido) == 4 * 3600
    assert cx.duracao_parede_s(registro(rx.PLANEJADO)) is None
