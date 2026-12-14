"""Testes do limite de época do serviço de treino (passo 10c, decisão 1).

Usam os dublês e a configuração de brinquedo do ``test_servico_treino`` (3
épocas, 2 lotes por época). Uma sessão que para na época 2 e outra que
continua têm de terminar iguais ao treino sem pausa.
"""

import pytest

from concrete_crack.domain import registro_execucao as rx
from concrete_crack.ports.treino import Retomada
from concrete_crack.services.treino import COMPLETO, PAUSADO, treinar
from test_servico_treino import (
    AMBIENTE,
    COM,
    VAZIOS,
    Armazem,
    Diario,
    Gravador,
    configuracao,
    portas,
    registro_planejado,
    sem_queda,
)


def sessao_ate(registro, armazem, gravador, ate_epoca):
    return treinar(
        registro,
        AMBIENTE,
        configuracao(),
        COM,
        VAZIOS,
        portas(armazem.diario, armazem, gravador),
        ate_epoca,
    )


def test_limite_na_epoca_2_pausa_com_o_last_da_epoca_2() -> None:
    diario = Diario()
    armazem, gravador = Armazem(diario), Gravador(diario)
    resultado = sessao_ate(registro_planejado(), armazem, gravador, 2)
    assert resultado.situacao == PAUSADO
    assert resultado.epocas_nesta_sessao == 2
    assert resultado.registro.andamento.status == rx.EM_EXECUCAO
    assert [linha.epoca for linha in resultado.registro.andamento.epocas] == [1, 2]
    assert armazem.last == Retomada(2, 4, armazem.last.candidatos)
    assert diario.eventos[-1] == "last 2"


def test_pausar_e_continuar_termina_igual_ao_treino_sem_pausa() -> None:
    referencia, armazem_ref, _ = sem_queda()
    diario = Diario()
    armazem, gravador = Armazem(diario), Gravador(diario)
    sessao_ate(registro_planejado(), armazem, gravador, 2)
    final = sessao_ate(gravador.registro, armazem, gravador, None)
    assert final.situacao == COMPLETO
    assert final.epocas_nesta_sessao == 1
    assert final.registro.andamento.epocas == referencia.registro.andamento.epocas
    assert armazem.last == armazem_ref.last
    assert armazem.candidatos == armazem_ref.candidatos


def test_limite_igual_ao_numero_de_epocas_e_completo() -> None:
    diario = Diario()
    armazem, gravador = Armazem(diario), Gravador(diario)
    assert sessao_ate(registro_planejado(), armazem, gravador, 3).situacao == COMPLETO


def test_limite_ja_alcancado_e_recusado_sem_gravar_nada() -> None:
    diario = Diario()
    armazem, gravador = Armazem(diario), Gravador(diario)
    sessao_ate(registro_planejado(), armazem, gravador, 2)
    antes = (list(diario.eventos), gravador.registro, armazem.last)
    with pytest.raises(ValueError, match="já está na época 2"):
        sessao_ate(gravador.registro, armazem, gravador, 2)
    assert (diario.eventos, gravador.registro, armazem.last) == antes


@pytest.mark.parametrize("limite", [0, 4])
def test_limite_fora_das_epocas_e_recusado(limite: int) -> None:
    diario = Diario()
    armazem, gravador = Armazem(diario), Gravador(diario)
    with pytest.raises(ValueError, match="entre 1 e 3"):
        sessao_ate(registro_planejado(), armazem, gravador, limite)
    assert diario.eventos == []
