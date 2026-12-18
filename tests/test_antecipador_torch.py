"""O treino real com a leitura antecipada em paralelo (passo 10p, decisão 3).

Roda na job dl (marcador torch). Repete o treino de 3 épocas do
``test_treino_torch``, com a U-Net real em CPU, trocando só o antecipador
sequencial por quatro leitores em threads. Tem de terminar com os mesmos
tensores, as mesmas linhas do registro e o mesmo ``last``.
"""

import dataclasses
from pathlib import Path

import pytest

from test_treino_torch import (
    AMBIENTE,
    COM,
    VAZIOS,
    configuracao,
    gravar_tiles,
    mesmos_tensores,
    montar,
    registro_planejado,
    sem_queda,  # noqa: F401
    ultimo_last,
)

pytestmark = pytest.mark.torch


def test_quatro_leitores_terminam_identicos_ao_sequencial(
    sem_queda,  # noqa: F811
    tmp_path: Path,
) -> None:
    from concrete_crack.infrastructure.antecipador import AntecipadorThreads
    from concrete_crack.services.treino import treinar

    pasta_ref, modelo_ref, resultado_ref = sem_queda
    gravar_tiles(tmp_path / "tiles")
    modelo, portas = montar(tmp_path)
    paralelas = dataclasses.replace(portas, antecipador=AntecipadorThreads(4))
    resultado = treinar(
        registro_planejado(), AMBIENTE, configuracao(), COM, VAZIOS, paralelas
    )
    assert mesmos_tensores(modelo, modelo_ref)
    assert (
        resultado.registro.andamento.epocas == resultado_ref.registro.andamento.epocas
    )
    assert ultimo_last(tmp_path) == ultimo_last(pasta_ref)
