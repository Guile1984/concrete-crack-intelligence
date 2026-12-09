"""Trava das referências medidas das regras de leitura das curvas (A79).

Duas referências não são escolhidas: saem dos registros versionados do ajuste
do Frangi (A66, A67). Estes testes as recalculam a partir dos arquivos em
``experiments/``, sem os dados, e falham se um registro ou uma referência for
editado.
"""

import json
import math
from pathlib import Path

from concrete_crack.config.caminhos import caminho_ajuste_frangi, caminho_grade_frangi
from concrete_crack.config.regras import REGRAS
from concrete_crack.infrastructure.registro_json import ler_jsonl

RAIZ = Path(__file__).resolve().parents[1]


def test_cldice_sem_limpeza_e_o_melhor_das_80_configuracoes_de_tamanho_0() -> None:
    grade = ler_jsonl(caminho_grade_frangi(RAIZ))
    sem_limpeza = [
        linha for linha in grade if linha["configuracao"]["tamanho_minimo"] == 0
    ]
    assert len(sem_limpeza) == 80
    melhor = max(linha["resumo"]["cldice"]["valor"] for linha in sem_limpeza)
    assert melhor == REGRAS.cldice_frangi_sem_limpeza


def test_amplitude_maxima_e_a_largura_do_intervalo_do_frangi() -> None:
    ajuste = json.loads(caminho_ajuste_frangi(RAIZ).read_text(encoding="utf-8"))
    intervalo = ajuste["escolhida"]["intervalo"]
    largura = intervalo["superior"] - intervalo["inferior"]
    assert round(largura, 4) == REGRAS.amplitude_maxima_seeds


def test_queda_minima_e_a_metade_da_amplitude_arredondada_para_cima() -> None:
    metade_em_centesimos = REGRAS.amplitude_maxima_seeds / 2 * 100
    assert math.ceil(metade_em_centesimos) / 100 == REGRAS.queda_minima_curva
