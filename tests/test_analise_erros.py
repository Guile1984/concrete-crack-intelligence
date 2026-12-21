"""Testes da tabela por foto e da seleção em domínio puro (A84, A84a).

Puros: rodam na job core. As contagens de brinquedo dão métricas conferidas
à mão; a seleção usa 7 fotos e grupos de 2, para os empates e a união
caberem em contas curtas. A escolha do Frangi sem limpeza e as perdas para
ele usam grades e tabelas de poucas linhas (passo 12c).
"""

import pytest

from concrete_crack.domain.agregacao import ImagemAvaliada
from concrete_crack.domain.analise_erros import (
    GRUPOS,
    MAIOR_AMPLITUDE,
    MAIOR_PERDA_FRANGI,
    MELHORES_CLDICE,
    MENOR_PRECISAO,
    MENOR_RECALL,
    PIORES_CLDICE,
    FotoSelecionada,
    LinhaFoto,
    amplitudes_por_foto,
    configuracao_sem_limpeza,
    linha_da_foto,
    para_selecao,
    perdas_para_o_frangi,
    seed_mediana,
    selecionar,
)
from concrete_crack.domain.grade import ConfiguracaoFrangi
from concrete_crack.domain.metricas import Contagens, ContagensEsqueleto


def test_linha_da_foto_tira_as_quatro_metricas() -> None:
    avaliada = ImagemAvaliada(
        "rgb/001.jpg", Contagens(7, 7, 0, 67), ContagensEsqueleto(7, 14, 7, 7)
    )
    linha = linha_da_foto(avaliada)
    assert linha.foto == "rgb/001.jpg"
    assert linha.precisao == 0.5
    assert linha.recall == 1.0
    assert linha.dice == pytest.approx(2 / 3)
    assert linha.cldice == pytest.approx(2 / 3)


def test_previsao_vazia_deixa_a_precisao_indefinida() -> None:
    avaliada = ImagemAvaliada(
        "rgb/002.jpg", Contagens(0, 0, 7, 74), ContagensEsqueleto(0, 0, 0, 7)
    )
    linha = linha_da_foto(avaliada)
    assert linha.precisao is None
    assert linha.recall == 0.0 and linha.dice == 0.0 and linha.cldice == 0.0


def test_metrica_indefinida_conta_como_zero_na_selecao() -> None:
    assert para_selecao(None) == 0.0
    assert para_selecao(0.7) == 0.7


def test_seed_mediana() -> None:
    cldice = {
        "s1_seed20261205": 0.9442,
        "s1_seed20261206": 0.9445,
        "s1_seed20261207": 0.9439,
    }
    assert seed_mediana(cldice) == "s1_seed20261205"


def test_seed_mediana_com_numero_par_e_recusada() -> None:
    with pytest.raises(ValueError, match="ímpar"):
        seed_mediana({"a": 0.9, "b": 0.8})


def linha(foto: str, p, r, c) -> LinhaFoto:
    return LinhaFoto(foto, p, r, None, c)


def test_amplitudes_por_foto_com_indefinido_como_zero() -> None:
    t1 = [linha("a", 1, 1, 0.9), linha("b", 1, 1, None)]
    t2 = [linha("a", 1, 1, 0.7), linha("b", 1, 1, 0.4)]
    t3 = [linha("a", 1, 1, 0.8), linha("b", 1, 1, 0.1)]
    amplitudes = amplitudes_por_foto([t1, t2, t3])
    assert amplitudes == pytest.approx({"a": 0.2, "b": 0.4})


def test_amplitudes_de_fotos_diferentes_sao_recusadas() -> None:
    with pytest.raises(ValueError, match="mesmas fotos"):
        amplitudes_por_foto([[linha("a", 1, 1, 1)], [linha("b", 1, 1, 1)]])
    with pytest.raises(ValueError, match="duas seeds"):
        amplitudes_por_foto([[linha("a", 1, 1, 1)]])


TABELA = [
    linha("a", 0.9, 0.9, 0.95),
    linha("b", 0.5, 0.8, 0.60),
    linha("c", None, 0.0, 0.0),
    linha("d", 0.9, 0.3, 0.60),
    linha("e", 0.6, 0.9, 0.95),
    linha("f", 0.8, 0.7, 0.90),
    linha("g", 0.9, 0.9, 0.80),
]
AMPLITUDES = {"a": 0.0, "b": 0.3, "c": 0.0, "d": 0.1, "e": 0.0, "f": 0.3, "g": 0.2}
PERDAS = {"a": -0.1, "b": 0.0, "c": 0.5, "d": -0.2, "e": -0.3, "f": 0.0, "g": 0.2}


def test_selecao_dos_seis_grupos_com_empate_pelo_nome() -> None:
    selecao = selecionar(TABELA, AMPLITUDES, PERDAS, 2)
    grupos = {f.foto: f.grupos for f in selecao}
    assert [f.foto for f in selecao] == ["c", "b", "a", "e", "d", "f", "g"]
    assert grupos["c"] == (
        PIORES_CLDICE,
        MENOR_RECALL,
        MENOR_PRECISAO,
        MAIOR_PERDA_FRANGI,
    )
    assert grupos["b"] == (PIORES_CLDICE, MENOR_PRECISAO, MAIOR_AMPLITUDE)
    assert grupos["a"] == (MELHORES_CLDICE,)
    assert grupos["e"] == (MELHORES_CLDICE,)
    assert grupos["d"] == (MENOR_RECALL,)
    assert grupos["f"] == (MAIOR_AMPLITUDE,)
    assert grupos["g"] == (MAIOR_PERDA_FRANGI,)


def test_grupo_maior_que_as_fotos_pega_todas() -> None:
    selecao = selecionar(TABELA, AMPLITUDES, PERDAS, 10)
    assert len(selecao) == 7
    assert all(len(f.grupos) == len(GRUPOS) for f in selecao)


def test_selecao_devolve_fotos_selecionadas() -> None:
    selecao = selecionar(TABELA[:1], {"a": 0.0}, {"a": 0.0}, 1)
    assert selecao == (FotoSelecionada("a", GRUPOS),)


@pytest.mark.parametrize(
    ("tabela", "amplitudes", "perdas", "trecho"),
    [
        (TABELA + TABELA[:1], AMPLITUDES, PERDAS, "uma única vez"),
        (TABELA, {"a": 0.0}, PERDAS, "mesmas fotos"),
        (TABELA, AMPLITUDES, {"a": 0.0}, "mesmas fotos"),
    ],
)
def test_fontes_incoerentes_sao_recusadas(tabela, amplitudes, perdas, trecho) -> None:
    with pytest.raises(ValueError, match=trecho):
        selecionar(tabela, amplitudes, perdas, 2)


def config(limiar: float, tamanho: int) -> ConfiguracaoFrangi:
    return ConfiguracaoFrangi((1.0, 2.0), 0.0, limiar, tamanho)


def test_melhor_sem_limpeza_com_empate_na_ordem_da_grade() -> None:
    grade = [
        (config(0.25, 0), 0.70),
        (config(0.25, 100), 0.90),
        (config(0.35, 0), 0.75),
        (config(0.45, 0), 0.75),
    ]
    assert configuracao_sem_limpeza(grade) == (2, config(0.35, 0), 0.75)


def test_grade_sem_configuracao_sem_limpeza_e_recusada() -> None:
    with pytest.raises(ValueError, match="sem limpeza"):
        configuracao_sem_limpeza([(config(0.25, 100), 0.9)])


def test_perdas_para_o_frangi() -> None:
    rede = [linha("a", 1, 1, 0.9), linha("b", 1, 1, None)]
    frangi = [linha("b", 1, 1, 0.6), linha("a", 1, 1, 0.8)]
    assert perdas_para_o_frangi(rede, frangi) == pytest.approx({"a": -0.1, "b": 0.6})


def test_perdas_com_fotos_diferentes_sao_recusadas() -> None:
    with pytest.raises(ValueError, match="mesmas fotos"):
        perdas_para_o_frangi([linha("a", 1, 1, 1)], [linha("b", 1, 1, 1)])
