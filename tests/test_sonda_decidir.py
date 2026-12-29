"""Testes do subcomando sonda-decidir com as sondas reais (passo 10l; A81).

Sem torch: rodam na job core. Leem os JSONs da T4 e da L4 commitados em
``experiments/``, como saíram do Colab, e travam os números da A81: a L4
escolhida pelo empate, 106,592219 contra 99,338188 unidades no plano, 4,91
unidades gastas na sonda com o saldo de 191,72. Mudar um JSON, uma regra ou
uma conta quebra estes testes.
"""

import json
import shutil
from pathlib import Path

import pytest

from concrete_crack.presentation.treino import (
    caminho_sonda_commitada,
    decidir_sonda,
    ler_sondas,
    main,
)

RAIZ_REAL = Path(__file__).resolve().parents[1]
SALDO = 191.72


def montar_raiz(tmp_path: Path) -> Path:
    raiz = tmp_path / "projeto"
    for gpu in ("T4", "L4"):
        destino = caminho_sonda_commitada(raiz, gpu)
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(caminho_sonda_commitada(RAIZ_REAL, gpu), destino)
    return raiz


def alterar(raiz: Path, gpu: str, **campos) -> None:
    caminho = caminho_sonda_commitada(raiz, gpu)
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    dados.update(campos)
    caminho.write_text(json.dumps(dados), encoding="utf-8")


def test_sondas_reais_escolhem_a_l4_pelo_empate() -> None:
    decisao = decidir_sonda(RAIZ_REAL, SALDO)
    planos = {gpu: a.unidades_plano for gpu, a in decisao.avaliacoes.items()}
    assert round(planos["L4"], 6) == 106.592219
    assert round(planos["T4"], 6) == 99.338188
    assert (planos["L4"] - planos["T4"]) / planos["T4"] < 0.10
    assert decisao.gpu == "L4"


def test_sondas_reais_confirmam_as_regras() -> None:
    decisao = decidir_sonda(RAIZ_REAL, SALDO)
    l4, t4 = decisao.avaliacoes["L4"], decisao.avaliacoes["T4"]
    assert (l4.precisao, t4.precisao) == ("bfloat16", "float16")
    assert l4.deterministico and t4.deterministico
    assert l4.retomada_identica and t4.retomada_identica
    assert l4.memoria_ok and t4.memoria_ok
    assert l4.leitura_paralela and t4.leitura_paralela
    assert round(l4.segundos_epoca, 1) == 361.2
    assert round(decisao.unidades_gastas, 2) == 4.91
    assert round(decisao.unidades_previstas, 6) == 111.502219
    assert decisao.cabe and decisao.contrariedades == ()


def test_sonda_faltando_e_recusada(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    caminho_sonda_commitada(raiz, "T4").unlink()
    with pytest.raises(FileNotFoundError):
        decidir_sonda(raiz, SALDO)


@pytest.mark.parametrize(
    ("campos", "trecho"),
    [
        ({"commit": "b" * 40}, "commit diferentes"),
        ({"runtime_colab": "outra"}, "runtime_colab diferentes"),
        ({"tiles_regenerados": False}, "não regenerou os tiles"),
    ],
)
def test_sondas_que_nao_se_comparam_sao_recusadas(
    tmp_path: Path, campos, trecho: str
) -> None:
    raiz = montar_raiz(tmp_path)
    alterar(raiz, "T4", **campos)
    with pytest.raises(ValueError, match=trecho):
        decidir_sonda(raiz, SALDO)


def test_sondas_de_versao_desconhecida_sao_recusadas(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    for gpu in ("T4", "L4"):
        alterar(raiz, gpu, hash_regras="c" * 64)
    with pytest.raises(ValueError, match="não é de nenhuma das versões"):
        ler_sondas(raiz)
    with pytest.raises(ValueError, match="não é de nenhuma das versões"):
        decidir_sonda(raiz, SALDO)


def test_saldo_acima_do_inicial_e_recusado(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="196.63"):
        decidir_sonda(montar_raiz(tmp_path), 200.0)


def test_main_imprime_a_escolha_e_o_orcamento(tmp_path: Path, capsys) -> None:
    argv = ["--raiz", str(montar_raiz(tmp_path)), "sonda-decidir", "--saldo", "191.72"]
    assert main(argv) == 0
    saida = capsys.readouterr().out
    assert "GPU escolhida: L4" in saida
    assert "Orçamento: 111.50 de 160 unidades (gasto até aqui: 4.91); cabe" in saida
    assert "Nada contraria as regras." in saida
