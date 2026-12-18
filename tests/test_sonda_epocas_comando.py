"""Testes do subcomando sonda-epocas com o registro real (passo 10w; A82).

Sem torch: rodam na job core. Leem o registro abandonado da parte 2, as duas
sondas e o manifesto do ambiente, commitados como saíram do Colab, e travam
os números da A82: sem divergência (perda 1,0045 → 0,2118), época medida de
179,697 s contra 361,2 s estimados, 65,304038 unidades no plano e 8,05 gastas
com o saldo de 188,58. Mudar um JSON, uma regra ou uma conta quebra estes
testes.
"""

import json
import shutil
from pathlib import Path

import pytest

from concrete_crack.domain.identidade_execucao import hash_das_regras
from concrete_crack.presentation.treino import (
    avaliar_sonda_epocas,
    caminho_ambiente_treino,
    caminho_sonda_commitada,
    caminho_sonda_epocas,
    main,
)

RAIZ_REAL = Path(__file__).resolve().parents[1]
SALDO = 188.58


def montar_raiz(tmp_path: Path) -> Path:
    raiz = tmp_path / "projeto"
    caminhos = [
        caminho_ambiente_treino,
        lambda r: caminho_sonda_commitada(r, "T4"),
        lambda r: caminho_sonda_commitada(r, "L4"),
        lambda r: caminho_sonda_epocas(r, "L4"),
    ]
    for caminho in caminhos:
        destino = caminho(raiz)
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(caminho(RAIZ_REAL), destino)
    return raiz


def alterar_registro(raiz: Path, mudar) -> None:
    caminho = caminho_sonda_epocas(raiz, "L4")
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    mudar(dados)
    caminho.write_text(json.dumps(dados, ensure_ascii=False), encoding="utf-8")


def test_registro_real_nao_diverge() -> None:
    a = avaliar_sonda_epocas(RAIZ_REAL, SALDO)
    assert not a.divergiu
    assert [round(p, 4) for p in a.perdas] == [1.0045, 0.2118]
    assert a.passos_nao_finitos == 0
    assert a.contrariedades == ()


def test_registro_real_trava_a_epoca_e_o_orcamento() -> None:
    a = avaliar_sonda_epocas(RAIZ_REAL, SALDO)
    assert round(a.segundos_epoca, 3) == 179.697
    assert round(a.segundos_epoca_estimada, 1) == 361.2
    assert round(a.razao_estimada_medida, 2) == 2.01
    assert round(a.segundos_passo, 3) == 0.106
    assert round(a.unidades_plano, 6) == 65.304038
    assert round(a.unidades_gastas, 2) == 8.05
    assert round(a.unidades_previstas, 6) == 73.354038
    assert a.cabe


def test_registro_faltando_e_recusado(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    caminho_sonda_epocas(raiz, "L4").unlink()
    with pytest.raises(FileNotFoundError):
        avaliar_sonda_epocas(raiz, SALDO)


def test_registro_nao_abandonado_e_recusado(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    alterar_registro(raiz, lambda d: d.update(status="em execução", motivo=None))
    with pytest.raises(ValueError, match="em execução"):
        avaliar_sonda_epocas(raiz, SALDO)


def test_registro_sem_ambiente_e_recusado(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    alterar_registro(raiz, lambda d: d.update(ambiente=None))
    with pytest.raises(ValueError, match="não rodou"):
        avaliar_sonda_epocas(raiz, SALDO)


@pytest.mark.parametrize(
    ("campo", "valor", "trecho"),
    [("gpu", "T4", "rodou na T4"), ("runtime_colab", "outra", "runtime outra")],
)
def test_outra_gpu_ou_runtime_e_recusada(
    tmp_path: Path, campo: str, valor: str, trecho: str
) -> None:
    raiz = montar_raiz(tmp_path)
    alterar_registro(raiz, lambda d: d["ambiente"].update({campo: valor}))
    with pytest.raises(ValueError, match=trecho):
        avaliar_sonda_epocas(raiz, SALDO)


def test_plano_de_outras_regras_e_recusado(tmp_path: Path) -> None:
    def outras_regras(dados: dict) -> None:
        regras = dados["plano"]["regras"]
        regras["treinos_previstos"] = 11
        dados["plano"]["hash_regras"] = hash_das_regras(regras)

    raiz = montar_raiz(tmp_path)
    alterar_registro(raiz, outras_regras)
    with pytest.raises(ValueError, match="plano da parte 2"):
        avaliar_sonda_epocas(raiz, SALDO)


def test_uma_epoca_so_e_recusada(tmp_path: Path) -> None:
    def uma_epoca(dados: dict) -> None:
        primeira = dados["epocas"][0]
        dados["epocas"] = [primeira]
        dados["duracoes"]["epocas_s"] = (
            primeira["segundos_treino"] + primeira["segundos_validacao"]
        )

    raiz = montar_raiz(tmp_path)
    alterar_registro(raiz, uma_epoca)
    with pytest.raises(ValueError, match="pelo menos 2 épocas"):
        avaliar_sonda_epocas(raiz, SALDO)


def test_saldo_acima_do_antes_da_parte_2_e_recusado(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="191.49"):
        avaliar_sonda_epocas(montar_raiz(tmp_path), 191.50)


def test_main_imprime_a_avaliacao(tmp_path: Path, capsys) -> None:
    argv = ["--raiz", str(montar_raiz(tmp_path)), "sonda-epocas", "--saldo", "188.58"]
    assert main(argv) == 0
    saida = capsys.readouterr().out
    assert "Divergiu: não (perda 1.0045 -> 0.2118; passos não finitos: 0)" in saida
    assert "Época medida: 179.7 s; estimada pela sonda: 361.2 s; razão 2.01" in saida
    assert "Passo da última época: 0.106 s" in saida
    assert "Unidades do plano: 65.30" in saida
    assert "Orçamento: 73.35 de 160 unidades (gasto até aqui: 8.05); cabe" in saida
    assert "Nada contraria as regras." in saida


def test_main_com_erro_devolve_2(tmp_path: Path, capsys) -> None:
    argv = ["--raiz", str(montar_raiz(tmp_path)), "sonda-epocas", "--saldo", "999"]
    assert main(argv) == 2
    assert "191.49" in capsys.readouterr().err
