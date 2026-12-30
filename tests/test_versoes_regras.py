"""Testes das versões das regras (passo 14a; A93).

Sem torch: rodam na job core. A versão 2 daqui é fictícia: herda os 126
campos e acrescenta um. As leituras usam as sondas e o S1 commitados, e
conferem que o veredito não muda quando nasce uma versão, nem quando a versão
atual é trocada por outra que daria o veredito contrário.
"""

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import pytest

from concrete_crack.config.regras import (
    REGRAS,
    REGRAS_V1,
    VERSOES_REGRAS,
    RegrasPreRegistradas,
)
from concrete_crack.domain import registro_execucao as rx
from concrete_crack.domain.identidade_execucao import hash_das_regras
from concrete_crack.domain.versoes_regras import conferir_versoes, versao_do_hash
from concrete_crack.infrastructure.registro_execucao_json import (
    gravar_registro,
    ler_registro,
)
from concrete_crack.presentation import treino
from test_treino_comando import AMBIENTE, montar_raiz, planejar_sem_referencia
from test_treino_escolher import linhas_coerentes

RAIZ_REAL = Path(__file__).resolve().parents[1]
HASH_V1 = "d4d15f29c3cbdbed171581c7ca1b051e6c4e5cc501f189f30150c124063b22f1"
SALDO_SONDAS = 191.72
SALDO_EPOCAS = 188.58


@dataclass(frozen=True, slots=True)
class VersaoFicticia(RegrasPreRegistradas):
    escala_ficticia: str = "nativa"


V2 = VersaoFicticia()


@dataclass(frozen=True)
class A:
    x: float = 1.0
    y: int = 2


@dataclass(frozen=True)
class SoAcrescenta:
    y: int = 2
    x: float = 1.0
    z: int = 3


@dataclass(frozen=True)
class Altera:
    x: float = 1.5
    y: int = 2
    z: int = 3


@dataclass(frozen=True)
class AlteraSoOTipo:
    x: int = 1
    y: int = 2
    z: int = 3


@dataclass(frozen=True)
class Retira:
    x: float = 1.0
    z: int = 3


@dataclass(frozen=True)
class AlteraNaTerceira:
    x: float = 1.0
    y: int = 2
    z: int = 4
    w: int = 5


def hash_de(regras: object) -> str:
    return hash_das_regras(dataclasses.asdict(regras))


@pytest.fixture
def nasce_a_v2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(treino, "VERSOES_REGRAS", (REGRAS_V1, V2))
    monkeypatch.setattr(treino, "REGRAS", V2)


def test_versao_1_esta_congelada() -> None:
    assert len(dataclasses.fields(REGRAS_V1)) == 126
    assert hash_de(REGRAS_V1) == HASH_V1


def test_versoes_reais_so_acrescentam_e_a_atual_e_a_ultima() -> None:
    conferir_versoes(VERSOES_REGRAS)
    assert VERSOES_REGRAS[0] is REGRAS_V1
    assert VERSOES_REGRAS[-1] is REGRAS


def test_versao_que_so_acrescenta_e_aceita_em_qualquer_ordem_dos_campos() -> None:
    conferir_versoes([A(), SoAcrescenta()])
    conferir_versoes([REGRAS_V1, V2])


@pytest.mark.parametrize(
    ("versoes", "trecho"),
    [
        ([], "pelo menos uma versão"),
        ([A(), Altera()], "versão 2 das regras altera x;"),
        ([A(), AlteraSoOTipo()], "versão 2 das regras altera x;"),
        ([A(), Retira()], "versão 2 das regras retira y;"),
        ([A(), A()], "versão 2 das regras não acrescenta nada"),
        (
            [A(), SoAcrescenta(), AlteraNaTerceira()],
            "versão 3 das regras altera z;",
        ),
    ],
)
def test_versao_que_nao_so_acrescenta_e_recusada(versoes, trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        conferir_versoes(versoes)


def test_hash_acha_a_versao_certa() -> None:
    versoes = [A(), SoAcrescenta()]
    assert versao_do_hash(hash_de(A()), versoes) == A()
    assert versao_do_hash(hash_de(SoAcrescenta()), versoes) == SoAcrescenta()


def test_hash_desconhecido_e_recusado() -> None:
    with pytest.raises(ValueError, match=r"c{12} não é de nenhuma .*\(1 a 2\)"):
        versao_do_hash("c" * 64, [A(), SoAcrescenta()])


def test_busca_recusa_versoes_invalidas_mesmo_com_o_hash_presente() -> None:
    with pytest.raises(ValueError, match="altera x"):
        versao_do_hash(hash_de(A()), [A(), Altera()])


def test_leituras_do_s1_e_das_sondas_nao_mudam_com_uma_versao_nova(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def leituras() -> tuple:
        return (
            treino.ler_s1(RAIZ_REAL)[1],
            treino.decidir_sonda(RAIZ_REAL, SALDO_SONDAS),
            treino.avaliar_sonda_epocas(RAIZ_REAL, SALDO_EPOCAS),
        )

    antes = leituras()
    monkeypatch.setattr(treino, "VERSOES_REGRAS", (REGRAS_V1, V2))
    monkeypatch.setattr(treino, "REGRAS", V2)
    assert leituras() == antes


def test_leituras_usam_as_regras_do_registro_e_nao_as_atuais(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    outras = dataclasses.replace(
        REGRAS_V1,
        cldice_frangi_sem_limpeza=0.95,
        queda_minima_curva=0.0001,
        amplitude_maxima_seeds=0.0001,
        queda_relativa_plato=0.5,
        fracao_margem_orcamento=0.1,
        gpu_preferida="T4",
    )
    monkeypatch.setattr(treino, "REGRAS", outras)
    _, leitura = treino.ler_s1(RAIZ_REAL)
    assert not leitura.nao_supera_frangi and not leitura.instavel
    assert [seed.plato_alto for seed in leitura.seeds] == [True, False, False]
    assert treino.decidir_sonda(RAIZ_REAL, SALDO_SONDAS).gpu == "L4"
    assert treino.avaliar_sonda_epocas(RAIZ_REAL, SALDO_EPOCAS).cabe

    raiz = ["--raiz", str(RAIZ_REAL)]
    assert treino.main([*raiz, "ler-s1"]) == 0
    assert treino.main([*raiz, "sonda-decidir", "--saldo", str(SALDO_SONDAS)]) == 0
    assert treino.main([*raiz, "sonda-epocas", "--saldo", str(SALDO_EPOCAS)]) == 0
    saida = capsys.readouterr().out
    assert "(Frangi sem limpeza: 0.7958)" in saida
    assert "(máximo 0.0364)" in saida
    assert saida.count("de 160 unidades") == 2


def planejar(raiz: Path):
    return planejar_sem_referencia(
        raiz, "e1_ficticio", REGRAS_V1.seeds_treino[0], "h", "v", "s1_seed20261205"
    )


@pytest.mark.usefixtures("nasce_a_v2")
def test_plano_novo_usa_a_versao_atual(tmp_path: Path) -> None:
    plano = planejar(montar_raiz(tmp_path)).plano
    assert plano.hash_regras == hash_de(V2) != HASH_V1
    assert plano.regras["escala_ficticia"] == "nativa"
    treino.conferir_regras(plano)


@pytest.mark.usefixtures("nasce_a_v2")
def test_plano_da_versao_antiga_nao_roda_mais() -> None:
    plano = ler_registro(RAIZ_REAL / "experiments" / "s1_seed20261205.json").plano
    with pytest.raises(ValueError, match="As regras do código não são as do plano"):
        treino.conferir_regras(plano)


def test_escolha_final_recusa_um_treino_da_versao_antiga(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raiz = montar_raiz(tmp_path)
    registro = planejar(raiz)
    andamento = rx.mudar_status(registro.andamento, rx.EM_EXECUCAO, REGRAS.n_epocas)
    andamento = dataclasses.replace(andamento, epocas=tuple(linhas_coerentes(30)))
    copia = tmp_path / "drive" / "e1_ficticio.json"
    copia.parent.mkdir()
    gravar_registro(
        dataclasses.replace(registro, andamento=andamento, ambiente=AMBIENTE), copia
    )
    treino.registro_para_escolha(raiz, "e1_ficticio", copia, 190.0)
    monkeypatch.setattr(treino, "VERSOES_REGRAS", (REGRAS_V1, V2))
    monkeypatch.setattr(treino, "REGRAS", V2)
    with pytest.raises(ValueError, match="As regras do código não são as do plano"):
        treino.registro_para_escolha(raiz, "e1_ficticio", copia, 190.0)


def test_planejar_recusa_uma_versao_que_altera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raiz = montar_raiz(tmp_path)
    alterada = VersaoFicticia(n_epocas=40)
    monkeypatch.setattr(treino, "VERSOES_REGRAS", (REGRAS_V1, alterada))
    monkeypatch.setattr(treino, "REGRAS", alterada)
    with pytest.raises(ValueError, match="versão 2 das regras altera n_epocas;"):
        planejar(raiz)
    assert not treino.caminho_registro_execucao(raiz, "e1_ficticio").exists()
