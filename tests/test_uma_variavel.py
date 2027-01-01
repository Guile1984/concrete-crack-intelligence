"""Testes da trava de uma variável por vez (passo 15g; A105; R14).

Sem torch: rodam na job core. A referência é o S1 commitado, que rodou com a
versão 1 das regras e não tem o campo da escala; os planos novos são os da
versão atual. Os campos fictícios testam o que ainda não existe: uma regra nova
que mude o treino.
"""

import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from concrete_crack.config.caminhos import caminho_split
from concrete_crack.config.regras import REGRAS_V2
from concrete_crack.domain.identidade_execucao import hash_das_regras
from concrete_crack.domain.uma_variavel import (
    conferir_quantidade,
    conferir_uma_variavel,
    configuracao_de_treino,
    variaveis_diferentes,
)
from concrete_crack.infrastructure.registro_execucao_json import (
    gravar_registro,
    ler_registro,
    registro_de_dict,
    registro_em_dict,
)
from concrete_crack.presentation import treino
from test_treino_comando import montar_raiz

RAIZ_REAL = Path(__file__).resolve().parents[1]
S1 = "s1_seed20261205"
E1 = "e1_escala2_seed20261205"
SEED = 20261205


@pytest.fixture
def raiz(tmp_path: Path) -> Path:
    raiz = montar_raiz(tmp_path)
    shutil.copytree(RAIZ_REAL / "experiments", raiz / "experiments")
    return raiz


def planejar(raiz: Path, nome: str = "r1", seed: int = SEED, **trocas):
    argumentos = {
        "hipotese": "h",
        "variavel_alterada": "escala",
        "execucao_referencia": S1,
        "escala": 2,
        **trocas,
    }
    return treino.planejar(raiz, nome, seed, **argumentos)


def com_regra(plano, **regras):
    novas = {**plano.regras, **regras}
    return dataclasses.replace(plano, regras=novas, hash_regras=hash_das_regras(novas))


def test_a_escala_reduzida_contra_o_s1_e_aceita_e_relida(raiz: Path) -> None:
    registro = planejar(raiz)
    destino = treino.caminho_registro_execucao(raiz, "r1")
    assert json.loads(destino.read_text(encoding="utf-8"))["plano"]["escala"] == 2
    assert ler_registro(destino) == registro
    assert registro.plano.escala == 2


def test_outra_seed_da_mesma_configuracao_e_aceita(raiz: Path) -> None:
    planejar(raiz, seed=20261206, variavel_alterada="nenhuma", escala=1)


@pytest.mark.parametrize(
    ("trocas", "trecho"),
    [
        ({"variavel_alterada": "nenhuma", "escala": 1}, "nada muda, nem a seed"),
        ({"variavel_alterada": "peso_dice"}, "'peso_dice', e a que muda .* 'escala'"),
        ({"variavel_alterada": "nenhuma"}, "'nenhuma', e a que muda .* 'escala'"),
        ({"seed": 20261206, "escala": 1}, "'escala', e a que muda .* 'nenhuma'"),
        ({"escala": 4}, "A escala 4 não é uma das permitidas"),
        ({"escala": True}, "A escala True não é uma das permitidas"),
    ],
)
def test_plano_que_nao_muda_o_que_declara_e_recusado(
    raiz: Path, trocas: dict, trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        planejar(raiz, **trocas)
    assert not treino.caminho_registro_execucao(raiz, "r1").exists()


def test_referencia_sem_registro_ou_nao_concluida_e_recusada(raiz: Path) -> None:
    with pytest.raises(FileNotFoundError):
        planejar(raiz, execucao_referencia="nao_existe")
    planejar(raiz)
    with pytest.raises(ValueError, match="r1 está planejado; só um"):
        planejar(
            raiz, "r2", 20261206, variavel_alterada="nenhuma", execucao_referencia="r1"
        )


def equivalentes() -> tuple[dict, dict]:
    return treino.EQUIVALENTE_NO_S1, treino.NAO_MUDAM_O_TREINO


def test_duas_variaveis_sao_recusadas_com_os_nomes(raiz: Path) -> None:
    referencia = ler_registro(treino.caminho_registro_execucao(raiz, S1))
    plano = com_regra(planejar(raiz).plano, peso_dice=2.0)
    with pytest.raises(ValueError, match=r"em 2 variáveis \(escala, peso_dice\)"):
        conferir_uma_variavel(plano, referencia, *equivalentes())


def test_regra_nova_que_muda_o_treino_conta_pelo_equivalente(raiz: Path) -> None:
    referencia = ler_registro(treino.caminho_registro_execucao(raiz, S1))
    plano = planejar(raiz).plano
    no_s1, fora = equivalentes()
    com_nova = {**no_s1, "suavizacao": 0.0}
    igual = com_regra(plano, suavizacao=0.0)
    conferir_uma_variavel(igual, referencia, com_nova, fora)
    outra = com_regra(plano, suavizacao=0.1)
    with pytest.raises(ValueError, match="escala, suavizacao"):
        conferir_uma_variavel(outra, referencia, com_nova, fora)
    with pytest.raises(ValueError, match="escala, suavizacao"):
        conferir_uma_variavel(igual, referencia, no_s1, fora)


def test_diferenca_usa_o_texto_canonico() -> None:
    assert variaveis_diferentes({"a": 1, "b": (1, 2)}, {"a": 1.0, "b": [1, 2]}) == ["a"]
    assert variaveis_diferentes({"a": 1}, {"b": 1}) == ["a", "b"]


def test_so_a_escala_separa_o_plano_novo_do_s1(raiz: Path) -> None:
    referencia = ler_registro(treino.caminho_registro_execucao(raiz, S1)).plano
    novo = configuracao_de_treino(planejar(raiz).plano, *equivalentes())
    antigo = configuracao_de_treino(referencia, *equivalentes())
    assert variaveis_diferentes(novo, antigo) == ["escala"]
    assert len(antigo) == 127


def test_conta_configuracoes_e_nao_execucoes(raiz: Path) -> None:
    do_s1 = ler_registro(treino.caminho_registro_execucao(raiz, S1)).plano
    base = planejar(raiz).plano
    nativa = dataclasses.replace(base, escala=1)
    outra_seed = dataclasses.replace(base, seed=20261206)
    p2, p3, p4 = (com_regra(nativa, peso_dice=x) for x in (2.0, 3.0, 4.0))
    conferir_quantidade(
        p3, [do_s1, nativa, base, outra_seed, p2], do_s1, *equivalentes(), 3
    )
    with pytest.raises(ValueError, match="Seria a 4ª configuração .* limite .* 3"):
        conferir_quantidade(p4, [do_s1, base, p2, p3], do_s1, *equivalentes(), 3)


def test_planejar_conta_os_registros_da_pasta(raiz: Path) -> None:
    base = treino.montar_plano(raiz, "p", SEED, "h", "v", S1)
    for n in (2, 3):
        plano = dataclasses.replace(base, experiment_id=f"p{n}")
        treino.gravar_plano(raiz, com_regra(plano, peso_dice=float(n)))
    planejar(raiz)
    planejar(raiz, "r1_de_novo")
    treino.caminho_registro_execucao(raiz, "r1").unlink()
    treino.caminho_registro_execucao(raiz, "r1_de_novo").unlink()
    plano = dataclasses.replace(base, experiment_id="p4")
    treino.gravar_plano(raiz, com_regra(plano, peso_dice=4.0))
    with pytest.raises(ValueError, match="Seria a 4ª configuração"):
        planejar(raiz)


def test_s1_e_lido_como_nativa_e_regravado_sem_mudar_um_byte(
    raiz: Path, tmp_path: Path
) -> None:
    for seed in (5, 6, 7):
        nome = f"s1_seed2026120{seed}.json"
        registro = ler_registro(raiz / "experiments" / nome)
        assert registro.plano.escala == 1
        gravar_registro(registro, tmp_path / nome)
        original = (RAIZ_REAL / "experiments" / nome).read_bytes()
        assert (tmp_path / nome).read_bytes() == original


def test_plano_novo_sem_a_escala_e_recusado(raiz: Path) -> None:
    dados = registro_em_dict(planejar(raiz))
    del dados["plano"]["escala"]
    with pytest.raises(ValueError, match="não diz a escala"):
        registro_de_dict(dados)


def test_main_planeja_na_escala_reduzida(raiz: Path, capsys) -> None:
    argv = ["--raiz", str(raiz), "planejar", "r1", "--seed", str(SEED), "--escala", "2"]
    argv += ["--hipotese", "h", "--variavel", "escala", "--referencia", S1]
    assert treino.main(argv) == 0
    assert f"escala: 2; variável em relação a {S1}: escala" in capsys.readouterr().out
    assert treino.main([*argv[:3], "r2", *argv[4:-3], "nenhuma", *argv[-2:]]) == 2
    assert "a que muda" in capsys.readouterr().err


def test_split_e_registros_de_verdade_continuam_planejaveis(raiz: Path) -> None:
    """Os planos reais da pasta são lidos, e os JSON sem plano são pulados."""
    nomes = [p.experiment_id for p in treino.planos_registrados(raiz)]
    assert nomes == [E1, S1, "s1_seed20261206", "s1_seed20261207", "sonda_epocas_l4"]
    assert caminho_split(raiz).exists()


def test_o_plano_da_reduzida_so_muda_a_escala_em_relacao_ao_s1() -> None:
    """O plano commitado do experimento de resolução, e não um de teste (A107)."""
    pasta = RAIZ_REAL / "experiments"
    plano = ler_registro(pasta / f"{E1}.json").plano
    referencia = ler_registro(pasta / f"{S1}.json")
    assert (plano.experiment_id, plano.escala, plano.seed) == (E1, 2, SEED)
    assert plano.execucao_referencia == S1
    assert plano.hash_regras == hash_das_regras(dataclasses.asdict(REGRAS_V2))
    conferir_uma_variavel(
        plano, referencia, treino.EQUIVALENTE_NO_S1, treino.NAO_MUDAM_O_TREINO
    )
    campos = ("sha256_manifesto", "sha256_split", "fonte_id", "versao_dataset")
    for campo in campos:
        assert getattr(plano, campo) == getattr(referencia.plano, campo), campo
