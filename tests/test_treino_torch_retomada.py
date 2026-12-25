"""A retomada com os checkpoints reais em disco (A88; job dl, marcador torch).

O treino de 5 épocas do ``test_servico_treino_retomada``, mas com o
``ArmazemTorch`` e o ``GuardaCheckpoints`` de verdade, sobre uma rede de um
neurônio: a queda, a perda do ``last`` mais novo e a perda do arquivo de um
candidato acontecem nos arquivos.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.identidade_execucao import IdentidadeExecucao
from concrete_crack.services.treino import COMPLETO
from test_servico_treino import AMBIENTE, Diario, Gravador
from test_servico_treino_retomada import EPOCAS, registro_de_5_epocas, sessao

pytestmark = pytest.mark.torch


def armazem_real(pasta: Path, cair_no_last: int | None = None):
    """Objetos novos de uma sessão, com os arquivos em ``pasta``."""
    import torch

    from concrete_crack.infrastructure.checkpoints import GuardaCheckpoints
    from concrete_crack.infrastructure.treino_torch import ArmazemTorch

    class ArmazemQueCai(ArmazemTorch):
        diario = Diario()
        copias = REGRAS.copias_last

        def gravar_last(self, retomada) -> None:
            if retomada.epoca == cair_no_last:
                raise RuntimeError("queda do Colab ao gravar o last")
            super().gravar_last(retomada)

    modelo = torch.nn.Linear(1, 1)
    passo = SimpleNamespace(
        modelo=modelo,
        otimizador=torch.optim.AdamW(modelo.parameters()),
        escalador=None,
        precisao=AMBIENTE.precisao,
    )
    plano = registro_de_5_epocas().plano
    return ArmazemQueCai(
        GuardaCheckpoints(pasta, REGRAS.copias_last),
        passo,
        IdentidadeExecucao(AMBIENTE.commit, plano.hash_regras),
        plano.seed,
    )


def epocas_dos_candidatos(pasta: Path) -> list[int]:
    return sorted(int(p.stem.split("_e")[1]) for p in pasta.glob("candidato_e*.pt"))


@pytest.mark.parametrize("perder_o_mais_novo", [False, True])
@pytest.mark.parametrize("epoca", [4, 5])
def test_queda_com_troca_de_candidato_e_retomavel_nos_arquivos(
    tmp_path: Path, epoca: int, perder_o_mais_novo: bool
) -> None:
    from concrete_crack.infrastructure.gravacao_conferida import mais_recente

    gravador = Gravador(Diario())
    with pytest.raises(RuntimeError, match="queda do Colab"):
        sessao(registro_de_5_epocas(), armazem_real(tmp_path, epoca), gravador)
    if perder_o_mais_novo:
        vagas = {
            mais_recente([vaga]).recibo.epoca: vaga
            for vaga in armazem_real(tmp_path).guarda.vagas()
        }
        assert sorted(vagas) == [epoca - 2, epoca - 1]
        vagas[epoca - 1].unlink()
    resultado = sessao(gravador.registro, armazem_real(tmp_path), gravador)
    assert resultado.situacao == COMPLETO
    assert [linha.epoca for linha in resultado.registro.andamento.epocas] == list(
        range(1, EPOCAS + 1)
    )
    assert set(epocas_dos_candidatos(tmp_path)) >= {3, 4, 5}


def cair_na_epoca_5(pasta: Path) -> Gravador:
    """Deixa em disco os ``last`` das épocas 3 e 4 e os candidatos 1 a 5."""
    gravador = Gravador(Diario())
    with pytest.raises(RuntimeError, match="queda do Colab"):
        sessao(registro_de_5_epocas(), armazem_real(pasta, 5), gravador)
    assert epocas_dos_last(pasta) == [3, 4]
    return gravador


def epocas_dos_last(pasta: Path) -> list[int]:
    from concrete_crack.infrastructure.gravacao_conferida import validas_da_mais_nova

    vagas = armazem_real(pasta).guarda.vagas()
    return sorted(c.recibo.epoca for c in validas_da_mais_nova(vagas))


def perder(pasta: Path, epoca: int) -> None:
    """O arquivo do candidato não chegou ao Drive."""
    (pasta / f"candidato_e{epoca:02d}.pt").unlink()


def corromper(pasta: Path, epoca: int) -> None:
    """O arquivo chegou ao Drive pela metade."""
    arquivo = pasta / f"candidato_e{epoca:02d}.pt"
    arquivo.write_bytes(arquivo.read_bytes()[:-1])


@pytest.mark.parametrize("estragar", [perder, corromper])
def test_last_com_candidato_estragado_da_lugar_ao_anterior(
    tmp_path: Path, estragar
) -> None:
    """A época 4 só está no top do ``last`` da 4; o da 3 cita 1, 2 e 3."""
    gravador = cair_na_epoca_5(tmp_path)
    estragar(tmp_path, 4)
    resultado = sessao(gravador.registro, armazem_real(tmp_path), gravador)
    assert resultado.situacao == COMPLETO
    assert resultado.epocas_nesta_sessao == 2
    assert resultado.registro.andamento.retomadas[-1].da_epoca == 3
    assert set(epocas_dos_candidatos(tmp_path)) >= {3, 4, 5}


def test_depois_de_voltar_o_last_bom_nao_e_sobrescrito(tmp_path: Path) -> None:
    gravador = cair_na_epoca_5(tmp_path)
    perder(tmp_path, 4)
    armazem = armazem_real(tmp_path)
    boa = next(c for c in armazem.guarda.vagas() if c.name == "last_1.pt")
    antes = boa.read_bytes()
    retomada = armazem.retomar()
    assert retomada.epoca == 3
    assert epocas_dos_last(tmp_path) == [3]
    armazem.gravar_last(retomada)
    assert boa.read_bytes() == antes
    # e uma segunda queda, antes do last da época 4, continua retomável
    with pytest.raises(RuntimeError, match="queda do Colab"):
        sessao(gravador.registro, armazem_real(tmp_path, 4), gravador)
    resultado = sessao(gravador.registro, armazem_real(tmp_path), gravador)
    assert resultado.situacao == COMPLETO


def test_sem_nenhum_last_completo_recusa_e_nada_e_apagado(tmp_path: Path) -> None:
    """A época 3 está no top dos dois ``last``: sem ela, nenhum serve."""
    gravador = cair_na_epoca_5(tmp_path)
    perder(tmp_path, 3)
    antes = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(
        RuntimeError, match=r"da época 4 cita \[3\]; o da época 3 cita \[3\]"
    ):
        sessao(gravador.registro, armazem_real(tmp_path), gravador)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == antes
