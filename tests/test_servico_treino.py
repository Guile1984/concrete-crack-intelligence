"""Testes do serviço de treino com dublês (peça 9, commit 9.5; job core).

Os dublês são propositalmente simples: testam a ordem e a contabilidade da
sessão, não a qualidade do treino (isso é do 9.6, com a U-Net real). O treino
de teste tem 3 épocas, lotes de 2 (1 com fissura e 1 vazio), 2 tiles com
fissura e 3 vazios, ou seja, 2 lotes por época. O segmentador dublê acerta uma
fração da fissura que depende da época, para o Dice de validação variar:
0,5, 0,8 e 0,7 nas épocas 1, 2 e 3.
"""

import dataclasses
import json
import math

import numpy as np
import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain import registro_execucao as rx
from concrete_crack.domain.cabecalho_execucao import Ambiente, Plano, RegistroExecucao
from concrete_crack.domain.estatisticas_epoca import Passo
from concrete_crack.domain.identidade_execucao import hash_das_regras
from concrete_crack.ports.treino import Retomada
from concrete_crack.services.treino import (
    COMPLETO,
    FALHOU,
    ConfiguracaoTreino,
    PortasTreino,
    treinar,
)

N_EPOCAS = 3
LOTE = 2
PASSOS_POR_EPOCA = 2
COM = ("a/0_0", "a/4_0")
VAZIOS = ("b/0_0", "b/4_0", "b/8_0")
ACERTO_POR_EPOCA = {1: 0.5, 2: 0.8, 3: 0.7}


def regras_de_teste() -> dict:
    regras = json.loads(json.dumps(dataclasses.asdict(REGRAS)))
    regras["n_epocas"] = N_EPOCAS
    regras["tamanho_lote"] = LOTE
    return regras


def registro_planejado() -> RegistroExecucao:
    regras = regras_de_teste()
    plano = Plano(
        experiment_id="teste_servico",
        hipotese="O serviço segue a ordem das peças.",
        variavel_alterada="nenhuma",
        execucao_referencia="nenhuma",
        fonte_id="ccsd",
        versao_dataset="teste",
        sha256_manifesto="1" * 64,
        sha256_split="2" * 64,
        seed=REGRAS.seeds_treino[0],
        regras=regras,
        hash_regras=hash_das_regras(regras),
    )
    return RegistroExecucao(plano=plano, andamento=rx.Andamento())


AMBIENTE = Ambiente(
    commit="a" * 40,
    alteracoes_nao_commitadas=False,
    precisao="float32",
    modo_deterministico=True,
    gpu="CPU",
    unidades_antes=0.0,
    versoes={"python": "3.12"},
    runtime_colab="nenhuma",
    inicio="2026-12-13T16:00:00-03:00",
)


def configuracao(**outros) -> ConfiguracaoTreino:
    propositos = dict(REGRAS.propositos_semente)
    campos = {
        "n_epocas": N_EPOCAS,
        "tamanho_lote": LOTE,
        "razao_vazios": REGRAS.razao_vazios_por_fissura,
        "proposito_lotes": propositos["lotes"],
        "proposito_aumento": propositos["aumento"],
        "orientacoes": REGRAS.orientacoes_aumento,
        "faixa_brilho": REGRAS.faixa_brilho,
        "faixa_contraste": REGRAS.faixa_contraste,
        "limiares": REGRAS.limiares_frangi,
        "n_candidatos": REGRAS.n_candidatos_checkpoint,
        "copias_last": REGRAS.copias_last,
        "passos_por_epoca": PASSOS_POR_EPOCA,
        "gpu": "CPU",
    }
    campos.update(outros)
    return ConfiguracaoTreino(**campos)


class Diario:
    """Anota, em ordem, o que o serviço pediu ao armazém e ao gravador."""

    def __init__(self) -> None:
        self.eventos: list[str] = []


class Executor:
    def __init__(
        self, diario: Diario, queda_no_passo=None, nao_finitos=(), pesos_ok=True
    ):
        self.diario = diario
        self.queda_no_passo = queda_no_passo
        self.nao_finitos = set(nao_finitos)
        self.pesos_ok = pesos_ok
        self.passos: list[int] = []

    def treinar(self, imagens, mascaras, passo):
        if passo == self.queda_no_passo:
            raise RuntimeError("queda simulada do Colab")
        assert imagens.shape == (LOTE, 3, 4, 4) and mascaras.shape == (LOTE, 1, 4, 4)
        self.passos.append(passo)
        if passo in self.nao_finitos:
            return Passo(math.nan, 0.5, False), (1e-3, 1e-4)
        return Passo(0.1 + passo / 100, 0.5, False), (1e-3 - passo * 1e-5, 1e-4)

    def pesos_finitos(self):
        return self.pesos_ok

    def zerar_pico_memoria(self):
        pass

    def pico_memoria_bytes(self):
        return 1000


class Leitor:
    def ler_lote(self, ids):
        return [
            (np.full((4, 4, 3), 100, dtype=np.uint8), np.eye(4, dtype=bool))
            for _ in ids
        ]


class Segmentador:
    """Acerta, em cada foto, a fração da fissura da época atual."""

    def __init__(self, executor: Executor) -> None:
        self.executor = executor

    def mapear(self, imagem):
        epoca = self.executor.passos[-1] // PASSOS_POR_EPOCA + 1
        mapa = np.zeros(imagem.shape[:2], dtype=np.float32)
        acertos = round(ACERTO_POR_EPOCA[epoca] * 10)
        mapa[0, :acertos] = 0.9
        return mapa


def fotos():
    gabarito = np.zeros((2, 10), dtype=bool)
    gabarito[0, :] = True
    imagem = np.zeros((2, 10, 3), dtype=np.uint8)
    return [(imagem, gabarito), (imagem, gabarito)]


class Armazem:
    """O "disco" dos checkpoints, compartilhado entre sessões."""

    def __init__(self, diario: Diario, falhar_last_na_epoca=None) -> None:
        self.diario = diario
        self.falhar_last_na_epoca = falhar_last_na_epoca
        self.last: Retomada | None = None
        self.candidatos: dict[int, object] = {}

    def retomar(self):
        return self.last

    def gravar_last(self, retomada):
        if retomada.epoca == self.falhar_last_na_epoca:
            self.falhar_last_na_epoca = None
            raise RuntimeError("queda entre o registro e o last")
        self.diario.eventos.append(f"last {retomada.epoca}")
        self.last = retomada

    def gravar_candidato(self, candidato):
        self.diario.eventos.append(f"candidato {candidato.epoca}")
        self.candidatos[candidato.epoca] = candidato

    def apagar_candidato(self, epoca):
        self.diario.eventos.append(f"apaga {epoca}")
        self.candidatos.pop(epoca, None)


class Gravador:
    def __init__(self, diario: Diario) -> None:
        self.diario = diario
        self.registro: RegistroExecucao | None = None

    def gravar(self, registro):
        self.diario.eventos.append(f"registro {len(registro.andamento.epocas)}")
        self.registro = registro


def portas(diario, armazem, gravador, **do_executor) -> PortasTreino:
    executor = Executor(diario, **do_executor)
    return PortasTreino(
        executor=executor,
        leitor=Leitor(),
        segmentador=Segmentador(executor),
        fotos=fotos(),
        armazem=armazem,
        gravador=gravador,
        relogio=lambda: 0.0,
        agora=lambda: "2026-12-13T17:00:00-03:00",
    )


def sessao(registro, armazem, gravador, diario=None, **do_executor):
    diario = diario or armazem.diario
    return treinar(
        registro,
        AMBIENTE,
        configuracao(),
        COM,
        VAZIOS,
        portas(diario, armazem, gravador, **do_executor),
    )


def sem_queda():
    diario = Diario()
    armazem, gravador = Armazem(diario), Gravador(diario)
    resultado = sessao(registro_planejado(), armazem, gravador)
    return resultado, armazem, diario


def test_sessao_completa_treina_as_3_epocas_e_fica_em_execucao() -> None:
    resultado, armazem, _ = sem_queda()
    assert resultado.situacao == COMPLETO
    assert resultado.epocas_nesta_sessao == 3
    andamento = resultado.registro.andamento
    assert andamento.status == rx.EM_EXECUCAO
    assert [linha.passo for linha in andamento.epocas] == [2, 4, 6]
    assert resultado.registro.ambiente == AMBIENTE
    assert armazem.last == Retomada(3, 6, armazem.last.candidatos)


def test_validacao_e_candidatos_seguem_o_dice_de_cada_epoca() -> None:
    resultado, armazem, _ = sem_queda()
    dices = [linha.dice_validacao for linha in resultado.registro.andamento.epocas]
    assert dices == pytest.approx([2 * 0.5 / 1.5, 2 * 0.8 / 1.8, 2 * 0.7 / 1.7])
    assert [c.epoca for c in armazem.last.candidatos] == [2, 3, 1]
    assert sorted(armazem.candidatos) == [1, 2, 3]


def test_perdas_e_etas_da_linha_vem_dos_passos_da_epoca() -> None:
    resultado, _, _ = sem_queda()
    segunda = resultado.registro.andamento.epocas[1]
    assert segunda.perda_bce == pytest.approx((0.12 + 0.13) / 2)
    assert segunda.eta_decoder == pytest.approx(1e-3 - 3e-5)


def test_ordem_no_fim_de_cada_epoca_candidato_registro_last() -> None:
    _, _, diario = sem_queda()
    assert diario.eventos == [
        "registro 0",
        "candidato 1",
        "registro 1",
        "last 1",
        "candidato 2",
        "registro 2",
        "last 2",
        "candidato 3",
        "registro 3",
        "last 3",
    ]


def test_queda_no_meio_da_epoca_e_retomada_dao_o_mesmo_registro() -> None:
    referencia, armazem_ref, _ = sem_queda()
    diario = Diario()
    armazem, gravador = Armazem(diario), Gravador(diario)
    with pytest.raises(RuntimeError, match="queda simulada"):
        sessao(registro_planejado(), armazem, gravador, queda_no_passo=5)
    retomado = sessao(gravador.registro, armazem, gravador)
    assert retomado.epocas_nesta_sessao == 1
    assert retomado.registro.andamento.epocas == referencia.registro.andamento.epocas
    assert retomado.registro.andamento.retomadas == (
        rx.EventoRetomada(2, 0, "2026-12-13T17:00:00-03:00", "CPU"),
    )
    assert armazem.last == armazem_ref.last


def test_queda_entre_registro_e_last_corta_a_linha_na_retomada() -> None:
    referencia, _, _ = sem_queda()
    diario = Diario()
    armazem, gravador = Armazem(diario, falhar_last_na_epoca=3), Gravador(diario)
    with pytest.raises(RuntimeError, match="entre o registro e o last"):
        sessao(registro_planejado(), armazem, gravador)
    assert len(gravador.registro.andamento.epocas) == 3
    retomado = sessao(gravador.registro, armazem, gravador)
    assert retomado.registro.andamento.epocas == referencia.registro.andamento.epocas
    assert retomado.registro.andamento.retomadas[0].linhas_cortadas == 1


def test_pesos_nao_finitos_levam_a_falhou_sem_linha_e_sem_last() -> None:
    diario = Diario()
    armazem, gravador = Armazem(diario), Gravador(diario)
    resultado = sessao(registro_planejado(), armazem, gravador, pesos_ok=False)
    assert resultado.situacao == FALHOU
    assert resultado.registro.andamento.status == rx.FALHOU
    assert "época 1" in resultado.registro.motivo
    assert resultado.registro.andamento.epocas == ()
    assert armazem.last is None


def test_epoca_sem_passo_finito_leva_a_falhou() -> None:
    diario = Diario()
    armazem, gravador = Armazem(diario), Gravador(diario)
    resultado = sessao(registro_planejado(), armazem, gravador, nao_finitos={0, 1})
    assert resultado.situacao == FALHOU
    assert "Nenhum passo" in resultado.registro.motivo


def test_passo_nao_finito_isolado_e_contado_e_o_treino_segue() -> None:
    diario = Diario()
    armazem, gravador = Armazem(diario), Gravador(diario)
    resultado = sessao(registro_planejado(), armazem, gravador, nao_finitos={1})
    assert resultado.situacao == COMPLETO
    assert resultado.registro.andamento.epocas[0].passos_nao_finitos == 1


@pytest.mark.parametrize(
    ("outros", "trecho"),
    [({"n_epocas": 30}, "n_epocas"), ({"proposito_aumento": 9}, "proposito_aumento")],
)
def test_configuracao_diferente_das_regras_do_plano_e_recusada(outros, trecho) -> None:
    diario = Diario()
    with pytest.raises(ValueError, match=trecho):
        treinar(
            registro_planejado(),
            AMBIENTE,
            configuracao(**outros),
            COM,
            VAZIOS,
            portas(diario, Armazem(diario), Gravador(diario)),
        )


def test_epoca_com_outro_numero_de_lotes_e_recusada() -> None:
    diario = Diario()
    with pytest.raises(ValueError, match="lotes"):
        treinar(
            registro_planejado(),
            AMBIENTE,
            configuracao(passos_por_epoca=3),
            COM,
            VAZIOS,
            portas(diario, Armazem(diario), Gravador(diario)),
        )


def test_registro_em_status_final_nao_volta_a_treinar() -> None:
    falho = registro_planejado()
    falho = dataclasses.replace(
        falho, andamento=rx.Andamento(status=rx.ABANDONADO), motivo="teste"
    )
    diario = Diario()
    with pytest.raises(ValueError, match="não volta a treinar"):
        sessao(falho, Armazem(diario), Gravador(diario))
