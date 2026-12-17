"""Testes do serviço da sonda de passos, com dublês (A80, commit 10.3b).

Sem torch: rodam na job core. O relógio é falso e só anda quando os dublês
o mandam andar: 0,25 s em cada leitura de lote, 2 s em cada passo na
precisão mista, 3 s em float32, 0,1 s em cada foto lida e 0,5 s em cada
previsão. Assim, cada tempo medido pode ser conferido à mão. A corrida é
pequena (1 passo de aquecimento, 3 medidos, retomada no passo 2), mas os
papéis das cinco corridas são os da A80.
"""

import dataclasses
import hashlib
import json
import math

import numpy as np
import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.estatisticas_epoca import Passo
from concrete_crack.presentation.treino import caminho_da_sonda, configuracao_da_sonda
from concrete_crack.services.sonda import lotes_da_sonda, sondar

COM = tuple(f"a/{x}_0" for x in range(0, 24, 4))
VAZIOS = tuple(f"b/{x}_0" for x in range(0, 24, 4))
CONFIG = dataclasses.replace(
    configuracao_da_sonda("bfloat16"),
    passos_aquecimento=1,
    passos_medidos=3,
    passo_retomada=2,
    tamanho_lote=2,
)


class Relogio:
    def __init__(self) -> None:
        self.agora = 0.0

    def __call__(self) -> float:
        return self.agora


class Leitor:
    def __init__(self, relogio: Relogio) -> None:
        self.relogio = relogio
        self.lidos: list[tuple[str, ...]] = []

    def ler_lote(self, ids):
        self.relogio.agora += 0.25
        self.lidos.append(tuple(ids))
        return [
            (np.full((4, 4, 3), 100, dtype=np.uint8), np.eye(4, dtype=bool))
            for _ in ids
        ]


class Executor:
    """Lembra os passos que treinou; o hash depende só deles e da precisão."""

    def __init__(self, fabrica, precisao: str, deterministico: bool) -> None:
        self.fabrica = fabrica
        self.precisao = precisao
        self.deterministico = deterministico
        self.passos: list[int] = []
        self.importado = False
        self.liberado = False

    def treinar(self, imagens, mascaras, passo):
        assert not self.liberado, "treinou depois de liberar"
        self.fabrica.relogio.agora += 3.0 if self.precisao == "float32" else 2.0
        self.passos.append(passo)
        if passo in self.fabrica.nao_finitos:
            return Passo(math.nan, 0.5, False), (0.0, 0.0)
        return Passo(0.1, 0.5, False), (0.0, 0.0)

    def pesos_finitos(self):
        return True

    def zerar_pico_memoria(self):
        pass

    def pico_memoria_bytes(self):
        return 1000

    def hash_pesos(self):
        texto = f"{self.precisao}|{self.passos}"
        return hashlib.sha256(texto.encode()).hexdigest()

    def exportar_estado(self):
        return json.dumps(self.passos).encode()

    def importar_estado(self, estado):
        self.passos = json.loads(estado)
        self.importado = True

    def liberar(self):
        self.liberado = True


class Segmentador:
    def __init__(self, relogio: Relogio) -> None:
        self.relogio = relogio

    def mapear(self, imagem):
        self.relogio.agora += 0.5
        return np.zeros(imagem.shape[:2], dtype=np.float32)


class Fabrica:
    def __init__(self, relogio: Relogio, nao_finitos=()) -> None:
        self.relogio = relogio
        self.nao_finitos = set(nao_finitos)
        self.executores: list[Executor] = []
        self.segmentadores: list[str] = []

    def executor(self, precisao, deterministico):
        executor = Executor(self, precisao, deterministico)
        self.executores.append(executor)
        return executor

    def segmentador(self, precisao):
        self.segmentadores.append(precisao)
        return Segmentador(self.relogio)


class Fotos:
    def __init__(self, relogio: Relogio) -> None:
        self.relogio = relogio

    def __iter__(self):
        gabarito = np.zeros((2, 10), dtype=bool)
        gabarito[0, :] = True
        for _ in range(2):
            self.relogio.agora += 0.1
            yield np.zeros((2, 10, 3), dtype=np.uint8), gabarito


def rodar(nao_finitos=()):
    relogio = Relogio()
    fabrica = Fabrica(relogio, nao_finitos)
    leitor = Leitor(relogio)
    resultado = sondar(fabrica, leitor, Fotos(relogio), CONFIG, COM, VAZIOS, relogio)
    return resultado, fabrica, leitor


def test_cinco_corridas_com_a_precisao_e_o_modo_da_a80() -> None:
    resultado, fabrica, _ = rodar()
    criados = [(e.precisao, e.deterministico) for e in fabrica.executores]
    assert criados == [
        ("bfloat16", True),
        ("bfloat16", True),
        ("bfloat16", True),
        ("bfloat16", True),
        ("bfloat16", False),
        ("float32", True),
    ]
    assert sorted(resultado.corridas) == ["R1", "R2", "R3", "R4", "R5"]
    assert fabrica.segmentadores == ["bfloat16"]


def test_aquecimento_fica_fora_e_leitura_separada_da_gpu() -> None:
    resultado, _, _ = rodar()
    r1, r5 = resultado.corridas["R1"], resultado.corridas["R5"]
    assert r1.segundos_leitura == (0.25, 0.25, 0.25)
    assert r1.segundos_gpu == (2.0, 2.0, 2.0)
    assert r5.segundos_gpu == (3.0, 3.0, 3.0)
    assert r1.pico_memoria_bytes == 1000


def test_retomada_troca_de_rede_no_passo_e_termina_igual() -> None:
    resultado, fabrica, _ = rodar()
    antes, depois = fabrica.executores[2], fabrica.executores[3]
    assert antes.passos == [0, 1] and antes.liberado
    assert depois.importado and depois.passos == [0, 1, 2, 3]
    assert resultado.corridas["R3"].hash_pesos == resultado.corridas["R1"].hash_pesos
    assert resultado.corridas["R3"].segundos_gpu == (2.0, 2.0, 2.0)


def test_mesmos_lotes_em_todas_as_corridas() -> None:
    _, _, leitor = rodar()
    lotes = lotes_da_sonda(CONFIG, COM, VAZIOS)
    assert len(lotes) == 4
    assert leitor.lidos == lotes * 5


def test_toda_rede_e_liberada_no_fim() -> None:
    _, fabrica, _ = rodar()
    assert all(executor.liberado for executor in fabrica.executores)


def test_passo_nao_finito_conta_mesmo_no_aquecimento() -> None:
    resultado, _, _ = rodar(nao_finitos={0})
    assert resultado.corridas["R1"].passos_nao_finitos == 1


def test_validacao_cronometrada_em_tres_partes() -> None:
    resultado, _, _ = rodar()
    validacao = resultado.validacao
    assert validacao.segundos_leitura == pytest.approx(0.2)
    assert validacao.segundos_previsao == pytest.approx(1.0)
    assert validacao.segundos_metricas == 0.0
    assert validacao.segundos_total == pytest.approx(1.2)


def test_epoca_curta_demais_e_recusada() -> None:
    with pytest.raises(ValueError, match="a corrida pede 4"):
        lotes_da_sonda(CONFIG, COM[:3], VAZIOS)


def test_configuracao_da_sonda_vem_das_regras() -> None:
    config = configuracao_da_sonda("float16")
    assert config.seed == REGRAS.seeds_treino[0]
    assert (config.passos_aquecimento, config.passos_medidos) == (5, 50)
    assert config.passo_retomada == 25 and config.passos_totais == 55
    assert config.tamanho_lote == REGRAS.tamanho_lote
    assert config.precisao_gpu == "float16"


def test_caminho_da_sonda_usa_a_gpu_em_minusculas(tmp_path) -> None:
    assert caminho_da_sonda(tmp_path, "L4") == tmp_path / "sonda" / "sonda_l4.json"
