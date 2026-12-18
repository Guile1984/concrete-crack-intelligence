"""Testes do subcomando escolher sem torch (passo 11c; A77, item 4; A79).

Rodam na job core. Usam a raiz temporária e o plano de brinquedo do
``test_treino_comando``, uma cópia "em execução" com 30 épocas cujo top pelo
Dice é 30, 29 e 28, uma fábrica de brinquedo e 2 fotos de 9 × 9 pixels com a
fissura vertical do ``test_escolha_final``. A fábrica faz o top do Dice
perder no clDice: a época 30 prevê a fissura a 0,5 e um risco fora dela a
0,9 (clDice máximo 2/3, nos limiares até 0,45), e as épocas 29 e 28 preveem a
fissura a 0,9 e o risco a 0,3 (clDice 1 a partir de 0,35). Vence a 29, que
empata com a 28 no clDice e tem o Dice maior, e as ordens diferem.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain import registro_execucao as rx
from concrete_crack.domain.candidatos import Candidato, atualizar_candidatos
from concrete_crack.infrastructure.registro_execucao_json import (
    gravar_registro,
    ler_registro,
)
from concrete_crack.presentation.treino import (
    caminho_registro_execucao,
    escolher,
    main,
    pasta_local_do_treino,
    registro_concluido,
    registro_para_escolha,
)
from test_sonda import linha
from test_treino_comando import AMBIENTE, ID, montar_raiz, planejar_padrao

SALDO_DEPOIS = 192.5
FOTOS_NOMES = ("rgb/001.jpg", "rgb/019.jpg")


def linhas_coerentes(n: int) -> list:
    """n linhas com Dice crescente e a marca de candidata que a regra dá."""
    linhas, top = [], ()
    for epoca in range(1, n + 1):
        dice = 0.5 + epoca / 100
        atualizacao = atualizar_candidatos(
            top, Candidato(epoca, dice, 0.45), REGRAS.n_candidatos_checkpoint
        )
        top = atualizacao.candidatos
        linhas.append(
            dataclasses.replace(
                linha(epoca, 1.0 - epoca / 100),
                dice_validacao=dice,
                limiar=0.45,
                entrou_candidatos=atualizacao.entrou,
            )
        )
    return linhas


def copia_no_drive(tmp_path: Path, registro, n_epocas: int = 30) -> Path:
    andamento = rx.mudar_status(registro.andamento, rx.EM_EXECUCAO, REGRAS.n_epocas)
    andamento = dataclasses.replace(andamento, epocas=tuple(linhas_coerentes(n_epocas)))
    copia = dataclasses.replace(registro, andamento=andamento, ambiente=AMBIENTE)
    destino = tmp_path / "drive" / f"{ID}.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    gravar_registro(copia, destino)
    return destino


class Segmentador:
    def __init__(self, fissura: float, risco: float) -> None:
        self.fissura, self.risco = fissura, risco

    def mapear(self, imagem: np.ndarray) -> np.ndarray:
        mapa = np.zeros(imagem.shape[:2])
        mapa[1:8, 4] = self.fissura
        mapa[1:8, 1] = self.risco
        return mapa


class Fabrica:
    def sha256(self, epoca: int) -> str:
        return f"{epoca:02d}" * 32

    def segmentador(self, candidato: Candidato) -> Segmentador:
        if candidato.epoca == 30:
            return Segmentador(0.5, 0.9)
        return Segmentador(0.9, 0.3)


def fotos() -> list:
    gabarito = np.zeros((9, 9), dtype=bool)
    gabarito[1:8, 4] = True

    def carregar():
        return np.zeros((9, 9, 3), dtype=np.uint8), gabarito

    return [(nome, carregar) for nome in FOTOS_NOMES]


def preparar(tmp_path: Path, n_epocas: int = 30) -> tuple[Path, Path]:
    raiz = montar_raiz(tmp_path)
    copia = copia_no_drive(tmp_path, planejar_padrao(raiz), n_epocas)
    return raiz, copia


def test_escolher_grava_o_registro_concluido(tmp_path: Path) -> None:
    raiz, copia = preparar(tmp_path)
    registro, medidas = escolher(
        raiz, ID, copia, SALDO_DEPOIS, fabrica=Fabrica(), fotos=fotos()
    )
    assert [m.candidato.epoca for m in medidas] == [30, 29, 28]
    assert [m.cldice for m in medidas] == pytest.approx([2 / 3, 1.0, 1.0])
    lido = ler_registro(caminho_registro_execucao(raiz, ID))
    assert lido == registro
    assert lido.andamento.status == rx.CONCLUIDO
    resultado = lido.resultado
    assert resultado.melhor_epoca == 29
    assert resultado.limiar == 0.45
    assert resultado.ordem_difere
    assert resultado.unidades_depois == SALDO_DEPOIS
    assert sorted(resultado.hashes_checkpoints) == [
        "candidato_e28.pt",
        "candidato_e29.pt",
        "candidato_e30.pt",
    ]
    assert resultado.observacoes.startswith("Leitura da seed (A79): pico na época 30")


def test_escolher_guarda_o_cache_na_pasta_local(tmp_path: Path) -> None:
    raiz, copia = preparar(tmp_path)
    escolher(raiz, ID, copia, SALDO_DEPOIS, fabrica=Fabrica(), fotos=fotos())
    cache = pasta_local_do_treino(raiz, ID) / "cache_escolha"
    assert sorted(p.name for p in cache.iterdir()) == ["e28", "e29", "e30"]
    assert sorted(p.name for p in (cache / "e29").iterdir()) == [
        "rgb__001.jpg.json",
        "rgb__019.jpg.json",
    ]


def test_registro_ja_concluido_nao_se_reabre(tmp_path: Path) -> None:
    raiz, copia = preparar(tmp_path)
    escolher(raiz, ID, copia, SALDO_DEPOIS, fabrica=Fabrica(), fotos=fotos())
    with pytest.raises(ValueError, match="não se reabre"):
        registro_para_escolha(raiz, ID, copia, SALDO_DEPOIS)


def test_treino_incompleto_e_recusado(tmp_path: Path) -> None:
    raiz, copia = preparar(tmp_path, n_epocas=29)
    with pytest.raises(ValueError, match="com 29 épocas"):
        registro_para_escolha(raiz, ID, copia, SALDO_DEPOIS)


def test_saldo_acima_do_de_antes_e_recusado(tmp_path: Path) -> None:
    raiz, copia = preparar(tmp_path)
    with pytest.raises(ValueError, match="199.4"):
        registro_para_escolha(raiz, ID, copia, 199.5)


def test_copia_de_outro_plano_e_recusada(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    registro = planejar_padrao(raiz)
    outro = dataclasses.replace(
        registro, plano=dataclasses.replace(registro.plano, hipotese="Outra.")
    )
    copia = copia_no_drive(tmp_path, outro)
    with pytest.raises(ValueError, match="outro plano"):
        registro_para_escolha(raiz, ID, copia, SALDO_DEPOIS)


def test_medidas_de_outros_candidatos_sao_recusadas(tmp_path: Path) -> None:
    raiz, copia = preparar(tmp_path)
    registro = registro_para_escolha(raiz, ID, copia, SALDO_DEPOIS)
    _, medidas = escolher(
        raiz, ID, copia, SALDO_DEPOIS, fabrica=Fabrica(), fotos=fotos()
    )
    with pytest.raises(ValueError, match="não são dos candidatos"):
        registro_concluido(
            registro, medidas[:2], SALDO_DEPOIS, {}, "2026-12-18T15:00:00-03:00"
        )


def test_main_sem_a_copia_devolve_2(tmp_path: Path, capsys) -> None:
    raiz = montar_raiz(tmp_path)
    planejar_padrao(raiz)
    argv = [
        "--raiz",
        str(raiz),
        "escolher",
        ID,
        "--de",
        str(tmp_path / "nao_existe.json"),
        "--saldo-depois",
        "190",
    ]
    assert main(argv) == 2
    assert "Erro" in capsys.readouterr().err
