"""Testes do subcomando escolher sem torch (passo 11c; A77, item 4; A79).

Rodam na job core. Usam a raiz temporária e o plano de brinquedo do
``test_treino_comando``, uma cópia "em execução" com 30 épocas cujo top pelo
Dice é 30, 29 e 28, uma fábrica de brinquedo e 2 fotos de 9 × 9 pixels com a
fissura vertical do ``test_escolha_final``. A fábrica faz o top do Dice de
época perder no clDice: a época 30 prevê a fissura a 0,5 e um risco fora dela
a 0,9 (clDice máximo 2/3, nos limiares até 0,45); a 29, a fissura a 0,9 e o
risco a 0,3 (clDice 1 a partir de 0,35); a 28, o risco a 0,5 (clDice 1 a
partir de 0,55). O Dice refeito no limiar dos candidatos, 0,45, é 2/3, 1 e
2/3 (2 × 7 / 21 com o risco). Vence a 29, que empata com a 28 no clDice e tem
o Dice refeito maior; as duas ordens são 29, 28 e 30, e só pareceriam
diferentes com o Dice de época, que cresce até a 30 (A90).
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from concrete_crack.config.caminhos import caminho_manifesto_pixels
from concrete_crack.config.regras import REGRAS
from concrete_crack.domain import registro_execucao as rx
from concrete_crack.domain.cabecalho_execucao import AmbienteEscolha
from concrete_crack.domain.candidatos import Candidato, atualizar_candidatos
from concrete_crack.infrastructure.arquivos import sha256_do_arquivo
from concrete_crack.infrastructure.registro_execucao_json import (
    gravar_registro,
    ler_registro,
)
from concrete_crack.presentation.treino import (
    caminho_registro_execucao,
    main,
    pasta_local_do_treino,
    registro_concluido,
    registro_para_escolha,
)
from concrete_crack.presentation.treino import escolher as escolher_real
from test_sonda import linha
from test_treino_comando import AMBIENTE, ID, montar_raiz, planejar_padrao

SALDO_DEPOIS = 192.5
FOTOS_NOMES = ("rgb/001.jpg", "rgb/019.jpg")
AMBIENTE_ESCOLHA = AmbienteEscolha(
    "e" * 40, "a" * 40, "float32", 0.5, {"python": "3.12", "scikit-image": "0.26.0"}
)


def escolher(*args, **kwargs):
    """O ``escolher`` com o ambiente de brinquedo: a raiz não é um Git."""
    return escolher_real(*args, ambiente=AMBIENTE_ESCOLHA, **kwargs)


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
        return Segmentador(0.9, 0.5 if candidato.epoca == 28 else 0.3)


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
    assert not resultado.ordem_difere
    assert [f.candidato.epoca for f in resultado.finalistas] == [30, 29, 28]
    assert [f.dice_previsao for f in resultado.finalistas] == pytest.approx(
        [2 / 3, 1.0, 2 / 3]
    )
    assert [f.limiar_cldice for f in resultado.finalistas] == [0.05, 0.35, 0.55]
    assert resultado.ambiente_escolha == AMBIENTE_ESCOLHA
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


class Queda(Exception):
    """A interrupção de brinquedo, no meio da escolha."""


def fotos_com_queda_na_segunda() -> list:
    primeira, (nome, _) = fotos()

    def cair():
        raise Queda

    return [primeira, (nome, cair)]


def interromper(tmp_path: Path) -> tuple[Path, Path]:
    """Uma escolha que cai na segunda foto do primeiro candidato, o e30."""
    raiz, copia = preparar(tmp_path)
    with pytest.raises(Queda):
        escolher(
            raiz,
            ID,
            copia,
            SALDO_DEPOIS,
            fabrica=Fabrica(),
            fotos=fotos_com_queda_na_segunda(),
        )
    pasta = pasta_local_do_treino(raiz, ID) / "cache_escolha"
    assert [p.name for p in pasta.rglob("*.json")] == ["rgb__001.jpg.json"]
    return raiz, copia


def test_cache_novo_leva_a_chave_completa(tmp_path: Path) -> None:
    raiz, _ = interromper(tmp_path)
    pasta = pasta_local_do_treino(raiz, ID) / "cache_escolha"
    dados = json.loads((pasta / "e30" / "rgb__001.jpg.json").read_text("utf-8"))
    plano = ler_registro(caminho_registro_execucao(raiz, ID)).plano
    assert dados["formato"] == 2
    assert dados["chave"] == {
        "limiares": list(REGRAS.limiares_frangi),
        "sobreposicao": 0.5,
        "metodo_esqueleto": "zhang",
        "escala": 1,
        "lado": 512,
        "precisao": "float32",
        "hash_regras": plano.hash_regras,
        "sha256_manifesto_pixels": sha256_do_arquivo(caminho_manifesto_pixels(raiz)),
        "arvore_src": "a" * 40,
        "versoes": {"python": "3.12", "scikit-image": "0.26.0"},
    }


def test_escolha_interrompida_continua_do_cache(tmp_path: Path) -> None:
    raiz, copia = interromper(tmp_path)
    do_cache: list[bool] = []
    escolher(
        raiz,
        ID,
        copia,
        SALDO_DEPOIS,
        progresso=lambda *andamento: do_cache.append(andamento[-1]),
        fabrica=Fabrica(),
        fotos=fotos(),
    )
    assert do_cache == [True, False, False, False, False, False]


def test_biblioteca_atualizada_no_meio_para_a_escolha(tmp_path: Path) -> None:
    raiz, copia = interromper(tmp_path)
    novo = dataclasses.replace(
        AMBIENTE_ESCOLHA, versoes={"python": "3.12", "scikit-image": "0.27.0"}
    )
    trecho = r"versoes.scikit-image \(gravado 0.26.0, agora 0.27.0\)"
    with pytest.raises(ValueError, match=trecho):
        escolher_real(
            raiz,
            ID,
            copia,
            SALDO_DEPOIS,
            fabrica=Fabrica(),
            fotos=fotos(),
            ambiente=novo,
        )
    registro = ler_registro(caminho_registro_execucao(raiz, ID))
    assert registro.andamento.status == rx.PLANEJADO


def test_codigo_trocado_no_meio_para_a_escolha(tmp_path: Path) -> None:
    raiz, copia = interromper(tmp_path)
    novo = dataclasses.replace(AMBIENTE_ESCOLHA, arvore_src="b" * 40)
    trecho = f"chave.arvore_src .gravado {'a' * 40}, agora {'b' * 40}"
    with pytest.raises(ValueError, match=trecho):
        escolher_real(
            raiz,
            ID,
            copia,
            SALDO_DEPOIS,
            fabrica=Fabrica(),
            fotos=fotos(),
            ambiente=novo,
        )


def test_commit_que_nao_mexe_em_src_nao_para_a_escolha(tmp_path: Path) -> None:
    raiz, copia = interromper(tmp_path)
    novo = dataclasses.replace(AMBIENTE_ESCOLHA, commit="d" * 40)
    registro, _ = escolher_real(
        raiz,
        ID,
        copia,
        SALDO_DEPOIS,
        fabrica=Fabrica(),
        fotos=fotos(),
        ambiente=novo,
    )
    assert registro.resultado.ambiente_escolha == novo


def test_manifesto_de_pixels_trocado_no_meio_para_a_escolha(tmp_path: Path) -> None:
    raiz, copia = interromper(tmp_path)
    manifesto = caminho_manifesto_pixels(raiz)
    manifesto.write_bytes(manifesto.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="chave.sha256_manifesto_pixels"):
        escolher(raiz, ID, copia, SALDO_DEPOIS, fabrica=Fabrica(), fotos=fotos())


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
            registro,
            medidas[:2],
            SALDO_DEPOIS,
            {},
            "2026-12-18T15:00:00-03:00",
            AMBIENTE_ESCOLHA,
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
