"""Comando do treino da U-Net (Sprint 3b, peça 9, A79).

Uso, a partir da raiz do projeto, cada comando numa linha só::

    python -m concrete_crack.presentation.treino planejar <experiment_id>
        --seed 20261205 --escala 2 --hipotese "..." --variavel escala
        --referencia s1_seed20261205
    python -m concrete_crack.presentation.treino rodar <experiment_id>
        --drive /content/drive/MyDrive/concrete-crack --unidades 199.4
        [--ate-epoca 2] [--leitores 8]
    python -m concrete_crack.presentation.treino abandonar <experiment_id>
        --motivo "..." [--de <cópia do registro no Drive>]
    python -m concrete_crack.presentation.treino sonda
        --drive /content/drive/MyDrive/concrete-crack --unidades 199.4 --taxa 2.17
    python -m concrete_crack.presentation.treino sonda-decidir --saldo 191.72
        [--gravar]
    python -m concrete_crack.presentation.treino sonda-epocas --saldo 188.58
    python -m concrete_crack.presentation.treino escolher <experiment_id>
        --de data/treinos/<experiment_id>/<experiment_id>.json --saldo-depois 182.0
    python -m concrete_crack.presentation.treino ler-s1

O ``planejar`` roda no computador local e grava o registro "planejado" em
``experiments/<experiment_id>.json``: o plano com a cópia de todos os campos
de ``REGRAS`` e o hash deles, a versão do CCSD da ficha de procedência, o
hash do manifesto de arquivos e o do split, e a seed, que tem de ser uma das
``seeds_treino`` (A76). O arquivo é commitado antes de rodar (A79, item 1), e
o comando recusa sobrescrever um registro que já existe. A referência tem de
ser um treino concluído, e o plano só pode diferir dela numa variável, que o
código calcula e confere com a ``--variavel`` ("nenhuma" se só a seed mudar);
também recusa a configuração que passar do limite além do S1 (A105).

O ``rodar`` roda no Colab, no clone do commit do plano, e segue as decisões 1
a 5 do passo 9l, com as conferências baratas antes das caras: pasta limpa e
regras do código iguais às do plano; registro do commit "planejado" e, se
houver, a cópia do Drive com o mesmo plano; determinismo ligado; GPU pelo
nome exato e a mesma da sessão anterior; tiles regenerados e conferidos pelo
manifesto de pixels (A52, item 7), com recibo para não regenerar na mesma
máquina; contagens exatas; fotos de validação do split; rede montada; e só
então o serviço de treino. O registro e os checkpoints ficam no Drive, em
``<drive>/treinos/<experiment_id>/``. O torch só é importado dentro do
``rodar``, para que o resto do módulo rode sem ele. Com ``--ate-epoca N``, a
sessão para depois do ``last`` da época N, como "pausado" (passo 10c). Os
lotes são preparados adiante por ``--leitores`` threads (padrão: os núcleos da
máquina), sem mudar um bit do resultado (passo 10p).

O ``abandonar`` roda no computador local e encerra um registro planejado como
"abandonado", com motivo: direto do plano do commit ou, com ``--de``, a partir
da cópia do Drive, que tem de ter o mesmo plano. A versão final substitui a
planejada em ``experiments/`` e é commitada (A79, item 1).

O ``sonda`` roda no Colab, uma vez em cada GPU, e faz a parte 1 da A80: as
mesmas conferências do ``rodar`` (sem plano: a sonda não é um treino), o tempo
dos tiles e da classificação, as cinco corridas, a validação cronometrada e o
JSON ``<drive>/sonda/sonda_<gpu>.json``, só com medições (passo 10e).

O ``sonda-decidir`` roda no computador local, sobre os JSONs das duas GPUs
commitados em ``experiments/``, e aplica as regras da A80 pelo domínio: confere
que as sondas são comparáveis, escolhe a GPU, refaz o orçamento com o saldo
digitado e lista o que contraria as regras (passo 10l). Com ``--gravar``, e só
se nada contrariar as regras, grava ``manifests/ambiente_treino.json`` com a
GPU escolhida, a runtime das sondas e o SHA-256 de cada uma; daí em diante, o
``rodar`` recusa outra GPU ou outra runtime (passo 10l, decisão 4).

O ``sonda-epocas`` roda no computador local e faz a parte 2 da A80 sobre
arquivos commitados, nunca sobre o Drive: o registro abandonado
``experiments/sonda_epocas_<gpu>.json`` da GPU do manifesto, a sonda dessa GPU
(tiles e taxa) e o manifesto do ambiente. Confere que o registro é dessa GPU,
dessa runtime e das regras das sondas, aplica a divergência, troca a época
estimada pela medida, refaz o orçamento com o saldo digitado e lista o que
contraria as regras; não grava nada (passo 10w).

O ``escolher`` roda no computador local, uma vez por treino de 30 épocas, e
faz a escolha final da A77 (item 4; passo 11a): parte da cópia do registro do
Drive, com o mesmo plano do commit e todas as épocas; refaz o top de
candidatos pelas linhas e confere as marcas; mede cada candidato nas fotos de
validação, na CPU, em float32 e com sobreposição de 50%, em todos os limiares
da grade e sem limpeza, com o cache retomável em
``data/treinos/<experiment_id>/cache_escolha/``; escolhe pelo clDice e grava o
registro "concluído", com o Dice refeito nas mesmas previsões, o limiar do
clDice, o ambiente desta medida (A90) e a leitura da seed pelas regras da A79
nas observações. Recusa começar com mudanças não commitadas em ``src/``. Os
candidatos e os recibos ficam em
``data/treinos/<experiment_id>/checkpoints/``, fora do Git.

O ``ler-s1`` roda no computador local, depois das 3 escolhas finais, sobre os
registros concluídos ``experiments/s1_seed<seed>.json`` de cada uma das
``seeds_treino``, e aplica as regras de leitura da A79: as da seed (1, 2, do
platô e 5) e as da configuração (3, o clDice médio contra o Frangi sem
limpeza, e 4, a amplitude entre seeds). Não grava nada: a leitura vai para o
NOTES (passo 11a, decisão 1).
"""

import argparse
import dataclasses
import functools
import importlib.metadata
import json
import os
import platform
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

from ..config.caminhos import (
    caminho_fontes,
    caminho_indice_tiles,
    caminho_manifesto_arquivos,
    caminho_manifesto_pesos_unet,
    caminho_manifesto_pixels,
    caminho_split,
    pasta_dados_brutos,
    pasta_modelos,
    pasta_tiles,
)
from ..config.regras import (
    EQUIVALENTE_NO_S1,
    NAO_MUDAM_O_TREINO,
    REGRAS,
    REGRAS_V1,
    VERSOES_REGRAS,
    RegrasPreRegistradas,
    lado_do_tile,
)
from ..domain import registro_execucao as rx
from ..domain.cabecalho_execucao import (
    Ambiente,
    AmbienteEscolha,
    Plano,
    RegistroExecucao,
    Resultado,
)
from ..domain.candidatos import escolher_final
from ..domain.escolha_final import (
    MedidaCandidato,
    candidatos_do_registro,
    finalista_da_medida,
    texto_leitura_seed,
)
from ..domain.identidade_execucao import IdentidadeExecucao, hash_das_regras
from ..domain.leitura_curvas import (
    LeituraConfiguracao,
    LeituraSeed,
    ParametrosLeitura,
    ler_configuracao,
    ler_seed,
)
from ..domain.lotes_treino import lotes_da_epoca
from ..domain.registro_execucao import Andamento
from ..domain.sonda import (
    AvaliacaoEpocas,
    CriteriosSonda,
    DecisaoSonda,
    avaliar_epocas,
    decidir,
)
from ..domain.tiles_treino import ids_do_treino, separar_por_fissura
from ..domain.uma_variavel import conferir_quantidade, conferir_uma_variavel
from ..domain.versoes_regras import conferir_versoes, versao_do_hash
from ..infrastructure.ambiente_treino_json import (
    AmbienteTreino,
    gravar_ambiente,
    ler_ambiente,
)
from ..infrastructure.antecipador import AntecipadorThreads
from ..infrastructure.arquivos import sha256_do_arquivo
from ..infrastructure.cache_escolha_json import CacheEscolhaJson
from ..infrastructure.commit_git import (
    arvore_do_codigo,
    commit_atual,
    commit_do_codigo,
)
from ..infrastructure.fotos_validacao import (
    FotosValidacaoBrutas,
    FotoValidacao,
    preparar_foto_validacao,
)
from ..infrastructure.imagens import versao_pillow
from ..infrastructure.indice_tiles_json import carregar_indice_tiles
from ..infrastructure.manifesto import carregar_fontes
from ..infrastructure.manifesto_pixels_json import carregar_manifesto_pixels
from ..infrastructure.pesos_torchvision import baixar_url
from ..infrastructure.registro_divisao_json import carregar_registro_divisao
from ..infrastructure.registro_execucao_json import gravar_registro, ler_registro
from ..infrastructure.registro_pesos_url_json import carregar_registro_pesos_url
from ..infrastructure.sonda_json import RegistroSonda, ler_sonda
from ..infrastructure.tiles_treino_png import classificar_tiles
from ..ports.escolha_final import FabricaSegmentadores
from ..services.escolha_final import FotoEscolha, Progresso, medir_finalistas
from ..services.sonda import ConfiguracaoSonda, ResultadoSonda, sondar
from ..services.treino import (
    COMPLETO,
    FALHOU,
    PAUSADO,
    ConfiguracaoTreino,
    PortasTreino,
    ResultadoSessao,
    treinar,
)
from .estrutura import parear_fonte
from .tiles import ResultadoTiles, gerar_tiles

FONTE_TREINO = "ccsd"
FATOR_NATIVO = 1
ARQUIVO_RECIBO = "conferencia.json"
BIBLIOTECAS_DA_ESCOLHA = (
    "numpy",
    "scipy",
    "scikit-image",
    "pillow",
    "torch",
    "torchvision",
)
PRECISAO_DA_ESCOLHA = "float32"
INTERVALO_PROGRESSO = 25

# Contagens medidas antes de qualquer treino: tiles do treino (A53), com
# fissura e vazios (A56), lotes por época (A72, A74) e fotos de validação
# (split_v1). O rodar recusa começar se a sessão contar outra coisa.
TILES_TREINO = 15_178
COM_FISSURA = 4_223
VAZIOS = 10_955
LOTES_POR_EPOCA = 1_056
FOTOS_VALIDACAO = 69

# Nome exato que o CUDA informa → nome da GPU em ``precisao_por_gpu``.
GPUS = {"NVIDIA L4": "L4", "Tesla T4": "T4"}


def caminho_registro_execucao(raiz: Path, experiment_id: str) -> Path:
    """Devolve o caminho do registro de uma execução no repositório.

    Args:
        raiz: Raiz do projeto.
        experiment_id: Identificador da execução.

    Returns:
        O caminho de ``experiments/<experiment_id>.json``.
    """
    return raiz / "experiments" / f"{experiment_id}.json"


def pasta_do_treino(drive: Path, experiment_id: str) -> Path:
    """Devolve a pasta de uma execução no Drive.

    Args:
        drive: A pasta do projeto no Drive montado.
        experiment_id: Identificador da execução.

    Returns:
        O caminho de ``<drive>/treinos/<experiment_id>``.
    """
    return drive / "treinos" / experiment_id


def regras_do_plano() -> dict:
    """Todos os campos de ``REGRAS`` como ficam no JSON (tuplas viram listas).

    O hash é o mesmo com tuplas ou listas, porque o texto canônico as escreve
    iguais; a ida e volta pelo JSON só faz a cópia em memória ser igual à que
    a leitura do registro devolve.
    """
    return json.loads(json.dumps(dataclasses.asdict(REGRAS)))


def montar_plano(
    raiz: Path,
    experiment_id: str,
    seed: int,
    hipotese: str,
    variavel_alterada: str,
    execucao_referencia: str,
    escala: int = 1,
) -> Plano:
    """Monta o plano a partir das regras e dos manifestos, sem gravar.

    Args:
        raiz: Raiz do projeto.
        experiment_id: Identificador, igual ao nome do arquivo.
        seed: Uma das ``REGRAS.seeds_treino``.
        hipotese: O que a execução quer mostrar.
        variavel_alterada: O que muda em relação à referência.
        execucao_referencia: O ``experiment_id`` comparado.
        escala: Fator de redução da foto, um dos ``REGRAS.escalas_treino``.

    Raises:
        FileExistsError: Se o registro já existir.
        FileNotFoundError: Se faltar a ficha, o manifesto ou o split.
        ValueError: Se a seed não for uma das pré-registradas, o split não
            for do manifesto atual, o plano for inválido (identificador,
            textos vazios), ou a versão atual das regras não só acrescentar
            campos à anterior (A93).
    """
    conferir_versoes(VERSOES_REGRAS)
    destino = caminho_registro_execucao(raiz, experiment_id)
    if destino.exists():
        raise FileExistsError(
            f"O registro {destino.name} já existe; um plano não se reescreve. "
            "Outra hipótese é outro experiment_id."
        )
    if seed not in REGRAS.seeds_treino:
        raise ValueError(
            f"A seed {seed} não é uma das seeds_treino {REGRAS.seeds_treino} (A76)."
        )
    fichas = {ficha.id: ficha for ficha in carregar_fontes(caminho_fontes(raiz))}
    manifesto = caminho_manifesto_arquivos(raiz, FONTE_TREINO)
    sha_manifesto = sha256_do_arquivo(manifesto)
    split = caminho_split(raiz)
    if carregar_registro_divisao(split).sha256_manifesto != sha_manifesto:
        raise ValueError("O split não é do manifesto de arquivos atual.")
    regras = regras_do_plano()
    return Plano(
        experiment_id=experiment_id,
        hipotese=hipotese,
        variavel_alterada=variavel_alterada,
        execucao_referencia=execucao_referencia,
        fonte_id=FONTE_TREINO,
        versao_dataset=fichas[FONTE_TREINO].versao,
        sha256_manifesto=sha_manifesto,
        sha256_split=sha256_do_arquivo(split),
        seed=seed,
        regras=regras,
        hash_regras=hash_das_regras(regras),
        escala=escala,
    )


def gravar_plano(raiz: Path, plano: Plano) -> RegistroExecucao:
    """Grava o registro "planejado"; as conferências são do ``planejar``."""
    registro = RegistroExecucao(plano=plano, andamento=Andamento())
    destino = caminho_registro_execucao(raiz, plano.experiment_id)
    destino.parent.mkdir(parents=True, exist_ok=True)
    gravar_registro(registro, destino)
    return registro


def planos_registrados(raiz: Path) -> list[Plano]:
    """Os planos de todos os treinos em ``experiments/``, em ordem de nome.

    Os outros JSON da pasta (sondas curtas e ajuste do Frangi) não têm plano.
    """
    planos = []
    for caminho in sorted((raiz / "experiments").glob("*.json")):
        if "plano" in json.loads(caminho.read_text(encoding="utf-8")):
            planos.append(ler_registro(caminho).plano)
    return planos


def planejar(
    raiz: Path,
    experiment_id: str,
    seed: int,
    hipotese: str,
    variavel_alterada: str,
    execucao_referencia: str,
    escala: int = 1,
) -> RegistroExecucao:
    """Monta o plano, confere-o contra a referência e grava o registro (A105).

    Args:
        raiz: Raiz do projeto.
        experiment_id: Como em ``montar_plano``.
        seed: Como em ``montar_plano``.
        hipotese: Como em ``montar_plano``.
        variavel_alterada: O campo que muda, ou "nenhuma" se só a seed mudar.
        execucao_referencia: O ``experiment_id`` de um treino concluído.
        escala: Como em ``montar_plano``.

    Returns:
        O registro gravado, com status "planejado".

    Raises:
        FileExistsError, ValueError: Como em ``montar_plano``.
        FileNotFoundError: Também se faltar o registro da referência ou do S1.
        ValueError: Também se o plano não mudar exatamente o que declara, ou
            passar do limite de configurações além do S1.
    """
    plano = montar_plano(
        raiz,
        experiment_id,
        seed,
        hipotese,
        variavel_alterada,
        execucao_referencia,
        escala,
    )
    referencia = ler_registro(caminho_registro_execucao(raiz, execucao_referencia))
    conferir_uma_variavel(plano, referencia, EQUIVALENTE_NO_S1, NAO_MUDAM_O_TREINO)
    conferir_quantidade(
        plano,
        planos_registrados(raiz),
        ler_registro(caminho_registro_execucao(raiz, ids_do_s1()[0])).plano,
        EQUIVALENTE_NO_S1,
        NAO_MUDAM_O_TREINO,
        REGRAS.max_experimentos_adicionais,
    )
    return gravar_plano(raiz, plano)


def regras_do_registro(hash_regras: str) -> RegrasPreRegistradas:
    """A versão das regras com que um registro rodou, para lê-lo (A93).

    Raises:
        ValueError: Se o hash não for de nenhuma versão conhecida.
    """
    return versao_do_hash(hash_regras, VERSOES_REGRAS)


def conferir_regras(plano: Plano) -> None:
    """Exige que as regras do código sejam as da cópia no plano.

    Vale para o que é novo (rodar e escolher): só a versão atual serve (A93).

    Raises:
        ValueError: Se o hash de ``REGRAS`` for outro.
    """
    if hash_das_regras(dataclasses.asdict(REGRAS)) != plano.hash_regras:
        raise ValueError(
            "As regras do código não são as do plano: o commit clonado não é o "
            "do plano, ou as regras mudaram depois dele."
        )


def registro_da_sessao(
    raiz: Path, experiment_id: str, pasta_treino: Path
) -> RegistroExecucao:
    """Escolhe o registro desta sessão: a cópia do Drive ou o plano do commit.

    Args:
        raiz: Raiz do projeto (o clone do commit do plano).
        experiment_id: Identificador da execução.
        pasta_treino: A pasta da execução no Drive.

    Returns:
        A cópia do Drive, se existir; senão, o registro planejado do commit.

    Raises:
        FileNotFoundError: Se o commit não tiver o registro.
        ValueError: Se o registro do commit não estiver "planejado", ou se a
            cópia do Drive for de outro plano.
    """
    planejado = ler_registro(caminho_registro_execucao(raiz, experiment_id))
    if planejado.andamento.status != rx.PLANEJADO:
        raise ValueError(
            f"O registro do commit está {planejado.andamento.status}; só um "
            "registro planejado vai para o Colab."
        )
    no_drive = pasta_treino / f"{experiment_id}.json"
    if not no_drive.exists():
        return planejado
    return copia_do_mesmo_plano(no_drive, planejado)


def copia_do_mesmo_plano(
    caminho: Path, planejado: RegistroExecucao
) -> RegistroExecucao:
    """Lê uma cópia do registro e exige o plano do registro planejado.

    Raises:
        ValueError: Se a cópia for de outro plano.
    """
    registro = ler_registro(caminho)
    if registro.plano != planejado.plano:
        raise ValueError(
            f"O registro em {caminho} é de outro plano; usá-lo misturaria dois "
            "experimentos."
        )
    return registro


def abandonar(
    raiz: Path, experiment_id: str, motivo: str, copia: Path | None = None
) -> RegistroExecucao:
    """Encerra um registro planejado como "abandonado" e grava a versão final.

    Args:
        raiz: Raiz do projeto.
        experiment_id: Identificador da execução.
        motivo: Por que a execução foi abandonada.
        copia: A cópia do registro no Drive, se a execução chegou a rodar.

    Returns:
        O registro abandonado, gravado em ``experiments/<experiment_id>.json``.

    Raises:
        FileNotFoundError: Se faltar o registro do commit ou a cópia.
        ValueError: Se o registro do commit não estiver "planejado", se a
            cópia for de outro plano ou estiver num status final, ou se o
            motivo estiver vazio.
    """
    destino = caminho_registro_execucao(raiz, experiment_id)
    planejado = ler_registro(destino)
    if planejado.andamento.status != rx.PLANEJADO:
        raise ValueError(
            f"O registro do commit está {planejado.andamento.status}; um registro "
            "encerrado não se reabre."
        )
    registro = planejado if copia is None else copia_do_mesmo_plano(copia, planejado)
    n_epocas = int(registro.plano.regras["n_epocas"])
    abandonado = dataclasses.replace(
        registro,
        andamento=rx.mudar_status(registro.andamento, rx.ABANDONADO, n_epocas),
        motivo=motivo,
    )
    gravar_registro(abandonado, destino)
    return abandonado


def gpu_pelo_nome(nome: str) -> str:
    """Traduz o nome que o CUDA informa para L4 ou T4, pelo nome exato.

    Raises:
        ValueError: Se a GPU não for uma das de ``precisao_por_gpu`` (R21).
    """
    if nome not in GPUS:
        raise ValueError(
            f"A GPU {nome!r} não é uma das pré-registradas "
            f"({', '.join(GPUS)}); troque a GPU da sessão (R21)."
        )
    return GPUS[nome]


def caminho_ambiente_treino(raiz: Path) -> Path:
    """Devolve ``manifests/ambiente_treino.json``."""
    return raiz / "manifests" / "ambiente_treino.json"


def conferir_ambiente(ambiente: AmbienteTreino, gpu: str, runtime: str) -> None:
    """Exige a GPU e a runtime escolhidas pela sonda (A80, item 5; A81).

    Raises:
        ValueError: Se a GPU ou a runtime da sessão forem outras.
    """
    if gpu != ambiente.gpu:
        raise ValueError(
            f"Esta sessão tem a {gpu}, e a sonda escolheu a {ambiente.gpu}: troque "
            "a GPU da sessão (A81)."
        )
    if runtime != ambiente.runtime_colab:
        raise ValueError(
            f"Esta sessão roda na runtime {runtime}, e a sonda fixou a "
            f"{ambiente.runtime_colab}: escolha a versão fixa certa (A80, item 5)."
        )


def ambiente_escolhido(raiz: Path) -> AmbienteTreino:
    """Lê o manifesto do ambiente, com uma mensagem clara se ele faltar.

    Raises:
        FileNotFoundError: Se o ``sonda-decidir --gravar`` ainda não rodou.
    """
    caminho = caminho_ambiente_treino(raiz)
    if not caminho.exists():
        raise FileNotFoundError(
            f"Falta {caminho.name}: rode o sonda-decidir --gravar e commite o "
            "manifesto antes de treinar (A81)."
        )
    return ler_ambiente(caminho)


def conferir_gpu_da_retomada(registro: RegistroExecucao, gpu: str) -> None:
    """Exige, numa execução já começada, a mesma GPU da primeira sessão (R21).

    Raises:
        ValueError: Se a GPU for outra.
    """
    if registro.ambiente is not None and registro.ambiente.gpu != gpu:
        raise ValueError(
            f"A execução começou na {registro.ambiente.gpu}, e esta sessão tem "
            f"a {gpu}: sem GPU mista (R21)."
        )


def recibo_dos_tiles(raiz: Path, commit: str) -> dict[str, str]:
    """O conteúdo do recibo de tiles conferidos nesta máquina."""
    return {
        "commit": commit,
        "sha256_manifesto_pixels": sha256_do_arquivo(caminho_manifesto_pixels(raiz)),
        "versao_pillow": versao_pillow(),
    }


def _mostrar_progresso(feitas: int, total: int) -> None:
    if feitas % INTERVALO_PROGRESSO == 0 or feitas == total:
        print(f"  tiles: {feitas}/{total} fotos", file=sys.stderr)


def conferir_tiles(
    raiz: Path,
    commit: str,
    gerar: Callable[..., ResultadoTiles] = gerar_tiles,
) -> bool:
    """Regenera e confere os tiles, a menos que esta máquina já o tenha feito.

    Args:
        raiz: Raiz do projeto.
        commit: O commit desta sessão.
        gerar: A geração dos tiles; o padrão é o comando ``tiles``.

    Returns:
        True se os tiles foram regenerados agora; False se o recibo valia.

    Raises:
        ValueError: Se a geração não conferir os hashes (inclusive se ela
            registrasse um manifesto novo em vez de conferir).
    """
    recibo = pasta_tiles(raiz, FONTE_TREINO) / ARQUIVO_RECIBO
    esperado = recibo_dos_tiles(raiz, commit)
    if recibo.exists() and json.loads(recibo.read_text(encoding="utf-8")) == esperado:
        return False
    recibo.unlink(missing_ok=True)
    resultado = gerar(raiz, FONTE_TREINO, _mostrar_progresso)
    if resultado.modo != "conferido":
        raise ValueError(
            f"Os tiles saíram no modo {resultado.modo!r}; o treino exige o modo "
            "conferido, contra o manifesto de pixels do commit (A52, item 7)."
        )
    recibo.parent.mkdir(parents=True, exist_ok=True)
    recibo.write_text(json.dumps(esperado, indent=2) + "\n", encoding="utf-8")
    return True


def tiles_do_treino(
    raiz: Path, escala: int = FATOR_NATIVO
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Os tiles do treino, separados em com fissura e vazios (A72).

    Os identificadores são os da grade nativa, e com fissura é o tile com pelo
    menos 1 pixel nativo de fissura: as duas listas são as mesmas em qualquer
    escala. A escala só diz de onde as máscaras são lidas (A106).
    """
    ids = ids_do_treino(carregar_indice_tiles(caminho_indice_tiles(raiz)))
    tem_fissura = classificar_tiles(pasta_tiles(raiz, FONTE_TREINO), ids, escala)
    return separar_por_fissura(ids, tem_fissura)


def configuracao_do_treino(
    com_fissura: Sequence[str], vazios: Sequence[str], seed: int, gpu: str
) -> ConfiguracaoTreino:
    """Os parâmetros do serviço de treino, todos de ``REGRAS``.

    Os lotes por época são contados montando os lotes da época 1 pela própria
    função da A72, e não por uma fórmula à parte.
    """
    propositos = dict(REGRAS.propositos_semente)
    lotes = lotes_da_epoca(
        com_fissura,
        vazios,
        REGRAS.razao_vazios_por_fissura,
        REGRAS.tamanho_lote,
        seed,
        1,
        propositos["lotes"],
    )
    return ConfiguracaoTreino(
        n_epocas=REGRAS.n_epocas,
        tamanho_lote=REGRAS.tamanho_lote,
        razao_vazios=REGRAS.razao_vazios_por_fissura,
        proposito_lotes=propositos["lotes"],
        proposito_aumento=propositos["aumento"],
        orientacoes=REGRAS.orientacoes_aumento,
        faixa_brilho=REGRAS.faixa_brilho,
        faixa_contraste=REGRAS.faixa_contraste,
        limiares=REGRAS.limiares_frangi,
        n_candidatos=REGRAS.n_candidatos_checkpoint,
        copias_last=REGRAS.copias_last,
        passos_por_epoca=len(lotes),
        gpu=gpu,
    )


def conferir_contagens(
    n_com_fissura: int, n_vazios: int, passos_por_epoca: int, n_validacao: int
) -> None:
    """Exige as contagens medidas antes do treino (A53, A56, A72, split).

    Raises:
        ValueError: Com cada contagem que difere, obtida e esperada.
    """
    obtidas = {
        "tiles do treino": (n_com_fissura + n_vazios, TILES_TREINO),
        "com fissura": (n_com_fissura, COM_FISSURA),
        "vazios": (n_vazios, VAZIOS),
        "lotes por época": (passos_por_epoca, LOTES_POR_EPOCA),
        "fotos de validação": (n_validacao, FOTOS_VALIDACAO),
    }
    diferentes = [
        f"{nome}: {obtida} em vez de {esperada}"
        for nome, (obtida, esperada) in obtidas.items()
        if obtida != esperada
    ]
    if diferentes:
        raise ValueError("Contagens diferentes das medidas: " + "; ".join(diferentes))


def fotos_da_validacao(raiz: Path) -> list[FotoValidacao]:
    """As fotos de validação, na ordem do split, com os hashes da escala 1.

    Raises:
        KeyError: Se uma foto não tiver máscara pareada ou hashes no manifesto.
        ValueError: Se uma foto não tiver a escala nativa no manifesto.
    """
    divisao = carregar_registro_divisao(caminho_split(raiz)).divisao
    return fotos_preparaveis(raiz, divisao.validacao)


def fotos_preparaveis(raiz: Path, nomes: Sequence[str]) -> list[FotoValidacao]:
    """Fotos do CCSD, na ordem dada, com os hashes da escala 1 (A52, A54).

    Serve às fotos de validação e, na análise de erros, às do treino do teste
    de subajuste (A84, item 5).

    Raises:
        KeyError: Se uma foto não tiver máscara pareada ou hashes no manifesto.
        ValueError: Se uma foto não tiver a escala nativa no manifesto.
    """
    mascara_de = {
        foto: mascara for mascara, foto in parear_fonte(raiz, FONTE_TREINO).pares
    }
    manifesto = carregar_manifesto_pixels(caminho_manifesto_pixels(raiz))
    pasta = pasta_dados_brutos(raiz, FONTE_TREINO)
    itens = []
    for foto in nomes:
        nativas = [
            e for e in manifesto.da_foto(foto).escalas if e.fator == FATOR_NATIVO
        ]
        if len(nativas) != 1:
            raise ValueError(f"A foto {foto} não tem a escala nativa no manifesto.")
        itens.append(
            FotoValidacao(
                foto=pasta / foto,
                mascara=pasta / mascara_de[foto],
                sha256_foto=nativas[0].foto,
                sha256_mascara=nativas[0].mascara,
            )
        )
    return itens


def pesos_do_encoder(
    raiz: Path, baixar: Callable[[str, Path], Path] = baixar_url
) -> tuple[Path, str]:
    """O arquivo dos pesos ImageNet e o hash dele, baixando se faltar (A69).

    O hash não é conferido aqui: ``carregar_pesos_encoder`` o confere antes
    de ler o arquivo.
    """
    registro = carregar_registro_pesos_url(caminho_manifesto_pesos_unet(raiz))
    caminho = pasta_modelos(raiz) / registro.arquivo
    if not caminho.exists():
        baixar(registro.url, caminho)
    return caminho, registro.sha256


def _agora() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def rodar(
    raiz: Path,
    experiment_id: str,
    drive: Path,
    unidades: float,
    ate_epoca: int | None = None,
    leitores: int | None = None,
) -> ResultadoSessao:
    """Roda uma sessão de treino no Colab, conferindo tudo antes da GPU.

    Args:
        raiz: Raiz do clone do commit do plano.
        experiment_id: Identificador da execução.
        drive: A pasta do projeto no Drive montado; precisa existir.
        unidades: Saldo de unidades de computação antes desta sessão.
        ate_epoca: A última época desta sessão; None vai até o fim.
        leitores: Threads da leitura antecipada; None usa os núcleos da
            máquina.

    Returns:
        Como a sessão terminou.

    Raises:
        RuntimeError: Se a pasta estiver suja ou não houver GPU.
        FileNotFoundError: Se o Drive não estiver montado ou faltar arquivo.
        ValueError: Se qualquer conferência falhar.
    """
    from ..infrastructure.sessao_torch import (
        ligar_determinismo,
        montar_adaptadores,
        nome_da_gpu,
        versoes_torch,
    )
    from ..infrastructure.treino_torch import LeitorTilesPng

    commit = commit_atual(raiz)
    if not drive.is_dir():
        raise FileNotFoundError(
            f"A pasta {drive} não existe: o Drive está montado? Sem ele, os "
            "checkpoints ficariam no disco da máquina e sumiriam na queda."
        )
    pasta = pasta_do_treino(drive, experiment_id)
    registro = registro_da_sessao(raiz, experiment_id, pasta)
    plano = registro.plano
    conferir_regras(plano)
    runtime = os.environ.get("COLAB_RELEASE_TAG", "")
    if not runtime:
        raise ValueError("A variável COLAB_RELEASE_TAG não existe: isto é o Colab?")
    ligar_determinismo(REGRAS.modo_deterministico, REGRAS.permitir_tf32)
    gpu = gpu_pelo_nome(nome_da_gpu())
    conferir_ambiente(ambiente_escolhido(raiz), gpu, runtime)
    conferir_gpu_da_retomada(registro, gpu)
    precisao = dict(REGRAS.precisao_por_gpu)[gpu]
    inicio = _agora()
    conferir_tiles(raiz, commit)
    com_fissura, vazios = tiles_do_treino(raiz, plano.escala)
    config = configuracao_do_treino(com_fissura, vazios, plano.seed, gpu)
    itens = fotos_da_validacao(raiz)
    conferir_contagens(
        len(com_fissura), len(vazios), config.passos_por_epoca, len(itens)
    )
    caminho_pesos, sha256_pesos = pesos_do_encoder(raiz)
    pasta.mkdir(parents=True, exist_ok=True)
    adaptadores = montar_adaptadores(
        REGRAS,
        plano.seed,
        config.passos_por_epoca,
        precisao,
        "cuda",
        caminho_pesos,
        sha256_pesos,
        IdentidadeExecucao(commit, plano.hash_regras),
        pasta / "checkpoints",
        pasta / f"{experiment_id}.json",
        plano.escala,
    )
    ambiente = Ambiente(
        commit=commit,
        alteracoes_nao_commitadas=False,
        precisao=precisao,
        modo_deterministico=REGRAS.modo_deterministico,
        gpu=gpu,
        unidades_antes=unidades,
        versoes={
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": versao_pillow(),
            **versoes_torch(),
        },
        runtime_colab=runtime,
        inicio=inicio,
    )
    portas = PortasTreino(
        executor=adaptadores.executor,
        leitor=LeitorTilesPng(
            pasta_tiles(raiz, FONTE_TREINO),
            plano.escala,
            REGRAS.regra_mascara_reduzida,
        ),
        segmentador=adaptadores.segmentador,
        fotos=FotosValidacaoBrutas(itens, REGRAS.limiar_binarizacao),
        armazem=adaptadores.armazem,
        gravador=adaptadores.gravador,
        relogio=time.perf_counter,
        agora=_agora,
        antecipador=AntecipadorThreads(leitores or os.cpu_count() or 1),
    )
    return treinar(registro, ambiente, config, com_fissura, vazios, portas, ate_epoca)


def configuracao_da_sonda(precisao_gpu: str) -> ConfiguracaoSonda:
    """Os parâmetros da sonda, todos de ``REGRAS`` (A80, itens 1 e 2)."""
    propositos = dict(REGRAS.propositos_semente)
    return ConfiguracaoSonda(
        seed=REGRAS.seeds_treino[0],
        precisao_gpu=precisao_gpu,
        passos_aquecimento=REGRAS.passos_aquecimento_sonda,
        passos_medidos=REGRAS.passos_sonda,
        passo_retomada=REGRAS.passo_retomada_sonda,
        tamanho_lote=REGRAS.tamanho_lote,
        razao_vazios=REGRAS.razao_vazios_por_fissura,
        proposito_lotes=propositos["lotes"],
        proposito_aumento=propositos["aumento"],
        orientacoes=REGRAS.orientacoes_aumento,
        faixa_brilho=REGRAS.faixa_brilho,
        faixa_contraste=REGRAS.faixa_contraste,
        limiares=REGRAS.limiares_frangi,
    )


def caminho_da_sonda(drive: Path, gpu: str) -> Path:
    """Devolve ``<drive>/sonda/sonda_<gpu>.json``, com a GPU em minúsculas."""
    return drive / "sonda" / f"sonda_{gpu.lower()}.json"


def sondar_gpu(raiz: Path, drive: Path, unidades: float, taxa: float) -> Path:
    """Roda a parte 1 da sonda na GPU desta sessão e grava o JSON.

    Args:
        raiz: Raiz do clone do commit da sonda.
        drive: A pasta do projeto no Drive montado; precisa existir.
        unidades: Saldo de unidades de computação antes desta sessão.
        taxa: Taxa em unidades por hora mostrada pelo Colab para esta GPU.

    Returns:
        O caminho do JSON gravado.

    Raises:
        RuntimeError: Se a pasta estiver suja ou não houver GPU.
        FileNotFoundError: Se o Drive não estiver montado ou faltar arquivo.
        FileExistsError: Se a sonda desta GPU já existir no Drive.
        ValueError: Se qualquer conferência falhar.
    """
    from ..infrastructure.sessao_torch import (
        ligar_determinismo,
        memoria_da_gpu,
        nome_da_gpu,
        versoes_torch,
    )
    from ..infrastructure.sonda_json import RegistroSonda, gravar_sonda
    from ..infrastructure.sonda_torch import FabricaSondaTorch
    from ..infrastructure.treino_torch import LeitorTilesPng

    commit = commit_atual(raiz)
    if not drive.is_dir():
        raise FileNotFoundError(f"A pasta {drive} não existe: o Drive está montado?")
    if unidades < 0 or taxa <= 0:
        raise ValueError("O saldo não pode ser negativo, e a taxa deve ser positiva.")
    runtime = os.environ.get("COLAB_RELEASE_TAG", "")
    if not runtime:
        raise ValueError("A variável COLAB_RELEASE_TAG não existe: isto é o Colab?")
    ligar_determinismo(REGRAS.modo_deterministico, REGRAS.permitir_tf32)
    nome = nome_da_gpu()
    gpu = gpu_pelo_nome(nome)
    destino = caminho_da_sonda(drive, gpu)
    if destino.exists():
        raise FileExistsError(
            f"A sonda {destino} já existe; apague-a antes de repetir a medição."
        )
    precisao = dict(REGRAS.precisao_por_gpu)[gpu]
    inicio = _agora()
    antes = time.perf_counter()
    regenerados = conferir_tiles(raiz, commit)
    segundos_tiles = time.perf_counter() - antes
    antes = time.perf_counter()
    com_fissura, vazios = tiles_do_treino(raiz)
    segundos_classificacao = time.perf_counter() - antes
    config_treino = configuracao_do_treino(
        com_fissura, vazios, REGRAS.seeds_treino[0], gpu
    )
    itens = fotos_da_validacao(raiz)
    conferir_contagens(
        len(com_fissura), len(vazios), config_treino.passos_por_epoca, len(itens)
    )
    caminho_pesos, sha256_pesos = pesos_do_encoder(raiz)
    fabrica = FabricaSondaTorch(
        REGRAS,
        REGRAS.seeds_treino[0],
        config_treino.passos_por_epoca,
        "cuda",
        caminho_pesos,
        sha256_pesos,
    )
    resultado: ResultadoSonda = sondar(
        fabrica,
        LeitorTilesPng(pasta_tiles(raiz, FONTE_TREINO)),
        FotosValidacaoBrutas(itens, REGRAS.limiar_binarizacao),
        configuracao_da_sonda(precisao),
        com_fissura,
        vazios,
        time.perf_counter,
    )
    validacao = resultado.validacao
    registro = RegistroSonda(
        gpu=gpu,
        nome_gpu=nome,
        memoria_total_bytes=memoria_da_gpu(),
        taxa_unidades_hora=taxa,
        unidades_antes=unidades,
        commit=commit,
        hash_regras=hash_das_regras(dataclasses.asdict(REGRAS)),
        runtime_colab=runtime,
        versoes={
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": versao_pillow(),
            **versoes_torch(),
        },
        inicio=inicio,
        segundos_tiles=segundos_tiles,
        tiles_regenerados=regenerados,
        segundos_classificacao=segundos_classificacao,
        segundos_validacao_leitura=validacao.segundos_leitura,
        segundos_validacao_previsao=validacao.segundos_previsao,
        segundos_validacao_metricas=validacao.segundos_metricas,
        corridas=resultado.corridas,
    )
    gravar_sonda(registro, destino)
    return destino


def caminho_sonda_commitada(raiz: Path, gpu: str) -> Path:
    """Devolve ``experiments/sonda_<gpu>.json``, com a GPU em minúsculas."""
    return raiz / "experiments" / f"sonda_{gpu.lower()}.json"


def criterios_da_sonda(regras: RegrasPreRegistradas) -> CriteriosSonda:
    """Os critérios da decisão, todos das regras da sonda e das contagens medidas."""
    return CriteriosSonda(
        passos_por_epoca=LOTES_POR_EPOCA,
        n_epocas=regras.n_epocas,
        treinos=regras.treinos_previstos,
        ganho_minimo=regras.ganho_minimo_precisao,
        fracao_maxima_memoria=regras.fracao_maxima_memoria,
        fracao_maxima_leitura=regras.fracao_maxima_leitura,
        gpu_preferida=regras.gpu_preferida,
        diferenca_empate=regras.diferenca_empate_gpu,
        teto_unidades=regras.teto_unidades,
        fracao_margem=regras.fracao_margem_orcamento,
        precisao_por_gpu=dict(regras.precisao_por_gpu),
        modo_deterministico=regras.modo_deterministico,
    )


def ler_sondas(raiz: Path) -> list[RegistroSonda]:
    """Lê as sondas commitadas das duas GPUs e exige que se comparem.

    Raises:
        FileNotFoundError: Se faltar a sonda de alguma GPU.
        ValueError: Se as sondas não forem comparáveis (commit, regras ou
            runtime diferentes, tiles não regenerados), ou se as regras delas
            não forem de nenhuma versão conhecida (A93).
    """
    registros = [ler_sonda(caminho_sonda_commitada(raiz, gpu)) for gpu in GPUS.values()]
    for campo in ("commit", "hash_regras", "runtime_colab"):
        if len({getattr(r, campo) for r in registros}) != 1:
            raise ValueError(f"As sondas têm {campo} diferentes; não se comparam.")
    regras_do_registro(registros[0].hash_regras)
    sem_tiles = [r.gpu for r in registros if not r.tiles_regenerados]
    if sem_tiles:
        raise ValueError(
            f"A sonda da {', '.join(sem_tiles)} não regenerou os tiles; o custo "
            "deles ficaria fora da previsão."
        )
    return registros


def teto_do_plano(raiz: Path) -> float:
    """As unidades que o plano pode ocupar, pelas regras das sondas (A80, A93)."""
    regras = regras_do_registro(ler_sondas(raiz)[0].hash_regras)
    return regras.teto_unidades * regras.fracao_margem_orcamento


def decidir_sonda(raiz: Path, saldo: float) -> DecisaoSonda:
    """Aplica as regras da A80 às sondas commitadas das duas GPUs.

    Args:
        raiz: Raiz do projeto.
        saldo: O saldo de unidades agora, digitado.

    Returns:
        A decisão: a GPU, o orçamento e as contrariedades.

    Raises:
        FileNotFoundError: Se faltar a sonda de alguma GPU.
        ValueError: Se as sondas não se compararem, ou se o saldo passar do
            saldo antes da primeira sessão.
    """
    registros = ler_sondas(raiz)
    primeira = min(registros, key=lambda r: r.inicio)
    if saldo > primeira.unidades_antes:
        raise ValueError(
            f"O saldo {saldo} passa do saldo antes da primeira sessão "
            f"({primeira.unidades_antes})."
        )
    return decidir(
        [r.medicao() for r in registros],
        criterios_da_sonda(regras_do_registro(registros[0].hash_regras)),
        primeira.unidades_antes - saldo,
    )


def gravar_ambiente_escolhido(raiz: Path, decisao: DecisaoSonda) -> Path:
    """Grava o manifesto do ambiente, só se nada contrariar as regras.

    Returns:
        O caminho do manifesto gravado.

    Raises:
        ValueError: Se a decisão contrariar as regras (passo 10l, decisão 3).
        FileExistsError: Se o manifesto já existir.
    """
    if decisao.contrariedades:
        raise ValueError(
            "A decisão contraria as regras; nada é gravado antes de um "
            "pré-registro: " + "; ".join(decisao.contrariedades)
        )
    registros = ler_sondas(raiz)
    ambiente = AmbienteTreino(
        gpu=decisao.gpu,
        runtime_colab=registros[0].runtime_colab,
        sha256_sondas={
            r.gpu: sha256_do_arquivo(caminho_sonda_commitada(raiz, r.gpu))
            for r in registros
        },
    )
    destino = caminho_ambiente_treino(raiz)
    gravar_ambiente(ambiente, destino)
    return destino


def caminho_sonda_epocas(raiz: Path, gpu: str) -> Path:
    """Devolve ``experiments/sonda_epocas_<gpu>.json``, com a GPU em minúsculas."""
    return caminho_registro_execucao(raiz, f"sonda_epocas_{gpu.lower()}")


def avaliar_sonda_epocas(raiz: Path, saldo: float) -> AvaliacaoEpocas:
    """Aplica a parte 2 da A80 ao registro abandonado da GPU escolhida.

    Args:
        raiz: Raiz do projeto.
        saldo: O saldo de unidades agora, digitado.

    Returns:
        A avaliação: divergência, época medida e orçamento refeito.

    Raises:
        FileNotFoundError: Se faltar o manifesto, uma sonda ou o registro.
        ValueError: Se as sondas não se compararem, se o registro não estiver
            "abandonado", for de outra GPU ou runtime, tiver regras que não
            são as das sondas ou menos de 2 épocas, ou se o saldo passar do
            saldo antes da parte 2.
    """
    ambiente = ambiente_escolhido(raiz)
    sondas = ler_sondas(raiz)
    registro = ler_registro(caminho_sonda_epocas(raiz, ambiente.gpu))
    if registro.andamento.status != rx.ABANDONADO:
        raise ValueError(
            f"O registro da parte 2 está {registro.andamento.status}; encerre-o "
            "com o abandonar e commite antes de avaliar (passo 10w, decisão 1)."
        )
    sessao = registro.ambiente
    if sessao is None:
        raise ValueError("O registro da parte 2 não tem ambiente: ele não rodou.")
    if sessao.gpu != ambiente.gpu or sessao.runtime_colab != ambiente.runtime_colab:
        raise ValueError(
            f"A parte 2 rodou na {sessao.gpu} com a runtime {sessao.runtime_colab}, "
            f"e o manifesto fixou a {ambiente.gpu} com a {ambiente.runtime_colab}."
        )
    if registro.plano.hash_regras != sondas[0].hash_regras:
        raise ValueError("As regras do plano da parte 2 não são as das sondas.")
    if len(registro.andamento.epocas) < 2:
        raise ValueError("A parte 2 precisa de pelo menos 2 épocas no registro.")
    if saldo > sessao.unidades_antes:
        raise ValueError(
            f"O saldo {saldo} passa do saldo antes da parte 2 "
            f"({sessao.unidades_antes})."
        )
    sonda = next(s for s in sondas if s.gpu == ambiente.gpu)
    primeira = min(sondas, key=lambda s: s.inicio)
    return avaliar_epocas(
        registro.andamento.epocas,
        sonda.medicao(),
        criterios_da_sonda(regras_do_registro(registro.plano.hash_regras)),
        primeira.unidades_antes - saldo,
    )


def pasta_local_do_treino(raiz: Path, experiment_id: str) -> Path:
    """Devolve ``data/treinos/<experiment_id>``, fora do Git (passo 11a)."""
    return raiz / "data" / "treinos" / experiment_id


def pasta_cache_escolha(raiz: Path, experiment_id: str) -> Path:
    """Devolve ``data/treinos/<experiment_id>/cache_escolha`` (passo 11a)."""
    return pasta_local_do_treino(raiz, experiment_id) / "cache_escolha"


def _itens_legiveis(regras: RegrasPreRegistradas) -> dict[str, object]:
    return {
        "limiares": regras.limiares_frangi,
        "sobreposicao": regras.sobreposicao_previsao,
        "metodo_esqueleto": regras.metodo_esqueleto,
        "lado": regras.lado_tile_nativo,
        "precisao": PRECISAO_DA_ESCOLHA,
    }


def chave_do_cache_s1() -> dict[str, object]:
    """A chave dos caches do S1, no formato 1, com a versão 1 das regras (A95)."""
    return _itens_legiveis(REGRAS_V1)


def chave_do_cache(
    raiz: Path, plano: Plano, ambiente: AmbienteEscolha
) -> dict[str, object]:
    """O que, além do candidato, define a medida guardada no cache (A95).

    Os itens de ``_itens_legiveis`` já estão no hash das regras, menos a
    precisão; ficam por serem legíveis. A escala vem do plano (A106).
    """
    return {
        **_itens_legiveis(REGRAS),
        "escala": plano.escala,
        "lado": lado_do_tile(REGRAS, plano.escala),
        "precisao": ambiente.precisao,
        "hash_regras": plano.hash_regras,
        "sha256_manifesto_pixels": sha256_do_arquivo(caminho_manifesto_pixels(raiz)),
        "arvore_src": ambiente.arvore_src,
        "versoes": dict(ambiente.versoes),
    }


def ambiente_da_escolha(raiz: Path) -> AmbienteEscolha:
    """O código, a precisão, a sobreposição e as versões da escolha (A90).

    Raises:
        RuntimeError: Se houver mudanças não commitadas em ``src/``.
    """
    commit = commit_do_codigo(raiz)
    versoes = {"python": platform.python_version()}
    for nome in BIBLIOTECAS_DA_ESCOLHA:
        versoes[nome] = importlib.metadata.version(nome)
    return AmbienteEscolha(
        commit=commit,
        arvore_src=arvore_do_codigo(raiz),
        precisao=PRECISAO_DA_ESCOLHA,
        sobreposicao=REGRAS.sobreposicao_previsao,
        versoes=versoes,
    )


def parametros_leitura(regras: RegrasPreRegistradas) -> ParametrosLeitura:
    """Os números das regras de leitura da A79, tirados das regras do registro."""
    return ParametrosLeitura(
        queda_minima=regras.queda_minima_curva,
        distancia_minima_pico_fim=regras.distancia_minima_pico_fim,
        epocas_pico_tardio=regras.epocas_pico_tardio,
        janela_treino_curto=regras.janela_treino_curto,
        janela_plato=regras.janela_plato,
        queda_relativa_plato=regras.queda_relativa_plato,
        cldice_referencia=regras.cldice_frangi_sem_limpeza,
        amplitude_maxima=regras.amplitude_maxima_seeds,
    )


def registro_para_escolha(
    raiz: Path, experiment_id: str, copia: Path, saldo_depois: float
) -> RegistroExecucao:
    """Lê a cópia do Drive e exige um treino terminado do plano do commit.

    Raises:
        FileNotFoundError: Se faltar o registro do commit ou a cópia.
        ValueError: Se o registro do commit não estiver "planejado", a cópia
            for de outro plano, não estiver "em execução" com todas as
            épocas, as regras de hoje não forem as do plano, ou o saldo
            passar do saldo antes do treino.
    """
    planejado = ler_registro(caminho_registro_execucao(raiz, experiment_id))
    if planejado.andamento.status != rx.PLANEJADO:
        raise ValueError(
            f"O registro do commit está {planejado.andamento.status}; um registro "
            "encerrado não se reabre."
        )
    registro = copia_do_mesmo_plano(copia, planejado)
    epocas = len(registro.andamento.epocas)
    if registro.andamento.status != rx.EM_EXECUCAO or epocas != REGRAS.n_epocas:
        raise ValueError(
            f"A cópia está {registro.andamento.status} com {epocas} épocas; a "
            f"escolha final pede o treino em execução com as {REGRAS.n_epocas}."
        )
    conferir_regras(registro.plano)
    ambiente = registro.ambiente
    if ambiente is None or saldo_depois > ambiente.unidades_antes:
        antes = None if ambiente is None else ambiente.unidades_antes
        raise ValueError(
            f"O saldo {saldo_depois} passa do saldo antes do treino ({antes})."
        )
    return registro


def registro_concluido(
    registro: RegistroExecucao,
    medidas: Sequence[MedidaCandidato],
    saldo_depois: float,
    hashes_checkpoints: dict[str, str],
    fim: str,
    ambiente: AmbienteEscolha,
) -> RegistroExecucao:
    """Monta o registro "concluído" com a escolha final e a leitura da seed.

    Raises:
        ValueError: Se as medidas não forem dos candidatos do registro.
    """
    linhas = registro.andamento.epocas
    candidatos = candidatos_do_registro(linhas, REGRAS.n_candidatos_checkpoint)
    if tuple(m.candidato for m in medidas) != candidatos:
        raise ValueError("As medidas não são dos candidatos do registro.")
    finalistas = tuple(finalista_da_medida(m, REGRAS.limiares_frangi) for m in medidas)
    vencedor = escolher_final(finalistas)
    leitura = ler_seed(
        [linha.dice_validacao for linha in linhas],
        [linha.perda_total for linha in linhas],
        [linha.passos_nao_finitos for linha in linhas],
        parametros_leitura(REGRAS),
    )
    resultado = Resultado(
        fim=fim,
        unidades_depois=saldo_depois,
        melhor_epoca=vencedor.vencedor.candidato.epoca,
        limiar=vencedor.vencedor.candidato.limiar,
        finalistas=finalistas,
        ordem_difere=vencedor.ordem_difere,
        hashes_checkpoints=hashes_checkpoints,
        observacoes=texto_leitura_seed(leitura),
        ambiente_escolha=ambiente,
    )
    andamento = rx.mudar_status(registro.andamento, rx.CONCLUIDO, REGRAS.n_epocas)
    return dataclasses.replace(registro, andamento=andamento, resultado=resultado)


def fotos_da_escolha(raiz: Path) -> list[FotoEscolha]:
    """As fotos de validação com o nome do split e a leitura conferida."""
    nomes = carregar_registro_divisao(caminho_split(raiz)).divisao.validacao
    return fotos_para_medir(raiz, nomes)


def fotos_para_medir(raiz: Path, nomes: Sequence[str]) -> list[FotoEscolha]:
    """Fotos do CCSD, na ordem dada, com o nome e a leitura conferida."""
    itens = fotos_preparaveis(raiz, nomes)
    return [
        (
            nome,
            functools.partial(preparar_foto_validacao, item, REGRAS.limiar_binarizacao),
        )
        for nome, item in zip(nomes, itens, strict=True)
    ]


def escolher(
    raiz: Path,
    experiment_id: str,
    copia: Path,
    saldo_depois: float,
    progresso: Progresso | None = None,
    fabrica: FabricaSegmentadores | None = None,
    fotos: Sequence[FotoEscolha] | None = None,
    ambiente: AmbienteEscolha | None = None,
) -> tuple[RegistroExecucao, tuple[MedidaCandidato, ...]]:
    """A escolha final de um treino, com o registro "concluído" gravado.

    Args:
        raiz: Raiz do projeto.
        experiment_id: Identificador da execução.
        copia: A cópia do registro baixada do Drive.
        saldo_depois: O saldo de unidades anotado depois da sessão.
        progresso: Chamado depois de cada foto.
        fabrica: A fábrica dos segmentadores; None usa a U-Net na CPU com os
            candidatos de ``data/treinos/<experiment_id>/checkpoints``.
        fotos: As fotos; None usa as de validação do split.
        ambiente: O ambiente da medida; None lê o desta máquina.

    Returns:
        O registro gravado e a medida de cada candidato.

    Raises:
        RuntimeError: Se houver mudanças não commitadas em ``src/``, antes de
            qualquer previsão.
        ValueError: Se o cache de uma escolha interrompida for de outra medida
            (A95).
    """
    registro = registro_para_escolha(raiz, experiment_id, copia, saldo_depois)
    if ambiente is None:
        ambiente = ambiente_da_escolha(raiz)
    candidatos = candidatos_do_registro(
        registro.andamento.epocas, REGRAS.n_candidatos_checkpoint
    )
    pasta = pasta_local_do_treino(raiz, experiment_id)
    if fabrica is None:
        from ..infrastructure.checkpoints import GuardaCheckpoints
        from ..infrastructure.escolha_torch import FabricaCandidatosTorch

        guarda = GuardaCheckpoints(pasta / "checkpoints", REGRAS.copias_last)
        fabrica = FabricaCandidatosTorch(guarda, REGRAS, escala=registro.plano.escala)
    shas = {c.epoca: fabrica.sha256(c.epoca) for c in candidatos}
    cache = CacheEscolhaJson(
        pasta_cache_escolha(raiz, experiment_id),
        chave_do_cache(raiz, registro.plano, ambiente),
        shas,
    )
    medidas = medir_finalistas(
        candidatos,
        fotos_da_escolha(raiz) if fotos is None else fotos,
        fabrica,
        cache,
        REGRAS.limiares_frangi,
        REGRAS.metodo_esqueleto,
        progresso,
    )
    hashes = {f"candidato_e{epoca:02d}.pt": sha for epoca, sha in shas.items()}
    concluido = registro_concluido(
        registro, medidas, saldo_depois, hashes, _agora(), ambiente
    )
    gravar_registro(concluido, caminho_registro_execucao(raiz, experiment_id))
    return concluido, medidas


def ids_do_s1() -> list[str]:
    """Os ``experiment_id`` do S1, um por seed da versão 1 das regras (passo 10y)."""
    return [f"s1_seed{seed}" for seed in REGRAS_V1.seeds_treino]


def leitura_da_seed(registro: RegistroExecucao) -> LeituraSeed:
    """As regras da seed (1, 2, do platô e 5) aplicadas às linhas do registro.

    As regras são as da versão com que o registro rodou (A93).

    Raises:
        ValueError: Se o hash das regras não for de nenhuma versão conhecida.
    """
    linhas = registro.andamento.epocas
    return ler_seed(
        [linha.dice_validacao for linha in linhas],
        [linha.perda_total for linha in linhas],
        [linha.passos_nao_finitos for linha in linhas],
        parametros_leitura(regras_do_registro(registro.plano.hash_regras)),
    )


def cldice_final(registro: RegistroExecucao) -> float:
    """O clDice do checkpoint escolhido, tirado dos finalistas do resultado.

    Raises:
        ValueError: Se o registro não tiver resultado.
    """
    resultado = registro.resultado
    if resultado is None:
        raise ValueError(
            f"O registro {registro.plano.experiment_id} não tem resultado."
        )
    return next(
        f.cldice
        for f in resultado.finalistas
        if f.candidato.epoca == resultado.melhor_epoca
    )


def ler_s1(raiz: Path) -> tuple[list[RegistroExecucao], LeituraConfiguracao]:
    """Lê os 3 registros do S1 e aplica as regras de leitura da A79.

    Returns:
        Os registros, na ordem das seeds, e a leitura da configuração.

    Raises:
        FileNotFoundError: Se faltar o registro de alguma seed.
        ValueError: Se algum registro não estiver "concluído", ou se eles não
            tiverem as mesmas regras, de uma versão conhecida (A93).
    """
    registros = [ler_registro(caminho_registro_execucao(raiz, i)) for i in ids_do_s1()]
    abertos = [
        r.plano.experiment_id for r in registros if r.andamento.status != rx.CONCLUIDO
    ]
    if abertos:
        raise ValueError(
            f"Ainda sem a escolha final: {', '.join(abertos)}; rode o escolher e "
            "commite antes da leitura."
        )
    if len({r.plano.hash_regras for r in registros}) != 1:
        raise ValueError("Os registros do S1 têm regras diferentes; não se comparam.")
    leitura = ler_configuracao(
        [leitura_da_seed(r) for r in registros],
        [cldice_final(r) for r in registros],
        parametros_leitura(regras_do_registro(registros[0].plano.hash_regras)),
    )
    return registros, leitura


def _executar_planejar(raiz: Path, args: argparse.Namespace) -> None:
    registro = planejar(
        raiz,
        args.experiment_id,
        args.seed,
        args.hipotese,
        args.variavel,
        args.referencia,
        args.escala,
    )
    plano = registro.plano
    destino = caminho_registro_execucao(raiz, plano.experiment_id)
    print(f"Registro planejado gravado em {destino}")
    print(
        f"Seed: {plano.seed}; escala: {plano.escala}; variável em relação a "
        f"{plano.execucao_referencia}: {plano.variavel_alterada}; hash das regras: "
        f"{plano.hash_regras[:12]}"
    )
    print("Faça o commit e o push antes de rodar no Colab (A79, item 1).")


def _executar_rodar(raiz: Path, args: argparse.Namespace) -> ResultadoSessao:
    resultado = rodar(
        raiz,
        args.experiment_id,
        args.drive.resolve(),
        args.unidades,
        args.ate_epoca,
        args.leitores,
    )
    andamento = resultado.registro.andamento
    print(f"Situação: {resultado.situacao}; status do registro: {andamento.status}")
    print(
        f"Épocas nesta sessão: {resultado.epocas_nesta_sessao}; "
        f"no registro: {len(andamento.epocas)} de {REGRAS.n_epocas}"
    )
    if andamento.epocas:
        ultima = andamento.epocas[-1]
        print(
            f"Época {ultima.epoca}: Dice de validação {ultima.dice_validacao:.4f} "
            f"no limiar {ultima.limiar}"
        )
    if resultado.situacao == COMPLETO:
        print("Próximo passo: a escolha final por clDice, no computador local (A77).")
    elif resultado.situacao == PAUSADO:
        print("Pausado no limite: para continuar, rode de novo com um limite maior.")
    else:
        print(f"Motivo: {resultado.registro.motivo}")
    return resultado


def _executar_abandonar(raiz: Path, args: argparse.Namespace) -> None:
    copia = None if args.de is None else args.de.resolve()
    registro = abandonar(raiz, args.experiment_id, args.motivo, copia)
    destino = caminho_registro_execucao(raiz, registro.plano.experiment_id)
    print(f"Registro abandonado gravado em {destino}")
    print(f"Épocas no registro: {len(registro.andamento.epocas)}")
    print("Faça o commit e o push da versão final (A79, item 1).")


def _executar_sonda(raiz: Path, args: argparse.Namespace) -> None:
    destino = sondar_gpu(raiz, args.drive.resolve(), args.unidades, args.taxa)
    print(f"Sonda gravada em {destino}")
    print("Anote o saldo depois da sessão; as decisões vêm do sonda decidir (A80).")


def _executar_sonda_decidir(raiz: Path, args: argparse.Namespace) -> None:
    decisao = decidir_sonda(raiz, args.saldo)
    for gpu, a in sorted(decisao.avaliacoes.items()):
        print(f"{gpu}:")
        print(f"  determinismo: {'fica' if a.deterministico else 'sai'}")
        print(f"  retomada idêntica: {'sim' if a.retomada_identica else 'não'}")
        print(f"  ganho da precisão: {a.ganho_precisao:.2f} -> {a.precisao}")
        print(f"  custo do modo: {a.custo_modo:.3f}")
        print(f"  memória: {'cabe' if a.memoria_ok else 'não cabe'}")
        print(f"  leitura antecipada: {'obrigatória' if a.leitura_paralela else 'não'}")
        print(f"  época: {a.segundos_epoca:.1f} s")
        print(f"  unidades do plano: {a.unidades_plano:.2f}")
    teto = teto_do_plano(raiz)
    print(f"GPU escolhida: {decisao.gpu}")
    print(
        f"Orçamento: {decisao.unidades_previstas:.2f} de {teto:.0f} unidades "
        f"(gasto até aqui: {decisao.unidades_gastas:.2f}); "
        f"{'cabe' if decisao.cabe else 'não cabe'}"
    )
    if decisao.contrariedades:
        print("Contraria as regras; é preciso um pré-registro antes do S1:")
        for item in decisao.contrariedades:
            print(f"  - {item}")
    else:
        print("Nada contraria as regras.")
    if args.gravar:
        destino = gravar_ambiente_escolhido(raiz, decisao)
        print(f"Ambiente gravado em {destino}; commite-o com a A81.")


def _executar_sonda_epocas(raiz: Path, args: argparse.Namespace) -> None:
    avaliacao = avaliar_sonda_epocas(raiz, args.saldo)
    perdas = " -> ".join(f"{perda:.4f}" for perda in avaliacao.perdas)
    print(
        f"Divergiu: {'sim' if avaliacao.divergiu else 'não'} (perda {perdas}; "
        f"passos não finitos: {avaliacao.passos_nao_finitos})"
    )
    print(
        f"Época medida: {avaliacao.segundos_epoca:.1f} s; estimada pela sonda: "
        f"{avaliacao.segundos_epoca_estimada:.1f} s; razão "
        f"{avaliacao.razao_estimada_medida:.2f}"
    )
    print(f"Passo da última época: {avaliacao.segundos_passo:.3f} s")
    print(f"Unidades do plano: {avaliacao.unidades_plano:.2f}")
    teto = teto_do_plano(raiz)
    print(
        f"Orçamento: {avaliacao.unidades_previstas:.2f} de {teto:.0f} unidades "
        f"(gasto até aqui: {avaliacao.unidades_gastas:.2f}); "
        f"{'cabe' if avaliacao.cabe else 'não cabe'}"
    )
    if avaliacao.contrariedades:
        print("Contraria as regras; é preciso um pré-registro antes do S1:")
        for item in avaliacao.contrariedades:
            print(f"  - {item}")
    else:
        print("Nada contraria as regras.")


def _mostrar_foto() -> Progresso:
    anterior = [time.perf_counter()]

    def mostrar(epoca: int, feitas: int, total: int, do_cache: bool) -> None:
        agora = time.perf_counter()
        origem = "cache" if do_cache else f"{agora - anterior[0]:.1f} s"
        anterior[0] = agora
        print(
            f"  candidato e{epoca:02d}: {feitas}/{total} fotos ({origem})", flush=True
        )

    return mostrar


def _executar_escolher(raiz: Path, args: argparse.Namespace) -> None:
    registro, _ = escolher(
        raiz, args.experiment_id, args.de.resolve(), args.saldo_depois, _mostrar_foto()
    )
    resultado = registro.resultado
    assert resultado is not None
    for f in resultado.finalistas:
        c = f.candidato
        print(
            f"Candidato e{c.epoca:02d}: Dice {f.dice_previsao:.4f} no limiar "
            f"{c.limiar} (na época, sem sobreposição: {c.dice:.4f}); "
            f"clDice {f.cldice:.4f} no limiar {f.limiar_cldice}"
        )
    print(f"Vencedor: época {resultado.melhor_epoca}; limiar do S1: {resultado.limiar}")
    print(
        "Ordem pelo clDice diferente da ordem pelo Dice: "
        f"{'sim' if resultado.ordem_difere else 'não'}"
    )
    print(resultado.observacoes)
    destino = caminho_registro_execucao(raiz, args.experiment_id)
    print(f"Registro concluído gravado em {destino}; commite-o (A79, item 1).")


def _sim_nao(valor: bool) -> str:
    return "sim" if valor else "não"


def _executar_ler_s1(raiz: Path, args: argparse.Namespace) -> None:
    registros, leitura = ler_s1(raiz)
    regras = regras_do_registro(registros[0].plano.hash_regras)
    for registro, seed in zip(registros, leitura.seeds, strict=True):
        resultado = registro.resultado
        assert resultado is not None
        final = cldice_final(registro)
        print(
            f"{registro.plano.experiment_id}: clDice final {final:.4f} "
            f"(época {resultado.melhor_epoca}); pico do Dice na época "
            f"{seed.epoca_pico} ({seed.dice_pico:.4f}); overfitting: "
            f"{_sim_nao(seed.overfitting)}; treino curto: "
            f"{_sim_nao(seed.treino_curto)}; platô alto: {_sim_nao(seed.plato_alto)}; "
            f"instabilidade numérica: {_sim_nao(seed.instabilidade_numerica)}"
        )
    print(
        f"clDice médio: {leitura.cldice_medio:.4f} (Frangi sem limpeza: "
        f"{regras.cldice_frangi_sem_limpeza:.4f}); supera o Frangi (regra 3): "
        f"{_sim_nao(not leitura.nao_supera_frangi)}"
    )
    if leitura.rotulo_frangi is not None:
        print(f"Causa provável (regra 3): {leitura.rotulo_frangi}")
    print(
        f"Amplitude entre seeds: {leitura.amplitude_cldice:.4f} (máximo "
        f"{regras.amplitude_maxima_seeds:.4f}); instável (regra 4): "
        f"{_sim_nao(leitura.instavel)}"
    )
    print("A leitura vai para o NOTES; nada foi gravado (A79, item 4).")


def main(argv: Sequence[str] | None = None) -> int:
    """Executa um subcomando do treino.

    Args:
        argv: Argumentos da linha de comando; None usa ``sys.argv``.

    Returns:
        0 em sucesso (inclusive "pausado"); 2 em erro; 1 se o treino
        terminar como "falhou".
    """
    parser = argparse.ArgumentParser(
        prog="python -m concrete_crack.presentation.treino",
        description="Planeja e roda os treinos da U-Net (A79).",
    )
    parser.add_argument(
        "--raiz", type=Path, default=Path("."), help="raiz do projeto (padrão: .)"
    )
    subcomandos = parser.add_subparsers(dest="subcomando", required=True)
    planejar_p = subcomandos.add_parser(
        "planejar", help="grava o registro planejado em experiments/"
    )
    planejar_p.add_argument("experiment_id")
    planejar_p.add_argument("--seed", type=int, required=True)
    planejar_p.add_argument("--hipotese", required=True)
    planejar_p.add_argument("--variavel", required=True)
    planejar_p.add_argument("--referencia", required=True)
    planejar_p.add_argument("--escala", type=int, default=FATOR_NATIVO)
    rodar_p = subcomandos.add_parser("rodar", help="roda uma sessão no Colab")
    rodar_p.add_argument("experiment_id")
    rodar_p.add_argument("--drive", type=Path, required=True)
    rodar_p.add_argument("--unidades", type=float, required=True)
    rodar_p.add_argument("--ate-epoca", type=int, default=None)
    rodar_p.add_argument("--leitores", type=int, default=None)
    abandonar_p = subcomandos.add_parser(
        "abandonar", help="encerra um registro como abandonado, com motivo"
    )
    abandonar_p.add_argument("experiment_id")
    abandonar_p.add_argument("--motivo", required=True)
    abandonar_p.add_argument("--de", type=Path, default=None)
    sonda_p = subcomandos.add_parser(
        "sonda", help="parte 1 da sonda na GPU desta sessão (A80)"
    )
    sonda_p.add_argument("--drive", type=Path, required=True)
    sonda_p.add_argument("--unidades", type=float, required=True)
    sonda_p.add_argument("--taxa", type=float, required=True)
    decidir_p = subcomandos.add_parser(
        "sonda-decidir", help="aplica as regras da A80 às sondas commitadas"
    )
    decidir_p.add_argument("--saldo", type=float, required=True)
    decidir_p.add_argument("--gravar", action="store_true")
    epocas_p = subcomandos.add_parser(
        "sonda-epocas", help="aplica a parte 2 da A80 ao registro abandonado"
    )
    epocas_p.add_argument("--saldo", type=float, required=True)
    escolher_p = subcomandos.add_parser(
        "escolher", help="escolha final de um treino pelo clDice (A77)"
    )
    escolher_p.add_argument("experiment_id")
    escolher_p.add_argument("--de", type=Path, required=True)
    escolher_p.add_argument("--saldo-depois", type=float, required=True)
    subcomandos.add_parser("ler-s1", help="regras de leitura da A79 sobre o S1")
    args = parser.parse_args(argv)
    raiz = args.raiz.resolve()
    try:
        if args.subcomando == "planejar":
            _executar_planejar(raiz, args)
            return 0
        if args.subcomando == "abandonar":
            _executar_abandonar(raiz, args)
            return 0
        if args.subcomando == "sonda":
            _executar_sonda(raiz, args)
            return 0
        if args.subcomando == "sonda-decidir":
            _executar_sonda_decidir(raiz, args)
            return 0
        if args.subcomando == "sonda-epocas":
            _executar_sonda_epocas(raiz, args)
            return 0
        if args.subcomando == "escolher":
            _executar_escolher(raiz, args)
            return 0
        if args.subcomando == "ler-s1":
            _executar_ler_s1(raiz, args)
            return 0
        resultado = _executar_rodar(raiz, args)
    except (ValueError, OSError, KeyError, RuntimeError) as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 2
    return 1 if resultado.situacao == FALHOU else 0


if __name__ == "__main__":
    raise SystemExit(main())
