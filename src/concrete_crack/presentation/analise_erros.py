"""A análise de erros do S1 (3e; A84, A84a): a tabela por foto da rede.

Uso, a partir da raiz do projeto, no computador local::

    python -m concrete_crack.presentation.analise_erros tabela
    python -m concrete_crack.presentation.analise_erros frangi
    python -m concrete_crack.presentation.analise_erros selecionar
    python -m concrete_crack.presentation.analise_erros paineis
    python -m concrete_crack.presentation.analise_erros subajuste
    python -m concrete_crack.presentation.analise_erros julgar
    python -m concrete_crack.presentation.analise_erros corrigir rgb/217.jpg 1 3
        --motivo "..."
    python -m concrete_crack.presentation.analise_erros resultado

O ``tabela`` lê os 3 registros concluídos do S1 e, de cada um, o cache da
escolha final em ``data/treinos/<experiment_id>/cache_escolha``, conferido
pela chave da medida e pelo SHA-256 do vencedor tirado do próprio registro
(os ``.pt`` não precisam estar presentes). Para cada foto da validação, grava
a precisão, o recall, o Dice e o clDice do vencedor no limiar do S1 e, só como
informação, no melhor limiar do clDice, em ``reports/s1_erros/tabela_rede.json``.
Não faz previsão nova. Imprime, por seed, a média do clDice no melhor limiar,
que tem de reproduzir o clDice final do registro (A83).

O ``frangi`` mede, foto a foto, a melhor configuração sem limpeza da grade da
A66 (a referência da A79, regra 3) com os mesmos mapas em cache e o mesmo
gabarito do ajuste, e grava ``reports/s1_erros/tabela_frangi.json``; a média
do clDice por foto tem de reproduzir a da grade, ou o comando recusa.

O ``selecionar`` lê as duas tabelas, escolhe a seed mediana pelo clDice final
e forma os seis grupos da A84 (item 3) no limiar do S1, com a A84a; grava
``reports/s1_erros/selecao.json`` e lista as fotos com os seus grupos.

O ``paineis`` prevê de novo, na CPU, só as fotos da seleção, com o vencedor da
seed mediana; confere que as contagens de cada foto reproduzem as do cache da
escolha final (A84b, decisão 3 do passo 12d) e grava, em
``data/inspecao_s1/``, fora do Git, um painel JPEG em resolução nativa por
foto (foto pura e foto com VP verde, FP vermelho e FN azul). Um painel já
gravado não é refeito.

O ``subajuste`` mede o mesmo vencedor em 69 fotos do treino sorteadas por hash
(A84, item 5), com o cache retomável em
``data/treinos/<experiment_id>/cache_subajuste``, e grava o Dice médio e o
veredito em ``reports/s1_erros/subajuste.json``. O ``tabela-subajuste`` lê o
mesmo cache, sem prever nada, exige que as notas por foto refaçam as médias
desse arquivo e as grava em ``reports/s1_erros/tabela_subajuste.json`` (A96).

O ``julgar`` conduz o julgamento por categorias (A84, item 4; A84c): as fotos
da seleção numa ordem cega, embaralhada por hash, com cópias dos painéis
numeradas só pela posição cega em ``data/inspecao_s1/cego/``; sem nome de
foto, grupo ou métrica na tela. Grava cada resposta na hora em
``reports/s1_erros/julgamento.json``. O ``corrigir`` muda uma resposta já dada,
com motivo. O ``resultado`` só roda com todas as fotos julgadas e o subajuste
medido; aplica as regras da A84 (item 6) e grava
``reports/s1_erros/leitura.json``.
"""

import argparse
import dataclasses
import json
import shutil
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from ..config.caminhos import caminho_grade_frangi, caminho_split
from ..config.regras import REGRAS_V1
from ..config.regras_analise_erros import (
    CATEGORIA_FINA,
    CATEGORIA_GABARITO,
    REGRAS_ERROS,
)
from ..domain import registro_execucao as rx
from ..domain.agregacao import ImagemAvaliada
from ..domain.amostragem import amostrar_por_hash, embaralhar_por_hash
from ..domain.analise_erros import (
    FotoSelecionada,
    LeituraErros,
    LinhaFoto,
    ResultadoSubajuste,
    amplitudes_por_foto,
    configuracao_sem_limpeza,
    ler_erros,
    linha_da_foto,
    painel_de_erros,
    perdas_para_o_frangi,
    resumir_subajuste,
    seed_mediana,
    selecionar,
)
from ..domain.cabecalho_execucao import RegistroExecucao
from ..domain.candidatos import Candidato
from ..domain.escolha_final import avaliar_mapa, medir_candidato
from ..domain.grade import ConfiguracaoFrangi
from ..domain.posprocessamento import binarizar
from ..domain.registro_categorias import RegistroCategorias
from ..infrastructure.arquivos import sha256_do_arquivo
from ..infrastructure.cache_escolha_json import FORMATO_S1, CacheEscolhaJson
from ..infrastructure.imagens import gravar_jpeg
from ..infrastructure.registro_categorias_json import (
    gravar_registro_categorias,
    ler_registro_categorias,
)
from ..infrastructure.registro_divisao_json import carregar_registro_divisao
from ..infrastructure.registro_execucao_json import ler_registro
from ..ports.escolha_final import FabricaSegmentadores
from ..ports.mapas_por_escala import MapasPorEscala
from ..ports.segmentador import Segmentador
from ..services.ajuste_frangi import avaliar_grade
from ..services.escolha_final import FotoEscolha, Progresso, avaliar_fotos
from .inspecao import abrir_imagem
from .sessao_categorias import (
    AmbienteCategorias,
    interpretar,
    rodar_sessao_categorias,
    rubrica,
)
from .treino import (
    caminho_registro_execucao,
    chave_do_cache_s1,
    cldice_final,
    fotos_para_medir,
    ler_s1,
    pasta_cache_escolha,
    pasta_local_do_treino,
)

LARGURA_SEPARADOR = 40
QUALIDADE_JPEG = 95

FORMATO_TABELA = 1


@dataclass(frozen=True, slots=True)
class TabelaSeed:
    """A tabela por foto do vencedor de uma seed do S1.

    Attributes:
        experiment_id: O treino.
        epoca: A época do vencedor.
        limiar_s1: O limiar do S1 (o do Dice do vencedor, A77).
        limiar_cldice: O limiar de maior clDice do vencedor (informativo).
        cldice_final: O clDice final do registro, para conferência.
        no_limiar_s1: Uma linha por foto no limiar do S1.
        no_limiar_cldice: Uma linha por foto no limiar de maior clDice.
    """

    experiment_id: str
    epoca: int
    limiar_s1: float
    limiar_cldice: float
    cldice_final: float
    no_limiar_s1: tuple[LinhaFoto, ...]
    no_limiar_cldice: tuple[LinhaFoto, ...]


def caminho_tabela_rede(raiz: Path) -> Path:
    """Devolve ``reports/s1_erros/tabela_rede.json``."""
    return raiz / "reports" / "s1_erros" / "tabela_rede.json"


def _epoca_do_arquivo(nome: str) -> int:
    if not (nome.startswith("candidato_e") and nome.endswith(".pt")):
        raise ValueError(f"Nome de candidato inesperado no registro: {nome}.")
    return int(nome.removeprefix("candidato_e").removesuffix(".pt"))


def tabela_da_seed(
    raiz: Path, registro: RegistroExecucao, fotos: Sequence[str]
) -> TabelaSeed:
    """A tabela por foto do vencedor de um registro concluído, pelo cache.

    Raises:
        FileNotFoundError: Se faltar a avaliação de alguma foto no cache.
        ValueError: Se o cache tiver outra chave ou outro candidato.
    """
    resultado = registro.resultado
    if resultado is None:
        raise ValueError(
            f"O registro {registro.plano.experiment_id} não tem resultado."
        )
    experiment_id = registro.plano.experiment_id
    shas = {
        _epoca_do_arquivo(nome): sha
        for nome, sha in resultado.hashes_checkpoints.items()
    }
    cache = CacheEscolhaJson(
        pasta_cache_escolha(raiz, experiment_id),
        chave_do_cache_s1(),
        shas,
        FORMATO_S1,
    )
    epoca = resultado.melhor_epoca
    avaliadas_por_foto: list[tuple[ImagemAvaliada, ...]] = []
    for foto in fotos:
        avaliadas = cache.ler(epoca, foto)
        if avaliadas is None:
            raise FileNotFoundError(
                f"Falta no cache a foto {foto} do candidato e{epoca:02d} de "
                f"{experiment_id}; rode o escolher desse treino."
            )
        avaliadas_por_foto.append(avaliadas)
    limiares = REGRAS_V1.limiares_frangi
    vencedor = next(
        f.candidato for f in resultado.finalistas if f.candidato.epoca == epoca
    )
    medida = medir_candidato(
        Candidato(epoca, vencedor.dice, vencedor.limiar), avaliadas_por_foto, limiares
    )
    i_s1 = limiares.index(resultado.limiar)
    return TabelaSeed(
        experiment_id=experiment_id,
        epoca=epoca,
        limiar_s1=resultado.limiar,
        limiar_cldice=medida.limiar,
        cldice_final=cldice_final(registro),
        no_limiar_s1=tuple(linha_da_foto(a[i_s1]) for a in avaliadas_por_foto),
        no_limiar_cldice=tuple(
            linha_da_foto(a[medida.indice_limiar]) for a in avaliadas_por_foto
        ),
    )


def tabelas_da_rede(raiz: Path, fotos: Sequence[str] | None = None) -> list[TabelaSeed]:
    """As tabelas das 3 seeds do S1, na ordem das seeds.

    Args:
        raiz: Raiz do projeto.
        fotos: As fotos; None usa as de validação do split, na ordem dele.
    """
    registros, _ = ler_s1(raiz)
    if fotos is None:
        fotos = carregar_registro_divisao(caminho_split(raiz)).divisao.validacao
    return [tabela_da_seed(raiz, registro, fotos) for registro in registros]


def media_cldice(linhas: Sequence[LinhaFoto]) -> float | None:
    """A média do clDice nas fotos com clDice definido, como na A63."""
    valores = [linha.cldice for linha in linhas if linha.cldice is not None]
    return sum(valores) / len(valores) if valores else None


def gravar_tabela_rede(tabelas: Sequence[TabelaSeed], destino: Path) -> None:
    """Grava as tabelas em JSON, com ``null`` onde a métrica não tem definição."""
    dados = {
        "formato": FORMATO_TABELA,
        "limiares": list(REGRAS_V1.limiares_frangi),
        "seeds": [asdict(t) for t in tabelas],
    }
    destino.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(dados, ensure_ascii=False, indent=2) + "\n"
    destino.write_text(texto, encoding="utf-8", newline="\n")


def ler_tabela_rede(caminho: Path) -> list[TabelaSeed]:
    """Lê as tabelas gravadas por ``gravar_tabela_rede``.

    Raises:
        ValueError: Se o formato for outro.
    """
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    if dados.get("formato") != FORMATO_TABELA:
        raise ValueError(f"Formato inesperado na tabela: {dados.get('formato')}.")

    def linhas(itens: list[dict]) -> tuple[LinhaFoto, ...]:
        return tuple(LinhaFoto(**item) for item in itens)

    return [
        TabelaSeed(
            experiment_id=s["experiment_id"],
            epoca=s["epoca"],
            limiar_s1=s["limiar_s1"],
            limiar_cldice=s["limiar_cldice"],
            cldice_final=s["cldice_final"],
            no_limiar_s1=linhas(s["no_limiar_s1"]),
            no_limiar_cldice=linhas(s["no_limiar_cldice"]),
        )
        for s in dados["seeds"]
    ]


@dataclass(frozen=True, slots=True)
class TabelaFrangi:
    """A tabela por foto do Frangi sem limpeza da comparação.

    Attributes:
        indice: A posição da configuração na grade da A66.
        configuracao: A configuração.
        cldice_grade: O clDice médio dela na grade.
        linhas: Uma linha por foto, na ordem das fotos.
    """

    indice: int
    configuracao: ConfiguracaoFrangi
    cldice_grade: float
    linhas: tuple[LinhaFoto, ...]


def caminho_tabela_frangi(raiz: Path) -> Path:
    """Devolve ``reports/s1_erros/tabela_frangi.json``."""
    return raiz / "reports" / "s1_erros" / "tabela_frangi.json"


def caminho_selecao(raiz: Path) -> Path:
    """Devolve ``reports/s1_erros/selecao.json``."""
    return raiz / "reports" / "s1_erros" / "selecao.json"


def grade_do_frangi(caminho: Path) -> list[tuple[ConfiguracaoFrangi, float]]:
    """As configurações da grade gravada na A66, com o clDice médio de cada."""
    grade = []
    for texto in caminho.read_text(encoding="utf-8").splitlines():
        if not texto.strip():
            continue
        linha = json.loads(texto)
        c = linha["configuracao"]
        configuracao = ConfiguracaoFrangi(
            tuple(c["faixa"]), c["sigma_fundo"], c["limiar"], c["tamanho_minimo"]
        )
        grade.append((configuracao, linha["resumo"]["cldice"]["valor"]))
    return grade


def tabela_do_frangi(
    raiz: Path,
    fotos: Sequence[str],
    ler_gabarito: Callable[[str], np.ndarray],
    mapas: MapasPorEscala,
    referencia: float = REGRAS_V1.cldice_frangi_sem_limpeza,
    progresso: Callable[[int, int], None] | None = None,
) -> TabelaFrangi:
    """Mede, foto a foto, o Frangi sem limpeza da referência da A79.

    Raises:
        ValueError: Se a melhor configuração sem limpeza da grade não der a
            referência, ou se a média por foto não reproduzir a grade.
    """
    indice, configuracao, cldice_grade = configuracao_sem_limpeza(
        grade_do_frangi(caminho_grade_frangi(raiz))
    )
    if cldice_grade != referencia:
        raise ValueError(
            f"A melhor configuração sem limpeza da grade dá {cldice_grade}, e a "
            f"referência da A79 é {referencia}."
        )
    avaliacao = avaliar_grade(
        fotos,
        ler_gabarito,
        mapas,
        [configuracao],
        REGRAS_V1.conectividade_componentes,
        REGRAS_V1.metodo_esqueleto,
        progresso,
    )
    _, imagens = avaliacao.por_configuracao[0]
    linhas = tuple(linha_da_foto(imagem) for imagem in imagens)
    media = media_cldice(linhas)
    if media is None or abs(media - cldice_grade) > 1e-12:
        raise ValueError(
            f"A média por foto ({media}) não reproduz a grade ({cldice_grade})."
        )
    return TabelaFrangi(indice, configuracao, cldice_grade, linhas)


def gravar_tabela_frangi(tabela: TabelaFrangi, destino: Path) -> None:
    """Grava a tabela do Frangi em JSON."""
    dados = {"formato": FORMATO_TABELA, **dataclasses.asdict(tabela)}
    destino.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(dados, ensure_ascii=False, indent=2) + "\n"
    destino.write_text(texto, encoding="utf-8", newline="\n")


def ler_tabela_frangi(caminho: Path) -> TabelaFrangi:
    """Lê a tabela gravada por ``gravar_tabela_frangi``.

    Raises:
        ValueError: Se o formato for outro.
    """
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    if dados.get("formato") != FORMATO_TABELA:
        raise ValueError(f"Formato inesperado na tabela: {dados.get('formato')}.")
    c = dados["configuracao"]
    return TabelaFrangi(
        dados["indice"],
        ConfiguracaoFrangi(
            tuple(c["faixa"]), c["sigma_fundo"], c["limiar"], c["tamanho_minimo"]
        ),
        dados["cldice_grade"],
        tuple(LinhaFoto(**item) for item in dados["linhas"]),
    )


@dataclass(frozen=True, slots=True)
class Selecao:
    """As fotos da inspeção e de onde vieram (A84, item 3).

    Attributes:
        experiment_id: A seed mediana pelo clDice final.
        epoca: A época do vencedor dela.
        limiar: O limiar do S1.
        tamanho_grupo: Fotos por grupo.
        fotos: As fotos, na ordem em que aparecem, grupo a grupo.
    """

    experiment_id: str
    epoca: int
    limiar: float
    tamanho_grupo: int
    fotos: tuple[FotoSelecionada, ...]


def selecao_s1(tabelas: Sequence[TabelaSeed], frangi: TabelaFrangi) -> Selecao:
    """Escolhe a seed mediana e forma os seis grupos da A84."""
    por_id = {t.experiment_id: t for t in tabelas}
    mediana = por_id[seed_mediana({i: t.cldice_final for i, t in por_id.items()})]
    amplitudes = amplitudes_por_foto([t.no_limiar_s1 for t in tabelas])
    perdas = perdas_para_o_frangi(mediana.no_limiar_s1, frangi.linhas)
    fotos = selecionar(
        mediana.no_limiar_s1, amplitudes, perdas, REGRAS_ERROS.tamanho_grupo
    )
    return Selecao(
        mediana.experiment_id,
        mediana.epoca,
        mediana.limiar_s1,
        REGRAS_ERROS.tamanho_grupo,
        fotos,
    )


def gravar_selecao(selecao: Selecao, destino: Path) -> None:
    """Grava a seleção em JSON."""
    dados = {"formato": FORMATO_TABELA, **dataclasses.asdict(selecao)}
    destino.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(dados, ensure_ascii=False, indent=2) + "\n"
    destino.write_text(texto, encoding="utf-8", newline="\n")


def ler_selecao(caminho: Path) -> Selecao:
    """Lê a seleção gravada por ``gravar_selecao``.

    Raises:
        ValueError: Se o formato for outro.
    """
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    if dados.get("formato") != FORMATO_TABELA:
        raise ValueError(f"Formato inesperado na seleção: {dados.get('formato')}.")
    return Selecao(
        dados["experiment_id"],
        dados["epoca"],
        dados["limiar"],
        dados["tamanho_grupo"],
        tuple(FotoSelecionada(f["foto"], tuple(f["grupos"])) for f in dados["fotos"]),
    )


def pasta_paineis(raiz: Path) -> Path:
    """Devolve ``data/inspecao_s1``, fora do Git (A84b)."""
    return raiz / "data" / "inspecao_s1"


def nome_do_painel(posicao: int, foto: str) -> str:
    """O arquivo do painel: a posição na seleção e a foto, sem barras."""
    return f"{posicao:02d}_{foto.replace('/', '__')}.jpg"


def caminho_subajuste(raiz: Path) -> Path:
    """Devolve ``reports/s1_erros/subajuste.json``."""
    return raiz / "reports" / "s1_erros" / "subajuste.json"


def caminho_tabela_subajuste(raiz: Path) -> Path:
    """Devolve ``reports/s1_erros/tabela_subajuste.json`` (A96)."""
    return raiz / "reports" / "s1_erros" / "tabela_subajuste.json"


@dataclass(frozen=True, slots=True)
class Vencedor:
    """O vencedor da seed mediana, como a seleção o registrou."""

    experiment_id: str
    candidato: Candidato
    limiar: float
    shas: dict[int, str]


def vencedor_do_registro(registro: RegistroExecucao) -> Vencedor:
    """O vencedor que um registro concluído guarda.

    Raises:
        ValueError: Se o registro não estiver concluído.
    """
    experiment_id = registro.plano.experiment_id
    resultado = registro.resultado
    if registro.andamento.status != rx.CONCLUIDO or resultado is None:
        raise ValueError(f"O registro {experiment_id} não está concluído.")
    candidato = next(
        f.candidato
        for f in resultado.finalistas
        if f.candidato.epoca == resultado.melhor_epoca
    )
    shas = {
        _epoca_do_arquivo(nome): sha
        for nome, sha in resultado.hashes_checkpoints.items()
    }
    return Vencedor(experiment_id, candidato, resultado.limiar, shas)


def vencedor_da_selecao(raiz: Path, selecao: Selecao) -> Vencedor:
    """Lê o registro da seed da seleção e confere que bate com ela.

    Raises:
        ValueError: Se o registro não estiver concluído ou o vencedor e o
            limiar não forem os da seleção.
    """
    vencedor = vencedor_do_registro(
        ler_registro(caminho_registro_execucao(raiz, selecao.experiment_id))
    )
    if (vencedor.candidato.epoca, vencedor.limiar) != (selecao.epoca, selecao.limiar):
        raise ValueError("O vencedor do registro não é o da seleção.")
    return vencedor


def fabrica_na_cpu(
    raiz: Path, experiment_id: str, escala: int = 1
) -> FabricaSegmentadores:
    """A U-Net na CPU, com os candidatos de um treino, na escala do plano dele."""
    from ..infrastructure.checkpoints import GuardaCheckpoints
    from ..infrastructure.escolha_torch import FabricaCandidatosTorch

    pasta = pasta_local_do_treino(raiz, experiment_id) / "checkpoints"
    return FabricaCandidatosTorch(
        GuardaCheckpoints(pasta, REGRAS_V1.copias_last), REGRAS_V1, escala=escala
    )


def cache_da_escolha_s1(raiz: Path, vencedor: Vencedor) -> CacheEscolhaJson:
    """O cache da escolha final de um treino do S1, no formato 1 (A95)."""
    return CacheEscolhaJson(
        pasta_cache_escolha(raiz, vencedor.experiment_id),
        chave_do_cache_s1(),
        vencedor.shas,
        FORMATO_S1,
    )


def prever_conferido(
    foto: str,
    carregar: Callable[[], tuple[np.ndarray, np.ndarray]],
    segmentador: Segmentador,
    guardadas: tuple[ImagemAvaliada, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prevê uma foto de novo e exige as contagens do cache da escolha final.

    Args:
        foto: Identificador da foto.
        carregar: Devolve (imagem, gabarito).
        segmentador: O vencedor, pronto para prever.
        guardadas: As avaliações da foto no cache, uma por limiar.

    Returns:
        A imagem, o gabarito e o mapa previsto.

    Raises:
        ValueError: Se alguma contagem, de pixels ou de esqueleto, mudar.
    """
    imagem, gabarito = carregar()
    mapa = segmentador.mapear(imagem)
    refeitas = avaliar_mapa(
        foto, mapa, gabarito, REGRAS_V1.limiares_frangi, REGRAS_V1.metodo_esqueleto
    )
    if refeitas != guardadas:
        raise ValueError(
            f"A previsão nova da foto {foto} não reproduz o cache da escolha "
            "final; nada dela foi gravado."
        )
    return imagem, gabarito, mapa


def gerar_paineis(
    raiz: Path,
    fabrica: FabricaSegmentadores | None = None,
    fotos: Sequence[FotoEscolha] | None = None,
    mostrar: Callable[[str], None] | None = None,
) -> list[Path]:
    """Os painéis das fotos da seleção, conferidos contra o cache.

    Args:
        raiz: Raiz do projeto.
        fabrica: A fábrica dos segmentadores; None usa a U-Net na CPU.
        fotos: As fotos (nome e leitura); None lê as da seleção do disco.
        mostrar: Chamado com uma linha por painel.

    Returns:
        Os caminhos dos painéis, na ordem da seleção.

    Raises:
        ValueError: Se a previsão nova de uma foto não reproduzir o cache.
        FileNotFoundError: Se faltar a avaliação de uma foto no cache.
    """
    selecao = ler_selecao(caminho_selecao(raiz))
    vencedor = vencedor_da_selecao(raiz, selecao)
    nomes = [f.foto for f in selecao.fotos]
    carregar = dict(fotos_para_medir(raiz, nomes) if fotos is None else fotos)
    cache = cache_da_escolha_s1(raiz, vencedor)
    if fabrica is None:
        fabrica = fabrica_na_cpu(raiz, vencedor.experiment_id)
    segmentador = None
    caminhos = []
    for posicao, foto in enumerate(nomes, start=1):
        destino = pasta_paineis(raiz) / nome_do_painel(posicao, foto)
        caminhos.append(destino)
        if destino.exists():
            if mostrar is not None:
                mostrar(f"  {posicao:2d}. {foto}: já existe")
            continue
        guardadas = cache.ler(vencedor.candidato.epoca, foto)
        if guardadas is None:
            raise FileNotFoundError(f"Falta no cache a foto {foto}.")
        if segmentador is None:
            segmentador = fabrica.segmentador(vencedor.candidato)
        inicio = time.perf_counter()
        imagem, gabarito, mapa = prever_conferido(
            foto, carregar[foto], segmentador, guardadas
        )
        previsao = binarizar(mapa, vencedor.limiar)
        painel = painel_de_erros(imagem, previsao, gabarito, LARGURA_SEPARADOR)
        gravar_jpeg(destino, painel, QUALIDADE_JPEG)
        if mostrar is not None:
            segundos = time.perf_counter() - inicio
            mostrar(f"  {posicao:2d}. {foto}: conferida e gravada ({segundos:.1f} s)")
    return caminhos


def _cache_do_subajuste(raiz: Path, vencedor: Vencedor) -> CacheEscolhaJson:
    return CacheEscolhaJson(
        pasta_local_do_treino(raiz, vencedor.experiment_id) / "cache_subajuste",
        chave_do_cache_s1(),
        vencedor.shas,
        FORMATO_S1,
    )


def medir_subajuste(
    raiz: Path,
    fabrica: FabricaSegmentadores | None = None,
    fotos: Sequence[FotoEscolha] | None = None,
    progresso: Progresso | None = None,
) -> tuple[ResultadoSubajuste, list[str], Vencedor]:
    """O teste de subajuste da A84 (item 5), com o cache retomável.

    Returns:
        O resultado, as fotos do treino medidas e o vencedor.
    """
    selecao = ler_selecao(caminho_selecao(raiz))
    vencedor = vencedor_da_selecao(raiz, selecao)
    if fotos is None:
        treino = carregar_registro_divisao(caminho_split(raiz)).divisao.treino
        nomes = list(
            amostrar_por_hash(
                treino, REGRAS_ERROS.n_fotos_treino, REGRAS_ERROS.seed_amostra_treino
            )
        )
        fotos = fotos_para_medir(raiz, nomes)
    if fabrica is None:
        fabrica = fabrica_na_cpu(raiz, vencedor.experiment_id)
    cache = _cache_do_subajuste(raiz, vencedor)
    avaliadas = avaliar_fotos(
        vencedor.candidato,
        fotos,
        fabrica,
        cache,
        REGRAS_V1.limiares_frangi,
        REGRAS_V1.metodo_esqueleto,
        progresso,
    )
    i = REGRAS_V1.limiares_frangi.index(vencedor.limiar)
    resultado = resumir_subajuste(
        [a[i] for a in avaliadas], REGRAS_ERROS.dice_minimo_treino
    )
    return resultado, [foto for foto, _ in fotos], vencedor


def gravar_subajuste(
    resultado: ResultadoSubajuste,
    fotos: Sequence[str],
    vencedor: Vencedor,
    destino: Path,
) -> None:
    """Grava o teste de subajuste em JSON."""
    dados = {
        "formato": FORMATO_TABELA,
        "experiment_id": vencedor.experiment_id,
        "epoca": vencedor.candidato.epoca,
        "limiar": vencedor.limiar,
        "seed_amostra": REGRAS_ERROS.seed_amostra_treino,
        "fotos": list(fotos),
        **dataclasses.asdict(resultado),
    }
    destino.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(dados, ensure_ascii=False, indent=2) + "\n"
    destino.write_text(texto, encoding="utf-8", newline="\n")


def linhas_do_subajuste(raiz: Path) -> tuple[Vencedor, tuple[LinhaFoto, ...]]:
    """As notas por foto do teste de subajuste, só do cache (A96).

    Returns:
        O vencedor medido e uma linha por foto, na ordem do teste.

    Raises:
        FileNotFoundError: Se faltar o teste gravado ou uma foto no cache.
        ValueError: Se o teste gravado for de outro vencedor, ou se as notas
            não refizerem as médias dele.
    """
    dados = json.loads(caminho_subajuste(raiz).read_text(encoding="utf-8"))
    vencedor = vencedor_da_selecao(raiz, ler_selecao(caminho_selecao(raiz)))
    medido = (dados["experiment_id"], dados["epoca"], dados["limiar"])
    epoca = vencedor.candidato.epoca
    if medido != (vencedor.experiment_id, epoca, vencedor.limiar):
        raise ValueError("O subajuste gravado é de outro vencedor.")
    cache = _cache_do_subajuste(raiz, vencedor)
    i = REGRAS_V1.limiares_frangi.index(vencedor.limiar)
    avaliadas = []
    for foto in dados["fotos"]:
        por_limiar = cache.ler(epoca, foto)
        if por_limiar is None:
            raise FileNotFoundError(f"Falta no cache do subajuste a foto {foto}.")
        avaliadas.append(por_limiar[i])
    refeito = dataclasses.asdict(resumir_subajuste(avaliadas, dados["dice_minimo"]))
    diferentes = [nome for nome, valor in refeito.items() if dados[nome] != valor]
    if diferentes:
        raise ValueError(
            f"O cache não refaz o subajuste gravado: {', '.join(diferentes)}."
        )
    return vencedor, tuple(linha_da_foto(avaliada) for avaliada in avaliadas)


def gravar_tabela_subajuste(
    vencedor: Vencedor, linhas: Sequence[LinhaFoto], destino: Path
) -> None:
    """Grava as notas por foto do teste de subajuste em JSON."""
    dados = {
        "formato": FORMATO_TABELA,
        "experiment_id": vencedor.experiment_id,
        "epoca": vencedor.candidato.epoca,
        "limiar": vencedor.limiar,
        "linhas": [asdict(linha) for linha in linhas],
    }
    destino.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(dados, ensure_ascii=False, indent=2) + "\n"
    destino.write_text(texto, encoding="utf-8", newline="\n")


def caminho_julgamento(raiz: Path) -> Path:
    """Devolve ``reports/s1_erros/julgamento.json``."""
    return raiz / "reports" / "s1_erros" / "julgamento.json"


def caminho_leitura(raiz: Path) -> Path:
    """Devolve ``reports/s1_erros/leitura.json``."""
    return raiz / "reports" / "s1_erros" / "leitura.json"


def pasta_cega(raiz: Path) -> Path:
    """Devolve ``data/inspecao_s1/cego``, as cópias dos painéis sem nome."""
    return pasta_paineis(raiz) / "cego"


def registro_do_julgamento(raiz: Path) -> RegistroCategorias:
    """O julgamento em andamento, ou um novo, na ordem cega da A84c.

    Raises:
        ValueError: Se o julgamento gravado for de outra seleção.
    """
    origem = caminho_selecao(raiz)
    sha = sha256_do_arquivo(origem)
    destino = caminho_julgamento(raiz)
    if destino.exists():
        registro = ler_registro_categorias(destino)
        if registro.sha256_selecao != sha:
            raise ValueError("O julgamento gravado é de outra seleção.")
        return registro
    fotos = [f.foto for f in ler_selecao(origem).fotos]
    return RegistroCategorias(
        sha256_selecao=sha,
        categorias_validas=REGRAS_ERROS.categorias,
        ordem=embaralhar_por_hash(fotos, REGRAS_ERROS.seed_ordem_julgamento),
    )


def preparar_paineis_cegos(raiz: Path, registro: RegistroCategorias) -> list[Path]:
    """Copia cada painel para ``cego/NN.jpg``, NN a posição cega.

    Raises:
        FileNotFoundError: Se faltar o painel de alguma foto.
    """
    posicao_na_selecao = {
        f.foto: i for i, f in enumerate(ler_selecao(caminho_selecao(raiz)).fotos, 1)
    }
    copias = []
    for posicao, foto in enumerate(registro.ordem, start=1):
        origem = pasta_paineis(raiz) / nome_do_painel(posicao_na_selecao[foto], foto)
        if not origem.exists():
            raise FileNotFoundError(f"Falta o painel {origem}; rode o paineis.")
        destino = pasta_cega(raiz) / f"{posicao:02d}.jpg"
        if not destino.exists():
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origem, destino)
        copias.append(destino)
    return copias


def texto_da_rubrica() -> str:
    """A rubrica com as categorias da A84, numeradas."""
    r = REGRAS_ERROS
    return rubrica(
        r.categorias_fn, r.categorias_fp, r.categorias_largura, r.categorias_outras
    )


def leitura_do_julgamento(raiz: Path) -> LeituraErros:
    """Aplica as regras da A84 (item 6) ao julgamento completo.

    Raises:
        ValueError: Se o julgamento não estiver completo ou não for desta
            seleção, ou se o subajuste for de outro vencedor.
        FileNotFoundError: Se faltar o julgamento, o subajuste ou uma tabela.
    """
    registro = ler_registro_categorias(caminho_julgamento(raiz))
    if registro.sha256_selecao != sha256_do_arquivo(caminho_selecao(raiz)):
        raise ValueError("O julgamento é de outra seleção.")
    if not registro.completo:
        raise ValueError(f"Faltam {len(registro.pendentes)} fotos por julgar.")
    selecao = ler_selecao(caminho_selecao(raiz))
    subajuste = json.loads(caminho_subajuste(raiz).read_text(encoding="utf-8"))
    if (subajuste["experiment_id"], subajuste["epoca"]) != (
        selecao.experiment_id,
        selecao.epoca,
    ):
        raise ValueError("O subajuste não é do vencedor da seleção.")
    mediana = next(
        t
        for t in ler_tabela_rede(caminho_tabela_rede(raiz))
        if t.experiment_id == selecao.experiment_id
    )
    r = REGRAS_ERROS
    return ler_erros(
        selecao.fotos,
        {foto: registro.categorias_de(foto) for foto in registro.ordem},
        mediana.no_limiar_s1,
        subajuste["subajuste"],
        r.categorias,
        CATEGORIA_FINA,
        [c for c in r.categorias_fp if c != CATEGORIA_GABARITO],
        CATEGORIA_GABARITO,
        r.fotos_minimas_categoria,
        r.margem_recall,
    )


def _executar_tabela(raiz: Path) -> None:
    tabelas = tabelas_da_rede(raiz)
    destino = caminho_tabela_rede(raiz)
    gravar_tabela_rede(tabelas, destino)
    for t in tabelas:
        no_cldice = media_cldice(t.no_limiar_cldice)
        no_s1 = media_cldice(t.no_limiar_s1)
        print(
            f"{t.experiment_id}: e{t.epoca:02d}; clDice médio no limiar "
            f"{t.limiar_cldice}: {no_cldice:.4f} (registro: {t.cldice_final:.4f}); "
            f"no limiar do S1 ({t.limiar_s1}): {no_s1:.4f}"
        )
    print(
        f"Tabela gravada em {destino}; {len(tabelas[0].no_limiar_s1)} fotos por seed."
    )


def _mostrar_progresso(feitas: int, total: int) -> None:
    if feitas % 10 == 0 or feitas == total:
        print(f"  Frangi: {feitas}/{total} fotos", flush=True)


def _executar_frangi(raiz: Path) -> None:
    from .ajuste_frangi import gabarito_e_mapas

    ler_gabarito, mapas = gabarito_e_mapas(raiz, "ccsd")
    fotos = carregar_registro_divisao(caminho_split(raiz)).divisao.validacao
    tabela = tabela_do_frangi(
        raiz, fotos, ler_gabarito, mapas, progresso=_mostrar_progresso
    )
    destino = caminho_tabela_frangi(raiz)
    gravar_tabela_frangi(tabela, destino)
    print(
        f"Frangi sem limpeza (posição {tabela.indice} da grade): clDice médio por "
        f"foto {media_cldice(tabela.linhas):.10f} (grade: {tabela.cldice_grade:.10f})"
    )
    print(f"Tabela gravada em {destino}; {len(tabela.linhas)} fotos.")


def _executar_selecionar(raiz: Path) -> None:
    selecao = selecao_s1(
        ler_tabela_rede(caminho_tabela_rede(raiz)),
        ler_tabela_frangi(caminho_tabela_frangi(raiz)),
    )
    destino = caminho_selecao(raiz)
    gravar_selecao(selecao, destino)
    print(
        f"Seed mediana: {selecao.experiment_id} (e{selecao.epoca:02d}), limiar "
        f"{selecao.limiar}; grupos de {selecao.tamanho_grupo}"
    )
    for n, foto in enumerate(selecao.fotos, start=1):
        print(f"  {n:2d}. {foto.foto}: {'; '.join(foto.grupos)}")
    print(f"Seleção gravada em {destino}; {len(selecao.fotos)} fotos.")


def _executar_paineis(raiz: Path) -> None:
    caminhos = gerar_paineis(raiz, mostrar=print)
    print(f"{len(caminhos)} painéis em {pasta_paineis(raiz)}.")


def _mostrar_foto_treino(epoca: int, feitas: int, total: int, do_cache: bool) -> None:
    origem = "cache" if do_cache else "medida"
    print(f"  treino: {feitas}/{total} fotos ({origem})", flush=True)


def _executar_subajuste(raiz: Path) -> None:
    resultado, fotos, vencedor = medir_subajuste(raiz, progresso=_mostrar_foto_treino)
    destino = caminho_subajuste(raiz)
    gravar_subajuste(resultado, fotos, vencedor, destino)
    print(
        f"{vencedor.experiment_id} (e{vencedor.candidato.epoca:02d}), limiar "
        f"{vencedor.limiar}, {resultado.n_fotos} fotos do treino: Dice médio "
        f"{resultado.dice_medio:.4f} (mínimo {resultado.dice_minimo:.2f}); "
        f"clDice médio {resultado.cldice_medio:.4f}"
    )
    print(f"Subajuste (A84, item 5): {'sim' if resultado.subajuste else 'não'}")
    print(f"Gravado em {destino}.")


def _executar_tabela_subajuste(raiz: Path) -> None:
    vencedor, linhas = linhas_do_subajuste(raiz)
    destino = caminho_tabela_subajuste(raiz)
    gravar_tabela_subajuste(vencedor, linhas, destino)
    print(
        f"{vencedor.experiment_id} (e{vencedor.candidato.epoca:02d}), limiar "
        f"{vencedor.limiar}: {len(linhas)} fotos do treino; as notas refazem as "
        "médias do subajuste.json"
    )
    print("Menores Dice:")
    com_dice = sorted((lf.dice, lf.foto) for lf in linhas if lf.dice is not None)
    for valor, foto in com_dice[:3]:
        print(f"  {foto}: {valor:.4f}")
    print(f"Gravado em {destino}.")


def _agora_local() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _executar_julgar(raiz: Path) -> None:
    registro = registro_do_julgamento(raiz)
    copias = preparar_paineis_cegos(raiz, registro)
    destino = caminho_julgamento(raiz)
    gravar_registro_categorias(registro, destino)
    ambiente = AmbienteCategorias(
        ler=input,
        escrever=print,
        abrir=abrir_imagem,
        agora=_agora_local,
        gravar=lambda r: gravar_registro_categorias(r, destino),
    )
    rodar_sessao_categorias(
        registro, lambda posicao: copias[posicao - 1], texto_da_rubrica(), ambiente
    )


def _executar_corrigir(raiz: Path, args: argparse.Namespace) -> None:
    registro = registro_do_julgamento(raiz)
    validas = registro.categorias_validas
    categorias = interpretar(" ".join(args.numeros), validas)
    registro = registro.corrigir(
        args.foto, categorias, args.motivo, _agora_local(), args.observacao
    )
    gravar_registro_categorias(registro, caminho_julgamento(raiz))
    print(f"{args.foto}: {'; '.join(registro.categorias_de(args.foto))}")


def _executar_resultado(raiz: Path) -> None:
    leitura = leitura_do_julgamento(raiz)
    destino = caminho_leitura(raiz)
    destino.write_text(
        json.dumps(dataclasses.asdict(leitura), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print("Contagem por categoria (20 fotos):")
    for categoria, n in leitura.contagem.items():
        print(f"  {n:2d}  {categoria}")

    def entra(valor: bool) -> str:
        return "entra" if valor else "não entra"

    print(
        f"Peso maior da classe fissura: {entra(leitura.peso_classe_entra)}"
        f" (fissura fina em {leitura.fina_no_menor_recall} das 5 de menor recall; "
        f"recall delas {leitura.recall_grupo:.4f} contra {leitura.recall_geral:.4f} "
        f"- {REGRAS_ERROS.margem_recall})"
    )
    print(f"ResNet-34: {entra(leitura.resnet34_entra)} (subajuste)")
    print("Resolução: entra (sempre)")
    achados = "; ".join(leitura.achados_fp) if leitura.achados_fp else "nenhum"
    print(f"Achados de FP (sem experimento): {achados}")
    print(f"Possível erro do gabarito: {leitura.erro_do_gabarito} fotos (A56)")
    print(f"Gravado em {destino}.")


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada da linha de comando."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raiz", type=Path, default=Path.cwd())
    subcomandos = parser.add_subparsers(dest="subcomando", required=True)
    subcomandos.add_parser("tabela", help="a tabela por foto da rede, do cache")
    subcomandos.add_parser("frangi", help="a tabela por foto do Frangi sem limpeza")
    subcomandos.add_parser("selecionar", help="os seis grupos da A84")
    subcomandos.add_parser("paineis", help="os painéis das fotos da seleção")
    subcomandos.add_parser("subajuste", help="o teste de subajuste da A84")
    subcomandos.add_parser(
        "tabela-subajuste", help="as notas por foto do subajuste, do cache"
    )
    subcomandos.add_parser("julgar", help="o julgamento cego por categorias")
    corrigir_p = subcomandos.add_parser("corrigir", help="muda uma resposta dada")
    corrigir_p.add_argument("foto")
    corrigir_p.add_argument("numeros", nargs="+")
    corrigir_p.add_argument("--motivo", required=True)
    corrigir_p.add_argument("--observacao")
    subcomandos.add_parser("resultado", help="as regras de leitura da A84")
    args = parser.parse_args(argv)
    try:
        if args.subcomando == "tabela":
            _executar_tabela(args.raiz.resolve())
            return 0
        if args.subcomando == "frangi":
            _executar_frangi(args.raiz.resolve())
            return 0
        if args.subcomando == "selecionar":
            _executar_selecionar(args.raiz.resolve())
            return 0
        if args.subcomando == "paineis":
            _executar_paineis(args.raiz.resolve())
            return 0
        if args.subcomando == "subajuste":
            _executar_subajuste(args.raiz.resolve())
            return 0
        if args.subcomando == "tabela-subajuste":
            _executar_tabela_subajuste(args.raiz.resolve())
            return 0
        if args.subcomando == "julgar":
            _executar_julgar(args.raiz.resolve())
            return 0
        if args.subcomando == "corrigir":
            _executar_corrigir(args.raiz.resolve(), args)
            return 0
        if args.subcomando == "resultado":
            _executar_resultado(args.raiz.resolve())
            return 0
    except (OSError, ValueError, KeyError) as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
