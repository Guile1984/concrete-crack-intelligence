"""Sessão interativa do julgamento por categorias, com entrada e saída injetadas.

O molde é a sessão da Sprint 1: o laço não chama ``input`` nem ``print``
diretamente, recebe funções, e o registro é gravado depois de cada resposta.
Mostra só a posição cega ("Painel 3 de 20"), nunca o nome da foto, os grupos de
origem ou qualquer métrica (A84c).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..domain.registro_categorias import OUTRO, RegistroCategorias, conferir_resposta

INTERVALO_RUBRICA = 5
PERGUNTA = "Categorias (números separados por espaço) ou [s]air > "
PERGUNTA_OBSERVACAO = "Observação (Enter para pular) > "
PERGUNTA_OBSERVACAO_OUTRO = 'Observação, obrigatória com "outro" > '


def rubrica(
    fn: Sequence[str],
    fp: Sequence[str],
    largura: Sequence[str],
    outras: Sequence[str],
) -> str:
    """O texto da rubrica, com as categorias numeradas na ordem da lista."""
    linhas = [
        "Painel: à esquerda a foto; à direita, verde = acerto, vermelho = a rede",
        "marcou e o gabarito não (FP), azul = o gabarito marca e a rede não (FN).",
        "Use o zoom. Escolha todas as categorias que se aplicam (A84, A84c).",
    ]
    numero = 1
    for titulo, grupo in (
        ("Falta (FN)", fn),
        ("Excesso (FP)", fp),
        ("Largura (R16)", largura),
        ("Controle", outras),
    ):
        linhas.append(f"{titulo}:")
        for categoria in grupo:
            linhas.append(f"  {numero:2d}. {categoria}")
            numero += 1
    linhas.append(
        '"sem erro relevante": nenhum lugar específico a apontar como errado;'
        " não se combina com outra."
    )
    linhas.append("Só você julga (A33).")
    return "\n".join(linhas)


@dataclass(frozen=True, slots=True)
class AmbienteCategorias:
    """As funções de que a sessão precisa do mundo exterior.

    Attributes:
        ler: Mostra uma pergunta e devolve a resposta; ``EOFError`` encerra.
        escrever: Mostra uma linha de texto.
        abrir: Abre uma imagem no visualizador.
        agora: Devolve a hora atual em ISO 8601 com fuso.
        gravar: Grava o registro de forma durável.
    """

    ler: Callable[[str], str]
    escrever: Callable[[str], None]
    abrir: Callable[[Path], None]
    agora: Callable[[], str]
    gravar: Callable[[RegistroCategorias], None]


def interpretar(resposta: str, validas: Sequence[str]) -> tuple[str, ...]:
    """Converte "1 10" nas categorias de números 1 e 10.

    Raises:
        ValueError: Se algum número não existir ou a resposta estiver vazia.
    """
    partes = resposta.split()
    if not partes:
        raise ValueError("Digite pelo menos um número.")
    categorias = []
    for parte in partes:
        if not parte.isdigit() or not 1 <= int(parte) <= len(validas):
            raise ValueError(f"Número inválido: {parte}. Use de 1 a {len(validas)}.")
        categorias.append(validas[int(parte) - 1])
    return tuple(categorias)


def rodar_sessao_categorias(
    registro: RegistroCategorias,
    imagem_de: Callable[[int], Path],
    texto_rubrica: str,
    ambiente: AmbienteCategorias,
) -> RegistroCategorias:
    """Conduz o julgamento das fotos pendentes, uma por vez, na ordem cega.

    Args:
        registro: O registro atual; a sessão continua das pendentes.
        imagem_de: Dada a posição cega (a partir de 1), devolve o painel.
        texto_rubrica: A rubrica, reimpressa a cada ``INTERVALO_RUBRICA``.
        ambiente: Entrada, saída, visualizador, relógio e gravação.

    Returns:
        O registro ao final: completo, ou parcial se a sessão foi interrompida.
    """
    escrever = ambiente.escrever
    if registro.completo:
        escrever("Todas as fotos já foram julgadas.")
        return registro
    total = len(registro.ordem)
    escrever(texto_rubrica)
    mostradas = 0
    while (foto := registro.proxima) is not None:
        posicao = registro.ordem.index(foto) + 1
        if mostradas and mostradas % INTERVALO_RUBRICA == 0:
            escrever(texto_rubrica)
        imagem = imagem_de(posicao)
        escrever(f"\nPainel {posicao} de {total}: {imagem}")
        try:
            ambiente.abrir(imagem)
        except OSError:
            escrever("Não consegui abrir a imagem; abra-a pelo caminho acima.")
        resposta = _perguntar(registro, ambiente)
        if resposta is None:
            escrever("Sessão interrompida. Rode de novo para continuar.")
            return registro
        categorias, observacao = resposta
        registro = registro.julgar(foto, categorias, ambiente.agora(), observacao)
        ambiente.gravar(registro)
        mostradas += 1
    escrever(f"\nTodas as {total} fotos foram julgadas.")
    return registro


def _perguntar(
    registro: RegistroCategorias, ambiente: AmbienteCategorias
) -> tuple[tuple[str, ...], str] | None:
    """Pergunta até ter uma resposta válida; devolve None para sair."""
    validas = registro.categorias_validas
    while True:
        try:
            resposta = ambiente.ler(PERGUNTA).strip().lower()
        except EOFError:
            return None
        if resposta == "s":
            return None
        try:
            categorias = interpretar(resposta, validas)
            # confere a combinação antes de pedir a observação; a de "outro"
            # é conferida depois, com a observação na mão
            conferir_resposta(categorias, "(a pedir)", validas)
        except ValueError as erro:
            ambiente.escrever(str(erro))
            continue
        observacao = _perguntar_observacao(ambiente, obrigatoria=OUTRO in categorias)
        if observacao is None:
            return None
        try:
            conferir_resposta(categorias, observacao, validas)
        except ValueError as erro:
            ambiente.escrever(str(erro))
            continue
        return categorias, observacao


def _perguntar_observacao(
    ambiente: AmbienteCategorias, obrigatoria: bool
) -> str | None:
    """A observação: opcional, ou obrigatória com "outro"; None para sair."""
    pergunta = PERGUNTA_OBSERVACAO_OUTRO if obrigatoria else PERGUNTA_OBSERVACAO
    while True:
        try:
            observacao = ambiente.ler(pergunta).strip()
        except EOFError:
            return None if obrigatoria else ""
        if observacao or not obrigatoria:
            return observacao
        ambiente.escrever('Com "outro", a observação é obrigatória.')
