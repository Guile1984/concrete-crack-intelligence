"""Leitura do commit em que o código está, para a identidade do treino (A77).

O hash do commit só descreve o código que rodou se a pasta não tiver mudanças
fora dele. Por isso a leitura recusa uma pasta suja: arquivo rastreado
alterado, apagado ou só adicionado ao índice, e arquivo novo que o Git não
ignora (um ``.py`` novo seria importado sem estar no commit). Os arquivos que
o ``.gitignore`` exclui (dados, checkpoints, saídas) não contam.
"""

import subprocess
from pathlib import Path


def _git(raiz: Path, *argumentos: str) -> str:
    """Executa um comando do Git na raiz e devolve a saída.

    Raises:
        RuntimeError: Se o Git não estiver instalado ou o comando falhar.
    """
    try:
        resultado = subprocess.run(
            ["git", "-C", str(raiz), *argumentos],
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError as erro:
        raise RuntimeError("O Git não está instalado ou não está no PATH.") from erro
    except subprocess.CalledProcessError as erro:
        raise RuntimeError(
            f"O comando git {' '.join(argumentos)} falhou: {erro.stderr.strip()}"
        ) from erro
    return resultado.stdout


def _exigir_limpo(raiz: Path, antes_de: str, *caminhos: str) -> None:
    """Recusa mudanças fora do commit, em toda a pasta ou só nos caminhos."""
    mudancas = _git(raiz, "status", "--porcelain", "--", *caminhos).splitlines()
    if mudancas:
        lista = "; ".join(linha.strip() for linha in mudancas[:5])
        if len(mudancas) > 5:
            lista += f"; e mais {len(mudancas) - 5}"
        raise RuntimeError(
            "A pasta tem mudanças fora do commit, e o hash do commit não "
            f"descreveria o código que roda: {lista}. Faça o commit e o push "
            f"antes de {antes_de}."
        )


def commit_atual(raiz: Path) -> str:
    """Devolve o hash completo do commit, recusando uma pasta suja.

    Args:
        raiz: Raiz do repositório.

    Returns:
        O hash do ``HEAD`` em 40 caracteres hexadecimais.

    Raises:
        RuntimeError: Se a raiz não for um repositório Git, o Git faltar, ou
            houver mudanças fora do commit, listadas na mensagem.
    """
    _exigir_limpo(raiz, "treinar")
    return _git(raiz, "rev-parse", "HEAD").strip()


def commit_do_codigo(raiz: Path) -> str:
    """O hash do commit, recusando só mudanças em ``src/`` (A90).

    Para a escolha final, que roda no computador local: um ``NOTES.md`` por
    commitar não muda o código que mede os finalistas.

    Raises:
        RuntimeError: Como em ``commit_atual``, só para ``src/``.
    """
    _exigir_limpo(raiz, "escolher", "src")
    return _git(raiz, "rev-parse", "HEAD").strip()


def arvore_do_codigo(raiz: Path) -> str:
    """A impressão digital do conteúdo de ``src/`` no commit atual (A96).

    É o hash que o próprio Git dá à pasta: só muda se algum arquivo dela
    mudar, e não a cada commit do repositório.

    Raises:
        RuntimeError: Se houver mudanças por commitar em ``src/``, ou se a
            pasta não estiver no commit.
    """
    _exigir_limpo(raiz, "escolher", "src")
    return _git(raiz, "rev-parse", "HEAD:src").strip()
