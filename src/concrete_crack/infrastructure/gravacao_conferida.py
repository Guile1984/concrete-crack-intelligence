"""Gravação conferida com recibo e vagas alternadas, conforme a A77 (item 2).

Cada arquivo vai primeiro para ``<destino>.parcial``, é forçado ao disco,
relido e conferido (tamanho e SHA-256) contra os bytes que deveriam ter
chegado; só então é renomeado com ``os.replace`` e conferido de novo. O
recibo (``<destino sem extensão>.json``, com tamanho, SHA-256 e época) é
gravado por último, pelo mesmo caminho: um arquivo só vale se o recibo
existe e bate com ele. Um recibo velho ao lado de um arquivo novo (queda
entre o ``os.replace`` e o recibo) invalida o arquivo sozinho.

As vagas alternadas guardam as cópias do ``last``: a gravação vai sempre
para uma vaga inválida ou para a de época mais antiga, e nunca toca a
cópia válida mais nova. Sem torch: os bytes chegam prontos.
"""

import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .arquivos import sha256_do_arquivo

SUFIXO_PARCIAL = ".parcial"


@dataclass(frozen=True, slots=True)
class Recibo:
    """O que um arquivo gravado deve ter para ser válido.

    Attributes:
        tamanho: Tamanho em bytes.
        sha256: SHA-256 do conteúdo.
        epoca: Época a que o arquivo pertence.
    """

    tamanho: int
    sha256: str
    epoca: int


@dataclass(frozen=True, slots=True)
class Conferido:
    """Um arquivo lido e conferido contra o seu recibo.

    Attributes:
        caminho: O arquivo.
        recibo: O recibo que ele cumpre.
        dados: O conteúdo lido, o mesmo que foi conferido.
    """

    caminho: Path
    recibo: Recibo
    dados: bytes


def caminho_recibo(arquivo: Path) -> Path:
    """O recibo de um arquivo: o mesmo nome, com a extensão ``.json``."""
    return arquivo.with_suffix(".json")


def _parcial(destino: Path) -> Path:
    return destino.with_name(destino.name + SUFIXO_PARCIAL)


def _exigir(caminho: Path, tamanho: int, sha256: str) -> None:
    """Recusa um arquivo cujo tamanho ou SHA-256 não seja o esperado."""
    if caminho.stat().st_size != tamanho or sha256_do_arquivo(caminho) != sha256:
        raise OSError(
            f"O arquivo {caminho.name} relido não confere com o que foi gravado."
        )


def gravar_conferido(dados: bytes, destino: Path) -> str:
    """Grava os bytes por ``.parcial``, conferindo antes e depois do replace.

    Args:
        dados: O conteúdo a gravar.
        destino: O arquivo final.

    Returns:
        O SHA-256 dos dados.

    Raises:
        OSError: Se a releitura não conferir; antes do ``os.replace``, o
            parcial é apagado e o destino não muda.
    """
    esperado = hashlib.sha256(dados).hexdigest()
    parcial = _parcial(destino)
    with parcial.open("wb") as saida:
        saida.write(dados)
        saida.flush()
        os.fsync(saida.fileno())
    try:
        _exigir(parcial, len(dados), esperado)
    except OSError:
        parcial.unlink(missing_ok=True)
        raise
    os.replace(parcial, destino)
    _exigir(destino, len(dados), esperado)
    return esperado


def gravar_com_recibo(dados: bytes, destino: Path, epoca: int) -> Recibo:
    """Grava o arquivo conferido e, por último, o recibo dele.

    Args:
        dados: O conteúdo a gravar.
        destino: O arquivo final.
        epoca: Época a que o arquivo pertence.

    Returns:
        O recibo gravado.

    Raises:
        OSError: Se o arquivo ou o recibo não conferirem na releitura.
    """
    sha256 = gravar_conferido(dados, destino)
    recibo = Recibo(tamanho=len(dados), sha256=sha256, epoca=epoca)
    texto = json.dumps(
        {"epoca": epoca, "sha256": sha256, "tamanho": len(dados)}, indent=2
    )
    gravar_conferido((texto + "\n").encode("utf-8"), caminho_recibo(destino))
    return recibo


def _ler_recibo(arquivo: Path) -> Recibo | None:
    """Lê o recibo de um arquivo; None se faltar ou estiver malformado."""
    try:
        conteudo = json.loads(caminho_recibo(arquivo).read_text(encoding="utf-8"))
        return Recibo(
            tamanho=int(conteudo["tamanho"]),
            sha256=str(conteudo["sha256"]),
            epoca=int(conteudo["epoca"]),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def ler_conferido(arquivo: Path) -> Conferido | None:
    """Lê um arquivo e o confere contra o recibo.

    Args:
        arquivo: O arquivo gravado.

    Returns:
        O arquivo conferido, ou None se o arquivo ou o recibo faltarem, o
        recibo estiver malformado, ou o tamanho ou o SHA-256 não baterem.
    """
    recibo = _ler_recibo(arquivo)
    if recibo is None or not arquivo.is_file():
        return None
    dados = arquivo.read_bytes()
    if len(dados) != recibo.tamanho:
        return None
    if hashlib.sha256(dados).hexdigest() != recibo.sha256:
        return None
    return Conferido(caminho=arquivo, recibo=recibo, dados=dados)


def escolher_vaga(vagas: Sequence[Path]) -> Path:
    """Escolhe a vaga da próxima gravação: nunca a válida mais nova.

    Args:
        vagas: As vagas, na ordem de preferência.

    Returns:
        A primeira vaga inválida; se todas forem válidas, a de época mais
        antiga.

    Raises:
        ValueError: Se não houver vagas.
    """
    if not vagas:
        raise ValueError("É preciso pelo menos uma vaga.")
    epocas: dict[Path, int] = {}
    for vaga in vagas:
        conferido = ler_conferido(vaga)
        if conferido is None:
            return vaga
        epocas[vaga] = conferido.recibo.epoca
    return min(vagas, key=lambda vaga: epocas[vaga])


def validas_da_mais_nova(vagas: Sequence[Path]) -> list[Conferido]:
    """As vagas válidas, já lidas e conferidas, da maior época para a menor."""
    validas = [c for c in map(ler_conferido, vagas) if c is not None]
    return sorted(validas, key=lambda c: c.recibo.epoca, reverse=True)


def mais_recente(vagas: Sequence[Path]) -> Conferido | None:
    """A vaga válida de maior época, já lida e conferida; None se nenhuma."""
    validas = validas_da_mais_nova(vagas)
    return validas[0] if validas else None


def apagar_com_recibo(arquivo: Path) -> None:
    """Apaga o arquivo, o recibo e as sobras ``.parcial``, se existirem."""
    recibo = caminho_recibo(arquivo)
    for caminho in (arquivo, recibo, _parcial(arquivo), _parcial(recibo)):
        caminho.unlink(missing_ok=True)
