"""Gravação e leitura do registro dos pesos baixados por URL, em JSON (A69)."""

import json
from pathlib import Path

from ..domain.pesos_url import RegistroPesosUrl
from .registro_json import gravar_json

CAMPOS = ("url", "arquivo", "tamanho_bytes", "sha256", "data_download")


def gravar_registro_pesos_url(registro: RegistroPesosUrl, destino: Path) -> None:
    """Grava o registro em JSON determinístico (indentação 2, LF, quebra final).

    Args:
        registro: O registro a gravar.
        destino: Arquivo de destino; as pastas que faltarem são criadas.
    """
    gravar_json({campo: getattr(registro, campo) for campo in CAMPOS}, destino)


def carregar_registro_pesos_url(origem: Path) -> RegistroPesosUrl:
    """Lê um registro gravado por ``gravar_registro_pesos_url``.

    Args:
        origem: Arquivo JSON do registro.

    Returns:
        O registro, validado pelo domínio (inclusive o prefixo do SHA-256).

    Raises:
        FileNotFoundError: Se o arquivo não existir.
        ValueError: Se faltar ou sobrar algum campo, ou se algum for inválido.
    """
    conteudo = json.loads(origem.read_text(encoding="utf-8"))
    if set(conteudo) != set(CAMPOS):
        raise ValueError(
            f"Campos do registro de pesos: esperados {sorted(CAMPOS)}, "
            f"encontrados {sorted(conteudo)}."
        )
    return RegistroPesosUrl(**conteudo)
