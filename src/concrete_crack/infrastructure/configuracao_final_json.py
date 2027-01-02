"""A configuração congelada em JSON, que só se grava uma vez (A111)."""

import json
from dataclasses import asdict
from pathlib import Path

from ..domain.configuracao_final import ConfiguracaoFinal, RedeCongelada

FORMATO = 1


def ler_configuracao_final(caminho: Path) -> ConfiguracaoFinal:
    """Lê a configuração congelada.

    Raises:
        FileNotFoundError: Se ela ainda não existir.
        ValueError: Se o formato for outro ou o conteúdo não for válido.
    """
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    if dados.pop("formato", None) != FORMATO:
        raise ValueError(f"{caminho.name} não está no formato {FORMATO}.")
    redes = tuple(RedeCongelada(**rede) for rede in dados.pop("redes"))
    return ConfiguracaoFinal(**dados, redes=redes)


def gravar_configuracao_final(configuracao: ConfiguracaoFinal, caminho: Path) -> None:
    """Grava a configuração, ou confere que a gravada é a mesma.

    Raises:
        ValueError: Se já houver outra configuração: congelada, ela não muda.
    """
    if caminho.exists():
        if ler_configuracao_final(caminho) != configuracao:
            raise ValueError(
                f"{caminho.name} já está congelada com outra configuração (A111). "
                "Nada mudou."
            )
        return
    conteudo = {"formato": FORMATO, **asdict(configuracao)}
    texto = json.dumps(conteudo, ensure_ascii=False, indent=1) + "\n"
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(texto, encoding="utf-8", newline="\n")
