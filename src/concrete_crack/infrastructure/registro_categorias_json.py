"""Leitura e gravação do julgamento por categorias em JSON (A84c).

Cada gravação escreve primeiro num arquivo provisório e depois renomeia, para
que uma sessão interrompida não deixe o registro pela metade. Na leitura, o
domínio valida tudo de novo: um arquivo editado à mão com uma resposta
inválida é recusado.
"""

import json
import os
from pathlib import Path

from ..domain.registro_categorias import (
    CorrecaoFoto,
    JulgamentoFoto,
    RegistroCategorias,
)

FORMATO = 1


def gravar_registro_categorias(registro: RegistroCategorias, destino: Path) -> None:
    """Grava o registro em JSON, de forma durável."""
    dados = {
        "formato": FORMATO,
        "sha256_selecao": registro.sha256_selecao,
        "categorias_validas": list(registro.categorias_validas),
        "ordem": list(registro.ordem),
        "julgamentos": [
            {
                "foto": j.foto,
                "categorias": list(j.categorias),
                "registrado_em": j.registrado_em,
                "observacao": j.observacao,
            }
            for j in registro.julgamentos
        ],
        "correcoes": [
            {
                "foto": c.foto,
                "de": list(c.de),
                "para": list(c.para),
                "motivo": c.motivo,
                "registrado_em": c.registrado_em,
            }
            for c in registro.correcoes
        ],
    }
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_name(destino.name + ".parcial")
    texto = json.dumps(dados, ensure_ascii=False, indent=2) + "\n"
    parcial.write_text(texto, encoding="utf-8", newline="\n")
    os.replace(parcial, destino)


def ler_registro_categorias(caminho: Path) -> RegistroCategorias:
    """Lê o registro gravado por ``gravar_registro_categorias``.

    Raises:
        ValueError: Se o formato for outro ou o conteúdo for incoerente.
    """
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    if dados.get("formato") != FORMATO:
        raise ValueError(f"Formato inesperado no julgamento: {dados.get('formato')}.")
    return RegistroCategorias(
        sha256_selecao=dados["sha256_selecao"],
        categorias_validas=tuple(dados["categorias_validas"]),
        ordem=tuple(dados["ordem"]),
        julgamentos=tuple(
            JulgamentoFoto(
                j["foto"], tuple(j["categorias"]), j["registrado_em"], j["observacao"]
            )
            for j in dados["julgamentos"]
        ),
        correcoes=tuple(
            CorrecaoFoto(
                c["foto"],
                tuple(c["de"]),
                tuple(c["para"]),
                c["motivo"],
                c["registrado_em"],
            )
            for c in dados["correcoes"]
        ),
    )
