"""Cache em disco das avaliações da escolha final (passo 11a, decisão 2).

Implementa o port ``CacheAvaliacoes``. Cada foto avaliada com um candidato
vira um JSON pequeno em ``<pasta>/e<época>/<foto>.json``, com as contagens
de pixels e de esqueleto de cada limiar. Cada arquivo leva a chave do que o
produziu; um arquivo de outra chave é recusado, e não reaproveitado, porque
mediria outra coisa. O arquivo é gravado primeiro com outro nome e depois
renomeado, para que uma execução interrompida não deixe uma avaliação pela
metade (lição 8 do NOTES).

Há dois formatos (A95). O 1 é o dos caches do S1: o SHA-256 do candidato, a
grade, a sobreposição, o método do esqueleto, o lado e a precisão. O 2, o das
escolhas novas, soma o hash das regras do plano, que cobre todos os campos,
inclusive os futuros, o do manifesto de pixels, que identifica as fotos e as
máscaras, o do conteúdo de ``src/`` (A96) e as versões das bibliotecas. Um
formato não lê o outro.
"""

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path

from ..domain.agregacao import ImagemAvaliada
from ..domain.metricas import Contagens, ContagensEsqueleto

FORMATO_S1 = 1
FORMATO = 2
ITENS_DO_FORMATO_2 = (
    "hash_regras",
    "sha256_manifesto_pixels",
    "arvore_src",
    "versoes",
    "escala",
)
_AUSENTE = "ausente"
SUFIXO_PARCIAL = ".parcial"
_FOTO = re.compile(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*")


def nome_do_arquivo(foto: str) -> str:
    """O nome do arquivo de uma foto: as barras viram ``__``.

    Raises:
        ValueError: Se o identificador tiver caracteres fora do esperado,
            ``__`` (o que tornaria dois nomes iguais) ou partes ``.`` e ``..``.
    """
    partes = foto.split("/")
    if not _FOTO.fullmatch(foto) or "__" in foto or {".", ".."} & set(partes):
        raise ValueError(f"Identificador de foto inesperado: {foto!r}.")
    return foto.replace("/", "__") + ".json"


def diferencas(
    gravado: Mapping[str, object], esperado: Mapping[str, object], prefixo: str = ""
) -> list[str]:
    """O que difere entre dois cabeçalhos, item a item, com os dois valores.

    Args:
        gravado: O cabeçalho do arquivo.
        esperado: O cabeçalho desta medida.
        prefixo: O nome do item que contém estes, com um ponto no fim.

    Returns:
        Um texto por item diferente, na ordem do cabeçalho esperado; os itens
        que só o arquivo tem vêm no fim.
    """
    textos = []
    for nome in [*esperado, *(n for n in gravado if n not in esperado)]:
        antes, agora = gravado.get(nome, _AUSENTE), esperado.get(nome, _AUSENTE)
        if isinstance(antes, Mapping) and isinstance(agora, Mapping):
            textos += diferencas(antes, agora, f"{prefixo}{nome}.")
        elif antes != agora:
            textos.append(f"{prefixo}{nome} (gravado {antes}, agora {agora})")
    return textos


class CacheEscolhaJson:
    """As avaliações de cada candidato, uma foto por arquivo."""

    def __init__(
        self,
        pasta: Path,
        chave: Mapping[str, object],
        sha256_por_epoca: Mapping[int, str],
        formato: int = FORMATO,
    ) -> None:
        """Guarda onde gravar e o que cada arquivo tem de ter.

        Args:
            pasta: A pasta do cache do treino.
            chave: O que, além do candidato, define a medida.
            sha256_por_epoca: O SHA-256 do arquivo de cada candidato.
            formato: 2 nas escolhas novas; 1 só para os caches do S1.

        Raises:
            ValueError: Se o formato não existir, se faltar um item do
                formato 2 na chave, ou se um deles aparecer no 1.
        """
        if formato not in {FORMATO_S1, FORMATO}:
            raise ValueError(f"O cache não tem o formato {formato}.")
        presentes = [n for n in ITENS_DO_FORMATO_2 if chave.get(n)]
        if formato == FORMATO and len(presentes) != len(ITENS_DO_FORMATO_2):
            faltam = [n for n in ITENS_DO_FORMATO_2 if n not in presentes]
            raise ValueError(f"Falta na chave do cache: {', '.join(faltam)} (A95).")
        if formato == FORMATO_S1 and presentes:
            raise ValueError(
                f"Os caches do S1 não guardaram {', '.join(presentes)} (A95)."
            )
        self.formato = formato
        self.pasta = pasta
        self.chave = json.loads(json.dumps(dict(chave)))
        self.sha256_por_epoca = dict(sha256_por_epoca)

    def caminho(self, epoca: int, foto: str) -> Path:
        """O arquivo de uma foto com um candidato."""
        return self.pasta / f"e{epoca:02d}" / nome_do_arquivo(foto)

    def _cabecalho(self, epoca: int, foto: str) -> dict:
        if epoca not in self.sha256_por_epoca:
            raise KeyError(f"Sem o SHA-256 do candidato da época {epoca}.")
        return {
            "formato": self.formato,
            "chave": self.chave,
            "sha256_candidato": self.sha256_por_epoca[epoca],
            "epoca": epoca,
            "foto": foto,
        }

    def ler(self, epoca: int, foto: str) -> tuple[ImagemAvaliada, ...] | None:
        """As avaliações guardadas, ou None se a foto ainda não foi feita.

        Raises:
            ValueError: Se o arquivo existir com outro formato, outra chave,
                outro candidato ou outra foto; a mensagem diz o que mudou, com
                o valor gravado e o de agora. Nada é apagado.
        """
        caminho = self.caminho(epoca, foto)
        if not caminho.exists():
            return None
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        gravado = {k: v for k, v in dados.items() if k != "limiares"}
        if gravado.get("formato") != self.formato:
            raise ValueError(
                f"O cache {caminho} está no formato {gravado.get('formato')}, e esta "
                f"medida usa o {self.formato} (A95). Nada foi apagado."
            )
        mudou = diferencas(gravado, self._cabecalho(epoca, foto))
        if mudou:
            raise ValueError(
                f"O cache {caminho} é de outra medida: {'; '.join(mudou)}. Nada foi "
                "apagado: volte ao que era para continuar, ou apague a pasta do "
                "cache desse candidato para medir de novo."
            )
        return tuple(
            ImagemAvaliada(
                foto,
                Contagens(*item["pixels"]),
                ContagensEsqueleto(*item["esqueletos"]),
            )
            for item in dados["limiares"]
        )

    def gravar(
        self, epoca: int, foto: str, avaliadas: tuple[ImagemAvaliada, ...]
    ) -> None:
        """Grava as avaliações, com nome provisório e renomeação no fim.

        Raises:
            ValueError: Se alguma avaliação for de outra foto.
        """
        if any(a.imagem != foto for a in avaliadas):
            raise ValueError(f"As avaliações não são todas da foto {foto}.")
        dados = self._cabecalho(epoca, foto)
        dados["limiares"] = [
            {
                "pixels": [a.pixels.vp, a.pixels.fp, a.pixels.fn, a.pixels.vn],
                "esqueletos": [
                    a.esqueletos.n_p,
                    a.esqueletos.d_p,
                    a.esqueletos.n_s,
                    a.esqueletos.d_s,
                ],
            }
            for a in avaliadas
        ]
        destino = self.caminho(epoca, foto)
        destino.parent.mkdir(parents=True, exist_ok=True)
        parcial = destino.with_name(destino.name + SUFIXO_PARCIAL)
        parcial.write_text(json.dumps(dados), encoding="utf-8")
        os.replace(parcial, destino)
