"""Cache em disco das avaliações da escolha final (passo 11a, decisão 2).

Implementa o port ``CacheAvaliacoes``. Cada foto avaliada com um candidato
vira um JSON pequeno em ``<pasta>/e<época>/<foto>.json``, com as contagens
de pixels e de esqueleto de cada limiar. Cada arquivo leva a chave do que o
produziu (o SHA-256 do candidato, a grade, a sobreposição, o método do
esqueleto, o lado e a precisão); um arquivo de outra chave é recusado, e não
reaproveitado, porque mediria outra coisa. O arquivo é gravado primeiro com
outro nome e depois renomeado, para que uma execução interrompida não deixe
uma avaliação pela metade (lição 8 do NOTES).
"""

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path

from ..domain.agregacao import ImagemAvaliada
from ..domain.metricas import Contagens, ContagensEsqueleto

FORMATO = 1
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


class CacheEscolhaJson:
    """As avaliações de cada candidato, uma foto por arquivo."""

    def __init__(
        self,
        pasta: Path,
        chave: Mapping[str, object],
        sha256_por_epoca: Mapping[int, str],
    ) -> None:
        """Guarda onde gravar e o que cada arquivo tem de ter.

        Args:
            pasta: A pasta do cache do treino.
            chave: O que, além do candidato, define a medida (grade,
                sobreposição, método, lado, precisão).
            sha256_por_epoca: O SHA-256 do arquivo de cada candidato.
        """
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
            "formato": FORMATO,
            "chave": self.chave,
            "sha256_candidato": self.sha256_por_epoca[epoca],
            "epoca": epoca,
            "foto": foto,
        }

    def ler(self, epoca: int, foto: str) -> tuple[ImagemAvaliada, ...] | None:
        """As avaliações guardadas, ou None se a foto ainda não foi feita.

        Raises:
            ValueError: Se o arquivo existir com outra chave, outro candidato
                ou outra foto.
        """
        caminho = self.caminho(epoca, foto)
        if not caminho.exists():
            return None
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        esperado = self._cabecalho(epoca, foto)
        diferentes = [k for k, v in esperado.items() if dados.get(k) != v]
        if diferentes:
            raise ValueError(
                f"O cache {caminho} foi feito com outros {', '.join(diferentes)}; "
                "apague a pasta do cache desse candidato para medir de novo."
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
