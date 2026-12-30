"""Armazém em disco dos mapas de score da rede (passo 15d; A101, item 3).

Cada foto vira um ``.npy`` em ``float32``, sem perda, e um recibo ``.json`` ao
lado, gravado por último: quem é o mapa (treino, época, SHA-256 do candidato e
foto), com que código e bibliotecas foi feito, o tamanho e o SHA-256. Um mapa
só vale se o recibo existe e bate com o arquivo; assim, uma execução
interrompida não deixa um mapa pela metade que seria reaproveitado.
"""

import hashlib
import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..domain.cabecalho_execucao import AmbienteEscolha
from .arquivos import sha256_do_arquivo
from .cache_escolha_json import diferencas, nome_do_arquivo
from .gravacao_conferida import caminho_recibo, gravar_conferido

FORMATO = 1


@dataclass(frozen=True, slots=True)
class MapaGravado:
    """O que identifica os bytes de um mapa gravado.

    Attributes:
        foto: Identificador da foto.
        altura: Altura do mapa, em pixels.
        largura: Largura do mapa, em pixels.
        tamanho: Tamanho do arquivo, em bytes.
        sha256: SHA-256 do arquivo.
    """

    foto: str
    altura: int
    largura: int
    tamanho: int
    sha256: str


def caminho_do_mapa(pasta: Path, experiment_id: str, epoca: int, foto: str) -> Path:
    """O arquivo ``.npy`` do mapa de uma foto com um candidato."""
    nome = Path(nome_do_arquivo(foto)).with_suffix(".npy")
    return pasta / experiment_id / f"e{epoca:02d}" / nome


class ArmazemMapasRede:
    """Os mapas de um candidato, uma foto por arquivo."""

    def __init__(
        self,
        pasta: Path,
        experiment_id: str,
        epoca: int,
        sha256_candidato: str,
        ambiente: AmbienteEscolha,
    ) -> None:
        """Guarda onde gravar e de quem são os mapas.

        Args:
            pasta: ``data/interim/mapas_rede``.
            experiment_id: O treino do candidato.
            epoca: A época do candidato.
            sha256_candidato: O SHA-256 do arquivo do candidato.
            ambiente: O código e as versões desta previsão.
        """
        self.pasta = pasta
        self.identidade = {
            "formato": FORMATO,
            "experiment_id": experiment_id,
            "epoca": epoca,
            "sha256_candidato": sha256_candidato,
            "arvore_src": ambiente.arvore_src,
            "precisao": ambiente.precisao,
            "sobreposicao": ambiente.sobreposicao,
            "versoes": dict(ambiente.versoes),
        }

    def caminho(self, foto: str) -> Path:
        """O arquivo ``.npy`` do mapa de uma foto."""
        return caminho_do_mapa(
            self.pasta, self.identidade["experiment_id"], self.identidade["epoca"], foto
        )

    def ler_recibo(self, foto: str) -> MapaGravado | None:
        """O mapa já gravado de uma foto, conferido, ou None se for preciso fazer.

        Returns:
            None se faltar o recibo ou o mapa, ou se o mapa não bater com o
            recibo.

        Raises:
            ValueError: Se o recibo for de outro candidato, foto, código ou
                versão de biblioteca; nada é apagado.
        """
        destino = self.caminho(foto)
        recibo = caminho_recibo(destino)
        if not recibo.is_file() or not destino.is_file():
            return None
        dados = json.loads(recibo.read_text(encoding="utf-8"))
        gravado = MapaGravado(**dados.pop("mapa"))
        mudou = diferencas(dados, self.identidade)
        if gravado.foto != foto:
            mudou.append(f"foto (gravado {gravado.foto}, agora {foto})")
        if mudou:
            raise ValueError(
                f"O mapa {destino} é de outra previsão: {'; '.join(mudou)}. Nada "
                "foi apagado."
            )
        if destino.stat().st_size != gravado.tamanho:
            return None
        return gravado if sha256_do_arquivo(destino) == gravado.sha256 else None

    def gravar(self, foto: str, mapa: np.ndarray) -> MapaGravado:
        """Grava o mapa e, por último, o recibo.

        Raises:
            ValueError: Se o mapa não for ``float32`` de duas dimensões;
                converter aqui gravaria um mapa que ninguém conferiu.
            OSError: Se o que foi relido não conferir.
        """
        if mapa.dtype != np.float32 or mapa.ndim != 2:
            raise ValueError(
                f"O mapa da foto {foto} deve ser float32, altura × largura."
            )
        memoria = io.BytesIO()
        np.save(memoria, mapa, allow_pickle=False)
        conteudo = memoria.getvalue()
        destino = self.caminho(foto)
        destino.parent.mkdir(parents=True, exist_ok=True)
        caminho_recibo(destino).unlink(missing_ok=True)
        sha256 = gravar_conferido(conteudo, destino)
        gravado = MapaGravado(foto, *mapa.shape, len(conteudo), sha256)
        texto = json.dumps(
            {**self.identidade, "mapa": asdict(gravado)}, ensure_ascii=False, indent=1
        )
        gravar_conferido((texto + "\n").encode("utf-8"), caminho_recibo(destino))
        return gravado


def ler_mapa(caminho: Path, esperado: MapaGravado) -> np.ndarray:
    """Lê um mapa e exige que seja o do manifesto versionado (A102).

    Raises:
        FileNotFoundError: Se o arquivo não existir.
        ValueError: Se os bytes não forem os do manifesto.
    """
    conteudo = caminho.read_bytes()
    if hashlib.sha256(conteudo).hexdigest() != esperado.sha256:
        raise ValueError(f"O mapa {caminho} não é o do manifesto.")
    return np.load(io.BytesIO(conteudo), allow_pickle=False)
