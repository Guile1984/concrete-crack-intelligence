"""Grava os mapas de score dos vencedores na validação (A101, item 3; A108).

Uso, a partir da raiz do projeto, no computador local e com o ``src/`` commitado::

    python -m concrete_crack.presentation.mapas_rede
    python -m concrete_crack.presentation.mapas_rede --treino <experiment_id>

Sem ``--treino``, são os 3 vencedores do S1. Para cada um, prevê de novo as fotos
de validação com o vencedor da escolha final, na CPU, em float32 e com 50% de
sobreposição, e exige que as contagens de pixels e de esqueleto nos 10 limiares
da escolha sejam idênticas às do cache dela. Só então grava o mapa em
``data/interim/mapas_rede/``, fora do Git, com um recibo. Pode ser interrompido
com Ctrl+C: ao rodar de novo, as fotos já gravadas são conferidas pelo recibo e
puladas.

Com os mapas completos, grava ``manifests/mapas_rede_s1.json``, que vai para o
Git: o SHA-256 de cada mapa, para que toda leitura futura prove que usou estes.
Com ``--treino``, faz o mesmo com um treino fora do S1, na escala do plano dele,
e grava ``manifests/mapas_rede_<experiment_id>.json``. Não lê o treino nem o
teste, e não escolhe nada.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from ..config.caminhos import (
    caminho_manifesto_mapas,
    caminho_manifesto_mapas_s1,
    pasta_mapas_rede,
)
from ..domain.cabecalho_execucao import AmbienteEscolha, RegistroExecucao
from ..infrastructure.cache_escolha_json import CacheEscolhaJson
from ..infrastructure.gravacao_conferida import gravar_conferido
from ..infrastructure.mapas_rede import ArmazemMapasRede, MapaGravado
from ..infrastructure.registro_execucao_json import ler_registro
from ..ports.escolha_final import FabricaSegmentadores
from ..services.escolha_final import FotoEscolha
from .analise_erros import (
    Vencedor,
    cache_da_escolha_s1,
    fabrica_na_cpu,
    prever_conferido,
    vencedor_do_registro,
)
from .treino import (
    ambiente_da_escolha,
    caminho_registro_execucao,
    chave_do_cache,
    fotos_da_escolha,
    ids_do_s1,
    ler_s1,
    pasta_cache_escolha,
)

FORMATO = 1
Mostrar = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class MapasDoVencedor:
    """Os mapas de um vencedor, na ordem das fotos da validação."""

    vencedor: Vencedor
    mapas: tuple[MapaGravado, ...]


def cache_da_escolha(raiz: Path, registro: RegistroExecucao) -> CacheEscolhaJson:
    """O cache da escolha final de um treino fora do S1, no formato 2 (A95).

    A chave é refeita com o ambiente em que a escolha mediu, e não com o de
    agora: é aquela medida que o mapa novo tem de reproduzir.

    Raises:
        ValueError: Se o registro não estiver concluído ou não disser onde a
            escolha foi medida.
    """
    vencedor = vencedor_do_registro(registro)
    medida = registro.resultado.ambiente_escolha
    if medida is None:
        raise ValueError(f"{vencedor.experiment_id} não diz onde a escolha mediu.")
    return CacheEscolhaJson(
        pasta_cache_escolha(raiz, vencedor.experiment_id),
        chave_do_cache(raiz, registro.plano, medida),
        vencedor.shas,
    )


def gravar_mapas(
    raiz: Path,
    vencedor: Vencedor,
    fotos: Sequence[FotoEscolha],
    ambiente: AmbienteEscolha,
    fabrica: FabricaSegmentadores | None = None,
    mostrar: Mostrar | None = None,
    cache: CacheEscolhaJson | None = None,
    escala: int = 1,
) -> MapasDoVencedor:
    """Grava os mapas que faltam de um vencedor, cada um conferido.

    Args:
        raiz: Raiz do projeto.
        vencedor: O vencedor de um treino.
        fotos: As fotos (nome e leitura).
        ambiente: O código e as versões desta previsão.
        fabrica: A fábrica dos segmentadores; None usa a U-Net na CPU.
        mostrar: Chamado com uma linha por foto.
        cache: O cache da escolha final; None usa o de um treino do S1.
        escala: A escala do plano, para a fábrica padrão.

    Raises:
        FileNotFoundError: Se faltar a avaliação de uma foto no cache.
        ValueError: Se a previsão não reproduzir o cache, se o checkpoint não
            for o do registro, ou se um mapa já gravado for de outra previsão.
    """
    epoca = vencedor.candidato.epoca
    if cache is None:
        cache = cache_da_escolha_s1(raiz, vencedor)
    armazem = ArmazemMapasRede(
        pasta_mapas_rede(raiz),
        vencedor.experiment_id,
        epoca,
        vencedor.shas[epoca],
        ambiente,
    )
    segmentador = None
    mapas = []
    for feitas, (foto, carregar) in enumerate(fotos, start=1):
        inicio = time.perf_counter()
        gravado = armazem.ler_recibo(foto)
        situacao = "já gravada"
        if gravado is None:
            guardadas = cache.ler(epoca, foto)
            if guardadas is None:
                raise FileNotFoundError(f"Falta no cache a foto {foto}.")
            if segmentador is None:
                if fabrica is None:
                    fabrica = fabrica_na_cpu(raiz, vencedor.experiment_id, escala)
                if fabrica.sha256(epoca) != vencedor.shas[epoca]:
                    raise ValueError(
                        f"O checkpoint e{epoca:02d} de {vencedor.experiment_id} não "
                        "é o do registro."
                    )
                segmentador = fabrica.segmentador(vencedor.candidato)
            _, _, mapa = prever_conferido(foto, carregar, segmentador, guardadas)
            gravado = armazem.gravar(foto, mapa)
            situacao = "conferida e gravada"
        mapas.append(gravado)
        if mostrar is not None:
            segundos = time.perf_counter() - inicio
            mostrar(
                f"  {vencedor.experiment_id} {feitas:2d}/{len(fotos)} {foto}: "
                f"{situacao} ({segundos:.1f} s)"
            )
    return MapasDoVencedor(vencedor, tuple(mapas))


def gravar_manifesto(
    destino: Path, conjuntos: Sequence[MapasDoVencedor], ambiente: AmbienteEscolha
) -> Path:
    """Grava o manifesto dos mapas; devolve o caminho."""
    dados = {
        "formato": FORMATO,
        "conjunto": "validacao",
        "arvore_src": ambiente.arvore_src,
        "precisao": ambiente.precisao,
        "sobreposicao": ambiente.sobreposicao,
        "versoes": dict(ambiente.versoes),
        "vencedores": [
            {
                "experiment_id": c.vencedor.experiment_id,
                "epoca": c.vencedor.candidato.epoca,
                "sha256_candidato": c.vencedor.shas[c.vencedor.candidato.epoca],
                "mapas": [asdict(mapa) for mapa in c.mapas],
            }
            for c in conjuntos
        ],
    }
    texto = json.dumps(dados, ensure_ascii=False, indent=1) + "\n"
    gravar_conferido(texto.encode("utf-8"), destino)
    return destino


def manifesto_do_treino(raiz: Path, experiment_id: str) -> Path:
    """O manifesto em que estão os mapas de um treino, do S1 ou não."""
    if experiment_id in ids_do_s1():
        return caminho_manifesto_mapas_s1(raiz)
    return caminho_manifesto_mapas(raiz, experiment_id)


def ler_manifesto(
    raiz: Path, caminho: Path | None = None
) -> dict[tuple[str, int], tuple[MapaGravado, ...]]:
    """Os mapas de um manifesto versionado, por (treino, época do vencedor).

    Args:
        raiz: Raiz do projeto.
        caminho: O manifesto; None usa o do S1.

    Raises:
        FileNotFoundError: Se o manifesto não existir; rode o ``mapas_rede``.
    """
    if caminho is None:
        caminho = caminho_manifesto_mapas_s1(raiz)
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    return {
        (v["experiment_id"], v["epoca"]): tuple(MapaGravado(**m) for m in v["mapas"])
        for v in dados["vencedores"]
    }


def gravar_mapas_do_s1(
    raiz: Path,
    ambiente: AmbienteEscolha | None = None,
    fabrica: FabricaSegmentadores | None = None,
    fotos: Sequence[FotoEscolha] | None = None,
    mostrar: Mostrar | None = None,
) -> tuple[Path, tuple[MapasDoVencedor, ...]]:
    """Grava os mapas dos 3 vencedores do S1 e, no fim, o manifesto.

    Args:
        raiz: Raiz do projeto.
        ambiente: O ambiente da previsão; None lê o desta máquina.
        fabrica: A fábrica dos segmentadores; None usa a U-Net na CPU.
        fotos: As fotos; None usa as de validação do split.
        mostrar: Chamado com uma linha por foto.

    Raises:
        RuntimeError: Se houver mudanças não commitadas em ``src/``.
        FileNotFoundError, ValueError: Como em ``gravar_mapas``.
    """
    registros, _ = ler_s1(raiz)
    if ambiente is None:
        ambiente = ambiente_da_escolha(raiz)
    if fotos is None:
        fotos = fotos_da_escolha(raiz)
    conjuntos = tuple(
        gravar_mapas(
            raiz, vencedor_do_registro(registro), fotos, ambiente, fabrica, mostrar
        )
        for registro in registros
    )
    destino = caminho_manifesto_mapas_s1(raiz)
    return gravar_manifesto(destino, conjuntos, ambiente), conjuntos


def gravar_mapas_do_treino(
    raiz: Path,
    experiment_id: str,
    ambiente: AmbienteEscolha | None = None,
    fabrica: FabricaSegmentadores | None = None,
    fotos: Sequence[FotoEscolha] | None = None,
    mostrar: Mostrar | None = None,
) -> tuple[Path, tuple[MapasDoVencedor, ...]]:
    """Grava os mapas do vencedor de um treino fora do S1 e o seu manifesto.

    Args:
        raiz: Raiz do projeto.
        experiment_id: O treino, já com a escolha final.
        ambiente: Como em ``gravar_mapas_do_s1``.
        fabrica: Como em ``gravar_mapas_do_s1``.
        fotos: Como em ``gravar_mapas_do_s1``.
        mostrar: Como em ``gravar_mapas_do_s1``.

    Raises:
        RuntimeError: Se houver mudanças não commitadas em ``src/``.
        FileNotFoundError: Como em ``gravar_mapas``.
        ValueError: Também se o treino for do S1, que já tem manifesto, ou não
            estiver concluído.
    """
    if experiment_id in ids_do_s1():
        raise ValueError(f"{experiment_id} é do S1, e os mapas dele já têm manifesto.")
    registro = ler_registro(caminho_registro_execucao(raiz, experiment_id))
    cache = cache_da_escolha(raiz, registro)
    if ambiente is None:
        ambiente = ambiente_da_escolha(raiz)
    if fotos is None:
        fotos = fotos_da_escolha(raiz)
    conjunto = gravar_mapas(
        raiz,
        vencedor_do_registro(registro),
        fotos,
        ambiente,
        fabrica,
        mostrar,
        cache,
        registro.plano.escala,
    )
    destino = caminho_manifesto_mapas(raiz, experiment_id)
    return gravar_manifesto(destino, (conjunto,), ambiente), (conjunto,)


def main(argv: Sequence[str] | None = None) -> int:
    """Grava os mapas e o manifesto.

    Args:
        argv: Argumentos da linha de comando; None usa ``sys.argv``.

    Returns:
        0 em sucesso; 2 em erro; 130 se interrompido com Ctrl+C.
    """
    parser = argparse.ArgumentParser(
        prog="python -m concrete_crack.presentation.mapas_rede",
        description="Grava os mapas de score dos vencedores (A101, A108).",
    )
    parser.add_argument("--raiz", type=Path, default=Path("."))
    parser.add_argument("--treino", default=None, help="um treino fora do S1")
    args = parser.parse_args(argv)
    raiz = args.raiz.resolve()

    def mostrar(linha: str) -> None:
        print(linha, flush=True)

    try:
        if args.treino is None:
            destino, conjuntos = gravar_mapas_do_s1(raiz, mostrar=mostrar)
        else:
            destino, conjuntos = gravar_mapas_do_treino(
                raiz, args.treino, mostrar=mostrar
            )
    except (ValueError, OSError, KeyError, RuntimeError) as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrompido; rode de novo para continuar.", file=sys.stderr)
        return 130
    mapas = [mapa for conjunto in conjuntos for mapa in conjunto.mapas]
    gigabytes = sum(mapa.tamanho for mapa in mapas) / 1e9
    print(
        f"{len(mapas)} mapas de {len(conjuntos)} vencedores, {gigabytes:.1f} GB; as "
        "contagens refazem o cache da escolha final em todas as fotos."
    )
    print(f"Manifesto gravado em {destino}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
