"""O erro da rede por distância até as bordas, na validação (passo 15f; A104).

Uso, a partir da raiz do projeto, depois do ``mapas_rede``::

    python -m concrete_crack.presentation.erro_borda

Lê os mapas dos 3 vencedores do S1, conferidos pelo manifesto versionado,
binariza no limiar do S1 e separa os acertos e os erros por faixa: até a borda
da foto (0 a 64, 64 a 128, 128 a 256 px, contra o interior) e, só no interior,
até a borda do tile que melhor vê o pixel (128 a 160 px contra 192 ou mais),
onde apareceriam as emendas da remontagem. As contagens das faixas de cada foto
têm de somar as do cache da escolha final, ou o comando recusa.

Compara cada faixa com a referência da mesma foto, com o intervalo do bootstrap
por grupo, aplica a regra de leitura da A104 e grava
``reports/bordas/erro_borda_s1.json``. Só informa: não decide nada. Não lê o
treino nem o teste.
"""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..config.caminhos import (
    caminho_grupos,
    caminho_manifesto_mapas_s1,
    pasta_mapas_rede,
)
from ..config.regras import REGRAS_V1
from ..domain.agregacao import media
from ..domain.bootstrap import Intervalo, bootstrap_pareado
from ..domain.faixas_borda import (
    ContagensFaixa,
    Faixa,
    contar_na_faixa,
    distancia_a_borda,
    distancia_ao_melhor_tile,
    queda_relevante,
)
from ..domain.metricas import esqueleto, precisao, recall
from ..domain.posprocessamento import binarizar
from ..infrastructure.arquivos import sha256_do_arquivo
from ..infrastructure.mapas_rede import MapaGravado, caminho_do_mapa, ler_mapa
from ..infrastructure.registro_grupos_json import carregar_registro_grupos
from ..services.escolha_final import FotoEscolha
from .analise_erros import Vencedor, cache_da_escolha_s1, vencedor_do_registro
from .mapas_rede import ler_manifesto
from .treino import fotos_da_escolha, ler_s1

FORMATO = 1
QUEDA_MINIMA_CLDICE = REGRAS_V1.queda_minima_curva
"""A menor queda que conta, a mesma das curvas do S1 (A79, A104)."""

INTERIOR = Faixa("interior", 256, None)
FAIXAS_FOTO = (
    Faixa("0 a 64", 0, 64),
    Faixa("64 a 128", 64, 128),
    Faixa("128 a 256", 128, 256),
    INTERIOR,
)
CENTRO_DO_TILE = Faixa("tile 192 ou mais", 192, None)
FAIXAS_TILE = (Faixa("tile 128 a 160", 128, 160), CENTRO_DO_TILE)
COMPARACOES = (
    *((faixa.nome, INTERIOR.nome) for faixa in FAIXAS_FOTO[:-1]),
    (FAIXAS_TILE[0].nome, CENTRO_DO_TILE.nome),
)

PorFaixa = dict[str, ContagensFaixa]


@dataclass(frozen=True, slots=True)
class Comparacao:
    """Uma faixa contra a sua referência, numa seed.

    Attributes:
        faixa: O nome da faixa.
        referencia: O nome da faixa de referência.
        n_fotos: Fotos com o clDice definido nas duas.
        cldice: A média do clDice da faixa nessas fotos.
        cldice_referencia: A média da referência nas mesmas fotos.
        intervalo: A diferença média e o intervalo por grupo.
    """

    faixa: str
    referencia: str
    n_fotos: int
    cldice: float
    cldice_referencia: float
    intervalo: Intervalo


def mascaras_das_faixas(altura: int, largura: int) -> dict[str, np.ndarray]:
    """Os pixels de cada faixa de uma foto, pelo nome."""
    borda = distancia_a_borda(altura, largura)
    lado = REGRAS_V1.lado_tile_nativo
    passo = round(lado * (1 - REGRAS_V1.sobreposicao_previsao))
    tile = distancia_ao_melhor_tile(altura, largura, lado, passo)
    dentro = INTERIOR.pixels(borda)
    return {
        **{faixa.nome: faixa.pixels(borda) for faixa in FAIXAS_FOTO},
        **{faixa.nome: faixa.pixels(tile) & dentro for faixa in FAIXAS_TILE},
    }


def conferir_soma(foto: str, contagens: PorFaixa, guardada: object) -> None:
    """Exige que as faixas da foto somem as contagens da escolha final.

    Args:
        foto: Identificador da foto.
        contagens: As contagens de todas as faixas.
        guardada: A avaliação da foto no cache, no mesmo limiar.

    Raises:
        ValueError: Se alguma das oito contagens não bater.
    """
    partes = [contagens[faixa.nome] for faixa in FAIXAS_FOTO]
    soma = [
        *(sum(getattr(p.pixels, n) for p in partes) for n in ("vp", "fp", "fn", "vn")),
        *(sum(getattr(p, n) for p in partes) for n in ("n_p", "d_p", "n_s", "d_s")),
    ]
    p, e = guardada.pixels, guardada.esqueletos
    if soma != [p.vp, p.fp, p.fn, p.vn, e.n_p, e.d_p, e.n_s, e.d_s]:
        raise ValueError(f"As faixas da foto {foto} não somam o cache da escolha.")


def medir(
    raiz: Path,
    fotos: Sequence[FotoEscolha] | None = None,
    mostrar: Callable[[str], None] | None = None,
) -> tuple[list[Vencedor], dict[str, list[PorFaixa]], list[str]]:
    """Conta os acertos e os erros de cada foto, seed e faixa.

    Args:
        raiz: Raiz do projeto.
        fotos: As fotos; None usa as de validação do split.
        mostrar: Chamado com uma linha por foto.

    Returns:
        Os vencedores, as contagens por treino (uma por foto) e as fotos.

    Raises:
        FileNotFoundError: Se faltar o manifesto, um mapa ou uma foto no cache.
        ValueError: Se o manifesto não for destes vencedores e fotos, um mapa
            não for o do manifesto, ou as faixas não somarem o cache.
    """
    vencedores = [vencedor_do_registro(registro) for registro in ler_s1(raiz)[0]]
    manifesto = ler_manifesto(raiz)
    if fotos is None:
        fotos = fotos_da_escolha(raiz)
    nomes = [foto for foto, _ in fotos]
    mapas: dict[str, dict[str, MapaGravado]] = {}
    for v in vencedores:
        gravados = manifesto.get((v.experiment_id, v.candidato.epoca), ())
        if [m.foto for m in gravados] != nomes:
            raise ValueError(
                f"O manifesto não tem os mapas de {v.experiment_id} nestas fotos."
            )
        mapas[v.experiment_id] = {m.foto: m for m in gravados}
    caches = {v.experiment_id: cache_da_escolha_s1(raiz, v) for v in vencedores}
    metodo = REGRAS_V1.metodo_esqueleto
    contagens: dict[str, list[PorFaixa]] = {v.experiment_id: [] for v in vencedores}
    for feitas, (foto, carregar) in enumerate(fotos, start=1):
        _, gabarito = carregar()
        do_gabarito = esqueleto(gabarito, metodo)
        faixas = mascaras_das_faixas(*gabarito.shape)
        for v in vencedores:
            treino, epoca = v.experiment_id, v.candidato.epoca
            caminho = caminho_do_mapa(pasta_mapas_rede(raiz), treino, epoca, foto)
            previsao = binarizar(ler_mapa(caminho, mapas[treino][foto]), v.limiar)
            da_previsao = esqueleto(previsao, metodo)
            por_faixa = {
                nome: contar_na_faixa(
                    previsao, gabarito, da_previsao, do_gabarito, dentro
                )
                for nome, dentro in faixas.items()
            }
            guardadas = caches[treino].ler(epoca, foto)
            if guardadas is None:
                raise FileNotFoundError(f"Falta no cache a foto {foto}.")
            i = REGRAS_V1.limiares_frangi.index(v.limiar)
            conferir_soma(foto, por_faixa, guardadas[i])
            contagens[treino].append(por_faixa)
        if mostrar is not None:
            mostrar(f"  {feitas:2d}/{len(fotos)} {foto}")
    return vencedores, contagens, nomes


def comparar(
    contagens: Sequence[PorFaixa],
    grupos: Sequence[str],
    faixa: str,
    referencia: str,
) -> Comparacao:
    """Compara o clDice de uma faixa com o da referência, foto a foto.

    Args:
        contagens: As contagens de uma seed, uma por foto.
        grupos: O grupo de cada foto, na mesma ordem.
        faixa: O nome da faixa.
        referencia: O nome da faixa de referência.

    Raises:
        ValueError: Se nenhuma foto tiver o clDice definido nas duas.
    """
    pares = [
        (c[faixa].cldice, c[referencia].cldice, grupo)
        for c, grupo in zip(contagens, grupos, strict=True)
        if c[faixa].cldice is not None and c[referencia].cldice is not None
    ]
    if not pares:
        raise ValueError(f"Nenhuma foto tem fissura em {faixa} e em {referencia}.")
    intervalo = bootstrap_pareado(
        [a - b for a, b, _ in pares],
        [grupo for *_, grupo in pares],
        REGRAS_V1.n_reamostragens_bootstrap,
        REGRAS_V1.nivel_confianca_bootstrap,
        REGRAS_V1.seed_bootstrap,
    )
    n = len(pares)
    return Comparacao(
        faixa,
        referencia,
        n,
        sum(a for a, *_ in pares) / n,
        sum(b for _, b, _ in pares) / n,
        intervalo,
    )


def _medias(contagens: Sequence[PorFaixa], faixa: str) -> dict[str, float | None]:
    com_fissura = [
        c[faixa] for c in contagens if c[faixa].pixels.vp + c[faixa].pixels.fn
    ]
    return {
        "n_com_fissura": len(com_fissura),
        "precisao": media([precisao(c.pixels) for c in com_fissura]).valor,
        "recall": media([recall(c.pixels) for c in com_fissura]).valor,
    }


def caminho_erro_borda(raiz: Path) -> Path:
    """Devolve ``reports/bordas/erro_borda_s1.json``."""
    return raiz / "reports" / "bordas" / "erro_borda_s1.json"


def analisar(
    raiz: Path, contagens: dict[str, list[PorFaixa]], fotos: list[str]
) -> dict:
    """Aplica as comparações e a regra de leitura; devolve o relatório."""
    grupo_de = {
        foto: grupo[0]
        for grupo in carregar_registro_grupos(caminho_grupos(raiz, "ccsd")).grupos
        for foto in grupo
    }
    grupos = [grupo_de[foto] for foto in fotos]
    comparacoes = {
        treino: [comparar(c, grupos, *par) for par in COMPARACOES]
        for treino, c in contagens.items()
    }
    return {
        "formato": FORMATO,
        "conjunto": "validacao",
        "sha256_manifesto_mapas": sha256_do_arquivo(caminho_manifesto_mapas_s1(raiz)),
        "queda_minima_cldice": QUEDA_MINIMA_CLDICE,
        "faixas": [asdict(f) for f in (*FAIXAS_FOTO, *FAIXAS_TILE)],
        "queda_relevante": {
            faixa: queda_relevante(
                [c[i].intervalo for c in comparacoes.values()], QUEDA_MINIMA_CLDICE
            )
            for i, (faixa, _) in enumerate(COMPARACOES)
        },
        "seeds": {
            treino: {
                "comparacoes": [asdict(c) for c in comparacoes[treino]],
                "medias": {
                    f.nome: _medias(contagens[treino], f.nome)
                    for f in (*FAIXAS_FOTO, *FAIXAS_TILE)
                },
                "fotos": {
                    foto: {
                        nome: [
                            *(getattr(c.pixels, n) for n in ("vp", "fp", "fn", "vn")),
                            *(getattr(c, n) for n in ("n_p", "d_p", "n_s", "d_s")),
                        ]
                        for nome, c in por_faixa.items()
                    }
                    for foto, por_faixa in zip(fotos, contagens[treino], strict=True)
                },
            }
            for treino in contagens
        },
    }


def formatar(dados: dict) -> str:
    """O relatório: uma tabela por seed e a leitura no fim."""
    textos = [f"Erro por distância até a borda (A104), {dados['conjunto']}"]
    for treino, seed in dados["seeds"].items():
        textos.append(f"{treino}")
        textos.append(
            "  faixa             fotos  clDice  refer.  diferença  "
            "intervalo de 95%      precisão  recall"
        )
        for c in seed["comparacoes"]:
            m, i = seed["medias"][c["faixa"]], c["intervalo"]
            textos.append(
                f"  {c['faixa']:<16}  {c['n_fotos']:5d}  {c['cldice']:.4f}  "
                f"{c['cldice_referencia']:.4f}  {i['estimativa']:+.4f}    "
                f"[{i['inferior']:+.4f}; {i['superior']:+.4f}]    "
                f"{m['precisao']:.4f}    {m['recall']:.4f}"
            )
    for faixa, relevante in dados["queda_relevante"].items():
        textos.append(f"Queda relevante em {faixa}: {'sim' if relevante else 'não'}")
    return "\n".join(textos)


def main(argv: Sequence[str] | None = None) -> int:
    """Mede, imprime e grava.

    Args:
        argv: Argumentos da linha de comando; None usa ``sys.argv``.

    Returns:
        0 em sucesso; 2 em erro.
    """
    parser = argparse.ArgumentParser(
        prog="python -m concrete_crack.presentation.erro_borda",
        description="O erro da rede por distância até as bordas (A104).",
    )
    parser.add_argument("--raiz", type=Path, default=Path("."))
    raiz = parser.parse_args(argv).raiz.resolve()
    try:
        _, contagens, fotos = medir(
            raiz, mostrar=lambda linha: print(linha, file=sys.stderr, flush=True)
        )
        dados = analisar(raiz, contagens, fotos)
    except (ValueError, OSError, KeyError) as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 2
    destino = caminho_erro_borda(raiz)
    destino.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(dados, ensure_ascii=False, indent=1) + "\n"
    destino.write_text(texto, encoding="utf-8", newline="\n")
    print(formatar(dados))
    print(f"Gravado em {destino}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
