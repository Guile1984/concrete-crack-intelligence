"""Compara a rede reduzida com a nativa e aplica a regra da A97 (passo 16d; A108).

Uso, a partir da raiz do projeto, depois do ``mapas_rede`` dos dois treinos::

    python -m concrete_crack.presentation.comparar_resolucao <reduzida> <nativa>

Lê os mapas dos dois vencedores nas 69 fotos de validação, conferidos pelos
manifestos versionados. Cada rede usa, entre os 12 limiares da A101, o de maior
clDice médio, sem limpeza; o Dice é lido nesse mesmo limiar. As diferenças são
foto a foto, na resolução nativa, com o bootstrap pareado por grupo da A62. O
veredito sai da regra pré-registrada, e as métricas da A103, calculadas só no
limiar escolhido, vêm depois dele e não decidem nada.

Com dois treinos do S1, é um **ensaio**: as redes só diferem no sorteio, e a
resposta tem de ser "sem diferença relevante". O ensaio nunca grava arquivo.
Outro par é recusado. Não lê o treino nem o teste.
"""

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..config.caminhos import caminho_grupos, pasta_mapas_rede
from ..config.regras import REGRAS
from ..domain.agregacao import ImagemAvaliada, media, resumir
from ..domain.bootstrap import Intervalo, bootstrap_pareado
from ..domain.cabecalho_execucao import RegistroExecucao
from ..domain.escolha_final import MedidaCandidato, avaliar_mapa, medir_candidato
from ..domain.metricas import cldice_de_contagens, dice
from ..domain.posprocessamento import binarizar
from ..domain.regra_resolucao import julgar
from ..domain.tolerancia import ContagensTolerancia, contar_tolerancia, f1_tolerante
from ..domain.triagem_tiles import ContagensTiles, contar_tiles
from ..domain.uma_variavel import ESCALA
from ..infrastructure.arquivos import sha256_do_arquivo
from ..infrastructure.mapas_rede import MapaGravado, caminho_do_mapa, ler_mapa
from ..infrastructure.registro_execucao_json import ler_registro
from ..infrastructure.registro_grupos_json import carregar_registro_grupos
from ..services.escolha_final import FotoEscolha
from .analise_erros import Vencedor, vencedor_do_registro
from .mapas_rede import ler_manifesto, manifesto_do_treino
from .medicao_reducao import caminho_continuidade
from .treino import caminho_registro_execucao, fotos_da_escolha, ids_do_s1

FORMATO = 1
Mostrar = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class Lado:
    """Uma das duas redes, medida nas fotos de validação.

    Attributes:
        experiment_id: O treino.
        medida: O clDice e o Dice médios em cada um dos 12 limiares, e o
            limiar de maior clDice.
        avaliadas: As contagens de cada foto no limiar escolhido.
        tolerancias: As contagens do F1 com tolerância, no mesmo limiar.
        tiles: As contagens por tile, no mesmo limiar.
        sha256_manifesto: O SHA-256 do manifesto dos mapas lidos.
    """

    experiment_id: str
    medida: MedidaCandidato
    avaliadas: tuple[ImagemAvaliada, ...]
    tolerancias: tuple[ContagensTolerancia, ...]
    tiles: tuple[ContagensTiles, ...]
    sha256_manifesto: str


def e_ensaio(candidata: RegistroExecucao, referencia: RegistroExecucao) -> bool:
    """Se o par é o ensaio com o S1; recusa um par que não seja nenhum dos dois.

    Raises:
        ValueError: Se o par não for dois treinos diferentes do S1, nem um
            plano que só muda a escala contra a referência dele, na mesma seed.
    """
    a, b = candidata.plano, referencia.plano
    par = {a.experiment_id, b.experiment_id}
    if len(par) == 2 and par <= set(ids_do_s1()):
        return True
    declarado = (a.variavel_alterada, a.execucao_referencia, a.seed)
    if declarado == (ESCALA, b.experiment_id, b.seed) and a.escala > b.escala == 1:
        return False
    raise ValueError(
        f"{a.experiment_id} contra {b.experiment_id} não é a comparação da A97 nem "
        "o ensaio entre dois treinos do S1."
    )


def mapas_gravados(
    raiz: Path, vencedor: Vencedor, nomes: Sequence[str]
) -> dict[str, MapaGravado]:
    """Os mapas de um vencedor, pelo manifesto, conferidos contra as fotos.

    Raises:
        FileNotFoundError: Se o manifesto não existir.
        ValueError: Se ele não tiver os mapas do vencedor exatamente nestas fotos.
    """
    treino, epoca = vencedor.experiment_id, vencedor.candidato.epoca
    manifesto = ler_manifesto(raiz, manifesto_do_treino(raiz, treino))
    gravados = manifesto.get((treino, epoca), ())
    if [m.foto for m in gravados] != list(nomes):
        raise ValueError(f"O manifesto não tem os mapas de {treino} nestas fotos.")
    return {m.foto: m for m in gravados}


def conferir_com_o_registro(
    registro: RegistroExecucao, avaliadas: Sequence[Sequence[ImagemAvaliada]]
) -> None:
    """Exige que os mapas refaçam o clDice da escolha final, nos 10 limiares dela.

    Raises:
        ValueError: Se o clDice não for o do registro.
    """
    vencedor = vencedor_do_registro(registro)
    grade = REGRAS.limiares_frangi
    indices = [REGRAS.limiares_rede.index(limiar) for limiar in grade]
    refeito = medir_candidato(
        vencedor.candidato, [[a[i] for i in indices] for a in avaliadas], grade
    ).cldice
    final = next(
        f.cldice
        for f in registro.resultado.finalistas
        if f.candidato == vencedor.candidato
    )
    if not math.isclose(refeito, final, rel_tol=0, abs_tol=1e-12):
        raise ValueError(
            f"Os mapas de {vencedor.experiment_id} dão clDice de {refeito}, e o "
            f"registro diz {final}."
        )


def medir(
    raiz: Path,
    registros: Sequence[RegistroExecucao],
    fotos: Sequence[FotoEscolha],
    mostrar: Mostrar | None = None,
) -> tuple[Lado, ...]:
    """Mede cada rede nas mesmas fotos, a partir dos mapas gravados.

    Args:
        raiz: Raiz do projeto.
        registros: Os registros concluídos das redes.
        fotos: As fotos de validação (nome e leitura).
        mostrar: Chamado com uma linha por foto, nas duas passadas.

    Raises:
        FileNotFoundError: Se faltar um manifesto ou um mapa.
        ValueError: Se um manifesto for de outras fotos, um mapa não for o do
            manifesto, ou os mapas não refizerem o clDice do registro.
    """
    nomes = [foto for foto, _ in fotos]
    vencedores = [vencedor_do_registro(registro) for registro in registros]
    gravados = [mapas_gravados(raiz, v, nomes) for v in vencedores]

    def mapa(i: int, foto: str) -> np.ndarray:
        v = vencedores[i]
        caminho = caminho_do_mapa(
            pasta_mapas_rede(raiz), v.experiment_id, v.candidato.epoca, foto
        )
        return ler_mapa(caminho, gravados[i][foto])

    por_rede: list[list[tuple[ImagemAvaliada, ...]]] = [[] for _ in registros]
    for feitas, (foto, carregar) in enumerate(fotos, start=1):
        _, gabarito = carregar()
        for i, avaliadas in enumerate(por_rede):
            avaliadas.append(
                avaliar_mapa(
                    foto,
                    mapa(i, foto),
                    gabarito,
                    REGRAS.limiares_rede,
                    REGRAS.metodo_esqueleto,
                )
            )
        if mostrar is not None:
            mostrar(f"  limiares {feitas:2d}/{len(fotos)} {foto}")
    for registro, avaliadas in zip(registros, por_rede, strict=True):
        conferir_com_o_registro(registro, avaliadas)
    medidas = [
        medir_candidato(v.candidato, avaliadas, REGRAS.limiares_rede)
        for v, avaliadas in zip(vencedores, por_rede, strict=True)
    ]
    tolerancias: list[list[ContagensTolerancia]] = [[] for _ in registros]
    tiles: list[list[ContagensTiles]] = [[] for _ in registros]
    for feitas, (foto, carregar) in enumerate(fotos, start=1):
        _, gabarito = carregar()
        for i, medida in enumerate(medidas):
            previsao = binarizar(mapa(i, foto), medida.limiar)
            tolerancias[i].append(
                contar_tolerancia(previsao, gabarito, REGRAS.tolerancia_f1)
            )
            tiles[i].append(
                contar_tiles(
                    previsao,
                    gabarito,
                    REGRAS.lado_tile_nativo,
                    REGRAS.minimo_pixels_tile,
                )
            )
        if mostrar is not None:
            mostrar(f"  complementares {feitas:2d}/{len(fotos)} {foto}")
    return tuple(
        Lado(
            v.experiment_id,
            medidas[i],
            tuple(a[medidas[i].indice_limiar] for a in por_rede[i]),
            tuple(tolerancias[i]),
            tuple(tiles[i]),
            sha256_do_arquivo(manifesto_do_treino(raiz, v.experiment_id)),
        )
        for i, v in enumerate(vencedores)
    )


def diferenca(
    notas: Sequence[float | None],
    notas_referencia: Sequence[float | None],
    grupos: Sequence[str],
) -> Intervalo:
    """A diferença média, foto a foto, com o intervalo por grupo (A62).

    As fotos sem fissura têm a nota indefinida nas duas redes e ficam de fora.

    Raises:
        ValueError: Se uma foto tiver a nota definida só numa das redes.
    """
    pares = list(zip(notas, notas_referencia, grupos, strict=True))
    if any((a is None) != (b is None) for a, b, _ in pares):
        raise ValueError("Uma foto tem a nota definida só numa das redes.")
    definidos = [(a - b, grupo) for a, b, grupo in pares if a is not None]
    return bootstrap_pareado(
        [d for d, _ in definidos],
        [grupo for _, grupo in definidos],
        REGRAS.n_reamostragens_bootstrap,
        REGRAS.nivel_confianca_bootstrap,
        REGRAS.seed_bootstrap,
    )


def complementares(
    tolerancias: Sequence[ContagensTolerancia], tiles: Sequence[ContagensTiles]
) -> dict:
    """As métricas da A103: a média por foto e a conta sobre todos os tiles."""
    somados = ContagensTiles(
        *(
            sum(getattr(t, nome) for t in tiles)
            for nome in ("positivos", "achados", "vazios", "alarmes", "fora")
        )
    )
    return {
        "f1_tolerante": media([f1_tolerante(t) for t in tolerancias]).valor,
        "recall_por_tile": media([t.recall for t in tiles]).valor,
        "alarme_falso_por_tile": media([t.alarme_falso for t in tiles]).valor,
        "tiles": asdict(somados),
        "recall_todos_os_tiles": somados.recall,
        "alarme_falso_todos_os_tiles": somados.alarme_falso,
    }


def _um_lado(lado: Lado) -> dict:
    resumo = resumir(lado.avaliadas)
    return {
        "experiment_id": lado.experiment_id,
        "epoca": lado.medida.candidato.epoca,
        "sha256_manifesto_mapas": lado.sha256_manifesto,
        "limiar": lado.medida.limiar,
        "limiar_na_ponta": lado.medida.limiar == REGRAS.limiares_rede[-1],
        "cldice": resumo.cldice.valor,
        "dice": resumo.dice.valor,
        "precisao": resumo.precisao.valor,
        "recall": resumo.recall.valor,
        "cldice_por_limiar": list(lado.medida.cldice_por_limiar),
        "dice_por_limiar": list(lado.medida.dice_por_limiar),
        "complementares": complementares(lado.tolerancias, lado.tiles),
        "fotos": {
            a.imagem: {
                "pixels": [getattr(a.pixels, n) for n in ("vp", "fp", "fn", "vn")],
                "esqueletos": [
                    getattr(a.esqueletos, n) for n in ("n_p", "d_p", "n_s", "d_s")
                ],
                "tolerancia": list(asdict(tolerancia).values()),
                "tiles": list(asdict(tile).values()),
            }
            for a, tolerancia, tile in zip(
                lado.avaliadas, lado.tolerancias, lado.tiles, strict=True
            )
        },
    }


def analisar(raiz: Path, candidata: Lado, referencia: Lado, ensaio: bool) -> dict:
    """Aplica a regra da A97 e monta o relatório."""
    grupo_de = {
        foto: grupo[0]
        for grupo in carregar_registro_grupos(caminho_grupos(raiz, "ccsd")).grupos
        for foto in grupo
    }
    fotos = [a.imagem for a in candidata.avaliadas]
    if fotos != [a.imagem for a in referencia.avaliadas]:
        raise ValueError("As duas redes não foram medidas nas mesmas fotos.")
    grupos = [grupo_de[foto] for foto in fotos]
    lados = (candidata, referencia)
    do_cldice = diferenca(
        *([cldice_de_contagens(a.esqueletos) for a in x.avaliadas] for x in lados),
        grupos,
    )
    do_dice = diferenca(*([dice(a.pixels) for a in x.avaliadas] for x in lados), grupos)
    veredito = julgar(
        do_cldice, do_dice, REGRAS.ganho_minimo_cldice, REGRAS.perda_maxima_dice
    )
    return {
        "formato": FORMATO,
        "conjunto": "validacao",
        "ensaio": ensaio,
        "ganho_minimo_cldice": REGRAS.ganho_minimo_cldice,
        "perda_maxima_dice": REGRAS.perda_maxima_dice,
        "limiares": list(REGRAS.limiares_rede),
        "diferencas": {"cldice": asdict(do_cldice), "dice": asdict(do_dice)},
        "condicoes": {
            "ganho": veredito.ganho,
            "acima_de_zero": veredito.acima_de_zero,
            "dice_preservado": veredito.dice_preservado,
        },
        "rotulo": veredito.rotulo,
        "substitui": veredito.substitui,
        "so_o_dice_falhou": veredito.so_o_dice_falhou,
        "candidata": _um_lado(candidata),
        "referencia": _um_lado(referencia),
    }


def formatar(dados: dict, dice_da_copia: float) -> str:
    """O relatório: as duas redes, as três condições, o veredito e a A103.

    Args:
        dados: A saída de ``analisar``.
        dice_da_copia: O Dice de quem copiasse a máscara reduzida (A99).
    """
    lados = (dados["candidata"], dados["referencia"])
    textos = ["Comparação da resolução (A97), validação"]
    if dados["ensaio"]:
        textos.append(
            "ENSAIO entre dois treinos do S1: nada é gravado; a resposta certa é "
            '"sem diferença relevante"'
        )
    for lado in lados:
        aviso = " (ponta da grade)" if lado["limiar_na_ponta"] else ""
        textos.append(
            f"  {lado['experiment_id']} (e{lado['epoca']:02d}), limiar "
            f"{lado['limiar']}{aviso}: clDice {lado['cldice']:.4f}, Dice "
            f"{lado['dice']:.4f}"
        )
    for nome, chave in (("clDice", "cldice"), ("Dice", "dice")):
        d = dados["diferencas"][chave]
        textos.append(
            f"Diferença de {nome}: {d['estimativa']:+.4f} "
            f"[{d['inferior']:+.4f}; {d['superior']:+.4f}]"
        )
    condicoes = dados["condicoes"]
    for texto, chave in (
        (f"ganho de clDice de {dados['ganho_minimo_cldice']} ou mais", "ganho"),
        ("intervalo do ganho inteiro acima de zero", "acima_de_zero"),
        (
            f"limite inferior do Dice acima de -{dados['perda_maxima_dice']}",
            "dice_preservado",
        ),
    ):
        textos.append(f"  {'cumpriu' if condicoes[chave] else 'não cumpriu'}: {texto}")
    textos.append(f"Veredito: {dados['rotulo']}")
    if dados["so_o_dice_falhou"]:
        textos.append(
            f"  Só o Dice falhou. Uma cópia perfeita da máscara reduzida já perde "
            f"{1 - dice_da_copia:.4f} de Dice na borda (A99, item 3); a decisão "
            "continua a da A97"
        )
    textos.append("Complementares, sem efeito no veredito (A103):")
    for lado in lados:
        c = lado["complementares"]
        textos.append(
            f"  {lado['experiment_id']}: F1 com tolerância {c['f1_tolerante']:.4f}; "
            f"por tile, recall {c['recall_por_tile']:.4f} e alarme falso "
            f"{c['alarme_falso_por_tile']:.4f}"
        )
    return "\n".join(textos)


def caminho_comparacao(raiz: Path) -> Path:
    """Devolve ``reports/resolucao/comparacao_escala2.json``."""
    return raiz / "reports" / "resolucao" / "comparacao_escala2.json"


def main(argv: Sequence[str] | None = None) -> int:
    """Mede, julga, imprime e, fora do ensaio, grava.

    Args:
        argv: Argumentos da linha de comando; None usa ``sys.argv``.

    Returns:
        0 em sucesso; 2 em erro.
    """
    parser = argparse.ArgumentParser(
        prog="python -m concrete_crack.presentation.comparar_resolucao",
        description="Compara a rede reduzida com a nativa (A97, A108).",
    )
    parser.add_argument("candidata")
    parser.add_argument("referencia")
    parser.add_argument("--raiz", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    raiz = args.raiz.resolve()
    try:
        registros = [
            ler_registro(caminho_registro_execucao(raiz, nome))
            for nome in (args.candidata, args.referencia)
        ]
        ensaio = e_ensaio(*registros)
        lados = medir(
            raiz,
            registros,
            fotos_da_escolha(raiz),
            lambda linha: print(linha, file=sys.stderr, flush=True),
        )
        dados = analisar(raiz, *lados, ensaio)
        continuidade = json.loads(caminho_continuidade(raiz).read_text("utf-8"))
        texto = formatar(dados, continuidade["dice_medio"][continuidade["escolhida"]])
    except (ValueError, OSError, KeyError) as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 2
    print(texto)
    if ensaio:
        return 0
    destino = caminho_comparacao(raiz)
    destino.parent.mkdir(parents=True, exist_ok=True)
    conteudo = json.dumps(dados, ensure_ascii=False, indent=1) + "\n"
    destino.write_text(conteudo, encoding="utf-8", newline="\n")
    print(f"Gravado em {destino}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
