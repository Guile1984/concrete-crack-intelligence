"""Convenções de pastas e de nomes de arquivos do projeto."""

from pathlib import Path


def caminho_fontes(raiz: Path) -> Path:
    """Devolve o caminho do manifesto de fontes (fichas de procedência).

    Args:
        raiz: Raiz do projeto.

    Returns:
        O caminho de ``manifests/fontes.json``.
    """
    return raiz / "manifests" / "fontes.json"


def pasta_dados_brutos(raiz: Path, fonte_id: str) -> Path:
    """Devolve a pasta dos dados brutos de uma fonte.

    Args:
        raiz: Raiz do projeto.
        fonte_id: Identificador da fonte (por exemplo ccsd).

    Returns:
        O caminho de ``data/raw/<fonte_id>``.
    """
    return raiz / "data" / "raw" / fonte_id


def caminho_manifesto_arquivos(raiz: Path, fonte_id: str) -> Path:
    """Devolve o caminho do manifesto de arquivos de uma fonte.

    Args:
        raiz: Raiz do projeto.
        fonte_id: Identificador da fonte (por exemplo ccsd).

    Returns:
        O caminho de ``manifests/arquivos_<fonte_id>.json``.
    """
    return raiz / "manifests" / f"arquivos_{fonte_id}.json"


def caminho_amostra_inspecao(raiz: Path, fonte_id: str) -> Path:
    """Devolve o caminho da amostra sorteada para a inspeção das máscaras.

    Args:
        raiz: Raiz do projeto.
        fonte_id: Identificador da fonte (por exemplo ccsd).

    Returns:
        O caminho de ``manifests/inspecao_<fonte_id>.json``.
    """
    return raiz / "manifests" / f"inspecao_{fonte_id}.json"


def pasta_imagens_inspecao(raiz: Path, fonte_id: str) -> Path:
    """Devolve a pasta das imagens preparadas para a inspeção das máscaras.

    Args:
        raiz: Raiz do projeto.
        fonte_id: Identificador da fonte (por exemplo ccsd).

    Returns:
        O caminho de ``data/interim/inspecao_<fonte_id>``.
    """
    return raiz / "data" / "interim" / f"inspecao_{fonte_id}"


def caminho_vereditos_inspecao(raiz: Path, fonte_id: str) -> Path:
    """Devolve o caminho do registro de vereditos da inspeção das máscaras.

    Args:
        raiz: Raiz do projeto.
        fonte_id: Identificador da fonte (por exemplo ccsd).

    Returns:
        O caminho de ``manifests/vereditos_inspecao_<fonte_id>.json``.
    """
    return raiz / "manifests" / f"vereditos_inspecao_{fonte_id}.json"


def caminho_manifesto_pesos(raiz: Path) -> Path:
    """Devolve o caminho do manifesto dos pesos da rede de embeddings.

    Args:
        raiz: Raiz do projeto.

    Returns:
        O caminho de ``manifests/pesos_embeddings.json``.
    """
    return raiz / "manifests" / "pesos_embeddings.json"


def caminho_manifesto_pesos_unet(raiz: Path) -> Path:
    """Devolve o caminho do manifesto dos pesos do encoder da U-Net (A69).

    Args:
        raiz: Raiz do projeto.

    Returns:
        O caminho de ``manifests/pesos_unet.json``.
    """
    return raiz / "manifests" / "pesos_unet.json"


def pasta_modelos(raiz: Path) -> Path:
    """Devolve a pasta dos pesos de redes pré-treinadas (fora do Git).

    Args:
        raiz: Raiz do projeto.

    Returns:
        O caminho de ``data/modelos``.
    """
    return raiz / "data" / "modelos"


def caminho_grupos(raiz: Path, fonte_id: str) -> Path:
    """Devolve o caminho do registro dos grupos de quase-duplicatas de uma fonte.

    Args:
        raiz: Raiz do projeto.
        fonte_id: Identificador da fonte (por exemplo ccsd).

    Returns:
        O caminho de ``manifests/grupos_<fonte_id>.json``.
    """
    return raiz / "manifests" / f"grupos_{fonte_id}.json"


def caminho_quase_ligadas(raiz: Path, fonte_id: str) -> Path:
    """Devolve o caminho do registro dos pares quase ligados de uma fonte.

    Args:
        raiz: Raiz do projeto.
        fonte_id: Identificador da fonte (por exemplo ccsd).

    Returns:
        O caminho de ``manifests/quase_ligadas_<fonte_id>.json``.
    """
    return raiz / "manifests" / f"quase_ligadas_{fonte_id}.json"


def caminho_split(raiz: Path) -> Path:
    """Devolve o caminho do registro da divisão do CCSD (versão 1).

    Args:
        raiz: Raiz do projeto.

    Returns:
        O caminho de ``manifests/split_v1.json``.
    """
    return raiz / "manifests" / "split_v1.json"


def caminho_indice_tiles(raiz: Path) -> Path:
    """Devolve o caminho do índice de tiles do CCSD (versão 1).

    Args:
        raiz: Raiz do projeto.

    Returns:
        O caminho de ``manifests/tiles_v1.json``.
    """
    return raiz / "manifests" / "tiles_v1.json"


def caminho_manifesto_pixels(raiz: Path) -> Path:
    """Devolve o caminho do manifesto de hashes dos pixels dos tiles (versão 1).

    Args:
        raiz: Raiz do projeto.

    Returns:
        O caminho de ``manifests/pixels_tiles_v1.json``.
    """
    return raiz / "manifests" / "pixels_tiles_v1.json"


def pasta_tiles(raiz: Path, fonte_id: str) -> Path:
    """Devolve a pasta dos tiles gerados de uma fonte (derivados, fora do Git).

    Args:
        raiz: Raiz do projeto.
        fonte_id: Identificador da fonte.

    Returns:
        O caminho de ``data/interim/tiles_<fonte_id>``.
    """
    return raiz / "data" / "interim" / f"tiles_{fonte_id}"


def caminho_constante_c(raiz: Path) -> Path:
    """Devolve o caminho do registro da constante c do Frangi (versão 1).

    Args:
        raiz: Raiz do projeto.

    Returns:
        O caminho de ``experiments/frangi_c_v1.json``.
    """
    return raiz / "experiments" / "frangi_c_v1.json"


def pasta_mapas_frangi(raiz: Path, fonte_id: str) -> Path:
    """Devolve a pasta do cache dos mapas do Frangi por escala (fora do Git).

    Args:
        raiz: Raiz do projeto.
        fonte_id: Identificador da fonte.

    Returns:
        O caminho de ``data/interim/mapas_frangi_<fonte_id>``.
    """
    return raiz / "data" / "interim" / f"mapas_frangi_{fonte_id}"


def caminho_ajuste_frangi(raiz: Path) -> Path:
    """Devolve o caminho do resumo do ajuste do Frangi na validação (versão 1).

    Args:
        raiz: Raiz do projeto.

    Returns:
        O caminho de ``experiments/frangi_ajuste_v1.json``.
    """
    return raiz / "experiments" / "frangi_ajuste_v1.json"


def caminho_grade_frangi(raiz: Path) -> Path:
    """Devolve o caminho dos resultados das 240 configurações (versão 1).

    Args:
        raiz: Raiz do projeto.

    Returns:
        O caminho de ``experiments/frangi_grade_v1.jsonl``.
    """
    return raiz / "experiments" / "frangi_grade_v1.jsonl"


def pasta_mapas_rede(raiz: Path) -> Path:
    """Devolve a pasta dos mapas de score da rede na validação (fora do Git; A101).

    Args:
        raiz: Raiz do projeto.

    Returns:
        ``data/interim/mapas_rede`` dentro da raiz.
    """
    return raiz / "data" / "interim" / "mapas_rede"


def caminho_manifesto_mapas_s1(raiz: Path) -> Path:
    """Devolve o caminho do manifesto dos mapas dos vencedores do S1 (A101).

    Args:
        raiz: Raiz do projeto.

    Returns:
        ``manifests/mapas_rede_s1.json`` dentro da raiz.
    """
    return raiz / "manifests" / "mapas_rede_s1.json"


def caminho_manifesto_mapas(raiz: Path, experiment_id: str) -> Path:
    """Devolve o caminho do manifesto dos mapas de um treino fora do S1 (A108).

    Args:
        raiz: Raiz do projeto.
        experiment_id: O treino.

    Returns:
        ``manifests/mapas_rede_<experiment_id>.json`` dentro da raiz.
    """
    return raiz / "manifests" / f"mapas_rede_{experiment_id}.json"


def caminho_configuracao_final(raiz: Path) -> Path:
    """Devolve o caminho da configuração congelada antes do teste (A111).

    Args:
        raiz: Raiz do projeto.

    Returns:
        ``manifests/configuracao_final.json`` dentro da raiz.
    """
    return raiz / "manifests" / "configuracao_final.json"
