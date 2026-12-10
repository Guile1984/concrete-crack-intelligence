"""Download único e conferência dos pesos do encoder da U-Net (A69, A70).

Uso, a partir da raiz do projeto::

    python -m concrete_crack.presentation.pesos_unet baixar
    python -m concrete_crack.presentation.pesos_unet conferir

O ``baixar`` lê do torchvision a URL dos pesos pré-registrados, baixa o arquivo
para ``data/modelos/`` e grava o manifesto ``manifests/pesos_unet.json`` com o
SHA-256 do arquivo recebido. Se o hash não começar pelo prefixo publicado no
nome, o registro é recusado e o manifesto não é gravado. Recusa se o manifesto
já existir: o primeiro download é a referência. O ``conferir`` confere o hash,
carrega os pesos no encoder em modo estrito e conta as chaves carregadas.

O torch e o torchvision vivem na infraestrutura e só são importados dentro das
funções que os usam, para que o resto do módulo rode sem eles.
"""

import argparse
import pickle
import sys
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from ..config.caminhos import caminho_manifesto_pesos_unet, pasta_modelos
from ..config.regras import REGRAS
from ..domain.pesos_url import RegistroPesosUrl
from ..infrastructure.arquivos import sha256_do_arquivo
from ..infrastructure.registro_pesos_url_json import (
    carregar_registro_pesos_url,
    gravar_registro_pesos_url,
)


def baixar_pesos_unet(
    raiz: Path,
    hoje: str,
    url_de: Callable[[str], str] | None = None,
    baixar: Callable[[str, Path], Path] | None = None,
) -> RegistroPesosUrl:
    """Baixa os pesos uma única vez e grava o manifesto com o hash recebido.

    Args:
        raiz: Raiz do projeto.
        hoje: Data do download, AAAA-MM-DD.
        url_de: Devolve a URL de um nome de pesos; None lê do torchvision.
        baixar: Baixa (url, destino) e devolve o destino; None usa a rede.

    Returns:
        O registro gravado.

    Raises:
        FileExistsError: Se o manifesto dos pesos já existir.
        ValueError: Se o hash recebido não começar pelo prefixo publicado.
        OSError: Se o download falhar.
    """
    manifesto = caminho_manifesto_pesos_unet(raiz)
    if manifesto.exists():
        raise FileExistsError(
            f"O manifesto dos pesos já existe: {manifesto}. O primeiro download "
            "é a referência e não se refaz."
        )
    if url_de is None or baixar is None:
        from ..infrastructure.pesos_torchvision import baixar_url, url_pesos_resnet18

        url_de = url_de or url_pesos_resnet18
        baixar = baixar or baixar_url
    url = url_de(REGRAS.pesos_encoder_unet)
    arquivo = url.rsplit("/", 1)[1]
    caminho = baixar(url, pasta_modelos(raiz) / arquivo)
    registro = RegistroPesosUrl(
        url=url,
        arquivo=arquivo,
        tamanho_bytes=caminho.stat().st_size,
        sha256=sha256_do_arquivo(caminho),
        data_download=hoje,
    )
    gravar_registro_pesos_url(registro, manifesto)
    return registro


def conferir_pesos_unet(raiz: Path) -> int:
    """Confere o hash e carrega os pesos no encoder em modo estrito (A70).

    Args:
        raiz: Raiz do projeto.

    Returns:
        Quantas chaves o encoder recebeu (parâmetros e buffers).

    Raises:
        FileNotFoundError: Se o manifesto ou o arquivo de pesos não existir.
        ValueError: Se o manifesto for inválido ou o hash não conferir.
        pickle.UnpicklingError: Se o arquivo tiver objetos além de tensores.
        RuntimeError: Se as chaves ou os formatos não corresponderem ao encoder.
    """
    registro = carregar_registro_pesos_url(caminho_manifesto_pesos_unet(raiz))
    from ..infrastructure.unet import UNetResNet18, carregar_pesos_encoder

    modelo = UNetResNet18(
        REGRAS.canais_decoder_unet,
        REGRAS.modo_subida_unet,
        REGRAS.media_normalizacao,
        REGRAS.desvio_normalizacao,
        REGRAS.estatisticas_bn_encoder,
    )
    carregar_pesos_encoder(
        modelo, pasta_modelos(raiz) / registro.arquivo, registro.sha256
    )
    return len(modelo.encoder.state_dict())


def main(argv: Sequence[str] | None = None) -> int:
    """Executa o download ou a conferência dos pesos.

    Args:
        argv: Argumentos da linha de comando; None usa ``sys.argv``.

    Returns:
        0 em sucesso; 2 em erro.
    """
    parser = argparse.ArgumentParser(
        prog="python -m concrete_crack.presentation.pesos_unet",
        description="Baixa uma única vez e confere os pesos do encoder da U-Net.",
    )
    parser.add_argument(
        "--raiz", type=Path, default=Path("."), help="raiz do projeto (padrão: .)"
    )
    comandos = parser.add_subparsers(dest="comando", required=True)
    comandos.add_parser("baixar", help="baixa os pesos e grava o manifesto")
    comandos.add_parser("conferir", help="confere o hash e carrega o encoder")
    args = parser.parse_args(argv)
    raiz = args.raiz.resolve()
    try:
        if args.comando == "baixar":
            registro = baixar_pesos_unet(raiz, date.today().isoformat())
            print(f"Pesos baixados de {registro.url}")
            print(f"Arquivo: {registro.arquivo} ({registro.tamanho_bytes} bytes)")
            print(f"SHA-256: {registro.sha256}")
            print(f"Manifesto: {caminho_manifesto_pesos_unet(raiz)}")
        else:
            chaves = conferir_pesos_unet(raiz)
            print(
                f"Pesos conferidos: hash confere e o encoder recebeu {chaves} "
                "chaves em modo estrito."
            )
    except (ValueError, OSError, RuntimeError, pickle.UnpicklingError) as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
