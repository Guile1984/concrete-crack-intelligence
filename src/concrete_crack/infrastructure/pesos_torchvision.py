"""Endereço e download dos pesos pré-treinados do torchvision (A69).

Funções finas, isoladas aqui para que o comando possa ser testado com
substitutos, sem rede. O torchvision é importado só dentro da função que o
usa, para que o download possa ser testado sem torch.
"""

import os
import shutil
import urllib.request
from pathlib import Path

TEMPO_LIMITE_S = 60


def url_pesos_resnet18(nome_pesos: str) -> str:
    """Devolve a URL que o torchvision declara para uns pesos da ResNet-18.

    Args:
        nome_pesos: Nome dos pesos no torchvision (``REGRAS.pesos_encoder_unet``).

    Returns:
        A URL, lida do próprio torchvision, sem ser digitada.

    Raises:
        KeyError: Se o torchvision não tiver pesos com esse nome.
    """
    from torchvision.models import ResNet18_Weights

    return ResNet18_Weights[nome_pesos].url


def baixar_url(url: str, destino: Path) -> Path:
    """Baixa um arquivo e o grava de forma atômica.

    O conteúdo vai primeiro para ``<destino>.parcial`` e só é renomeado para o
    destino quando chega inteiro; se o download falhar, o parcial é apagado, e
    nenhum arquivo pela metade fica com o nome final.

    Args:
        url: Endereço do arquivo.
        destino: Arquivo de destino; as pastas que faltarem são criadas.

    Returns:
        O destino.

    Raises:
        OSError: Se o download falhar (inclui ``urllib.error.URLError``).
    """
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_name(destino.name + ".parcial")
    try:
        with (
            parcial.open("wb") as saida,
            urllib.request.urlopen(url, timeout=TEMPO_LIMITE_S) as resposta,
        ):
            shutil.copyfileobj(resposta, saida)
        os.replace(parcial, destino)
    finally:
        parcial.unlink(missing_ok=True)
    return destino
