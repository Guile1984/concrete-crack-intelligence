"""U-Net com encoder ResNet-18 do torchvision e decoder próprio (A4, A68).

O encoder é a ResNet-18 sem a cabeça de classificação; os atalhos saem de
quatro pontos dela, e o fundo, do último estágio. O decoder tem um bloco por
redução do encoder: sobe 2× por vizinho mais próximo, concatena o atalho do
mesmo nível e aplica duas vezes conv 3×3 sem viés, BatchNorm e ReLU. A
normalização do ImageNet é feita dentro do modelo, e a saída é um logit por
pixel; a sigmoide fica fora, no adaptador que cumpre o port ``Segmentador``.

A rede nasce sem pesos pré-treinados; ``carregar_pesos_encoder`` põe no
encoder os pesos do ImageNet de um arquivo local, conferido por hash e lido em
modo estrito (A69).

Com as estatísticas "imagenet" (A75), as 20 BatchNorms do encoder ficam em
avaliação o tempo todo: ``train()`` é sobrescrito para reaplicar o ``.eval()``
a elas, porque o ``train()`` do PyTorch liga o modo de treino em todos os
submódulos, e ``requires_grad = False`` não impediria a média acumulada de
mudar a cada forward em modo de treino.
"""

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional
from torchvision.models import resnet18

from .arquivos import sha256_do_arquivo

FATOR_REDUCAO = 32
CANAIS_FUNDO = 512
CANAIS_ATALHOS = (256, 128, 64, 64)
CANAIS_RGB = 3
ESTATISTICAS_BN_ENCODER = frozenset({"imagenet", "lote"})


class BlocoDecoder(nn.Module):
    """Um bloco do decoder: sobe 2×, junta o atalho e aplica duas convoluções.

    As convoluções não têm viés porque o BatchNorm logo depois subtrai a média
    do canal, o que cancela qualquer viés somado antes dele.
    """

    def __init__(
        self, canais_baixo: int, canais_atalho: int, canais_saida: int, modo: str
    ) -> None:
        """Monta o bloco.

        Args:
            canais_baixo: Canais que chegam do nível de baixo.
            canais_atalho: Canais do atalho concatenado; 0 se não houver.
            canais_saida: Canais de saída das duas convoluções.
            modo: Modo do ``interpolate`` que sobe a resolução.
        """
        super().__init__()
        self.modo = modo
        self.convolucoes = nn.Sequential(
            nn.Conv2d(
                canais_baixo + canais_atalho,
                canais_saida,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(canais_saida),
            nn.ReLU(inplace=True),
            nn.Conv2d(canais_saida, canais_saida, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(canais_saida),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, atalho: torch.Tensor | None) -> torch.Tensor:
        """Sobe a resolução, concatena o atalho (se houver) e convolui."""
        x = functional.interpolate(x, scale_factor=2, mode=self.modo)
        if atalho is not None:
            x = torch.cat([x, atalho], dim=1)
        return self.convolucoes(x)


class UNetResNet18(nn.Module):
    """U-Net de saída única (logit de fissura por pixel).

    Attributes:
        encoder: A ResNet-18 sem ``avgpool`` e ``fc``.
        decoder: Os blocos do decoder, de baixo para cima.
        cabeca: Conv 1×1 que leva os canais do último bloco a um logit.
        media: Média por canal da normalização (buffer, não treinável).
        desvio: Desvio por canal da normalização (buffer, não treinável).
        estatisticas_bn_encoder: "imagenet" mantém as BatchNorms do encoder em
            avaliação o tempo todo (A75); "lote" deixa o ``train()`` padrão.
    """

    def __init__(
        self,
        canais_decoder: Sequence[int],
        modo_subida: str,
        media: tuple[float, float, float],
        desvio: tuple[float, float, float],
        estatisticas_bn_encoder: str,
    ) -> None:
        """Monta a rede com pesos aleatórios, em modo de treino.

        Args:
            canais_decoder: Canais de saída de cada bloco, de baixo para cima;
                um bloco por redução do encoder.
            modo_subida: Modo do ``interpolate`` nos blocos.
            media: Média por canal (RGB em [0, 1]) subtraída da entrada.
            desvio: Desvio por canal que divide a entrada.
            estatisticas_bn_encoder: "imagenet" ou "lote"
                (``REGRAS.estatisticas_bn_encoder``).

        Raises:
            ValueError: Se o número de blocos não for o de reduções do encoder,
                ou se as estatísticas não forem "imagenet" nem "lote".
        """
        super().__init__()
        if estatisticas_bn_encoder not in ESTATISTICAS_BN_ENCODER:
            raise ValueError(
                "As estatísticas das BatchNorms do encoder devem ser imagenet ou lote."
            )
        self.estatisticas_bn_encoder = estatisticas_bn_encoder
        if 2 ** len(canais_decoder) != FATOR_REDUCAO:
            raise ValueError(
                "O decoder precisa de um bloco por redução do encoder "
                f"({FATOR_REDUCAO} = 2 elevado ao número de blocos)."
            )
        encoder = resnet18(weights=None)
        del encoder.avgpool, encoder.fc
        self.encoder = encoder
        canais_baixo = (CANAIS_FUNDO, *canais_decoder[:-1])
        canais_atalho = (*CANAIS_ATALHOS, 0)
        self.decoder = nn.ModuleList(
            BlocoDecoder(baixo, atalho, saida, modo_subida)
            for baixo, atalho, saida in zip(
                canais_baixo, canais_atalho, canais_decoder, strict=True
            )
        )
        self.cabeca = nn.Conv2d(canais_decoder[-1], 1, kernel_size=1)
        self.register_buffer("media", torch.tensor(media).view(1, CANAIS_RGB, 1, 1))
        self.register_buffer("desvio", torch.tensor(desvio).view(1, CANAIS_RGB, 1, 1))
        self.train()

    def batchnorms_encoder(self) -> list[nn.BatchNorm2d]:
        """Devolve as BatchNorms do encoder, na ordem dos módulos."""
        return [m for m in self.encoder.modules() if isinstance(m, nn.BatchNorm2d)]

    def train(self, mode: bool = True) -> "UNetResNet18":
        """Liga ou desliga o modo de treino, mantendo a A75.

        Args:
            mode: True para treino, False para avaliação.

        Returns:
            O próprio modelo.
        """
        super().train(mode)
        if self.estatisticas_bn_encoder == "imagenet":
            for batchnorm in self.batchnorms_encoder():
                batchnorm.eval()
        return self

    def normalizar(self, x: torch.Tensor) -> torch.Tensor:
        """Aplica (x − média) / desvio, canal a canal.

        Raises:
            ValueError: Se a entrada não for (N, 3, H, W) com H e W múltiplos
                do fator de redução.
        """
        if x.ndim != 4 or x.shape[1] != CANAIS_RGB:
            raise ValueError(f"A entrada deve ser (N, 3, H, W); veio {tuple(x.shape)}.")
        altura, largura = x.shape[-2:]
        if altura % FATOR_REDUCAO or largura % FATOR_REDUCAO:
            raise ValueError(
                f"Altura e largura devem ser múltiplas de {FATOR_REDUCAO}; "
                f"vieram {altura} e {largura}."
            )
        return (x - self.media) / self.desvio

    def caracteristicas(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Passa a entrada pelo encoder e devolve os atalhos e o fundo.

        Returns:
            (a1, a2, a3, a4, fundo), nas escalas 1/2, 1/4, 1/8, 1/16 e 1/32.
        """
        e = self.encoder
        a1 = e.relu(e.bn1(e.conv1(self.normalizar(x))))
        a2 = e.layer1(e.maxpool(a1))
        a3 = e.layer2(a2)
        a4 = e.layer3(a3)
        return a1, a2, a3, a4, e.layer4(a4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Calcula o logit de fissura de cada pixel.

        Args:
            x: Imagens RGB em [0, 1], formato (N, 3, H, W).

        Returns:
            Logits no formato (N, 1, H, W), sem sigmoide.
        """
        a1, a2, a3, a4, x = self.caracteristicas(x)
        for bloco, atalho in zip(self.decoder, (a4, a3, a2, a1, None), strict=True):
            x = bloco(x, atalho)
        return self.cabeca(x)


CHAVES_CABECA_CLASSIFICACAO = frozenset({"fc.weight", "fc.bias"})


def carregar_pesos_encoder(
    modelo: UNetResNet18, caminho_pesos: Path, sha256_esperado: str
) -> None:
    """Põe no encoder os pesos de um arquivo da ResNet-18, com conferência.

    O hash do arquivo é conferido antes de qualquer leitura. O arquivo é lido
    com ``weights_only=True``, que recusa qualquer objeto além de tensores e
    tipos simples, em vez de executar o que estiver embutido nele. A cabeça de
    classificação (``fc.weight`` e ``fc.bias``) precisa estar no arquivo e é a
    única coisa retirada; o resto entra no encoder em modo estrito, que falha
    se sobrar ou faltar qualquer chave, ou se algum formato não bater.

    Args:
        modelo: A U-Net cujo encoder recebe os pesos; o decoder não muda.
        caminho_pesos: Arquivo ``.pth`` do torchvision em disco.
        sha256_esperado: Hash registrado no manifesto dos pesos.

    Raises:
        FileNotFoundError: Se o arquivo não existir.
        ValueError: Se o hash não conferir ou o arquivo não trouxer a cabeça
            de classificação.
        pickle.UnpicklingError: Se o arquivo tiver objetos além de tensores.
        RuntimeError: Se as chaves ou os formatos não corresponderem ao encoder.
    """
    obtido = sha256_do_arquivo(caminho_pesos)
    if obtido != sha256_esperado:
        raise ValueError(
            f"O hash dos pesos não confere: esperado {sha256_esperado[:12]}, "
            f"obtido {obtido[:12]}."
        )
    estado = torch.load(caminho_pesos, map_location="cpu", weights_only=True)
    if not CHAVES_CABECA_CLASSIFICACAO <= set(estado):
        raise ValueError(
            "O arquivo não traz a cabeça de classificação (fc.weight e fc.bias): "
            "não é o arquivo completo da ResNet-18 do torchvision."
        )
    sem_cabeca = {
        chave: valor
        for chave, valor in estado.items()
        if chave not in CHAVES_CABECA_CLASSIFICACAO
    }
    modelo.encoder.load_state_dict(sem_cabeca, strict=True)
