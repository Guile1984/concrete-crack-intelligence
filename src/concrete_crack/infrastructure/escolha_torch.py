"""Os segmentadores dos candidatos na CPU, para a escolha final (passo 11c).

Implementa o port ``FabricaSegmentadores``. Cada candidato é lido conferido
pelo recibo (A77, item 2), posto numa U-Net nova e comparado com o candidato
que o registro diz que ele é: a época, o Dice e o limiar gravados no arquivo
têm de ser os mesmos. A previsão é em float32, sem autocast, porque roda na
CPU, e com a sobreposição de 50% da previsão (``sobreposicao_previsao``,
A79, regra 3), não com a sobreposição 0 da validação de cada época. Na escala
reduzida, a U-Net vai dentro do ``SegmentadorReduzido`` (A106).
"""

from ..config.regras import RegrasPreRegistradas, lado_do_tile
from ..domain.candidatos import Candidato
from ..ports.segmentador import Segmentador
from .checkpoints import GuardaCheckpoints
from .gravacao_conferida import ler_conferido
from .segmentador_reduzido import SegmentadorReduzido
from .segmentador_unet import SegmentadorUNet
from .unet import UNetResNet18

PRECISAO_CPU = "float32"


class FabricaCandidatosTorch:
    """Monta, na CPU, o segmentador de cada candidato de um treino."""

    def __init__(
        self,
        guarda: GuardaCheckpoints,
        regras: RegrasPreRegistradas,
        lado: int | None = None,
        escala: int = 1,
    ) -> None:
        """Guarda onde estão os candidatos e as regras da rede.

        Args:
            guarda: Os checkpoints do treino, já baixados do Drive.
            regras: ``REGRAS``.
            lado: Lado dos tiles; None usa o da escala (os testes usam fotos
                pequenas).
            escala: O fator de redução com que a rede treinou; 1 é a nativa.
        """
        self.guarda = guarda
        self.regras = regras
        self.lado = lado_do_tile(regras, escala) if lado is None else lado
        self.escala = escala

    def sha256(self, epoca: int) -> str:
        """O SHA-256 do arquivo de um candidato, conferido contra o recibo.

        Raises:
            FileNotFoundError: Se o candidato faltar ou não conferir.
        """
        conferido = ler_conferido(self.guarda.caminho_candidato(epoca))
        if conferido is None:
            raise FileNotFoundError(
                f"O candidato da época {epoca} falta ou não confere com o recibo."
            )
        return conferido.recibo.sha256

    def segmentador(self, candidato: Candidato) -> Segmentador:
        """A U-Net com os pesos do candidato, pronta para prever na CPU.

        O mapa sai sempre na resolução nativa.

        Raises:
            FileNotFoundError: Se o candidato faltar ou não conferir.
            ValueError: Se o arquivo for de outro candidato.
        """
        r = self.regras
        modelo = UNetResNet18(
            r.canais_decoder_unet,
            r.modo_subida_unet,
            r.media_normalizacao,
            r.desvio_normalizacao,
            r.estatisticas_bn_encoder,
        )
        guardado = self.guarda.carregar_candidato(candidato.epoca, modelo)
        if guardado != candidato:
            raise ValueError(
                f"O arquivo do candidato da época {candidato.epoca} guarda "
                f"{guardado}, e o registro diz {candidato}."
            )
        modelo.eval()
        unet = SegmentadorUNet(
            modelo,
            lado=self.lado,
            sobreposicao=r.sobreposicao_previsao,
            fracao_sigma=r.sigma_peso_tile,
            peso_minimo=r.peso_minimo_tile,
            precisao=PRECISAO_CPU,
            tamanho_lote=r.tamanho_lote,
        )
        return unet if self.escala == 1 else SegmentadorReduzido(unet, self.escala)
