"""Programação da taxa de aprendizado, conforme a A74 e a A75.

Funções puras, sem torch. Dão, para cada passo do treino, o fator que
multiplica o η máximo de cada grupo de parâmetros; o serviço de treino
multiplica o fator do decoder por ``taxa_aprendizado`` e o do encoder por
``taxa_aprendizado`` × ``fracao_taxa_encoder``.

- Decoder e cabeça: aquecimento linear de 0 ao máximo nas primeiras épocas,
  depois cosseno até 0, atualizado a cada passo (A74).
- Encoder: 0 nas épocas congeladas, que ainda aquecem as médias do Adam dele
  (congelamento pela taxa); depois a mesma curva do decoder multiplicada por
  uma rampa linear própria, de 0 a 1, nas épocas de aquecimento do encoder; e
  daí em diante igual ao decoder (A75).
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ProgramacaoTaxa:
    """A programação da taxa de um treino.

    Attributes:
        passos_por_epoca: Passos do otimizador em cada época (lotes da época).
        n_epocas: Épocas do treino.
        epocas_aquecimento: Épocas do aquecimento linear do decoder.
        epocas_encoder_congelado: Épocas iniciais com o η do encoder em 0.
        epocas_aquecimento_encoder: Épocas da rampa própria do encoder, logo
            depois do congelamento.
    """

    passos_por_epoca: int
    n_epocas: int
    epocas_aquecimento: int
    epocas_encoder_congelado: int
    epocas_aquecimento_encoder: int

    def __post_init__(self) -> None:
        """Recusa uma programação sem passos ou sem épocas de cosseno."""
        if self.passos_por_epoca < 1 or self.n_epocas < 1:
            raise ValueError("A programação precisa de passos e de épocas.")
        if not 0 <= self.epocas_aquecimento < self.n_epocas:
            raise ValueError(
                "O aquecimento deve ter de 0 a menos que o número de épocas."
            )
        encoder = (self.epocas_encoder_congelado, self.epocas_aquecimento_encoder)
        if min(encoder) < 0 or sum(encoder) >= self.n_epocas:
            raise ValueError(
                "O congelamento e o aquecimento do encoder devem ser >= 0 e "
                "somar menos que o número de épocas."
            )

    @property
    def total_passos(self) -> int:
        """Passos do treino inteiro."""
        return self.passos_por_epoca * self.n_epocas

    def _conferir(self, passo: int) -> None:
        """Recusa um passo fora do treino."""
        if not 0 <= passo < self.total_passos:
            raise ValueError(f"O passo deve estar de 0 a {self.total_passos - 1}.")

    def fator_decoder(self, passo: int) -> float:
        """Fator do η do decoder e da cabeça no passo, de 0 a 1.

        Args:
            passo: Índice do passo do otimizador, a partir de 0.

        Returns:
            (passo + 1) / passos de aquecimento durante o aquecimento; depois,
            (1 + cos(π · p)) / 2, com p a fração percorrida do cosseno.

        Raises:
            ValueError: Se o passo estiver fora do treino.
        """
        self._conferir(passo)
        aquecimento = self.epocas_aquecimento * self.passos_por_epoca
        if passo < aquecimento:
            return (passo + 1) / aquecimento
        fracao = (passo - aquecimento) / (self.total_passos - aquecimento)
        return (1 + math.cos(math.pi * fracao)) / 2

    def fator_encoder(self, passo: int) -> float:
        """Fator do η do encoder no passo, de 0 a 1.

        Args:
            passo: Índice do passo do otimizador, a partir de 0.

        Returns:
            0 nas épocas congeladas; o fator do decoder vezes a rampa
            (passo − início + 1) / passos da rampa nas épocas de aquecimento
            do encoder; e o fator do decoder daí em diante.

        Raises:
            ValueError: Se o passo estiver fora do treino.
        """
        decoder = self.fator_decoder(passo)
        congelado = self.epocas_encoder_congelado * self.passos_por_epoca
        if passo < congelado:
            return 0.0
        rampa = self.epocas_aquecimento_encoder * self.passos_por_epoca
        if passo < congelado + rampa:
            return decoder * ((passo - congelado + 1) / rampa)
        return decoder
