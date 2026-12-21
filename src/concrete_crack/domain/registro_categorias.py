"""Registro do julgamento por categorias da análise de erros (A84, A84c).

O molde é o registro dos vereditos da Sprint 1: imutável, preso à seleção pelo
SHA-256 do arquivo dela, uma resposta por foto, e mudar uma resposta exige uma
correção com motivo, que guarda a anterior. A diferença é a resposta: um
conjunto de categorias, das válidas, em vez de um veredito. "Sem erro
relevante" não se combina com outra categoria, e "outro" exige observação.
As horas vêm de fora, para o domínio continuar puro.
"""

from dataclasses import dataclass, replace

from .registro_vereditos import PADRAO_SHA256, _validar_hora

SEM_ERRO_RELEVANTE = "sem erro relevante"
OUTRO = "outro"


def conferir_resposta(
    categorias: tuple[str, ...], observacao: str, validas: tuple[str, ...]
) -> None:
    """Recusa uma resposta inválida, antes de ela entrar no registro.

    Raises:
        ValueError: Se a resposta for vazia, repetir ou inventar categoria,
            combinar "sem erro relevante" com outra, ou usar "outro" sem
            observação.
    """
    if not categorias:
        raise ValueError("Escolha pelo menos uma categoria.")
    if len(set(categorias)) != len(categorias):
        raise ValueError("Uma categoria não pode se repetir na mesma resposta.")
    invalidas = [c for c in categorias if c not in validas]
    if invalidas:
        raise ValueError(f"Categorias fora da lista: {', '.join(invalidas)}.")
    if SEM_ERRO_RELEVANTE in categorias and len(categorias) > 1:
        raise ValueError(f'"{SEM_ERRO_RELEVANTE}" não se combina com outra categoria.')
    if OUTRO in categorias and not observacao.strip():
        raise ValueError(f'"{OUTRO}" exige uma observação.')


def na_ordem(categorias: tuple[str, ...], validas: tuple[str, ...]) -> tuple[str, ...]:
    """As categorias na ordem da lista válida, para comparar respostas."""
    return tuple(c for c in validas if c in categorias)


@dataclass(frozen=True, slots=True)
class JulgamentoFoto:
    """A resposta vigente sobre uma foto.

    Attributes:
        foto: A foto (por exemplo ``rgb/217.jpg``).
        categorias: As categorias vigentes, na ordem da lista válida.
        registrado_em: Hora ISO 8601 com fuso da primeira resposta.
        observacao: Comentário do Gui, possivelmente vazio.
    """

    foto: str
    categorias: tuple[str, ...]
    registrado_em: str
    observacao: str = ""

    def __post_init__(self) -> None:
        """Recusa horas inválidas."""
        _validar_hora(self.registrado_em)


@dataclass(frozen=True, slots=True)
class CorrecaoFoto:
    """Mudança de uma resposta já dada.

    Attributes:
        foto: A foto corrigida.
        de: As categorias anteriores.
        para: As categorias novas.
        motivo: Por que mudou; não pode ser vazio.
        registrado_em: Hora ISO 8601 com fuso da correção.
    """

    foto: str
    de: tuple[str, ...]
    para: tuple[str, ...]
    motivo: str
    registrado_em: str

    def __post_init__(self) -> None:
        """Recusa motivo vazio, resposta igual e hora inválida."""
        if not self.motivo.strip():
            raise ValueError("A correção precisa de um motivo.")
        if self.de == self.para:
            raise ValueError("A correção precisa mudar as categorias.")
        _validar_hora(self.registrado_em)


@dataclass(frozen=True, slots=True)
class RegistroCategorias:
    """As respostas sobre as fotos da seleção, na ordem cega do julgamento.

    Attributes:
        sha256_selecao: SHA-256 do arquivo da seleção; prende o registro a ela.
        categorias_validas: As categorias aceitas, na ordem da rubrica.
        ordem: As fotos na ordem cega do julgamento, sem repetição.
        julgamentos: As respostas, na ordem em que foram dadas.
        correcoes: As mudanças de resposta, na ordem em que ocorreram.
    """

    sha256_selecao: str
    categorias_validas: tuple[str, ...]
    ordem: tuple[str, ...]
    julgamentos: tuple[JulgamentoFoto, ...] = ()
    correcoes: tuple[CorrecaoFoto, ...] = ()

    def __post_init__(self) -> None:
        """Recusa registros incoerentes."""
        if not PADRAO_SHA256.fullmatch(self.sha256_selecao):
            raise ValueError("sha256_selecao deve ter 64 hexadecimais minúsculos.")
        validas = self.categorias_validas
        if SEM_ERRO_RELEVANTE not in validas or OUTRO not in validas:
            raise ValueError("A lista deve ter as categorias de controle.")
        if len(set(validas)) != len(validas):
            raise ValueError("As categorias válidas não podem se repetir.")
        if not self.ordem or len(set(self.ordem)) != len(self.ordem):
            raise ValueError("A ordem deve ter fotos, sem repetição.")
        julgadas = [j.foto for j in self.julgamentos]
        if len(set(julgadas)) != len(julgadas):
            raise ValueError("Há foto julgada mais de uma vez.")
        if not set(julgadas) <= set(self.ordem):
            raise ValueError("Há foto julgada que não está na seleção.")
        if not {c.foto for c in self.correcoes} <= set(julgadas):
            raise ValueError("Há correção de foto que não foi julgada.")
        for j in self.julgamentos:
            conferir_resposta(j.categorias, j.observacao, validas)
            if j.categorias != na_ordem(j.categorias, validas):
                raise ValueError("As categorias devem estar na ordem da lista.")

    @property
    def pendentes(self) -> tuple[str, ...]:
        """Fotos ainda não julgadas, na ordem cega."""
        julgadas = {j.foto for j in self.julgamentos}
        return tuple(f for f in self.ordem if f not in julgadas)

    @property
    def proxima(self) -> str | None:
        """A próxima foto a julgar, ou None se todas foram julgadas."""
        pendentes = self.pendentes
        return pendentes[0] if pendentes else None

    @property
    def completo(self) -> bool:
        """Verdadeiro quando todas as fotos foram julgadas."""
        return not self.pendentes

    def categorias_de(self, foto: str) -> tuple[str, ...]:
        """As categorias vigentes de uma foto julgada.

        Raises:
            KeyError: Se a foto não tiver sido julgada.
        """
        for j in self.julgamentos:
            if j.foto == foto:
                return j.categorias
        raise KeyError(f"A foto {foto} ainda não foi julgada.")

    def julgar(
        self,
        foto: str,
        categorias: tuple[str, ...],
        registrado_em: str,
        observacao: str = "",
    ) -> "RegistroCategorias":
        """Registra a resposta de uma foto ainda não julgada.

        Raises:
            ValueError: Se a foto não estiver na seleção, já tiver resposta,
                ou a resposta for inválida.
        """
        if foto not in self.ordem:
            raise ValueError(f"A foto {foto} não está na seleção.")
        if foto not in self.pendentes:
            raise ValueError(f"A foto {foto} já foi julgada; use uma correção.")
        conferir_resposta(categorias, observacao, self.categorias_validas)
        julgamento = JulgamentoFoto(
            foto,
            na_ordem(categorias, self.categorias_validas),
            registrado_em,
            observacao,
        )
        return replace(self, julgamentos=(*self.julgamentos, julgamento))

    def corrigir(
        self,
        foto: str,
        categorias: tuple[str, ...],
        motivo: str,
        registrado_em: str,
        observacao: str | None = None,
    ) -> "RegistroCategorias":
        """Muda a resposta de uma foto já julgada, guardando a anterior.

        Args:
            foto: A foto já julgada.
            categorias: As categorias novas.
            motivo: Por que mudou; não pode ser vazio.
            registrado_em: Hora ISO 8601 com fuso da correção.
            observacao: Nova observação; None mantém a atual.

        Raises:
            ValueError: Se a foto não tiver sido julgada, a resposta for
                inválida ou igual à atual, ou o motivo for vazio.
        """
        atual = next((j for j in self.julgamentos if j.foto == foto), None)
        if atual is None:
            raise ValueError(f"A foto {foto} ainda não foi julgada.")
        nova_observacao = atual.observacao if observacao is None else observacao
        conferir_resposta(categorias, nova_observacao, self.categorias_validas)
        para = na_ordem(categorias, self.categorias_validas)
        correcao = CorrecaoFoto(foto, atual.categorias, para, motivo, registrado_em)
        julgamentos = tuple(
            replace(j, categorias=para, observacao=nova_observacao)
            if j.foto == foto
            else j
            for j in self.julgamentos
        )
        return replace(
            self, julgamentos=julgamentos, correcoes=(*self.correcoes, correcao)
        )
