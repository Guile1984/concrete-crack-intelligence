"""Testes da sessão de julgamento por categorias, sem console (A84c).

Rodam na job core. A entrada é uma fila de respostas; a saída, uma lista de
linhas; o visualizador e a gravação são anotados, para provar que cada
resposta é gravada na hora e que a tela nunca mostra o nome da foto.
"""

from pathlib import Path

import pytest

from concrete_crack.domain.registro_categorias import (
    OUTRO,
    SEM_ERRO_RELEVANTE,
    RegistroCategorias,
)
from concrete_crack.presentation.sessao_categorias import (
    AmbienteCategorias,
    interpretar,
    rodar_sessao_categorias,
    rubrica,
)

VALIDAS = ("fina", "junta", SEM_ERRO_RELEVANTE, OUTRO)
ORDEM = ("rgb/217.jpg", "rgb/001.jpg")


class Console:
    def __init__(self, respostas: list[str]) -> None:
        self.respostas = list(respostas)
        self.saida: list[str] = []
        self.abertas: list[Path] = []
        self.gravados: list[RegistroCategorias] = []

    def ler(self, pergunta: str) -> str:
        if not self.respostas:
            raise EOFError
        return self.respostas.pop(0)

    def ambiente(self) -> AmbienteCategorias:
        return AmbienteCategorias(
            ler=self.ler,
            escrever=self.saida.append,
            abrir=self.abertas.append,
            agora=lambda: "2026-12-21T18:00:00-03:00",
            gravar=self.gravados.append,
        )


def sessao(respostas: list[str], registro=None) -> tuple[RegistroCategorias, Console]:
    console = Console(respostas)
    inicial = registro or RegistroCategorias("a" * 64, VALIDAS, ORDEM)
    final = rodar_sessao_categorias(
        inicial, lambda p: Path(f"cego/{p:02d}.jpg"), "RUBRICA", console.ambiente()
    )
    return final, console


def test_interpretar_numeros() -> None:
    assert interpretar("2 1", VALIDAS) == ("junta", "fina")
    with pytest.raises(ValueError, match="Número inválido: 5"):
        interpretar("5", VALIDAS)
    with pytest.raises(ValueError, match="pelo menos um"):
        interpretar("  ", VALIDAS)


def test_sessao_completa_grava_cada_resposta() -> None:
    final, console = sessao(["1 2", "", "3", "ok"])
    assert final.completo
    assert final.categorias_de("rgb/217.jpg") == ("fina", "junta")
    assert final.categorias_de("rgb/001.jpg") == (SEM_ERRO_RELEVANTE,)
    assert final.julgamentos[1].observacao == "ok"
    assert len(console.gravados) == 2
    assert console.abertas == [Path("cego/01.jpg"), Path("cego/02.jpg")]


def test_tela_nao_mostra_o_nome_da_foto() -> None:
    _, console = sessao(["1", "", "3", ""])
    texto = "\n".join(console.saida)
    assert "Painel 1 de 2" in texto and "Painel 2 de 2" in texto
    assert "rgb/" not in texto


def test_resposta_invalida_pergunta_de_novo() -> None:
    final, console = sessao(["9", "3 1", "1", "", "3", ""])
    assert "Número inválido: 9. Use de 1 a 4." in console.saida
    assert any("não se combina" in linha for linha in console.saida)
    assert final.categorias_de("rgb/217.jpg") == ("fina",)


def test_outro_exige_observacao() -> None:
    final, console = sessao(["4", "", "reflexo", "3", ""])
    assert any("obrigatória" in linha for linha in console.saida)
    assert final.julgamentos[0].observacao == "reflexo"


def test_sair_no_meio_e_retomar() -> None:
    parcial, _ = sessao(["1", "", "s"])
    assert parcial.pendentes == ("rgb/001.jpg",)
    final, console = sessao(["2", ""], parcial)
    assert final.completo
    assert console.abertas == [Path("cego/02.jpg")]


def test_registro_completo_nao_pergunta_nada() -> None:
    final, _ = sessao(["1", "", "1", ""])
    _, console = sessao([], final)
    assert console.saida == ["Todas as fotos já foram julgadas."]


def test_rubrica_numera_as_categorias_na_ordem() -> None:
    texto = rubrica(("fina",), ("junta",), ("larga",), (SEM_ERRO_RELEVANTE, OUTRO))
    assert "   1. fina" in texto and "   2. junta" in texto
    assert "   3. larga" in texto and "   5. outro" in texto
