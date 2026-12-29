"""Testes da leitura do commit com a recusa de pasta suja (A77, decisão 2).

Cada teste cria um repositório Git de verdade numa pasta temporária, com um
commit; não precisam de torch e rodam na job core. O nome, o e-mail e a
assinatura do autor são passados no próprio comando, para não depender da
configuração do Git de quem roda.
"""

import subprocess
from pathlib import Path

import pytest

from concrete_crack.infrastructure.commit_git import (
    arvore_do_codigo,
    commit_atual,
    commit_do_codigo,
)

AUTOR = (
    "-c",
    "user.name=Teste",
    "-c",
    "user.email=teste@exemplo.com",
    "-c",
    "commit.gpgsign=false",
)


def git(raiz: Path, *argumentos: str) -> str:
    resultado = subprocess.run(
        ["git", "-C", str(raiz), *AUTOR, *argumentos],
        capture_output=True,
        text=True,
        check=True,
    )
    return resultado.stdout.strip()


@pytest.fixture
def repositorio(tmp_path: Path) -> Path:
    """Repositório com um arquivo rastreado e um .gitignore, num commit só."""
    git(tmp_path, "init", "-q")
    (tmp_path / "codigo.py").write_text("x = 1\n", encoding="utf-8", newline="\n")
    (tmp_path / ".gitignore").write_text("dados/\n", encoding="utf-8", newline="\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "inicio")
    return tmp_path


def test_pasta_limpa_devolve_o_hash_do_head(repositorio: Path) -> None:
    commit = commit_atual(repositorio)
    assert commit == git(repositorio, "rev-parse", "HEAD")
    assert len(commit) == 40


def test_arquivo_rastreado_alterado_e_recusado(repositorio: Path) -> None:
    (repositorio / "codigo.py").write_text("x = 2\n", encoding="utf-8", newline="\n")
    with pytest.raises(RuntimeError, match="codigo.py"):
        commit_atual(repositorio)


def test_mudanca_so_no_indice_e_recusada(repositorio: Path) -> None:
    (repositorio / "codigo.py").write_text("x = 3\n", encoding="utf-8", newline="\n")
    git(repositorio, "add", "codigo.py")
    with pytest.raises(RuntimeError, match="mudanças fora do commit"):
        commit_atual(repositorio)


def test_arquivo_novo_nao_ignorado_e_recusado(repositorio: Path) -> None:
    (repositorio / "novo.py").write_text("y = 1\n", encoding="utf-8", newline="\n")
    with pytest.raises(RuntimeError, match="novo.py"):
        commit_atual(repositorio)


def test_arquivo_ignorado_nao_conta(repositorio: Path) -> None:
    (repositorio / "dados").mkdir()
    (repositorio / "dados" / "foto.png").write_bytes(b"\x89PNG")
    assert commit_atual(repositorio) == git(repositorio, "rev-parse", "HEAD")


def test_mensagem_lista_no_maximo_cinco_mudancas(repositorio: Path) -> None:
    for i in range(7):
        (repositorio / f"n{i}.py").write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match="e mais 2"):
        commit_atual(repositorio)


def test_pasta_que_nao_existe_e_recusada(tmp_path: Path) -> None:
    """Uma pasta sem repositório não serve: a pasta temporária fica dentro do
    projeto (``--basetemp``), e o Git subiria até o repositório do projeto."""
    with pytest.raises(RuntimeError, match="falhou"):
        commit_atual(tmp_path / "nao_existe")


def test_commit_do_codigo_aceita_mudanca_fora_de_src(repositorio: Path) -> None:
    """Um NOTES.md por commitar não muda o código que roda (A90)."""
    (repositorio / "NOTES.md").write_text("nota\n", encoding="utf-8")
    assert commit_do_codigo(repositorio) == git(repositorio, "rev-parse", "HEAD")
    with pytest.raises(RuntimeError, match="NOTES.md"):
        commit_atual(repositorio)


def test_commit_do_codigo_recusa_mudanca_em_src(repositorio: Path) -> None:
    (repositorio / "src").mkdir()
    (repositorio / "src" / "novo.py").write_text("y = 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="src/.*antes de escolher"):
        commit_do_codigo(repositorio)


def commit_com_src(repositorio: Path, texto: str) -> None:
    (repositorio / "src").mkdir(exist_ok=True)
    (repositorio / "src" / "medida.py").write_text(texto, "utf-8", newline="\n")
    git(repositorio, "add", ".")
    git(repositorio, "commit", "-q", "-m", "src")


def test_arvore_so_muda_com_o_conteudo_de_src(repositorio: Path) -> None:
    commit_com_src(repositorio, "y = 1\n")
    antes, commit = arvore_do_codigo(repositorio), commit_do_codigo(repositorio)
    assert len(antes) == 40
    (repositorio / "NOTES.md").write_text("nota\n", encoding="utf-8")
    git(repositorio, "add", ".")
    git(repositorio, "commit", "-q", "-m", "nota")
    assert commit_do_codigo(repositorio) != commit
    assert arvore_do_codigo(repositorio) == antes
    commit_com_src(repositorio, "y = 2\n")
    assert arvore_do_codigo(repositorio) != antes
    commit_com_src(repositorio, "y = 1\n")
    assert arvore_do_codigo(repositorio) == antes


def test_arvore_recusa_src_por_commitar_ou_ausente(repositorio: Path) -> None:
    with pytest.raises(RuntimeError, match="HEAD:src falhou"):
        arvore_do_codigo(repositorio)
    commit_com_src(repositorio, "y = 1\n")
    (repositorio / "src" / "medida.py").write_text("y = 3\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="medida.py.*antes de escolher"):
        arvore_do_codigo(repositorio)
