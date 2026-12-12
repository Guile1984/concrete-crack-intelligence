"""Testes da gravação conferida com recibo e das vagas alternadas (A77, item 2).

Sem torch: rodam na job core. Os conteúdos são bytes pequenos que dizem a
época que representam. As quedas são simuladas de duas formas: uma releitura
que não confere (a função de hash devolve um valor errado) e uma gravação
interrompida antes do recibo (o arquivo novo é gravado sem recibo novo).
"""

import hashlib
import json
from pathlib import Path

import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.infrastructure import gravacao_conferida as gc


def conteudo(epoca: int) -> bytes:
    return f"estado da época {epoca}".encode() * 100


def vagas(pasta: Path) -> list[Path]:
    return [pasta / f"last_{i}.pt" for i in range(1, REGRAS.copias_last + 1)]


def treinar_ate(pasta: Path, ultima: int) -> list[str]:
    """Grava o last das épocas 1 a ``ultima`` e devolve a vaga de cada uma."""
    escolhidas = []
    for epoca in range(1, ultima + 1):
        vaga = gc.escolher_vaga(vagas(pasta))
        gc.gravar_com_recibo(conteudo(epoca), vaga, epoca)
        escolhidas.append(vaga.name)
    return escolhidas


def epoca_de(caminho: Path) -> int | None:
    conferido = gc.ler_conferido(caminho)
    return None if conferido is None else conferido.recibo.epoca


def test_regras_tem_duas_copias_do_last() -> None:
    assert REGRAS.copias_last == 2


def test_gravacao_com_recibo_e_lida_de_volta(tmp_path: Path) -> None:
    destino = tmp_path / "last_1.pt"
    recibo = gc.gravar_com_recibo(conteudo(7), destino, 7)
    assert recibo.tamanho == len(conteudo(7))
    assert recibo.sha256 == hashlib.sha256(conteudo(7)).hexdigest()
    lido = gc.ler_conferido(destino)
    assert lido is not None
    assert lido.dados == conteudo(7)
    assert lido.recibo == recibo
    assert json.loads((tmp_path / "last_1.json").read_text())["epoca"] == 7
    assert not list(tmp_path.glob("*.parcial"))


def test_vagas_se_alternam_e_a_mais_nova_nunca_e_escolhida(tmp_path: Path) -> None:
    escolhidas = treinar_ate(tmp_path, 5)
    assert escolhidas == [
        "last_1.pt",
        "last_2.pt",
        "last_1.pt",
        "last_2.pt",
        "last_1.pt",
    ]
    assert epoca_de(tmp_path / "last_1.pt") == 5
    assert epoca_de(tmp_path / "last_2.pt") == 4
    assert gc.escolher_vaga(vagas(tmp_path)).name == "last_2.pt"
    mais_nova = gc.mais_recente(vagas(tmp_path))
    assert mais_nova is not None
    assert mais_nova.recibo.epoca == 5
    assert mais_nova.dados == conteudo(5)


def test_queda_a_releitura_do_parcial_falha_e_nada_muda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    treinar_ate(tmp_path, 4)
    monkeypatch.setattr(gc, "sha256_do_arquivo", lambda caminho: "0" * 64)
    with pytest.raises(OSError, match="não confere"):
        gc.gravar_com_recibo(conteudo(5), tmp_path / "last_1.pt", 5)
    assert epoca_de(tmp_path / "last_1.pt") == 3
    assert epoca_de(tmp_path / "last_2.pt") == 4
    assert not list(tmp_path.glob("*.parcial"))


def test_queda_b_arquivo_novo_sem_recibo_novo_invalida_a_vaga(tmp_path: Path) -> None:
    treinar_ate(tmp_path, 4)
    gc.gravar_conferido(conteudo(5), tmp_path / "last_1.pt")
    assert epoca_de(tmp_path / "last_1.pt") is None
    mais_nova = gc.mais_recente(vagas(tmp_path))
    assert mais_nova is not None
    assert mais_nova.caminho.name == "last_2.pt"
    assert mais_nova.recibo.epoca == 4
    assert gc.escolher_vaga(vagas(tmp_path)).name == "last_1.pt"


def test_queda_c_gravacao_completa_vale(tmp_path: Path) -> None:
    treinar_ate(tmp_path, 5)
    mais_nova = gc.mais_recente(vagas(tmp_path))
    assert mais_nova is not None
    assert mais_nova.recibo.epoca == 5


def test_queda_d_corrupcao_posterior_e_detectada_na_leitura(tmp_path: Path) -> None:
    treinar_ate(tmp_path, 5)
    arquivo = tmp_path / "last_1.pt"
    dados = bytearray(arquivo.read_bytes())
    dados[10] ^= 0xFF
    arquivo.write_bytes(bytes(dados))
    assert epoca_de(arquivo) is None
    mais_nova = gc.mais_recente(vagas(tmp_path))
    assert mais_nova is not None
    assert mais_nova.recibo.epoca == 4


@pytest.mark.parametrize("estrago", ["sem recibo", "recibo malformado", "sem arquivo"])
def test_arquivo_ou_recibo_faltando_ou_malformado_invalida(
    tmp_path: Path, estrago: str
) -> None:
    destino = tmp_path / "last_1.pt"
    gc.gravar_com_recibo(conteudo(1), destino, 1)
    if estrago == "sem recibo":
        (tmp_path / "last_1.json").unlink()
    elif estrago == "recibo malformado":
        (tmp_path / "last_1.json").write_text("{nada", encoding="utf-8")
    else:
        destino.unlink()
    assert gc.ler_conferido(destino) is None
    assert gc.mais_recente([destino]) is None


def test_apagar_remove_arquivo_recibo_e_sobras(tmp_path: Path) -> None:
    destino = tmp_path / "candidato_e07.pt"
    gc.gravar_com_recibo(conteudo(7), destino, 7)
    (tmp_path / "candidato_e07.pt.parcial").write_bytes(b"sobra")
    gc.apagar_com_recibo(destino)
    assert not list(tmp_path.iterdir())
    gc.apagar_com_recibo(destino)


def test_sem_vagas_e_recusado() -> None:
    with pytest.raises(ValueError, match="pelo menos uma vaga"):
        gc.escolher_vaga([])
