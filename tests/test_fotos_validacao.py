"""Testes das fotos de validação preparadas e conferidas (A34, A41, A52, A77).

Sem torch: rodam na job core. As fotos de teste são PNG pequenos gravados numa
pasta temporária; uma delas tem a etiqueta EXIF de orientação 6 (girar 90° no
sentido horário para exibir). Os hashes esperados são calculados no próprio
teste, com o NumPy, sem as funções de preparação.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.pixels import hash_pixels
from concrete_crack.infrastructure.fotos_validacao import (
    FotosValidacaoBrutas,
    FotoValidacao,
    preparar_foto_validacao,
)

LIMIAR = REGRAS.limiar_binarizacao


def gravar(pasta: Path, nome: str, orientacao: int | None) -> FotoValidacao:
    """Grava uma foto 2 × 3 e a máscara dela; devolve o item com os hashes certos."""
    armazenada = (np.arange(18, dtype=np.uint8) * 10).reshape(2, 3, 3)
    imagem = Image.fromarray(armazenada)
    if orientacao is None:
        imagem.save(pasta / f"{nome}.png")
    else:
        exif = Image.Exif()
        exif[0x0112] = orientacao
        imagem.save(pasta / f"{nome}.png", exif=exif)
    forma = (3, 2) if orientacao == 6 else (2, 3)
    mascara = np.zeros(forma, dtype=np.uint8)
    mascara[0, 0] = 255
    Image.fromarray(mascara).save(pasta / f"{nome}_mascara.png")
    exibida = np.rot90(armazenada, -1) if orientacao == 6 else armazenada
    return FotoValidacao(
        foto=pasta / f"{nome}.png",
        mascara=pasta / f"{nome}_mascara.png",
        sha256_foto=hash_pixels(exibida),
        sha256_mascara=hash_pixels(mascara),
    )


def test_foto_sem_exif_volta_como_gravada(tmp_path: Path) -> None:
    item = gravar(tmp_path, "a", None)
    foto, gabarito = preparar_foto_validacao(item, LIMIAR)
    assert foto.shape == (2, 3, 3)
    assert gabarito.dtype == np.bool_
    assert gabarito.sum() == 1 and gabarito[0, 0]


def test_foto_com_exif_6_volta_girada_e_alinhada_a_mascara(tmp_path: Path) -> None:
    item = gravar(tmp_path, "b", 6)
    foto, gabarito = preparar_foto_validacao(item, LIMIAR)
    assert foto.shape == (3, 2, 3)
    assert gabarito.shape == (3, 2)


@pytest.mark.parametrize("campo", ["sha256_foto", "sha256_mascara"])
def test_hash_que_nao_confere_e_recusado(tmp_path: Path, campo: str) -> None:
    item = gravar(tmp_path, "c", None)
    errado = dataclasses.replace(item, **{campo: "0" * 64})
    with pytest.raises(ValueError, match="não confere com o manifesto"):
        preparar_foto_validacao(errado, LIMIAR)


def test_fotos_saem_uma_por_vez_na_ordem_da_lista(tmp_path: Path) -> None:
    itens = [gravar(tmp_path, "b", 6), gravar(tmp_path, "a", None)]
    formatos = [foto.shape for foto, _ in FotosValidacaoBrutas(itens, LIMIAR)]
    assert formatos == [(3, 2, 3), (2, 3, 3)]


def test_percorrer_de_novo_le_de_novo(tmp_path: Path) -> None:
    fotos = FotosValidacaoBrutas([gravar(tmp_path, "a", None)], LIMIAR)
    assert len(list(fotos)) == len(list(fotos)) == 1


def test_lista_vazia_e_recusada() -> None:
    with pytest.raises(ValueError, match="pelo menos uma foto"):
        FotosValidacaoBrutas([], LIMIAR)


def test_arquivo_faltando_e_recusado(tmp_path: Path) -> None:
    item = gravar(tmp_path, "a", None)
    item.foto.unlink()
    with pytest.raises(FileNotFoundError):
        preparar_foto_validacao(item, LIMIAR)
