"""Sonda de passos de ponta a ponta, com a U-Net real em CPU (commit 10.3b).

Roda na job dl (marcador torch). Usa a ``FabricaSondaTorch`` real e o serviço
``sondar`` com tiles PNG de 64 px numa pasta temporária, corridas pequenas (1
passo de aquecimento, 3 medidos, retomada no passo 2) e uma foto de validação
de 128 × 128. Os pesos "ImageNet" são o arquivo falso do
``test_sessao_torch``. Em CPU não há precisão mista: a corrida "da GPU" é em
float32, e o que se testa é o caminho, os hashes e a retomada em memória.
"""

import dataclasses
import time
from pathlib import Path

import numpy as np
import pytest

from concrete_crack.config.regras import REGRAS
from test_servico_sonda import COM, CONFIG, VAZIOS

# Fixtures do test_sessao_torch: os pesos falsos e o estado do torch devolvido.
from test_sessao_torch import estado_do_torch, pesos  # noqa: F401

pytestmark = pytest.mark.torch

LADO = 64
CONFIG_CPU = dataclasses.replace(CONFIG, precisao_gpu="float32")


def gravar_tiles(pasta: Path) -> None:
    from concrete_crack.infrastructure.imagens import gravar_png
    from concrete_crack.infrastructure.tiles_treino_png import caminhos_do_tile

    gerador = np.random.default_rng(21)
    for id_tile in (*COM, *VAZIOS):
        foto, mascara = caminhos_do_tile(pasta, id_tile)
        gravar_png(foto, gerador.integers(0, 256, (LADO, LADO, 3), dtype=np.uint8))
        marcada = np.zeros((LADO, LADO), dtype=np.uint8)
        if id_tile in COM:
            marcada[np.arange(LADO), np.arange(LADO)] = 255
        gravar_png(mascara, marcada)


def fabrica(arquivo_pesos: tuple[Path, str]):
    from concrete_crack.infrastructure.sonda_torch import FabricaSondaTorch

    caminho, sha = arquivo_pesos
    return FabricaSondaTorch(
        REGRAS, REGRAS.seeds_treino[0], len(COM), "cpu", caminho, sha, lado=LADO
    )


def fotos():
    gerador = np.random.default_rng(22)
    imagem = gerador.integers(0, 256, (2 * LADO, 2 * LADO, 3), dtype=np.uint8)
    gabarito = np.zeros((2 * LADO, 2 * LADO), dtype=bool)
    gabarito[LADO, :] = True
    return [(imagem, gabarito)]


@pytest.fixture(scope="module")
def resultado(pesos, tmp_path_factory):  # noqa: F811
    import torch

    from concrete_crack.infrastructure.treino_torch import LeitorTilesPng
    from concrete_crack.services.sonda import sondar

    pasta = tmp_path_factory.mktemp("tiles")
    gravar_tiles(pasta)
    antes = (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cudnn.benchmark,
    )
    try:
        medido = sondar(
            fabrica(pesos),
            LeitorTilesPng(pasta),
            fotos(),
            CONFIG_CPU,
            COM,
            VAZIOS,
            time.perf_counter,
        )
    finally:
        torch.use_deterministic_algorithms(antes[0])
        torch.backends.cudnn.benchmark = antes[1]
    return medido


def test_r1_r2_e_r3_terminam_com_os_mesmos_pesos(resultado) -> None:
    c = resultado.corridas
    assert c["R1"].hash_pesos == c["R2"].hash_pesos == c["R3"].hash_pesos
    assert len(c["R1"].hash_pesos) == 64


def test_corridas_treinam_de_verdade(resultado, pesos, estado_do_torch) -> None:  # noqa: F811
    nova = fabrica(pesos).executor("float32", True)
    assert nova.hash_pesos() != resultado.corridas["R1"].hash_pesos


def test_tempos_medidos_e_validacao(resultado) -> None:
    for corrida in resultado.corridas.values():
        assert len(corrida.segundos_gpu) == 3
        assert min(corrida.segundos_leitura + corrida.segundos_gpu) >= 0
        assert corrida.pico_memoria_bytes == 0
        assert corrida.passos_nao_finitos == 0
    assert resultado.corridas["R4"].deterministico is False
    assert resultado.validacao.segundos_previsao > 0


def test_exportar_e_importar_reproduzem_rede_e_otimizador(
    pesos,  # noqa: F811
    estado_do_torch,  # noqa: F811
) -> None:
    import torch

    um = fabrica(pesos).executor("float32", True)
    imagens = np.zeros((2, 3, LADO, LADO), dtype=np.float32)
    mascaras = np.zeros((2, 1, LADO, LADO), dtype=np.float32)
    mascaras[:, :, LADO // 2, :] = 1.0
    um.treinar(imagens, mascaras, 0)
    outro = fabrica(pesos).executor("float32", True)
    outro.importar_estado(um.exportar_estado())
    assert outro.hash_pesos() == um.hash_pesos()
    estado_um = um.passo.otimizador.state_dict()["state"]
    estado_outro = outro.passo.otimizador.state_dict()["state"]
    assert all(
        torch.equal(estado_um[k]["exp_avg"], estado_outro[k]["exp_avg"])
        for k in estado_um
    )
    um.liberar()
    assert um.passo is None


def test_hash_ve_um_bit_o_nome_e_o_tipo() -> None:
    import torch

    from concrete_crack.infrastructure.sonda_torch import hash_dos_tensores

    base = {"a": torch.tensor([1.0, 2.0])}
    um_bit = torch.tensor([1.0, 2.0])
    um_bit.view(torch.int32)[0] ^= 1
    assert hash_dos_tensores(base) != hash_dos_tensores({"a": um_bit})
    assert hash_dos_tensores(base) != hash_dos_tensores({"b": base["a"]})
    assert hash_dos_tensores(base) != hash_dos_tensores(
        {"a": base["a"].to(torch.float64)}
    )
    contagem = {"n": torch.tensor(3)}
    meia = {"m": torch.ones(2, dtype=torch.bfloat16)}
    assert len(hash_dos_tensores(contagem)) == len(hash_dos_tensores(meia)) == 64


def test_memoria_sem_gpu_e_recusada() -> None:
    import torch

    from concrete_crack.infrastructure.sessao_torch import memoria_da_gpu

    if torch.cuda.is_available():
        pytest.skip("Esta máquina tem GPU.")
    with pytest.raises(RuntimeError, match="R21"):
        memoria_da_gpu()
