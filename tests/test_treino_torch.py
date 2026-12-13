"""Treino minúsculo de ponta a ponta, com a U-Net real em CPU (commit 9.6).

Roda na job dl (marcador torch). Usa a configuração do ``test_servico_treino``
(3 épocas, lotes de 2, 2 lotes por época) com os adaptadores reais: tiles PNG
de 64 px numa pasta temporária, ``SegmentadorUNet`` sem sobreposição numa foto
de validação de 128 × 128, ``GuardaCheckpoints`` e registro JSON em disco. A
execução que cai no meio da época 3 e é retomada com objetos novos tem de
terminar idêntica à que não caiu: pesos, registro e candidatos.
"""

from pathlib import Path

import numpy as np
import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.identidade_execucao import IdentidadeExecucao
from concrete_crack.domain.programacao_taxa import ProgramacaoTaxa
from test_servico_treino import (
    AMBIENTE,
    COM,
    N_EPOCAS,
    PASSOS_POR_EPOCA,
    VAZIOS,
    configuracao,
    registro_planejado,
)

pytestmark = pytest.mark.torch

LADO = 64
ARQUIVO_REGISTRO = "teste_servico.json"


def gravar_tiles(pasta: Path) -> None:
    from concrete_crack.infrastructure.imagens import gravar_png
    from concrete_crack.infrastructure.tiles_treino_png import caminhos_do_tile

    gerador = np.random.default_rng(11)
    for id_tile in (*COM, *VAZIOS):
        foto, mascara = caminhos_do_tile(pasta, id_tile)
        gravar_png(foto, gerador.integers(0, 256, (LADO, LADO, 3), dtype=np.uint8))
        marcada = np.zeros((LADO, LADO), dtype=np.uint8)
        if id_tile in COM:
            marcada[np.arange(LADO), np.arange(LADO)] = 255
        gravar_png(mascara, marcada)


def fotos_validacao() -> list:
    gerador = np.random.default_rng(12)
    imagem = gerador.integers(0, 256, (2 * LADO, 2 * LADO, 3), dtype=np.uint8)
    gabarito = np.zeros((2 * LADO, 2 * LADO), dtype=bool)
    gabarito[LADO, :] = True
    return [(imagem, gabarito)]


def montar(pasta: Path, cair_no_passo: int | None = None):
    """Objetos novos de uma sessão, todos lendo e gravando em ``pasta``."""
    from concrete_crack.infrastructure.checkpoints import GuardaCheckpoints
    from concrete_crack.infrastructure.passo_treino import (
        PassoTreino,
        criar_otimizador,
        criar_unet_inicial,
    )
    from concrete_crack.infrastructure.perda import PerdaBceDice
    from concrete_crack.infrastructure.segmentador_unet import SegmentadorUNet
    from concrete_crack.infrastructure.treino_torch import (
        ArmazemTorch,
        ExecutorTorch,
        GravadorRegistroJson,
        LeitorTilesPng,
    )
    from concrete_crack.services.treino import PortasTreino

    plano = registro_planejado().plano
    modelo = criar_unet_inicial(
        plano.seed,
        dict(REGRAS.propositos_semente)["pesos_iniciais"],
        REGRAS.canais_decoder_unet,
        REGRAS.modo_subida_unet,
        REGRAS.media_normalizacao,
        REGRAS.desvio_normalizacao,
        REGRAS.estatisticas_bn_encoder,
    )
    passo = PassoTreino(
        modelo,
        criar_otimizador(
            modelo, REGRAS.betas_adam, REGRAS.epsilon_adam, REGRAS.decaimento_pesos
        ),
        PerdaBceDice(
            REGRAS.peso_bce,
            REGRAS.peso_dice,
            REGRAS.epsilon_dice,
            REGRAS.peso_positivo_bce,
        ),
        ProgramacaoTaxa(PASSOS_POR_EPOCA, N_EPOCAS, 1, 1, 1),
        REGRAS.taxa_aprendizado,
        REGRAS.fracao_taxa_encoder,
        "float32",
        None,
    )

    class ExecutorQueCai(ExecutorTorch):
        def treinar(self, imagens, mascaras, numero):
            if numero == cair_no_passo:
                raise RuntimeError("queda simulada do Colab")
            return super().treinar(imagens, mascaras, numero)

    portas = PortasTreino(
        executor=ExecutorQueCai(passo),
        leitor=LeitorTilesPng(pasta / "tiles"),
        segmentador=SegmentadorUNet(
            modelo,
            lado=LADO,
            sobreposicao=REGRAS.sobreposicao_validacao_epoca,
            fracao_sigma=REGRAS.sigma_peso_tile,
            peso_minimo=REGRAS.peso_minimo_tile,
            precisao="float32",
            tamanho_lote=2,
        ),
        fotos=fotos_validacao(),
        armazem=ArmazemTorch(
            GuardaCheckpoints(pasta / "checkpoints", REGRAS.copias_last),
            passo,
            IdentidadeExecucao("a" * 40, plano.hash_regras),
            plano.seed,
        ),
        gravador=GravadorRegistroJson(pasta / ARQUIVO_REGISTRO),
        relogio=lambda: 0.0,
        agora=lambda: "2026-12-13T17:00:00-03:00",
    )
    return modelo, portas


def sessao(pasta: Path, registro, cair_no_passo: int | None = None):
    from concrete_crack.services.treino import treinar

    modelo, portas = montar(pasta, cair_no_passo)
    resultado = treinar(registro, AMBIENTE, configuracao(), COM, VAZIOS, portas)
    return modelo, resultado


def mesmos_tensores(a, b) -> bool:
    import torch

    estado_a, estado_b = a.state_dict(), b.state_dict()
    return set(estado_a) == set(estado_b) and all(
        torch.equal(estado_a[k], estado_b[k]) for k in estado_a
    )


def ultimo_last(pasta: Path):
    """O ponto de retomada do last mais novo da pasta, lido com objetos novos.

    Lido direto pelo ``GuardaCheckpoints``, sem passar pelo ``ArmazemTorch``,
    que é o adaptador em teste.
    """
    from concrete_crack.infrastructure.checkpoints import GuardaCheckpoints

    _, portas = montar(pasta / "leitura")
    passo = portas.armazem.passo
    return GuardaCheckpoints(pasta / "checkpoints", REGRAS.copias_last).retomar(
        passo.modelo,
        passo.otimizador,
        passo.escalador,
        portas.armazem.identidade,
        passo.precisao,
    )


@pytest.fixture(scope="module")
def sem_queda(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("sem_queda")
    gravar_tiles(pasta / "tiles")
    modelo, resultado = sessao(pasta, registro_planejado())
    return pasta, modelo, resultado


def test_treino_real_completa_as_3_epocas(sem_queda) -> None:
    from concrete_crack.domain import registro_execucao as rx
    from concrete_crack.infrastructure.registro_execucao_json import ler_registro
    from concrete_crack.services.treino import COMPLETO

    pasta, _, resultado = sem_queda
    assert resultado.situacao == COMPLETO
    gravado = ler_registro(pasta / ARQUIVO_REGISTRO)
    assert gravado.andamento.status == rx.EM_EXECUCAO
    assert [linha.passo for linha in gravado.andamento.epocas] == [2, 4, 6]
    assert all(linha.pico_memoria_bytes == 0 for linha in gravado.andamento.epocas)


def test_queda_e_retomada_com_objetos_novos_terminam_identicas(
    sem_queda, tmp_path: Path
) -> None:
    from concrete_crack.infrastructure.checkpoints import GuardaCheckpoints
    from concrete_crack.infrastructure.registro_execucao_json import ler_registro

    pasta_ref, modelo_ref, resultado_ref = sem_queda
    gravar_tiles(tmp_path / "tiles")
    with pytest.raises(RuntimeError, match="queda simulada"):
        sessao(tmp_path, registro_planejado(), cair_no_passo=5)
    lido = ler_registro(tmp_path / ARQUIVO_REGISTRO)
    assert len(lido.andamento.epocas) == 2
    modelo, resultado = sessao(tmp_path, lido)
    assert resultado.epocas_nesta_sessao == 1
    assert mesmos_tensores(modelo, modelo_ref)
    assert (
        resultado.registro.andamento.epocas == resultado_ref.registro.andamento.epocas
    )
    assert len(resultado.registro.andamento.retomadas) == 1
    assert ultimo_last(tmp_path) == ultimo_last(pasta_ref)
    nomes = sorted(p.name for p in (tmp_path / "checkpoints").glob("candidato_*"))
    nomes_ref = sorted(p.name for p in (pasta_ref / "checkpoints").glob("candidato_*"))
    assert nomes == nomes_ref
    for linha in resultado.registro.andamento.epocas:
        if not linha.entrou_candidatos:
            continue
        um, _ = montar(tmp_path / "x")
        outro, _ = montar(tmp_path / "y")
        GuardaCheckpoints(
            tmp_path / "checkpoints", REGRAS.copias_last
        ).carregar_candidato(linha.epoca, um)
        GuardaCheckpoints(
            pasta_ref / "checkpoints", REGRAS.copias_last
        ).carregar_candidato(linha.epoca, outro)
        assert mesmos_tensores(um, outro)


def test_seed_diferente_na_retomada_e_recusada(sem_queda) -> None:
    from concrete_crack.infrastructure.checkpoints import GuardaCheckpoints
    from concrete_crack.infrastructure.treino_torch import ArmazemTorch

    pasta, _, _ = sem_queda
    _, portas = montar(pasta / "outra")
    armazem = ArmazemTorch(
        GuardaCheckpoints(pasta / "checkpoints", REGRAS.copias_last),
        portas.armazem.passo,
        portas.armazem.identidade,
        REGRAS.seeds_treino[1],
    )
    with pytest.raises(ValueError, match="seed"):
        armazem.retomar()
