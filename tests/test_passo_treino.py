"""Testes do passo de treino em CPU (A71, A74, A75, A76; job dl, marcador torch).

O lote de teste tem 2 tiles de 64 px sorteados com semente fixa. A
programação é a das regras, com 1.056 passos por época: no passo 0 o encoder
está congelado (taxa 0) e o decoder aquece; no passo 2.112 os dois seguem o
cosseno.
"""

import math

import numpy as np
import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.programacao_taxa import ProgramacaoTaxa

pytestmark = pytest.mark.torch

PASSOS_POR_EPOCA = 1056
SEED = REGRAS.seeds_treino[0]
PROPOSITO_PESOS = dict(REGRAS.propositos_semente)["pesos_iniciais"]


def programacao() -> ProgramacaoTaxa:
    return ProgramacaoTaxa(
        PASSOS_POR_EPOCA,
        REGRAS.n_epocas,
        REGRAS.epocas_aquecimento,
        REGRAS.epocas_encoder_congelado,
        REGRAS.epocas_aquecimento_encoder,
    )


def lote(com_nan: bool = False) -> tuple[np.ndarray, np.ndarray]:
    gerador = np.random.default_rng(5)
    imagens = gerador.random((2, 3, 64, 64), dtype=np.float32)
    mascaras = (gerador.random((2, 1, 64, 64)) > 0.9).astype(np.float32)
    if com_nan:
        imagens[0, 0, 0, 0] = np.nan
    return imagens, mascaras


def montar(semente: int = SEED, precisao: str = "float32", escalador=None):
    """A rede inicial, o otimizador e o passo, como no treino."""
    from concrete_crack.infrastructure.passo_treino import (
        PassoTreino,
        criar_otimizador,
        criar_unet_inicial,
    )
    from concrete_crack.infrastructure.perda import PerdaBceDice

    modelo = criar_unet_inicial(
        semente,
        PROPOSITO_PESOS,
        REGRAS.canais_decoder_unet,
        REGRAS.modo_subida_unet,
        REGRAS.media_normalizacao,
        REGRAS.desvio_normalizacao,
        REGRAS.estatisticas_bn_encoder,
    )
    otimizador = criar_otimizador(
        modelo, REGRAS.betas_adam, REGRAS.epsilon_adam, REGRAS.decaimento_pesos
    )
    perda = PerdaBceDice(
        REGRAS.peso_bce,
        REGRAS.peso_dice,
        REGRAS.epsilon_dice,
        REGRAS.peso_positivo_bce,
    )
    passo = PassoTreino(
        modelo,
        otimizador,
        perda,
        programacao(),
        REGRAS.taxa_aprendizado,
        REGRAS.fracao_taxa_encoder,
        precisao,
        escalador,
    )
    return modelo, otimizador, passo


def copia(modulo) -> dict:
    return {k: v.clone() for k, v in modulo.state_dict().items()}


def iguais(a: dict, b: dict) -> bool:
    import torch

    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def test_grupos_separam_encoder_e_decoder_sem_sobra_nem_repeticao() -> None:
    modelo, otimizador, _ = montar()
    encoder, decoder = (g["params"] for g in otimizador.param_groups)
    assert sum(p.numel() for p in encoder) == 11_176_512
    assert sum(p.numel() for p in decoder) == 3_151_569
    ids = [id(p) for p in (*encoder, *decoder)]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in modelo.parameters()}
    assert all(
        g["weight_decay"] == REGRAS.decaimento_pesos for g in otimizador.param_groups
    )


@pytest.mark.parametrize(
    ("passo", "decoder", "encoder"),
    [
        (0, 1e-3 / 1056, 0.0),
        (1056, 1e-3, 1e-4 / 1056),
        (2112, 9.970689785771798e-4, 9.970689785771798e-5),
    ],
)
def test_taxas_de_cada_grupo_seguem_a_programacao(passo, decoder, encoder) -> None:
    from concrete_crack.infrastructure.passo_treino import definir_taxas

    _, otimizador, _ = montar()
    etas = definir_taxas(
        otimizador,
        programacao(),
        passo,
        REGRAS.taxa_aprendizado,
        REGRAS.fracao_taxa_encoder,
    )
    assert etas == pytest.approx((decoder, encoder))
    assert otimizador.param_groups[0]["lr"] == pytest.approx(encoder)
    assert otimizador.param_groups[1]["lr"] == pytest.approx(decoder)


def test_encoder_congelado_nao_muda_mas_o_adam_dele_aquece() -> None:
    modelo, otimizador, passo = montar()
    encoder_antes = copia(modelo.encoder)
    decoder_antes = copia(modelo.decoder)
    anotado, etas = passo(*lote(), passo=0)
    assert etas[1] == 0.0
    assert anotado.finito and not anotado.pulado_escalador
    assert iguais(copia(modelo.encoder), encoder_antes)
    assert not iguais(copia(modelo.decoder), decoder_antes)
    medias = [otimizador.state[p]["exp_avg"] for p in modelo.encoder.parameters()]
    assert any(bool(m.abs().sum() > 0) for m in medias)


def test_mesma_semente_e_mesmo_lote_dao_os_mesmos_pesos() -> None:
    primeiro, _, passo_1 = montar()
    segundo, _, passo_2 = montar()
    assert iguais(copia(primeiro), copia(segundo))
    passo_1(*lote(), passo=2112)
    passo_2(*lote(), passo=2112)
    assert iguais(copia(primeiro), copia(segundo))


def test_outra_semente_da_outro_decoder() -> None:
    primeiro, _, _ = montar(SEED)
    outro, _, _ = montar(REGRAS.seeds_treino[1])
    assert not iguais(copia(primeiro.decoder), copia(outro.decoder))


def test_perda_nao_finita_nao_toca_pesos_buffers_nem_adam() -> None:
    """Os buffers incluem as estatísticas das BatchNorms do decoder."""
    modelo, otimizador, passo = montar()
    antes = copia(modelo)
    anotado, _ = passo(*lote(com_nan=True), passo=2112)
    assert not anotado.finito
    assert iguais(copia(modelo), antes)
    assert len(otimizador.state) == 0


def test_gradscaler_que_estoura_pula_o_passo_e_e_detectado() -> None:
    import torch

    escalador = torch.amp.GradScaler("cpu", init_scale=1e30)
    modelo, _, passo = montar(precisao="float16", escalador=escalador)
    antes = {nome: p.clone() for nome, p in modelo.named_parameters()}
    anotado, _ = passo(*lote(), passo=2112)
    assert anotado.finito
    assert anotado.pulado_escalador
    assert escalador.get_scale() == pytest.approx(5e29)
    assert iguais(dict(modelo.named_parameters()), antes)


@pytest.mark.parametrize("precisao", ["bfloat16", "float32"])
def test_gradscaler_fora_do_float16_e_recusado(precisao: str) -> None:
    import torch

    with pytest.raises(ValueError, match="só nele"):
        montar(precisao=precisao, escalador=torch.amp.GradScaler("cpu"))


def test_float16_sem_gradscaler_e_recusado() -> None:
    with pytest.raises(ValueError, match="obrigatório em float16"):
        montar(precisao="float16")


def test_rede_fora_do_modo_de_treino_e_recusada() -> None:
    modelo, _, passo = montar()
    modelo.eval()
    with pytest.raises(RuntimeError, match="modo de treino"):
        passo(*lote(), passo=0)


def test_pesos_finitos_detecta_nan() -> None:
    import torch

    from concrete_crack.infrastructure.passo_treino import pesos_finitos

    modelo, _, _ = montar()
    assert pesos_finitos(modelo)
    with torch.no_grad():
        modelo.cabeca.bias.fill_(math.nan)
    assert not pesos_finitos(modelo)


def test_perda_recebe_float32_mesmo_com_a_rede_em_bfloat16() -> None:
    """A conversão da A76: em bfloat16, a soma da Dice perderia casas."""
    import torch

    modelo, _, passo = montar(precisao="bfloat16")
    tipos = {}
    modelo.register_forward_hook(
        lambda modulo, entrada, saida: tipos.update(rede=saida.dtype)
    )
    original = passo.perda.componentes

    def componentes(logits, alvo):
        tipos.update(perda=logits.dtype)
        return original(logits, alvo)

    passo.perda.componentes = componentes
    anotado, _ = passo(*lote(), passo=2112)
    assert anotado.finito
    assert tipos == {"rede": torch.bfloat16, "perda": torch.float32}
