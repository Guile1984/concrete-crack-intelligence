"""Testes da perda de treino com respostas conhecidas da lição 3.5 (marcador torch).

As contas dos testes são as da lição: a rede que responde só a proporção de
fissura (f = 0,014, A51), o lote de exemplo da decisão 3 da A71 e o gradiente
p − y da BCE. Os tensores usam float64 para a comparação com as contas à mão.
"""

import math

import pytest

from concrete_crack.config.regras import REGRAS

pytestmark = pytest.mark.torch

F = 0.014


def perda_das_regras():
    """A perda com os valores da A71."""
    from concrete_crack.infrastructure.perda import PerdaBceDice

    return PerdaBceDice(
        REGRAS.peso_bce,
        REGRAS.peso_dice,
        REGRAS.epsilon_dice,
        REGRAS.peso_positivo_bce,
    )


def lote_preguicoso():
    """1000 pixels, 14 de fissura (f = 0,014), e a rede respondendo p = f."""
    import torch

    alvo = torch.zeros(1, 1, 1, 1000, dtype=torch.float64)
    alvo[..., :14] = 1.0
    logit = math.log(F / (1 - F))
    return torch.full_like(alvo, logit), alvo


def test_bce_da_rede_que_so_responde_a_proporcao_e_0_0737() -> None:
    logits, alvo = lote_preguicoso()
    bce, _ = perda_das_regras().componentes(logits, alvo)
    esperado = F * -math.log(F) + (1 - F) * -math.log(1 - F)
    assert bce.item() == pytest.approx(esperado, abs=1e-12)
    assert round(esperado, 4) == 0.0737


def test_dice_soft_da_rede_que_so_responde_a_proporcao_e_f() -> None:
    import torch

    from concrete_crack.infrastructure.perda import dice_soft

    _, alvo = lote_preguicoso()
    dice = dice_soft(torch.full_like(alvo, F), alvo, epsilon=1e-12)
    assert dice.item() == pytest.approx(F, abs=1e-9)


def test_gradiente_da_bce_em_cada_logit_e_p_menos_y_sobre_n() -> None:
    import torch

    from concrete_crack.infrastructure.perda import PerdaBceDice

    logits = torch.tensor([[[[-2.0, 0.0, 1.5, 3.0]]]], dtype=torch.float64)
    logits.requires_grad_(True)
    alvo = torch.tensor([[[[0.0, 1.0, 0.0, 1.0]]]], dtype=torch.float64)
    so_bce = PerdaBceDice(1.0, 0.0, REGRAS.epsilon_dice, REGRAS.peso_positivo_bce)
    so_bce(logits, alvo).backward()
    esperado = (torch.sigmoid(logits.detach()) - alvo) / 4
    assert torch.allclose(logits.grad, esperado, atol=1e-12)


def tile_com_fissura():
    """Tile de 128 × 128 com Σy = 3.670, Σp·y = 2.936 e Σp = 3.670 (Dice 0,8)."""
    import torch

    alvo = torch.zeros(128 * 128, dtype=torch.float64)
    prob = torch.zeros_like(alvo)
    alvo[:3670] = 1.0
    prob[:3670] = 0.8
    prob[3670 : 3670 + 734] = 1.0
    return prob.view(1, 1, 128, 128), alvo.view(1, 1, 128, 128)


def test_lote_de_exemplo_da_a71_soma_no_lote() -> None:
    import torch

    from concrete_crack.infrastructure.perda import dice_soft

    prob, alvo = tile_com_fissura()
    assert dice_soft(prob, alvo, 1e-12).item() == pytest.approx(0.8, abs=1e-9)
    vazio_prob = torch.zeros(1, 1, 128, 128, dtype=torch.float64)
    vazio_prob.view(-1)[:10] = 1.0
    vazio_alvo = torch.zeros_like(vazio_prob)
    lote_prob = torch.cat([prob, prob, prob, vazio_prob])
    lote_alvo = torch.cat([alvo, alvo, alvo, vazio_alvo])
    dice = dice_soft(lote_prob, lote_alvo, REGRAS.epsilon_dice)
    assert dice.item() == pytest.approx(17_617 / 22_031, abs=1e-9)
    assert round(dice.item(), 4) == 0.7996


@pytest.mark.parametrize(("marcados", "esperado"), [(0, 1.0), (10, 1 / 11)])
def test_tile_vazio_com_epsilon_1(marcados: int, esperado: float) -> None:
    import torch

    from concrete_crack.infrastructure.perda import dice_soft

    prob = torch.zeros(1, 1, 64, 64, dtype=torch.float64)
    prob.view(-1)[:marcados] = 1.0
    dice = dice_soft(prob, torch.zeros_like(prob), REGRAS.epsilon_dice)
    assert dice.item() == pytest.approx(esperado, abs=1e-12)


def test_perda_total_e_bce_mais_um_menos_dice() -> None:
    logits, alvo = lote_preguicoso()
    perda = perda_das_regras()
    bce, dice = perda.componentes(logits, alvo)
    total = perda(logits, alvo)
    assert total.item() == pytest.approx(bce.item() + (1 - dice.item()), abs=1e-12)


def test_formatos_diferentes_sao_recusados() -> None:
    import torch

    with pytest.raises(ValueError, match="Formatos diferentes"):
        perda_das_regras()(torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 4, 5))


def test_alvo_que_nao_e_binario_e_recusado() -> None:
    import torch

    alvo = torch.full((1, 1, 4, 4), 0.5)
    with pytest.raises(ValueError, match="só 0"):
        perda_das_regras()(torch.zeros(1, 1, 4, 4), alvo)
