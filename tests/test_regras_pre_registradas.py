"""Trava das regras pré-registradas: mudar um valor exige editar este teste."""

from dataclasses import FrozenInstanceError, replace

import pytest

from concrete_crack.config.regras import REGRAS


def test_split_70_15_15() -> None:
    assert REGRAS.proporcao_treino == 0.70
    assert REGRAS.proporcao_validacao == 0.15
    assert REGRAS.proporcao_teste == 0.15


def test_seed_do_split_fixa() -> None:
    assert REGRAS.seed_split == 20261022


def test_no_maximo_tres_experimentos_adicionais() -> None:
    assert REGRAS.max_experimentos_adicionais == 3


def test_tres_seeds_por_configuracao() -> None:
    assert REGRAS.n_seeds_por_configuracao == 3


def test_teto_de_custo_de_20_dolares() -> None:
    assert REGRAS.teto_custo_usd == 20.0


def test_cldice_decide_o_criterio_1() -> None:
    assert REGRAS.metrica_decisao == "cldice"


def test_checkpoints_candidatos_por_dice_e_escolha_final_por_cldice() -> None:
    assert REGRAS.metrica_candidatos_checkpoint == "dice"
    assert REGRAS.n_candidatos_checkpoint == 3
    assert REGRAS.metrica_escolha_checkpoint == "cldice"


def test_cada_conjunto_de_teste_e_avaliado_uma_vez() -> None:
    assert REGRAS.avaliacoes_teste_por_conjunto == 1


def test_regras_sao_imutaveis() -> None:
    with pytest.raises(FrozenInstanceError):
        REGRAS.seed_split = 1


def test_proporcoes_que_nao_somam_um_sao_recusadas() -> None:
    with pytest.raises(ValueError, match="somam"):
        replace(REGRAS, proporcao_teste=0.20)


def test_inspecao_de_40_mascaras_com_seed_fixa() -> None:
    assert REGRAS.n_inspecao_mascaras == 40
    assert REGRAS.seed_inspecao_mascaras == 20261022


def test_mascaras_reprovadas_com_oito_ou_mais_inadequadas() -> None:
    assert REGRAS.limiar_reprovacao_mascaras == 8
    assert REGRAS.proporcao_relevante_mascaras == 0.25


def test_limiar_maior_que_a_amostra_e_recusado() -> None:
    with pytest.raises(ValueError, match="limiar"):
        replace(REGRAS, limiar_reprovacao_mascaras=41)


def test_binarizacao_no_meio_do_contraste_com_grade_de_16_em_16() -> None:
    assert REGRAS.limiares_binarizacao == tuple(range(16, 256, 16))
    assert REGRAS.limiar_binarizacao == 128


def test_patamar_entre_64_e_192_com_razao_minima_de_80_por_cento() -> None:
    assert REGRAS.limiar_patamar_baixo == 64
    assert REGRAS.limiar_patamar_alto == 192
    assert REGRAS.razao_minima_patamar == 0.80


def test_mascara_com_mais_de_10_por_cento_de_fissura_e_anomalia() -> None:
    assert REGRAS.fracao_maxima_fissura_por_mascara == 0.10


@pytest.mark.parametrize("grade", [(), (32, 16), (16, 16), (0, 128), (128, 256)])
def test_grade_invalida_e_recusada(grade: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="grade"):
        replace(REGRAS, limiares_binarizacao=grade)


def test_limiar_de_binarizacao_fora_da_grade_e_recusado() -> None:
    with pytest.raises(ValueError, match="binarização"):
        replace(REGRAS, limiar_binarizacao=100)


def test_patamar_invertido_ou_fora_da_grade_e_recusado() -> None:
    with pytest.raises(ValueError, match="patamar"):
        replace(REGRAS, limiar_patamar_baixo=192, limiar_patamar_alto=64)
    with pytest.raises(ValueError, match="patamar"):
        replace(REGRAS, limiar_patamar_alto=200)


@pytest.mark.parametrize("razao", [0.0, 1.5])
def test_razao_do_patamar_fora_do_intervalo_e_recusada(razao: float) -> None:
    with pytest.raises(ValueError, match="razão"):
        replace(REGRAS, razao_minima_patamar=razao)


@pytest.mark.parametrize("fracao", [0.0, 1.0])
def test_fracao_maxima_de_fissura_fora_do_intervalo_e_recusada(
    fracao: float,
) -> None:
    with pytest.raises(ValueError, match="fração"):
        replace(REGRAS, fracao_maxima_fissura_por_mascara=fracao)


def test_dhash_duplo_de_128_bits_com_leitura_reduzida_em_8() -> None:
    assert REGRAS.fator_leitura_duplicatas == 8
    assert REGRAS.lado_hash_duplicatas == 8


def test_controle_positivo_com_40_bases_e_seed_fixa() -> None:
    assert REGRAS.n_bases_controle_duplicatas == 40
    assert REGRAS.seed_controle_duplicatas == 20261106


def test_variacoes_fabricadas_do_controle_positivo() -> None:
    assert REGRAS.qualidade_jpeg_controle == 70
    assert REGRAS.fatores_brilho_controle == (0.85, 1.15)
    assert REGRAS.recortes_controle == (0.05, 0.10)


def test_limiar_reconhece_95_por_cento_das_variacoes() -> None:
    assert REGRAS.cobertura_limiar_duplicatas == 0.95


def test_hash_reprovado_com_grupo_acima_de_10_ou_pares_acima_de_2_por_cento() -> None:
    assert REGRAS.fracao_maxima_grupo_duplicatas == 0.10
    assert REGRAS.fracao_maxima_pares_duplicatas == 0.02


@pytest.mark.parametrize(
    ("campo", "valor", "trecho"),
    [
        ("fator_leitura_duplicatas", 0, "fator de leitura"),
        ("lado_hash_duplicatas", 1, "lado do hash"),
        ("n_bases_controle_duplicatas", 0, "base"),
        ("qualidade_jpeg_controle", 0, "qualidade"),
        ("qualidade_jpeg_controle", 96, "qualidade"),
        ("fatores_brilho_controle", (), "brilho"),
        ("fatores_brilho_controle", (1.0,), "brilho"),
        ("fatores_brilho_controle", (0.0,), "brilho"),
        ("recortes_controle", (), "recortes"),
        ("recortes_controle", (0.5,), "recortes"),
        ("recortes_controle", (0.0,), "recortes"),
        ("cobertura_limiar_duplicatas", 0.0, "cobertura"),
        ("cobertura_limiar_duplicatas", 1.5, "cobertura"),
        ("fracao_maxima_grupo_duplicatas", 1.0, "grupo"),
        ("fracao_maxima_pares_duplicatas", 0.0, "pares"),
    ],
)
def test_regras_de_duplicatas_invalidas_sao_recusadas(
    campo: str, valor: object, trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **{campo: valor})


def test_embeddings_dinov2_vit_s14_em_518_com_leitura_reduzida_em_4() -> None:
    assert REGRAS.modelo_embeddings == "vit_small_patch14_dinov2.lvd142m"
    assert REGRAS.lado_entrada_embeddings == 518
    assert REGRAS.fator_leitura_embeddings == 4


def test_grupo_com_densidade_de_50_por_cento_ou_mais_e_serie_real() -> None:
    assert REGRAS.densidade_minima_serie == 0.5


@pytest.mark.parametrize(
    ("campo", "valor", "trecho"),
    [
        ("modelo_embeddings", " ", "modelo"),
        ("lado_entrada_embeddings", 0, "múltiplo de 14"),
        ("lado_entrada_embeddings", 520, "múltiplo de 14"),
        ("fator_leitura_embeddings", 0, "fator de leitura"),
        ("densidade_minima_serie", 0.0, "densidade"),
        ("densidade_minima_serie", 1.0, "densidade"),
    ],
)
def test_regras_de_embeddings_invalidas_sao_recusadas(
    campo: str, valor: object, trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **{campo: valor})


def test_faixas_de_vizinho_em_1_2_5_10_e_20_vezes_t() -> None:
    assert REGRAS.multiplos_faixas_vizinho == (1.0, 2.0, 5.0, 10.0, 20.0)
    assert REGRAS.multiplos_sensibilidade_limiar == (2.0, 5.0)


def test_limitacao_relevante_com_mais_de_5_por_cento_ate_2t() -> None:
    assert REGRAS.multiplo_quase_ligadas == 2.0
    assert REGRAS.fracao_maxima_quase_ligadas == 0.05


@pytest.mark.parametrize(
    ("campo", "valor", "trecho"),
    [
        ("multiplos_faixas_vizinho", (), "faixas"),
        ("multiplos_faixas_vizinho", (2.0, 5.0), "faixas"),
        ("multiplos_faixas_vizinho", (1.0, 5.0, 2.0), "faixas"),
        ("multiplos_sensibilidade_limiar", (), "sensibilidade"),
        ("multiplos_sensibilidade_limiar", (1.0,), "sensibilidade"),
        ("multiplo_quase_ligadas", 3.0, "quase ligadas"),
        ("multiplo_quase_ligadas", 1.0, "quase ligadas"),
        ("fracao_maxima_quase_ligadas", 0.0, "quase ligadas"),
        ("fracao_maxima_quase_ligadas", 1.0, "quase ligadas"),
    ],
)
def test_regras_da_analise_de_vizinhos_invalidas_sao_recusadas(
    campo: str, valor: object, trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **{campo: valor})


def test_tiles_de_512_na_escala_nativa_e_256_na_reduzida_2x() -> None:
    assert REGRAS.lado_tile_nativo == 512
    assert REGRAS.fator_escala_reduzida == 2
    assert REGRAS.lado_tile_reduzido == 256


def test_mede_as_regras_maioria_e_qualquer_da_mascara_reduzida() -> None:
    assert REGRAS.regras_mascara_reduzida == ("maioria", "qualquer")


@pytest.mark.parametrize(
    ("campo", "valor", "trecho"),
    [
        ("lado_tile_nativo", 500, "múltiplo de 32"),
        ("lado_tile_reduzido", 128, "mesma área"),
        ("fator_escala_reduzida", 1, "fator"),
        ("regras_mascara_reduzida", (), "regras da máscara"),
        ("regras_mascara_reduzida", ("maioria", "maioria"), "regras da máscara"),
        ("regras_mascara_reduzida", ("media",), "regras da máscara"),
    ],
)
def test_regras_de_tiles_invalidas_sao_recusadas(
    campo: str, valor: object, trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **{campo: valor})


def test_cores_do_s2ds_identificadas_pelas_contagens_do_treino() -> None:
    assert dict(REGRAS.cores_classes_s2ds) == {
        "fundo": (0, 0, 0),
        "fissura": (255, 255, 255),
        "desplacamento": (255, 0, 0),
        "corrosao": (255, 255, 0),
        "eflorescencia": (0, 255, 255),
        "vegetacao": (0, 255, 0),
        "ponto_de_controle": (0, 0, 255),
    }


def test_fissura_do_s2ds_e_o_branco_e_o_alfa_e_255() -> None:
    assert REGRAS.classe_fissura_s2ds == "fissura"
    assert dict(REGRAS.cores_classes_s2ds)["fissura"] == (255, 255, 255)
    assert REGRAS.alfa_rotulos_s2ds == 255


@pytest.mark.parametrize(
    ("campo", "valor", "trecho"),
    [
        ("cores_classes_s2ds", (("a", (0, 0, 0)), ("b", (0, 0, 0))), "distintas"),
        ("cores_classes_s2ds", (("a", (0, 0, 0)), ("a", (1, 1, 1))), "distintas"),
        ("cores_classes_s2ds", (("fissura", (256, 0, 0)),), "canais"),
        ("classe_fissura_s2ds", "rachadura", "classe de fissura"),
        ("alfa_rotulos_s2ds", 300, "alfa"),
    ],
)
def test_regras_do_s2ds_invalidas_sao_recusadas(
    campo: str, valor: object, trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **{campo: valor})


def test_bootstrap_com_10000_reamostragens_e_intervalo_de_95_por_cento() -> None:
    assert REGRAS.n_reamostragens_bootstrap == 10_000
    assert REGRAS.nivel_confianca_bootstrap == 0.95


def test_seed_do_bootstrap_fixa_e_propria() -> None:
    assert REGRAS.seed_bootstrap == 20261117
    assert REGRAS.seed_bootstrap != REGRAS.seed_split


def test_esqueleto_do_cldice_pelo_metodo_de_zhang() -> None:
    assert REGRAS.metodo_esqueleto == "zhang"


def test_bootstrap_sorteia_grupos_no_ccsd_e_imagens_no_s2ds() -> None:
    assert dict(REGRAS.unidades_bootstrap) == {"ccsd": "grupo", "s2ds": "imagem"}


@pytest.mark.parametrize(
    ("campo", "valor", "trecho"),
    [
        ("n_reamostragens_bootstrap", 999, "reamostragens"),
        ("nivel_confianca_bootstrap", 0.0, "nível"),
        ("nivel_confianca_bootstrap", 1.0, "nível"),
        ("metodo_esqueleto", "medial", "esqueleto"),
        ("unidades_bootstrap", (("ccsd", "grupo"), ("ccsd", "imagem")), "unidades"),
        ("unidades_bootstrap", (("ccsd", "foto"),), "unidades"),
    ],
)
def test_regras_de_metricas_invalidas_sao_recusadas(
    campo: str, valor: object, trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **{campo: valor})


def test_frangi_com_beta_de_meio_e_c_pela_metade_do_percentil_99() -> None:
    assert REGRAS.beta_frangi == 0.5
    assert (REGRAS.fracao_c_frangi, REGRAS.percentil_c_frangi) == (0.5, 99.0)


def test_limpeza_de_componentes_com_vizinhanca_de_8() -> None:
    assert REGRAS.conectividade_componentes == 8


@pytest.mark.parametrize(
    ("campo", "valor", "trecho"),
    [
        ("beta_frangi", 0.0, "β"),
        ("fracao_c_frangi", 0.0, "fração"),
        ("fracao_c_frangi", 1.5, "fração"),
        ("percentil_c_frangi", 0.0, "percentil"),
        ("percentil_c_frangi", 101.0, "percentil"),
        ("conectividade_componentes", 6, "conectividade"),
    ],
)
def test_regras_do_frangi_invalidas_sao_recusadas(
    campo: str, valor: object, trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **{campo: valor})


def test_grade_do_frangi_com_oitavas_e_quatro_faixas() -> None:
    assert REGRAS.escalas_frangi == (1.0, 2.0, 4.0, 8.0, 16.0)
    assert REGRAS.faixas_escalas_frangi == (
        (1.0, 2.0, 4.0),
        (1.0, 2.0, 4.0, 8.0),
        (2.0, 4.0, 8.0, 16.0),
        (1.0, 2.0, 4.0, 8.0, 16.0),
    )


def test_grade_do_frangi_com_fundo_limiares_e_tamanhos() -> None:
    assert REGRAS.sigmas_fundo_frangi == (0.0, 64.0)
    assert REGRAS.limiares_frangi == (
        0.05,
        0.15,
        0.25,
        0.35,
        0.45,
        0.55,
        0.65,
        0.75,
        0.85,
        0.95,
    )
    assert REGRAS.tamanhos_minimos_frangi == (0, 100, 1000)


def test_grade_do_frangi_tem_240_configuracoes() -> None:
    tamanho = (
        len(REGRAS.faixas_escalas_frangi)
        * len(REGRAS.sigmas_fundo_frangi)
        * len(REGRAS.limiares_frangi)
        * len(REGRAS.tamanhos_minimos_frangi)
    )
    assert tamanho == 240


def test_c_do_frangi_com_40_fotos_e_100_mil_pixels_e_seed_propria() -> None:
    assert (REGRAS.n_fotos_c_frangi, REGRAS.n_pixels_c_frangi) == (40, 100_000)
    assert REGRAS.seed_c_frangi == 20261120
    outras = {REGRAS.seed_split, REGRAS.seed_bootstrap, REGRAS.seed_controle_duplicatas}
    assert REGRAS.seed_c_frangi not in outras


@pytest.mark.parametrize(
    ("campo", "valor", "trecho"),
    [
        ("escalas_frangi", (2.0, 1.0), "escalas"),
        ("faixas_escalas_frangi", ((1.0, 3.0),), "faixas"),
        ("faixas_escalas_frangi", ((1.0, 2.0), (1.0, 2.0)), "faixas"),
        ("sigmas_fundo_frangi", (0.0, 32.0), "fundo"),
        ("limiares_frangi", (0.5, 0.05), "limiares"),
        ("limiares_frangi", (0.0, 0.5), "limiares"),
        ("tamanhos_minimos_frangi", (100, 0), "tamanhos"),
        ("n_pixels_c_frangi", 0, "amostra"),
    ],
)
def test_grade_do_frangi_invalida_e_recusada(
    campo: str, valor: object, trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **{campo: valor})


def test_unet_com_encoder_resnet18_e_pesos_do_imagenet() -> None:
    assert REGRAS.encoder_unet == "resnet18"
    assert REGRAS.pesos_encoder_unet == "IMAGENET1K_V1"


def test_decoder_com_cinco_blocos_e_subida_por_vizinho_mais_proximo() -> None:
    assert REGRAS.canais_decoder_unet == (256, 128, 64, 32, 16)
    assert REGRAS.modo_subida_unet == "nearest"


def test_normalizacao_do_imagenet() -> None:
    assert REGRAS.media_normalizacao == (0.485, 0.456, 0.406)
    assert REGRAS.desvio_normalizacao == (0.229, 0.224, 0.225)


def test_fator_de_reducao_casa_com_o_decoder_e_com_os_tiles() -> None:
    assert REGRAS.fator_reducao_unet == 32 == 2 ** len(REGRAS.canais_decoder_unet)
    assert REGRAS.lado_tile_nativo // REGRAS.fator_reducao_unet == 16
    assert REGRAS.lado_tile_reduzido // REGRAS.fator_reducao_unet == 8


@pytest.mark.parametrize(
    ("mudancas", "trecho"),
    [
        ({"encoder_unet": "resnet34"}, "encoder"),
        ({"pesos_encoder_unet": "IMAGENET1K_V2"}, "pesos"),
        ({"canais_decoder_unet": (16, 32, 64, 128, 256)}, "canais"),
        ({"canais_decoder_unet": (256, 128, 64, 32, 0)}, "canais"),
        ({"canais_decoder_unet": (256, 128, 64, 32)}, "fator"),
        (
            {
                "canais_decoder_unet": (4096, 2048, 1024, 512, 256, 128, 64, 32, 16),
                "fator_reducao_unet": 512,
            },
            "múltiplos",
        ),
        ({"modo_subida_unet": "bilinear"}, "subida"),
        ({"media_normalizacao": (0.485, 0.456)}, "normalização"),
        ({"desvio_normalizacao": (0.229, 0.0, 0.225)}, "normalização"),
    ],
)
def test_arquitetura_da_unet_invalida_e_recusada(
    mudancas: dict[str, object], trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **mudancas)


def test_perda_e_bce_mais_dice_com_pesos_iguais() -> None:
    assert (REGRAS.peso_bce, REGRAS.peso_dice) == (1.0, 1.0)


def test_dice_soft_somada_no_lote_com_epsilon_1() -> None:
    assert REGRAS.epsilon_dice == 1.0
    assert REGRAS.agregacao_dice == "lote"


def test_bce_sem_peso_extra_para_a_fissura() -> None:
    assert REGRAS.peso_positivo_bce == 1.0


@pytest.mark.parametrize(
    ("mudancas", "trecho"),
    [
        ({"peso_bce": -1.0}, "pesos da perda"),
        ({"peso_bce": 0.0, "peso_dice": 0.0}, "pesos da perda"),
        ({"epsilon_dice": 0.0}, "ε da Dice"),
        ({"agregacao_dice": "tile"}, "agregação"),
        ({"peso_positivo_bce": 0.5}, "peso positivo"),
    ],
)
def test_perda_invalida_e_recusada(mudancas: dict[str, object], trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **mudancas)


def test_um_vazio_sorteado_por_tile_com_fissura_em_lotes_estratificados() -> None:
    assert REGRAS.razao_vazios_por_fissura == 1.0
    assert REGRAS.lotes_estratificados is True


@pytest.mark.parametrize("razao", [0.0, -1.0])
def test_treino_sem_tiles_vazios_e_recusado(razao: float) -> None:
    with pytest.raises(ValueError, match="razão de vazios"):
        replace(REGRAS, razao_vazios_por_fissura=razao)


def test_aumento_com_8_orientacoes_e_brilho_e_contraste_de_20_por_cento() -> None:
    assert REGRAS.orientacoes_aumento == 8
    assert REGRAS.faixa_brilho == (0.8, 1.2)
    assert REGRAS.faixa_contraste == (0.8, 1.2)


@pytest.mark.parametrize(
    ("mudancas", "trecho"),
    [
        ({"orientacoes_aumento": 2}, "orientações"),
        ({"faixa_brilho": (0.0, 1.2)}, "faixa de brilho"),
        ({"faixa_brilho": (1.1, 1.3)}, "faixa de brilho"),
        ({"faixa_contraste": (0.8,)}, "faixa de contraste"),
        ({"faixa_contraste": (0.5, 0.9)}, "faixa de contraste"),
    ],
)
def test_aumento_invalido_e_recusado(mudancas: dict[str, object], trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **mudancas)


def test_adamw_com_os_parametros_padrao_e_decaimento_de_1_por_cento() -> None:
    assert REGRAS.otimizador == "adamw"
    assert REGRAS.betas_adam == (0.9, 0.999)
    assert REGRAS.epsilon_adam == 1e-8
    assert REGRAS.decaimento_pesos == 0.01


def test_taxa_de_1e_3_no_decoder_e_um_decimo_no_encoder() -> None:
    assert REGRAS.taxa_aprendizado == 1e-3
    assert REGRAS.fracao_taxa_encoder == 0.1


def test_30_epocas_com_1_de_aquecimento_cosseno_e_lote_de_8() -> None:
    assert REGRAS.n_epocas == 30
    assert REGRAS.epocas_aquecimento == 1
    assert REGRAS.programacao_taxa == "cosseno"
    assert REGRAS.tamanho_lote == 8


@pytest.mark.parametrize(
    ("mudancas", "trecho"),
    [
        ({"otimizador": "sgd"}, "otimizador"),
        ({"betas_adam": (0.9, 1.0)}, "betas"),
        ({"taxa_aprendizado": 0.0}, "taxa de aprendizado"),
        ({"fracao_taxa_encoder": 0.0}, "fração da taxa"),
        ({"fracao_taxa_encoder": 1.5}, "fração da taxa"),
        ({"decaimento_pesos": -0.1}, "decaimento"),
        ({"programacao_taxa": "constante"}, "programação"),
        ({"epocas_aquecimento": 30}, "aquecimento"),
        ({"tamanho_lote": 7}, "tamanho do lote"),
    ],
)
def test_otimizacao_invalida_e_recusada(
    mudancas: dict[str, object], trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **mudancas)


def test_encoder_congelado_na_epoca_1_e_aquecido_na_epoca_2() -> None:
    assert REGRAS.epocas_encoder_congelado == 1
    assert REGRAS.epocas_aquecimento_encoder == 1


def test_batchnorms_do_encoder_com_as_estatisticas_do_imagenet() -> None:
    assert REGRAS.estatisticas_bn_encoder == "imagenet"


@pytest.mark.parametrize(
    ("mudancas", "trecho"),
    [
        ({"epocas_encoder_congelado": -1}, "negativas"),
        ({"epocas_aquecimento_encoder": -1}, "negativas"),
        ({"epocas_encoder_congelado": 29}, "época de cosseno"),
        ({"epocas_aquecimento_encoder": 29}, "época de cosseno"),
        ({"estatisticas_bn_encoder": "grupo"}, "estatísticas das BatchNorms"),
    ],
)
def test_congelamento_invalido_e_recusado(
    mudancas: dict[str, object], trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **mudancas)


def test_tres_seeds_de_treino_com_datas_proprias() -> None:
    assert REGRAS.seeds_treino == (20261205, 20261206, 20261207)
    assert len(REGRAS.seeds_treino) == REGRAS.n_seeds_por_configuracao


def test_propositos_das_sementes_lotes_aumento_e_pesos_iniciais() -> None:
    assert dict(REGRAS.propositos_semente) == {
        "lotes": 1,
        "aumento": 2,
        "pesos_iniciais": 3,
    }


def test_modo_deterministico_ligado_e_tf32_desligado() -> None:
    assert REGRAS.modo_deterministico is True
    assert REGRAS.permitir_tf32 is False


def test_bfloat16_na_l4_e_float16_na_t4() -> None:
    assert dict(REGRAS.precisao_por_gpu) == {"L4": "bfloat16", "T4": "float16"}


@pytest.mark.parametrize(
    ("mudancas", "trecho"),
    [
        ({"seeds_treino": (20261205, 20261206)}, "seeds do treino"),
        ({"seeds_treino": (20261205, 20261205, 20261207)}, "seeds do treino"),
        ({"seeds_treino": (0, 20261206, 20261207)}, "seeds do treino"),
        ({"seeds_treino": (20261022, 20261206, 20261207)}, "seeds do treino"),
        ({"propositos_semente": (("lotes", 1), ("aumento", 0))}, "propósitos"),
        ({"propositos_semente": (("lotes", 1), ("aumento", 1))}, "propósitos"),
        ({"precisao_por_gpu": (("L4", "int8"),)}, "precisão por GPU"),
        (
            {"precisao_por_gpu": (("L4", "bfloat16"), ("L4", "float16"))},
            "precisão por GPU",
        ),
    ],
)
def test_reprodutibilidade_invalida_e_recusada(
    mudancas: dict[str, object], trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **mudancas)


def test_last_com_duas_copias_e_selecao_do_s1_sem_limpeza() -> None:
    assert REGRAS.copias_last == 2
    assert REGRAS.tamanho_minimo_selecao_s1 == 0


@pytest.mark.parametrize(
    ("mudancas", "trecho"),
    [
        ({"copias_last": 0}, "cópias do last"),
        ({"tamanho_minimo_selecao_s1": 50}, "seleção do S1"),
        ({"tamanho_minimo_selecao_s1": -1}, "seleção do S1"),
    ],
)
def test_checkpoints_invalidos_sao_recusados(
    mudancas: dict[str, object], trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **mudancas)


def test_previsao_com_50_por_cento_e_validacao_da_epoca_sem_sobreposicao() -> None:
    assert REGRAS.sobreposicao_previsao == 0.5
    assert REGRAS.sobreposicao_validacao_epoca == 0.0


def test_pesos_gaussianos_com_sigma_de_um_oitavo_e_piso_de_um_milesimo() -> None:
    assert REGRAS.sigma_peso_tile == 0.125
    assert REGRAS.peso_minimo_tile == 0.001


@pytest.mark.parametrize(
    ("mudancas", "trecho"),
    [
        ({"sobreposicao_previsao": 1.0}, "sobreposição"),
        ({"sobreposicao_previsao": -0.1}, "sobreposição"),
        ({"sobreposicao_previsao": 0.3}, "passo da previsão"),
        ({"sobreposicao_validacao_epoca": 0.3}, "passo da previsão"),
        ({"sigma_peso_tile": 0.0}, "σ do peso"),
        ({"peso_minimo_tile": 0.0}, "peso mínimo"),
        ({"peso_minimo_tile": 1.0}, "peso mínimo"),
    ],
)
def test_previsao_invalida_e_recusada(mudancas: dict[str, object], trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **mudancas)


def test_curvas_com_queda_minima_de_2_centesimos_e_amplitude_de_0_0364() -> None:
    assert REGRAS.queda_minima_curva == 0.02
    assert REGRAS.amplitude_maxima_seeds == 0.0364


def test_janelas_das_curvas_de_5_3_10_e_5_epocas_com_plato_de_2_por_cento() -> None:
    assert REGRAS.distancia_minima_pico_fim == 5
    assert REGRAS.epocas_pico_tardio == 3
    assert REGRAS.janela_treino_curto == 10
    assert REGRAS.janela_plato == 5
    assert REGRAS.queda_relativa_plato == 0.02


def test_referencia_do_frangi_sem_limpeza() -> None:
    assert REGRAS.cldice_frangi_sem_limpeza == 0.7958201526188923


@pytest.mark.parametrize(
    ("mudancas", "trecho"),
    [
        ({"queda_minima_curva": 0.0}, "queda mínima"),
        ({"queda_minima_curva": 0.05}, "queda mínima"),
        ({"amplitude_maxima_seeds": 1.0}, "queda mínima"),
        ({"janela_plato": 0}, "janelas"),
        ({"janela_treino_curto": 30}, "janelas"),
        ({"queda_relativa_plato": 0.0}, "platô"),
        ({"cldice_frangi_sem_limpeza": 1.0}, "referência do Frangi"),
    ],
)
def test_leitura_das_curvas_invalida_e_recusada(
    mudancas: dict[str, object], trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **mudancas)
