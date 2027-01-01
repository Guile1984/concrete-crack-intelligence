"""Regras pré-registradas do projeto, decididas antes de ver qualquer resultado."""

import math
from dataclasses import dataclass

_UNICO_IMPLEMENTADO: tuple[tuple[str, object, str], ...] = (
    (
        "metrica_candidatos_checkpoint",
        "dice",
        "os candidatos são ranqueados pelo Dice de cada época (A77)",
    ),
    (
        "metrica_escolha_checkpoint",
        "cldice",
        "a escolha final é pelo maior clDice (A77)",
    ),
    (
        "lotes_estratificados",
        True,
        "todo lote leva a mesma proporção de tiles com e sem fissura (A72)",
    ),
    (
        "tamanho_minimo_selecao_s1",
        0,
        "a seleção dos checkpoints não limpa componentes (A77)",
    ),
)
"""Campos que o código não lê: o único valor aceito e o que ele faz (A94)."""


def crescente(valores: tuple[float, ...]) -> bool:
    """Se os valores não são vazios e crescem sem repetição."""
    return bool(valores) and all(
        a < b for a, b in zip(valores, valores[1:], strict=False)
    )


@dataclass(frozen=True, slots=True)
class RegrasPreRegistradas:
    """Constantes decididas no Discovery e na arquitetura, antes dos resultados.

    Alterar qualquer valor exige editar o teste de trava dele
    (``tests/test_regras_pre_registradas.py`` ou, da A80 em diante,
    ``tests/test_regras_sonda.py``) e registrar a decisão datada no NOTES.md.

    Esta classe é a versão 1, congelada (A93): os treinos do S1 e as sondas
    gravaram o hash dela. Uma regra nova entra numa versão nova, que herda
    desta e só acrescenta campos.

    Attributes:
        proporcao_treino: Fração das imagens-mãe no conjunto de treino.
        proporcao_validacao: Fração das imagens-mãe na validação.
        proporcao_teste: Fração das imagens-mãe no teste.
        seed_split: Semente do embaralhamento dos grupos no split.
        max_experimentos_adicionais: Máximo de experimentos além da referência.
        n_seeds_por_configuracao: Repetições com seeds diferentes por configuração.
        teto_custo_usd: Teto de custo de GPU para o projeto inteiro.
        metrica_decisao: Métrica que decide o critério 1.
        metrica_candidatos_checkpoint: Métrica que seleciona os candidatos.
        n_candidatos_checkpoint: Quantos checkpoints candidatos são guardados.
        metrica_escolha_checkpoint: Métrica que escolhe o checkpoint final.
        avaliacoes_teste_por_conjunto: Quantas vezes cada conjunto de teste é usado.
        n_inspecao_mascaras: Quantas imagens do CCSD entram na inspeção das máscaras.
        limiar_reprovacao_mascaras: Número mínimo de imagens inadequadas na amostra
            que reprova as máscaras do CCSD (aciona a contingência R18).
        proporcao_relevante_mascaras: Fração de imagens inadequadas considerada
            relevante; a regra foi calibrada para detectá-la.
        seed_inspecao_mascaras: Semente do sorteio das imagens a inspecionar.
        limiares_binarizacao: Grade de limiares de desvio do fundo (1 a 255),
            em ordem crescente, em que se mede a área de fissura das máscaras.
        limiar_binarizacao: Desvio do fundo a partir do qual um pixel da máscara
            vira fissura no treino; metade do contraste total (255).
        limiar_patamar_baixo: Limiar baixo da faixa em que se testa o patamar
            da curva de área.
        limiar_patamar_alto: Limiar alto da mesma faixa.
        razao_minima_patamar: Razão mínima entre a área no limiar alto e no
            baixo para a binarização ser classificada como robusta.
        fracao_maxima_fissura_por_mascara: Fração de pixels de fissura, no
            limiar de binarização, acima da qual uma máscara entra na lista de
            anomalias (suspeita de polaridade ou limiar inadequado).
        fator_leitura_duplicatas: Redução das fotos na leitura para o hash de
            quase-duplicatas (a orientação EXIF é aplicada depois da leitura).
        lado_hash_duplicatas: Lado do dHash; cada direção (horizontal e
            vertical) gera lado x lado bits, num total de 2 x lado x lado.
        n_bases_controle_duplicatas: Quantas fotos servem de base para as
            duplicatas fabricadas do controle positivo.
        seed_controle_duplicatas: Semente do sorteio das bases e dos lados de
            recorte do controle positivo.
        qualidade_jpeg_controle: Qualidade da recompressão JPEG fabricada.
        fatores_brilho_controle: Fatores de brilho das variações fabricadas.
        recortes_controle: Frações recortadas de um lado nas variações.
        cobertura_limiar_duplicatas: Fração mínima das variações fabricadas
            reconhecidas no limiar; o limiar é o menor inteiro que a atinge.
        fracao_maxima_grupo_duplicatas: O hash é reprovado se o maior grupo
            tiver mais que esta fração das fotos.
        fracao_maxima_pares_duplicatas: O hash é reprovado se mais que esta
            fração dos pares de fotos reais ficar a distância <= limiar.
        modelo_embeddings: Nome do modelo do timm que gera os embeddings
            (DINOv2 ViT-S/14, pesos oficiais da Meta, licença Apache 2.0).
        lado_entrada_embeddings: Lado da imagem quadrada na entrada da rede;
            518 é a resolução nativa do modelo e precisa ser múltiplo do
            patch de 14 pixels.
        fator_leitura_embeddings: Redução das fotos na leitura para os
            embeddings, antes do redimensionamento para a entrada da rede.
        densidade_minima_serie: Densidade do maior grupo (ligações internas
            dividido pelos pares possíveis) a partir da qual ele é declarado
            série real; abaixo, corrente. Não muda a ação, só o que se declara.
        multiplos_faixas_vizinho: Limites das faixas de distância ao vizinho
            mais próximo, como múltiplos do limiar T (análise descritiva).
        multiplos_sensibilidade_limiar: Múltiplos de T em que se descreve como
            o agrupamento ficaria; nenhum deles é uma opção de limiar.
        multiplo_quase_ligadas: Uma foto é "quase ligada" se o vizinho mais
            próximo estiver acima de T e até este múltiplo de T.
        fracao_maxima_quase_ligadas: A limitação de T é declarada relevante se
            mais que esta fração das fotos estiver quase ligada. Não muda a
            decisão da A46, só o que se declara.
        lado_tile_nativo: Lado do tile quadrado na escala nativa, em pixels;
            múltiplo de 32 para caber nas reduções da U-Net.
        fator_escala_reduzida: Fator de redução da foto inteira na segunda
            escala (média de área), antes do recorte.
        lado_tile_reduzido: Lado do tile na escala reduzida; cobre a mesma
            área da foto que o tile nativo (lado nativo / fator), para que a
            comparação entre escalas mude só a resolução.
        regras_mascara_reduzida: Regras de volta ao binário da máscara
            reduzida que a medição descritiva compara: "maioria" (fração de
            fissura >= 0,5) e "qualquer" (fração > 0). A escolha é da Sprint
            4a, antes do experimento de resolução.
        cores_classes_s2ds: Cor RGB de cada classe nos rótulos do S2DS,
            identificada pelas contagens de imagens e pixels do treino
            publicadas no README (A58).
        classe_fissura_s2ds: Classe que vira fissura na binarização do S2DS;
            todas as outras viram fundo.
        alfa_rotulos_s2ds: Valor do canal alfa exigido em todo pixel dos
            rótulos do S2DS; outro valor faz a binarização recusar o rótulo.
        n_reamostragens_bootstrap: Reamostragens do bootstrap pareado que dá
            o intervalo de confiança das diferenças entre métodos (A62).
        nivel_confianca_bootstrap: Nível do intervalo percentil do bootstrap.
        seed_bootstrap: Semente das reamostragens do bootstrap.
        metodo_esqueleto: Método do ``skeletonize`` do scikit-image usado no
            clDice; fixado porque o padrão pode mudar entre versões.
        unidades_bootstrap: Unidade sorteada no bootstrap, por fonte: no CCSD,
            o grupo de quase-duplicatas (A49), para as fotos de um grupo
            entrarem juntas; no S2DS, a imagem (A61).
        beta_frangi: Parâmetro β do Frangi, que pune formas arredondadas
            (o valor do artigo original, A65).
        fracao_c_frangi: Fração do percentil de S que dá a constante c do
            Frangi: "metade", como no artigo original (A65).
        percentil_c_frangi: Percentil de S, normalizado por σ² e medido uma
            vez nas imagens de treino, que dá a constante c (A65).
        conectividade_componentes: Vizinhança da limpeza de componentes
            pequenos: 8, para não quebrar fissuras diagonais (A65).
        escalas_frangi: Oitavas σ, em pixels, cujos mapas o ajuste calcula
            uma vez por foto e por fundo (A66).
        faixas_escalas_frangi: Faixas de escalas da grade; o mapa de uma faixa
            é o máximo dos mapas das suas escalas.
        sigmas_fundo_frangi: σ do borrão do fundo na grade; 0 desliga a
            correção, e os outros valores têm pelo menos 4 vezes a maior
            escala, para o borrão não apagar a fissura larga.
        limiares_frangi: Limiares da grade, aplicados ao mapa em [0, 1].
        tamanhos_minimos_frangi: Tamanhos mínimos de componente da grade, em
            pixels; 0 desliga a limpeza.
        n_fotos_c_frangi: Fotos do treino sorteadas para calcular o c.
        n_pixels_c_frangi: Pixels sorteados por foto para o percentil do c.
        seed_c_frangi: Semente do sorteio das fotos e dos pixels do c.
        encoder_unet: Encoder da U-Net, do torchvision, sem a cabeça de
            classificação (A4, A68).
        pesos_encoder_unet: Pesos pré-treinados do encoder; o arquivo é baixado
            uma vez e conferido por hash, nunca em silêncio no treino (A68).
        canais_decoder_unet: Canais de saída de cada bloco do decoder, de
            baixo para cima; cada bloco desfaz uma redução do encoder (A68).
        modo_subida_unet: Como o decoder sobe a resolução, antes da
            convolução: vizinho mais próximo, sem os artefatos em tabuleiro
            da convolução transposta e sem a recusa do modo bilinear no
            modo determinístico em CUDA (A68).
        media_normalizacao: Média por canal (RGB em [0, 1]) subtraída da
            entrada dentro do modelo; a do ImageNet, porque os pesos vêm dele.
        desvio_normalizacao: Desvio por canal que divide a entrada dentro do
            modelo; o do ImageNet.
        fator_reducao_unet: Redução total da entrada até o fundo do encoder
            (2 elevado ao número de reduções); o lado da entrada precisa ser
            múltiplo dele para os atalhos casarem com a subida (A68).
        peso_bce: Peso da BCE na perda de treino (A71).
        peso_dice: Peso da Dice soft na perda de treino (A71).
        epsilon_dice: Constante somada ao numerador e ao denominador da Dice
            soft; evita 0/0 e dá nota perfeita a um tile vazio sem marcação.
        agregacao_dice: Onde a Dice soft é calculada: "lote" soma as três
            parcelas de todos os tiles do lote numa conta só, para o erro
            pesar pelo tamanho e não pelo tile onde caiu (A71).
        peso_positivo_bce: Peso extra da fissura na BCE (``pos_weight``); 1 é
            sem peso extra, para a BCE manter as probabilidades calibradas.
        razao_vazios_por_fissura: Tiles sem fissura sorteados, a cada época do
            treino, para cada tile com fissura; todos os tiles com fissura
            entram em toda época (A72).
        lotes_estratificados: Se cada lote do treino leva a mesma proporção de
            tiles com e sem fissura, o que elimina o lote todo vazio, em que a
            Dice no lote fica hipersensível (A72).
        orientacoes_aumento: Orientações exatas sorteadas, com a mesma chance,
            no aumento de dados do treino: 8 são as 4 rotações de 90° com e sem
            espelho, que só trocam pixels de lugar, sem interpolação (A73).
        faixa_brilho: Faixa do fator b que multiplica a imagem, sorteado de
            forma uniforme a cada uso do tile; a máscara não muda (A73).
        faixa_contraste: Faixa do fator c do contraste em torno da média em
            cinza do tile, sorteado da mesma forma (A73).
        otimizador: Otimizador do treino (A74).
        betas_adam: β₁ e β₂ das médias móveis do gradiente e do seu quadrado.
        epsilon_adam: Constante que evita a divisão por zero no passo do Adam.
        taxa_aprendizado: η máximo do decoder e da cabeça, que nascem
            aleatórios (A74).
        fracao_taxa_encoder: Fração do η que o encoder pré-treinado recebe,
            para não apagar o que aprendeu no ImageNet (A74).
        decaimento_pesos: λ do AdamW, aplicado a todos os parâmetros.
        epocas_aquecimento: Épocas iniciais em que o η cresce em linha reta de
            0 ao máximo, passo a passo (A74).
        programacao_taxa: Como o η cai depois do aquecimento: cosseno até 0,
            atualizado a cada passo (A74).
        n_epocas: Épocas de cada treino (A74).
        tamanho_lote: Tiles por lote; precisa se dividir na razão de vazios
            da A72 em partes inteiras (A74).
        epocas_encoder_congelado: Épocas iniciais em que o η do encoder é 0:
            só o decoder e a cabeça aprendem, enquanto as médias do Adam do
            encoder se aquecem (A75).
        epocas_aquecimento_encoder: Épocas, logo depois do congelamento, em
            que o η do encoder cresce em linha reta de 0 ao máximo (A75).
        estatisticas_bn_encoder: Estatísticas das BatchNorms do encoder:
            "imagenet" as mantém em avaliação o treino todo, com a média e a
            variância do ImageNet; "lote" as deixaria em modo de treino (A75).
        seeds_treino: Sementes dos treinos, as mesmas em toda configuração
            comparada, para a comparação ser pareada por semente; um
            experimento de seed única usa a primeira (A76).
        propositos_semente: Código de cada propósito de sorteio, sempre o
            último elemento da tupla da semente; nunca zero, porque o NumPy
            completa a semente com zeros e um zero no fim faria duas tuplas
            diferentes darem o mesmo gerador (A76).
        modo_deterministico: Se o treino liga os algoritmos determinísticos do
            PyTorch, desliga o benchmark do cuDNN e fixa o workspace do cuBLAS
            (A76).
        precisao_por_gpu: Precisão das contas das camadas (autocast) em cada
            GPU; os pesos e a perda ficam sempre em float32 (A76).
        permitir_tf32: Se as contas pedidas em float32 podem usar o TF32 dos
            tensor cores; desligado, para float32 ser float32 (A76).
        copias_last: Quantas cópias do checkpoint de retomada ficam no Drive:
            o novo só substitui o anterior depois de relido e conferido (A77).
        tamanho_minimo_selecao_s1: Tamanho mínimo de componente, em pixels,
            na escolha dos checkpoints do S1; 0 é sem limpeza, que a rede só
            ajusta na Sprint 4a (A65, A77).
        sobreposicao_previsao: Fração do lado do tile em que tiles vizinhos se
            sobrepõem na previsão de tudo o que decide ou é reportado: a
            escolha final, a Sprint 4, os testes e a inferência (A78).
        sobreposicao_validacao_epoca: Sobreposição na validação de cada época,
            que só ranqueia os candidatos; 0 é a grade da A52 (A78).
        sigma_peso_tile: Desvio-padrão da gaussiana que pesa cada ponto do
            tile na remontagem, como fração do lado; o centro pesa mais (A78).
        peso_minimo_tile: Piso do peso gaussiano, para nenhum pixel ficar com
            soma de pesos zero (A78).
        queda_minima_curva: Menor variação do Dice de validação entre épocas
            tratada como mudança nas regras de leitura das curvas; metade da
            largura do intervalo do Frangi, arredondada para cima (A79).
        distancia_minima_pico_fim: Épocas, no mínimo, entre o pico da
            validação e o fim para declarar overfitting (A79).
        epocas_pico_tardio: O pico entre estas últimas épocas é tardio, um
            dos sinais de treino curto (A79).
        janela_treino_curto: Épocas finais em que a subida da validação é
            medida para declarar treino curto (A79).
        janela_plato: Épocas finais em que a queda da perda de treino é
            medida para rotular o platô alto (A79).
        queda_relativa_plato: Queda relativa da perda de treino na janela do
            platô abaixo da qual a perda é considerada parada (A79).
        cldice_frangi_sem_limpeza: Melhor clDice de validação do Frangi entre
            as configurações sem limpeza da grade da A66; a referência justa
            para o S1, que também roda sem limpeza (A77, A79).
        amplitude_maxima_seeds: Amplitude do clDice final entre as seeds acima
            da qual o treino é declarado instável; a largura do intervalo de
            confiança do Frangi na validação (A67, A79).
        passos_aquecimento_sonda: Passos iniciais de cada corrida da sonda,
            fora da medição do tempo (A80).
        passos_sonda: Passos medidos em cada corrida da sonda (A80, A76).
        passo_retomada_sonda: Passo em que a corrida da retomada é
            interrompida e continuada com objetos novos (A80).
        ganho_minimo_precisao: Razão mínima entre o tempo por passo em
            float32 e o da precisão mista para a precisão mista ficar (A80).
        fracao_maxima_memoria: Fração máxima da memória da GPU no pico para
            o lote ficar (A80, A74).
        fracao_maxima_leitura: Fração do tempo do passo gasta lendo os tiles
            a partir da qual entra a leitura antecipada em paralelo (A80).
        diferenca_empate_gpu: Diferença relativa de custo previsto abaixo da
            qual as GPUs empatam e vence a preferida (A80).
        gpu_preferida: A GPU que vence o empate de custo (DISCOVERY, A80).
        preco_100_unidades_usd: Preço avulso de 100 unidades de computação
            do Colab, que converte o teto em dólares em unidades (A80).
        teto_unidades: O teto de custo em unidades de computação, para todo
            o uso de GPU do projeto, de qualquer origem (A80).
        fracao_margem_orcamento: Fração do teto que a previsão do plano pode
            ocupar; o resto cobre quedas, retomadas e inferência (A80).
        treinos_previstos: Treinos de 30 épocas previstos no plano: S1, até
            3 experimentos adicionais e a configuração final (A80).
        epocas_sonda: Épocas reais da parte 2 da sonda, na GPU escolhida (A80).
    """

    proporcao_treino: float = 0.70
    proporcao_validacao: float = 0.15
    proporcao_teste: float = 0.15
    seed_split: int = 20261022
    max_experimentos_adicionais: int = 3
    n_seeds_por_configuracao: int = 3
    teto_custo_usd: float = 20.0
    metrica_decisao: str = "cldice"
    metrica_candidatos_checkpoint: str = "dice"
    n_candidatos_checkpoint: int = 3
    metrica_escolha_checkpoint: str = "cldice"
    avaliacoes_teste_por_conjunto: int = 1
    n_inspecao_mascaras: int = 40
    limiar_reprovacao_mascaras: int = 8
    proporcao_relevante_mascaras: float = 0.25
    seed_inspecao_mascaras: int = 20261022
    limiares_binarizacao: tuple[int, ...] = tuple(range(16, 256, 16))
    limiar_binarizacao: int = 128
    limiar_patamar_baixo: int = 64
    limiar_patamar_alto: int = 192
    razao_minima_patamar: float = 0.80
    fracao_maxima_fissura_por_mascara: float = 0.10
    fator_leitura_duplicatas: int = 8
    lado_hash_duplicatas: int = 8
    n_bases_controle_duplicatas: int = 40
    seed_controle_duplicatas: int = 20261106
    qualidade_jpeg_controle: int = 70
    fatores_brilho_controle: tuple[float, ...] = (0.85, 1.15)
    recortes_controle: tuple[float, ...] = (0.05, 0.10)
    cobertura_limiar_duplicatas: float = 0.95
    fracao_maxima_grupo_duplicatas: float = 0.10
    fracao_maxima_pares_duplicatas: float = 0.02
    modelo_embeddings: str = "vit_small_patch14_dinov2.lvd142m"
    lado_entrada_embeddings: int = 518
    fator_leitura_embeddings: int = 4
    densidade_minima_serie: float = 0.5
    multiplos_faixas_vizinho: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 20.0)
    multiplos_sensibilidade_limiar: tuple[float, ...] = (2.0, 5.0)
    multiplo_quase_ligadas: float = 2.0
    fracao_maxima_quase_ligadas: float = 0.05
    lado_tile_nativo: int = 512
    fator_escala_reduzida: int = 2
    lado_tile_reduzido: int = 256
    regras_mascara_reduzida: tuple[str, ...] = ("maioria", "qualquer")
    cores_classes_s2ds: tuple[tuple[str, tuple[int, int, int]], ...] = (
        ("fundo", (0, 0, 0)),
        ("fissura", (255, 255, 255)),
        ("desplacamento", (255, 0, 0)),
        ("corrosao", (255, 255, 0)),
        ("eflorescencia", (0, 255, 255)),
        ("vegetacao", (0, 255, 0)),
        ("ponto_de_controle", (0, 0, 255)),
    )
    classe_fissura_s2ds: str = "fissura"
    alfa_rotulos_s2ds: int = 255
    n_reamostragens_bootstrap: int = 10_000
    nivel_confianca_bootstrap: float = 0.95
    seed_bootstrap: int = 20261117
    metodo_esqueleto: str = "zhang"
    unidades_bootstrap: tuple[tuple[str, str], ...] = (
        ("ccsd", "grupo"),
        ("s2ds", "imagem"),
    )
    beta_frangi: float = 0.5
    fracao_c_frangi: float = 0.5
    percentil_c_frangi: float = 99.0
    conectividade_componentes: int = 8
    escalas_frangi: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0)
    faixas_escalas_frangi: tuple[tuple[float, ...], ...] = (
        (1.0, 2.0, 4.0),
        (1.0, 2.0, 4.0, 8.0),
        (2.0, 4.0, 8.0, 16.0),
        (1.0, 2.0, 4.0, 8.0, 16.0),
    )
    sigmas_fundo_frangi: tuple[float, ...] = (0.0, 64.0)
    limiares_frangi: tuple[float, ...] = (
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
    tamanhos_minimos_frangi: tuple[int, ...] = (0, 100, 1000)
    n_fotos_c_frangi: int = 40
    n_pixels_c_frangi: int = 100_000
    seed_c_frangi: int = 20261120
    encoder_unet: str = "resnet18"
    pesos_encoder_unet: str = "IMAGENET1K_V1"
    canais_decoder_unet: tuple[int, ...] = (256, 128, 64, 32, 16)
    modo_subida_unet: str = "nearest"
    media_normalizacao: tuple[float, float, float] = (0.485, 0.456, 0.406)
    desvio_normalizacao: tuple[float, float, float] = (0.229, 0.224, 0.225)
    fator_reducao_unet: int = 32
    peso_bce: float = 1.0
    peso_dice: float = 1.0
    epsilon_dice: float = 1.0
    agregacao_dice: str = "lote"
    peso_positivo_bce: float = 1.0
    razao_vazios_por_fissura: float = 1.0
    lotes_estratificados: bool = True
    orientacoes_aumento: int = 8
    faixa_brilho: tuple[float, float] = (0.8, 1.2)
    faixa_contraste: tuple[float, float] = (0.8, 1.2)
    otimizador: str = "adamw"
    betas_adam: tuple[float, float] = (0.9, 0.999)
    epsilon_adam: float = 1e-8
    taxa_aprendizado: float = 1e-3
    fracao_taxa_encoder: float = 0.1
    decaimento_pesos: float = 0.01
    epocas_aquecimento: int = 1
    programacao_taxa: str = "cosseno"
    n_epocas: int = 30
    tamanho_lote: int = 8
    epocas_encoder_congelado: int = 1
    epocas_aquecimento_encoder: int = 1
    estatisticas_bn_encoder: str = "imagenet"
    seeds_treino: tuple[int, ...] = (20261205, 20261206, 20261207)
    propositos_semente: tuple[tuple[str, int], ...] = (
        ("lotes", 1),
        ("aumento", 2),
        ("pesos_iniciais", 3),
    )
    modo_deterministico: bool = True
    precisao_por_gpu: tuple[tuple[str, str], ...] = (
        ("L4", "bfloat16"),
        ("T4", "float16"),
    )
    permitir_tf32: bool = False
    copias_last: int = 2
    tamanho_minimo_selecao_s1: int = 0
    sobreposicao_previsao: float = 0.5
    sobreposicao_validacao_epoca: float = 0.0
    sigma_peso_tile: float = 0.125
    peso_minimo_tile: float = 0.001
    queda_minima_curva: float = 0.02
    distancia_minima_pico_fim: int = 5
    epocas_pico_tardio: int = 3
    janela_treino_curto: int = 10
    janela_plato: int = 5
    queda_relativa_plato: float = 0.02
    cldice_frangi_sem_limpeza: float = 0.7958201526188923
    amplitude_maxima_seeds: float = 0.0364
    passos_aquecimento_sonda: int = 5
    passos_sonda: int = 50
    passo_retomada_sonda: int = 25
    ganho_minimo_precisao: float = 1.10
    fracao_maxima_memoria: float = 0.90
    fracao_maxima_leitura: float = 0.20
    diferenca_empate_gpu: float = 0.10
    gpu_preferida: str = "L4"
    preco_100_unidades_usd: float = 9.99
    teto_unidades: float = 200.0
    fracao_margem_orcamento: float = 0.80
    treinos_previstos: int = 10
    epocas_sonda: int = 2

    def __post_init__(self) -> None:
        """Recusa um split que não soma 1 e regras incoerentes entre si."""
        soma = self.proporcao_treino + self.proporcao_validacao + self.proporcao_teste
        if abs(soma - 1.0) > 1e-9:
            raise ValueError(f"As proporções do split somam {soma}, não 1.")
        if self.limiar_reprovacao_mascaras > self.n_inspecao_mascaras:
            raise ValueError("O limiar de reprovação excede o tamanho da amostra.")
        grade = self.limiares_binarizacao
        if (
            not grade
            or list(grade) != sorted(set(grade))
            or grade[0] < 1
            or grade[-1] > 255
        ):
            raise ValueError(
                "A grade de limiares deve ser crescente, sem repetição, de 1 a 255."
            )
        if self.limiar_binarizacao not in grade:
            raise ValueError("O limiar de binarização precisa estar na grade.")
        patamar = (self.limiar_patamar_baixo, self.limiar_patamar_alto)
        if not set(patamar) <= set(grade):
            raise ValueError("Os limiares do patamar precisam estar na grade.")
        if self.limiar_patamar_baixo >= self.limiar_patamar_alto:
            raise ValueError("O limiar baixo do patamar deve ser menor que o alto.")
        if not 0 < self.razao_minima_patamar <= 1:
            raise ValueError("A razão mínima do patamar deve estar em (0, 1].")
        if not 0 < self.fracao_maxima_fissura_por_mascara < 1:
            raise ValueError(
                "A fração máxima de fissura por máscara deve estar em (0, 1)."
            )
        self._validar_duplicatas()

    def _validar_duplicatas(self) -> None:
        """Recusa regras de quase-duplicatas fora dos intervalos válidos."""
        if self.fator_leitura_duplicatas < 1:
            raise ValueError("O fator de leitura das duplicatas deve ser >= 1.")
        if self.lado_hash_duplicatas < 2:
            raise ValueError("O lado do hash deve ser pelo menos 2.")
        if self.n_bases_controle_duplicatas < 1:
            raise ValueError("O controle positivo precisa de pelo menos 1 base.")
        if not 1 <= self.qualidade_jpeg_controle <= 95:
            raise ValueError("A qualidade JPEG do controle deve estar entre 1 e 95.")
        brilhos = self.fatores_brilho_controle
        if not brilhos or any(f <= 0 or f == 1 for f in brilhos):
            raise ValueError(
                "Os fatores de brilho devem ser positivos e diferentes de 1."
            )
        recortes = self.recortes_controle
        if not recortes or any(not 0 < r < 0.5 for r in recortes):
            raise ValueError("Os recortes devem estar em (0, 0,5).")
        if not 0 < self.cobertura_limiar_duplicatas <= 1:
            raise ValueError("A cobertura do limiar deve estar em (0, 1].")
        fracoes = (
            self.fracao_maxima_grupo_duplicatas,
            self.fracao_maxima_pares_duplicatas,
        )
        if any(not 0 < f < 1 for f in fracoes):
            raise ValueError(
                "As frações máximas de grupo e de pares devem estar em (0, 1)."
            )
        self._validar_embeddings()

    def _validar_embeddings(self) -> None:
        """Recusa regras de embeddings fora dos intervalos válidos."""
        if not self.modelo_embeddings.strip():
            raise ValueError("O nome do modelo de embeddings não pode ser vazio.")
        lado = self.lado_entrada_embeddings
        if lado < 14 or lado % 14 != 0:
            raise ValueError("O lado da entrada deve ser múltiplo de 14 (o patch).")
        if self.fator_leitura_embeddings < 1:
            raise ValueError("O fator de leitura dos embeddings deve ser >= 1.")
        if not 0 < self.densidade_minima_serie < 1:
            raise ValueError("A densidade mínima de série deve estar em (0, 1).")
        self._validar_vizinhos()

    def _validar_vizinhos(self) -> None:
        """Recusa regras da análise de vizinhos fora dos intervalos válidos."""
        faixas = self.multiplos_faixas_vizinho
        if not faixas or faixas[0] != 1.0 or list(faixas) != sorted(set(faixas)):
            raise ValueError(
                "As faixas de vizinho devem começar em 1 e ser crescentes."
            )
        sensibilidade = self.multiplos_sensibilidade_limiar
        if not sensibilidade or any(m <= 1 for m in sensibilidade):
            raise ValueError("Os múltiplos de sensibilidade devem ser maiores que 1.")
        if self.multiplo_quase_ligadas not in faixas[1:]:
            raise ValueError(
                "O múltiplo de quase ligadas deve ser uma das faixas acima de 1."
            )
        if not 0 < self.fracao_maxima_quase_ligadas < 1:
            raise ValueError("A fração máxima de quase ligadas deve estar em (0, 1).")
        self._validar_tiles()

    def _validar_tiles(self) -> None:
        """Recusa regras de tiles fora dos intervalos válidos."""
        for lado in (self.lado_tile_nativo, self.lado_tile_reduzido):
            if lado < 32 or lado % 32 != 0:
                raise ValueError("O lado do tile deve ser múltiplo de 32.")
        if self.fator_escala_reduzida < 2:
            raise ValueError("O fator da escala reduzida deve ser >= 2.")
        if (
            self.lado_tile_reduzido * self.fator_escala_reduzida
            != self.lado_tile_nativo
        ):
            raise ValueError(
                "O tile reduzido deve cobrir a mesma área da foto que o nativo."
            )
        regras = self.regras_mascara_reduzida
        validas = {"maioria", "qualquer", "suave"}
        if not regras or len(set(regras)) != len(regras) or not set(regras) <= validas:
            raise ValueError(
                "As regras da máscara reduzida devem ser distintas, entre "
                "maioria, qualquer e suave."
            )
        self._validar_s2ds()

    def _validar_s2ds(self) -> None:
        """Recusa um mapa de cores do S2DS ambíguo ou incompleto."""
        nomes = [nome for nome, _ in self.cores_classes_s2ds]
        cores = [cor for _, cor in self.cores_classes_s2ds]
        if len(set(nomes)) != len(nomes) or len(set(cores)) != len(cores):
            raise ValueError("As classes e as cores do S2DS devem ser distintas.")
        if any(not 0 <= canal <= 255 for cor in cores for canal in cor):
            raise ValueError("Os canais das cores do S2DS devem estar em [0, 255].")
        if self.classe_fissura_s2ds not in nomes:
            raise ValueError("A classe de fissura do S2DS deve estar no mapa.")
        if not 0 <= self.alfa_rotulos_s2ds <= 255:
            raise ValueError("O alfa dos rótulos do S2DS deve estar em [0, 255].")
        self._validar_metricas()

    def _validar_metricas(self) -> None:
        """Recusa regras de métricas e de bootstrap fora dos valores válidos."""
        if self.n_reamostragens_bootstrap < 1000:
            raise ValueError("O bootstrap precisa de pelo menos 1000 reamostragens.")
        if not 0 < self.nivel_confianca_bootstrap < 1:
            raise ValueError("O nível de confiança deve estar em (0, 1).")
        if self.metodo_esqueleto not in {"zhang", "lee"}:
            raise ValueError("O método do esqueleto deve ser zhang ou lee.")
        fontes = [fonte for fonte, _ in self.unidades_bootstrap]
        unidades = {unidade for _, unidade in self.unidades_bootstrap}
        if (
            not fontes
            or len(set(fontes)) != len(fontes)
            or not unidades <= {"grupo", "imagem"}
        ):
            raise ValueError(
                "As unidades do bootstrap devem ter fontes distintas e ser "
                "grupo ou imagem."
            )
        self._validar_frangi()

    def _validar_frangi(self) -> None:
        """Recusa regras do Frangi e da limpeza fora dos valores válidos."""
        if self.beta_frangi <= 0:
            raise ValueError("O β do Frangi deve ser positivo.")
        if not 0 < self.fracao_c_frangi <= 1:
            raise ValueError("A fração do c do Frangi deve estar em (0, 1].")
        if not 0 < self.percentil_c_frangi <= 100:
            raise ValueError("O percentil do c do Frangi deve estar em (0, 100].")
        if self.conectividade_componentes not in {4, 8}:
            raise ValueError("A conectividade dos componentes deve ser 4 ou 8.")
        self._validar_grade_frangi()

    def _validar_grade_frangi(self) -> None:
        """Recusa uma grade do Frangi mal formada."""
        escalas = self.escalas_frangi
        if not crescente(escalas) or escalas[0] <= 0:
            raise ValueError("As escalas devem ser positivas e crescentes.")
        faixas = self.faixas_escalas_frangi
        if (
            not faixas
            or len(set(faixas)) != len(faixas)
            or any(not crescente(f) or not set(f) <= set(escalas) for f in faixas)
        ):
            raise ValueError(
                "As faixas devem ser distintas, crescentes e feitas das escalas."
            )
        fundos = self.sigmas_fundo_frangi
        if not crescente(fundos) or any(
            0 < f < 4 * escalas[-1] or f < 0 for f in fundos
        ):
            raise ValueError(
                "Os σ do fundo devem ser crescentes e 0 ou pelo menos 4 vezes "
                "a maior escala."
            )
        limiares = self.limiares_frangi
        if not crescente(limiares) or limiares[0] <= 0 or limiares[-1] >= 1:
            raise ValueError("Os limiares devem ser crescentes e estar em (0, 1).")
        tamanhos = self.tamanhos_minimos_frangi
        if not crescente(tamanhos) or tamanhos[0] < 0:
            raise ValueError("Os tamanhos mínimos devem ser crescentes e >= 0.")
        if self.n_fotos_c_frangi < 1 or self.n_pixels_c_frangi < 1:
            raise ValueError("A amostra do c precisa de fotos e pixels.")
        self._validar_unet()

    def _validar_unet(self) -> None:
        """Recusa uma arquitetura da U-Net incoerente com o encoder e os tiles."""
        if self.encoder_unet != "resnet18":
            raise ValueError("O encoder da U-Net deve ser a resnet18 (A4).")
        if self.pesos_encoder_unet != "IMAGENET1K_V1":
            raise ValueError("Os pesos do encoder devem ser os IMAGENET1K_V1.")
        canais = self.canais_decoder_unet
        if (
            not canais
            or canais[-1] < 1
            or list(canais) != sorted(set(canais), reverse=True)
        ):
            raise ValueError("Os canais do decoder devem ser positivos e decrescentes.")
        if self.fator_reducao_unet != 2 ** len(canais):
            raise ValueError(
                "O fator de redução deve ser 2 elevado ao número de blocos do "
                "decoder: cada bloco desfaz uma redução."
            )
        for lado in (self.lado_tile_nativo, self.lado_tile_reduzido):
            if lado % self.fator_reducao_unet != 0:
                raise ValueError(
                    "Os lados dos tiles devem ser múltiplos do fator de redução."
                )
        if self.modo_subida_unet not in {"nearest"}:
            raise ValueError("O modo de subida do decoder deve ser nearest.")
        media, desvio = self.media_normalizacao, self.desvio_normalizacao
        if (
            len(media) != 3
            or len(desvio) != 3
            or any(not 0 <= m <= 1 for m in media)
            or any(d <= 0 for d in desvio)
        ):
            raise ValueError(
                "A normalização precisa de 3 médias em [0, 1] e 3 desvios positivos."
            )
        self._validar_perda()

    def _validar_perda(self) -> None:
        """Recusa uma perda de treino com pesos ou parâmetros inválidos."""
        if min(self.peso_bce, self.peso_dice) < 0 or not (
            self.peso_bce or self.peso_dice
        ):
            raise ValueError("Os pesos da perda devem ser >= 0 e não ambos zero.")
        if self.epsilon_dice <= 0:
            raise ValueError("O ε da Dice deve ser positivo.")
        if self.agregacao_dice not in {"lote"}:
            raise ValueError("A agregação da Dice deve ser lote.")
        if self.peso_positivo_bce < 1:
            raise ValueError("O peso positivo da BCE deve ser >= 1.")
        self._validar_amostragem()

    def _validar_amostragem(self) -> None:
        """Recusa uma amostragem de tiles do treino sem tiles vazios."""
        if self.razao_vazios_por_fissura <= 0:
            raise ValueError(
                "A razão de vazios por tile com fissura deve ser positiva: o "
                "treino precisa de tiles sem fissura."
            )
        self._validar_aumento()

    def _validar_aumento(self) -> None:
        """Recusa um aumento de dados com orientações ou faixas inválidas."""
        if self.orientacoes_aumento not in {1, 4, 8}:
            raise ValueError("As orientações do aumento devem ser 1, 4 ou 8.")
        for nome, faixa in (
            ("brilho", self.faixa_brilho),
            ("contraste", self.faixa_contraste),
        ):
            if len(faixa) != 2 or not 0 < faixa[0] <= 1 <= faixa[1]:
                raise ValueError(
                    f"A faixa de {nome} deve ter dois valores, o primeiro "
                    "positivo, e conter o 1 (sem mudança)."
                )
        self._validar_otimizacao()

    def _validar_otimizacao(self) -> None:
        """Recusa um otimizador, uma programação ou um lote inválidos."""
        if self.otimizador not in {"adamw"}:
            raise ValueError("O otimizador deve ser adamw.")
        if len(self.betas_adam) != 2 or any(
            not 0 < beta < 1 for beta in self.betas_adam
        ):
            raise ValueError("Os dois betas do Adam devem estar em (0, 1).")
        if self.epsilon_adam <= 0 or self.taxa_aprendizado <= 0:
            raise ValueError("O ε do Adam e a taxa de aprendizado devem ser positivos.")
        if not 0 < self.fracao_taxa_encoder <= 1:
            raise ValueError("A fração da taxa do encoder deve estar em (0, 1].")
        if self.decaimento_pesos < 0:
            raise ValueError("O decaimento de pesos não pode ser negativo.")
        if self.programacao_taxa not in {"cosseno"}:
            raise ValueError("A programação da taxa deve ser cosseno.")
        if not 0 <= self.epocas_aquecimento < self.n_epocas:
            raise ValueError(
                "O aquecimento deve ter de 0 a menos que o número de épocas."
            )
        por_lote = self.tamanho_lote / (1 + self.razao_vazios_por_fissura)
        if self.lotes_estratificados and (por_lote < 1 or not por_lote.is_integer()):
            raise ValueError(
                "O tamanho do lote deve se dividir na razão de vazios da A72 em "
                "partes inteiras."
            )
        self._validar_congelamento()

    def _validar_congelamento(self) -> None:
        """Recusa um congelamento do encoder sem épocas de cosseno ou inválido."""
        if min(self.epocas_encoder_congelado, self.epocas_aquecimento_encoder) < 0:
            raise ValueError(
                "As épocas de encoder congelado e de aquecimento do encoder não "
                "podem ser negativas."
            )
        if (
            self.epocas_encoder_congelado + self.epocas_aquecimento_encoder
            >= self.n_epocas
        ):
            raise ValueError(
                "O encoder precisa de pelo menos uma época de cosseno: congelado "
                "mais aquecimento deve ficar abaixo do número de épocas."
            )
        if self.estatisticas_bn_encoder not in {"imagenet", "lote"}:
            raise ValueError(
                "As estatísticas das BatchNorms do encoder devem ser imagenet ou lote."
            )
        self._validar_reprodutibilidade()

    def _validar_reprodutibilidade(self) -> None:
        """Recusa sementes, propósitos de sorteio ou precisões inválidos."""
        seeds = self.seeds_treino
        outras = {
            self.seed_split,
            self.seed_inspecao_mascaras,
            self.seed_controle_duplicatas,
            self.seed_bootstrap,
            self.seed_c_frangi,
        }
        if (
            len(seeds) != self.n_seeds_por_configuracao
            or len(set(seeds)) != len(seeds)
            or any(not 0 < seed < 2**32 for seed in seeds)
            or set(seeds) & outras
        ):
            raise ValueError(
                "As seeds do treino devem ser n_seeds_por_configuracao, distintas, "
                "de 1 a 2³² − 1 e diferentes das outras sementes do projeto."
            )
        nomes = [nome for nome, _ in self.propositos_semente]
        codigos = [codigo for _, codigo in self.propositos_semente]
        if (
            not nomes
            or len(set(nomes)) != len(nomes)
            or len(set(codigos)) != len(codigos)
            or min(codigos) < 1
        ):
            raise ValueError("Os propósitos das sementes devem ser distintos e >= 1.")
        gpus = [gpu for gpu, _ in self.precisao_por_gpu]
        precisoes = {precisao for _, precisao in self.precisao_por_gpu}
        if (
            not gpus
            or len(set(gpus)) != len(gpus)
            or not precisoes <= {"float32", "float16", "bfloat16"}
        ):
            raise ValueError(
                "A precisão por GPU deve ter GPUs distintas e precisões entre "
                "float32, float16 e bfloat16."
            )
        self._validar_checkpoints()

    def _validar_checkpoints(self) -> None:
        """Recusa um last sem cópia ou uma seleção do S1 fora da grade."""
        if self.copias_last < 1:
            raise ValueError("As cópias do last devem ser pelo menos 1.")
        if self.tamanho_minimo_selecao_s1 not in self.tamanhos_minimos_frangi:
            raise ValueError(
                "O tamanho mínimo da seleção do S1 deve estar na grade de "
                "tamanhos mínimos do Frangi."
            )
        self._validar_previsao()

    def _validar_previsao(self) -> None:
        """Recusa uma sobreposição ou pesos de remontagem inválidos."""
        for sobreposicao in (
            self.sobreposicao_previsao,
            self.sobreposicao_validacao_epoca,
        ):
            if not 0 <= sobreposicao < 1:
                raise ValueError("A sobreposição da previsão deve estar em [0, 1).")
            for lado in (self.lado_tile_nativo, self.lado_tile_reduzido):
                passo = lado * (1 - sobreposicao)
                if passo < 1 or not passo.is_integer():
                    raise ValueError(
                        "O passo da previsão deve ser um número inteiro de pixels "
                        "nos dois lados de tile."
                    )
        if self.sigma_peso_tile <= 0:
            raise ValueError("O σ do peso do tile deve ser positivo.")
        if not 0 < self.peso_minimo_tile < 1:
            raise ValueError("O peso mínimo do tile deve estar em (0, 1).")
        self._validar_leitura_curvas()

    def _validar_leitura_curvas(self) -> None:
        """Recusa regras de leitura das curvas incoerentes com as épocas."""
        if not 0 < self.queda_minima_curva <= self.amplitude_maxima_seeds < 1:
            raise ValueError(
                "A queda mínima da curva deve ser positiva e não maior que a "
                "amplitude máxima entre seeds, que fica abaixo de 1."
            )
        janelas = (
            self.distancia_minima_pico_fim,
            self.epocas_pico_tardio,
            self.janela_treino_curto,
            self.janela_plato,
        )
        if any(not 1 <= janela < self.n_epocas for janela in janelas):
            raise ValueError(
                "As janelas das curvas devem ter de 1 a menos que o número de épocas."
            )
        if not 0 < self.queda_relativa_plato < 1:
            raise ValueError("A queda relativa do platô deve estar em (0, 1).")
        if not 0 < self.cldice_frangi_sem_limpeza < 1:
            raise ValueError("A referência do Frangi sem limpeza deve estar em (0, 1).")
        self._validar_sonda()

    def _validar_sonda(self) -> None:
        """Recusa regras da sonda e do orçamento incoerentes entre si."""
        total = self.passos_aquecimento_sonda + self.passos_sonda
        if self.passos_aquecimento_sonda < 1 or self.passos_sonda < 2:
            raise ValueError(
                "A sonda precisa de pelo menos 1 passo de aquecimento e 2 medidos."
            )
        if not 0 < self.passo_retomada_sonda < total:
            raise ValueError(
                "O passo da retomada da sonda deve ficar dentro da corrida."
            )
        if self.ganho_minimo_precisao <= 1:
            raise ValueError("O ganho mínimo da precisão mista deve passar de 1.")
        if not 0 < self.fracao_maxima_memoria <= 1:
            raise ValueError("A fração máxima da memória deve estar em (0, 1].")
        if not 0 < self.fracao_maxima_leitura < 1:
            raise ValueError("A fração máxima da leitura deve estar em (0, 1).")
        if not 0 <= self.diferenca_empate_gpu < 1:
            raise ValueError("A diferença de empate das GPUs deve estar em [0, 1).")
        if self.gpu_preferida not in dict(self.precisao_por_gpu):
            raise ValueError("A GPU preferida deve ser uma das de precisao_por_gpu.")
        if self.preco_100_unidades_usd <= 0:
            raise ValueError("O preço das unidades deve ser positivo.")
        unidades = math.floor(self.teto_custo_usd / self.preco_100_unidades_usd * 100)
        if self.teto_unidades != unidades:
            raise ValueError(
                f"O teto em unidades deve ser {unidades}, a conversão do teto em "
                "dólares pelo preço avulso, arredondada para baixo."
            )
        if not 0 < self.fracao_margem_orcamento <= 1:
            raise ValueError("A margem do orçamento deve estar em (0, 1].")
        minimo = 2 * self.n_seeds_por_configuracao + self.max_experimentos_adicionais
        if self.treinos_previstos < minimo:
            raise ValueError(
                f"Os treinos previstos devem ser pelo menos {minimo}: S1 e "
                "configuração final com todas as seeds, mais os experimentos."
            )
        if not 1 <= self.epocas_sonda < self.n_epocas:
            raise ValueError(
                "As épocas da sonda devem ter de 1 a menos que o número de épocas."
            )
        self._validar_implementados()

    def _validar_implementados(self) -> None:
        """Recusa o valor que o código não segue, para o registro não mentir (A94)."""
        for nome, unico, comportamento in _UNICO_IMPLEMENTADO:
            valor = getattr(self, nome)
            if type(valor) is not type(unico) or valor != unico:
                raise ValueError(
                    f"{nome} = {valor!r} não está implementado; só vale {unico!r}: "
                    f"{comportamento}. Outro valor mudaria o hash e o registro, e "
                    "não o resultado."
                )


REGRAS_V1 = RegrasPreRegistradas()
"""A versão 1, com que rodaram as sondas e o S1 (hash ``d4d15f29…``)."""


@dataclass(frozen=True, slots=True)
class RegrasV2(RegrasPreRegistradas):
    """A versão 2: a 1, intacta, mais o que a Sprint 4a pré-registrou (A105).

    Attributes:
        limiares_rede: Limiares da leitura dos vencedores da rede, na 4b e na
            4d; a escolha da época continua com ``limiares_frangi`` (A101).
        tamanhos_minimos_rede: Tamanhos mínimos de componente da grade da 4d,
            em pixels na resolução nativa; 0 desliga a limpeza (A101).
        regra_mascara_reduzida: Quando um bloco da máscara reduzida é fissura:
            "maioria", com metade ou mais dos pixels, ou "qualquer" (A99).
        ganho_minimo_cldice: Ganho médio de clDice para uma mudança substituir
            a referência (A97).
        perda_maxima_dice: Até onde o limite inferior da diferença de Dice pode
            cair, em valor absoluto (A97).
        tolerancia_f1: O k do F1 com tolerância, em pixels (A103).
        minimo_pixels_tile: Pixels de fissura que tornam um tile positivo, no
            gabarito e na previsão (A103).
        escalas_treino: Fatores de redução com que um plano pode treinar; 1 é a
            escala nativa (A52, A105).
    """

    limiares_rede: tuple[float, ...] = (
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
        0.975,
        0.99,
    )
    tamanhos_minimos_rede: tuple[int, ...] = (0, 100, 1000)
    regra_mascara_reduzida: str = "maioria"
    ganho_minimo_cldice: float = 0.005
    perda_maxima_dice: float = 0.005
    tolerancia_f1: int = 2
    minimo_pixels_tile: int = 100
    escalas_treino: tuple[int, ...] = (1, 2)

    def __post_init__(self) -> None:
        """Recusa valores incoerentes entre si ou com a versão 1."""
        RegrasPreRegistradas.__post_init__(self)
        limiares = self.limiares_rede
        if not crescente(limiares) or limiares[0] <= 0 or limiares[-1] >= 1:
            raise ValueError("Os limiares da rede devem ser crescentes, em (0, 1).")
        if not set(self.limiares_frangi) <= set(limiares):
            raise ValueError(
                "A grade da rede deve conter a da escolha da época, para as duas "
                "leituras se compararem (A101)."
            )
        tamanhos = self.tamanhos_minimos_rede
        if not crescente(tamanhos) or tamanhos[0] != 0:
            raise ValueError(
                "Os tamanhos mínimos da rede devem ser crescentes a partir de 0, a "
                "opção sem limpeza."
            )
        if self.regra_mascara_reduzida not in {"maioria", "qualquer"}:
            raise ValueError("A regra da máscara reduzida é maioria ou qualquer.")
        if not 0 < self.ganho_minimo_cldice < 1 or not 0 < self.perda_maxima_dice < 1:
            raise ValueError("O ganho mínimo e a perda máxima devem estar em (0, 1).")
        if self.tolerancia_f1 < 1:
            raise ValueError("A tolerância do F1 deve ser de pelo menos 1 px.")
        if not 1 <= self.minimo_pixels_tile <= self.lado_tile_nativo**2:
            raise ValueError("O mínimo de fissura deve caber num tile.")
        if self.escalas_treino != (1, self.fator_escala_reduzida):
            raise ValueError("As escalas de treino são a nativa e a reduzida.")


REGRAS_V2 = RegrasV2()
"""A versão 2, com que rodam a Sprint 4b e as seguintes (A105)."""


def lado_do_tile(regras: RegrasPreRegistradas, escala: int) -> int:
    """O lado do tile numa escala, que cobre a mesma área da foto (A52).

    Raises:
        ValueError: Se a escala não for a nativa nem a reduzida.
    """
    lados = {
        1: regras.lado_tile_nativo,
        regras.fator_escala_reduzida: regras.lado_tile_reduzido,
    }
    if escala not in lados:
        raise ValueError(f"Não há tiles na escala {escala}.")
    return lados[escala]


NAO_SE_APLICA = "não se aplica"

EQUIVALENTE_NO_S1: dict[str, object] = {
    "limiares_rede": REGRAS_V1.limiares_frangi,
    "tamanhos_minimos_rede": (0,),
    "regra_mascara_reduzida": NAO_SE_APLICA,
    "ganho_minimo_cldice": NAO_SE_APLICA,
    "perda_maxima_dice": NAO_SE_APLICA,
    "tolerancia_f1": NAO_SE_APLICA,
    "minimo_pixels_tile": NAO_SE_APLICA,
    "escalas_treino": (1,),
}
"""A que cada campo posterior à versão 1 equivalia no S1 (A93, item 5)."""

NAO_MUDAM_O_TREINO: dict[str, str] = {
    "limiares_rede": "só na leitura dos vencedores, igual para a referência",
    "tamanhos_minimos_rede": "só na configuração final da 4d",
    "regra_mascara_reduzida": "só vale na escala reduzida, que já é a variável",
    "ganho_minimo_cldice": "regra de decisão, depois do treino",
    "perda_maxima_dice": "regra de decisão, depois do treino",
    "tolerancia_f1": "métrica complementar, depois do treino",
    "minimo_pixels_tile": "métrica complementar, depois do treino",
    "escalas_treino": "lista o que é permitido; a escala usada está no plano",
}
"""Campos novos que não contam como variável de um experimento, e por quê.

Um campo novo fora daqui conta: o plano é comparado com o equivalente no S1.
"""

VERSOES_REGRAS: tuple[RegrasPreRegistradas, ...] = (REGRAS_V1, REGRAS_V2)
"""Todas as versões, da mais antiga à atual (A93)."""

REGRAS: RegrasV2 = REGRAS_V2
"""A versão atual, a única com que se planeja, se roda e se escolhe."""
