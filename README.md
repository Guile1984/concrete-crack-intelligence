# concrete-crack-intelligence

[![CI](https://github.com/Guile1984/concrete-crack-intelligence/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Guile1984/concrete-crack-intelligence/actions/workflows/ci.yml)

Segmentação de fissuras visíveis em superfícies de concreto: um baseline clássico
não neural (filtro de Frangi) contra uma rede U-Net, com rigor experimental
(split por imagem-mãe, métricas que não se deixam enganar pela espessura da máscara,
teste externo e regras decididas antes de ver resultados).

> **Estado (2026-12-28):** em desenvolvimento. Concluídas as Sprints 0 (fundação),
> 1 (dados), 2 (métricas e baseline) e 3 (rede de referência). **Só existem resultados
> parciais, de validação:** o conjunto de teste e o dataset externo ainda não foram
> avaliados, e nenhuma das perguntas abaixo tem resposta. Este README será reescrito na
> Sprint 7, com os resultados finais e com cada limitação acompanhada da sua magnitude
> medida.

## Pergunta de pesquisa

Até que ponto uma rede de segmentação supera um método clássico não neural na
delimitação de fissuras visíveis na resolução da imagem; quanto desse desempenho se
mantém em um dataset de origem diferente; e quais descritores geométricos em pixels
permanecem estáveis o suficiente para serem reportados?

O projeto termina quando estas perguntas tiverem resposta com evidência. Responder
"não" ou "inconclusivo" é um resultado completo.

1. A rede supera o baseline clássico? (métrica de decisão: clDice, com intervalo de
   confiança da diferença pareada por imagem-mãe)
2. Quanto do desempenho sobrevive fora do domínio de treinamento?
3. Que descritores geométricos os dados suportam?

## Resultados parciais (validação)

**Estes números são otimistas e não respondem às perguntas acima.** Os dois métodos foram
ajustados nas mesmas 69 fotos em que são medidos aqui: a rede escolheu nelas a época e o
limiar, e o Frangi, os seus parâmetros. O tamanho desse otimismo não foi medido. A
comparação que vale é a do teste, avaliado uma única vez na Sprint 4.

| Método | clDice médio por foto |
| --- | --- |
| U-Net com encoder ResNet-18, média de 3 seeds, sem limpeza | 0,9442 |
| Frangi, sem limpeza de componentes | 0,7958 |
| Frangi, com limpeza de componentes | 0,8458 |

- A comparação em pé de igualdade é a primeira linha contra a segunda.
- As três seeds deram 0,9442, 0,9445 e 0,9439. Isso mede o efeito da seed, não o de
  trocar as fotos de treino.
- Todas as fotos vêm de uma só origem. O desempenho em outra origem só é medido na
  Sprint 5.

As decisões, os registros e as limitações por trás destes números estão no
[`NOTES.md`](NOTES.md) (A67, A83, A86 e seções 6, 13 e 14) e em
[`experiments/`](experiments/).

## O que este projeto não é

- Não analisa condição estrutural: analisa manifestações visuais.
- Segmentação não equivale a diagnóstico; ausência de fissura detectada não prova
  ausência de dano, e presença detectada não determina gravidade.
- Medidas em pixels não representam dimensões físicas sem calibração.
- As métricas valem para os datasets avaliados, e a generalização é limitada pelos dados.
- Finalidade acadêmica e de portfólio. Não substitui inspeção profissional, não
  constitui laudo nem parecer técnico e não deve ser usado isoladamente em decisões
  de segurança.

As magnitudes destas limitações serão medidas e publicadas na Sprint 7.

## Como o projeto é conduzido

- [`DISCOVERY.md`](DISCOVERY.md): problema, datasets, baseline, estratégia experimental,
  computação, riscos e orçamento de sprints (congelado).
- [`ARQUITETURA.md`](ARQUITETURA.md): camadas, diretórios, stack, testes, CI, pipeline e
  plano de sprints.
- [`NOTES.md`](NOTES.md): diário de decisões datadas, falhas provocadas, pendências e
  limitações.

O código tem seis camadas (`domain`, `ports`, `infrastructure`, `services`,
`presentation`, `config`); um teste de arquitetura impede que uma camada importe o que
não deve. As regras pré-registradas (split, seed, limite de experimentos, teto de custo)
estão travadas por teste.

Cada treino nasce como um registro em `experiments/`, com a hipótese escrita e commitada
antes de rodar. Os notebooks do Colab só chamam comandos já testados.

## Instalação

Requer Python 3.12.

```bash
conda env create -f environment.yml
conda activate concrete-crack
pip install -e ".[dev]"
pre-commit install
pytest
```

O PyTorch é opcional (`pip install -e ".[dev,dl]"`); só os adaptadores da rede o usam.

## Dados e licenças

Nenhum dado é versionado neste repositório, nem os pesos treinados. Os datasets são o
[Concrete Crack Segmentation Dataset](https://doi.org/10.17632/jwsn7tfbrp.1) (Özgenel,
CC BY 4.0), usado no treino, na validação e no teste, e o
[S2DS](https://github.com/ben-z-original/s2ds) (Benz e Rodehorst, uso acadêmico),
reservado para o teste externo. O download é manual, na página de cada autor. As fichas
de procedência e os hashes dos arquivos estão em [`manifests/`](manifests/), e este
comando confere uma cópia local contra eles:

```bash
python -m concrete_crack.presentation.dados verificar ccsd
```

## Licença

O código está sob a licença [MIT](LICENSE). Os datasets seguem as licenças dos seus
autores.
