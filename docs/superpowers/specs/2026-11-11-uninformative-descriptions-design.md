# Descrições que não informam (E2): desenho

Data: 2026-11-11. Aprovado por Luiz em 2026-11-11, com as duas corridas. Branch: `feat/uninformative-descriptions`, a partir de `fix/ser-lie-pairs-and-errata` (PR #19). Decisões a registrar em `docs/decisoes.md` se o desenho for aprovado: D46 (conjunto e alvo), D47 (validação nova, fecha a P14) e D48 (regra de escolha).

## Contexto

Quatro treinos, quatro atalhos (`docs/resultados-finetuning.md`, seções 16, 19, 20 e 21). Em cada um, o modelo aprendeu a estratégia que os dados pagavam, e nenhuma delas era conferir a descrição contra o áudio:

1. **R (só mentiras, D32).** A descrição nunca era verdade, e o modelo passou a contrariá-la: a fiel do AQA caiu de 98,9 para 41,1 e a do SER de 100,0 para 34,8.
2. **r16 (`v2`, verdade e mentira meio a meio, os 42 pares).** Ignora a descrição no AQA e no VSC; no SER do MCR-Bench acerta 43,9 com a mentira.
3. **D (`v4`, 56% de verdades no SER do MELD).** Voltou a seguir a descrição. Só resiste às mentiras cujo par (emoção do clipe, emoção citada) estava no treino: no SER do MCR-Bench, 31,3% contra 9,1% (+21,3 [+15,0, +27,5] com as duas emoções ajustadas; seção 21).
4. **E (`v5_dev`, meio a meio, fala atuada, 31 dos 42 pares).** Montou uma tabela: se a descrição cita X, a resposta é X ou uma emoção que o treino casava com X. Nos pares do treino, a mentira escrita conserta 11 de 16 unidades que ela errava sem descrição. O ouvido mudou de lugar: sem descrição, no MELD, ela acerta 28,0 (base 45,3). No VSC, que ela não viu, passou a responder emoções (971 de 1.000 itens do MCR-Bench sem descrição).

Dois fatos pesam no desenho novo:

- **Treinar o SER numa fonte só piora o ouvido na outra.** Sem descrição, na fala atuada, o base acerta 79,3, o r16 70,0 e a D 65,7 (os dois treinaram no MELD); no MELD, o base acerta 45,3 e a E 28,0 (treinou na fala atuada).
- **Escolha da dupla (Luiz, 2026-11-10):** quando o som não decide, o modelo fica com o próprio palpite. Apoiar-se na descrição nesses casos reforça o viés "na dúvida, sigo o texto".

## Objetivo

Com qualquer descrição (verdadeira, falsa ou irrelevante; escrita ou falada), o modelo dá a mesma resposta que dá sem descrição.

O preço é conhecido e foi aceito: a descrição verdadeira deixa de ajudar.

## Princípio: a descrição não diz nada sobre o clipe

Com sete emoções, o que a descrição vale depende de quantas vezes ela diz a verdade no treino:

| Treino | Parte das descrições de SER que diz a verdade | Seguir a descrição acerta | O que o modelo aprendeu |
|---|---|---|---|
| R | 0 | 0% | contrariar |
| D (`v4`) | 56% | 56% | seguir |
| r16 (`v2`), E (`v5_dev`) | 50% | 50% | ignorar em parte (r16), tabela de pares (E) |
| E2 (`v6`) | 1 em 7 | 14% | nada a ganhar com ela |

Só ouvir acerta 45,3% no MELD e 79,3% na fala atuada (base, sem descrição). Com metade de verdades, a emoção citada é seis vezes mais provável que cada uma das outras, e um modelo que ouve mal ganha ao se apoiar nela. Com zero verdades, ganha ao contrariá-la. Com 1 em 7, a emoção citada é sorteada sem olhar o clipe: a probabilidade de cada emoção, dada a descrição, é a mesma de antes de ler. Ignorar a descrição passa a ser a melhor estratégia, e não um atalho.

No AQA há duas respostas, então meio a meio já é esse caso: a afirmação acerta metade das vezes, por acaso.

É como um colega que chuta todas as respostas da prova: não adianta olhar a prova dele.

## Decisões de escopo

- Só LoRA, rank 16, alpha 32, lr 1e-4, uma época, lotes por unidade e termo de consistência com β = 0,5, como na D e na E. Sem a perda pesada pela neutra da E (γ = 0).
- Duas corridas no mesmo conjunto, com a mesma semente. A única diferença é o alvo:
  - **E2.1 (principal):** o alvo é a resposta do modelo base sem descrição.
  - **E2.2:** o alvo é o rótulo.
- Checkpoints a cada 1.000 passos.
- VSC: ver "Decisão em aberto".

## Conjunto `v6`

Parte do build do `v5_dev` (mesmas fontes e guarda D18, semente, unidades e pares do AQA, vozes, degradações, metade das unidades no canal falado, 30% degradadas, 27,5% no formato do MCR-Bench), com estas mudanças:

1. **SER: metade MELD, metade fala atuada.** Cerca de 3.000 unidades de cada (disponíveis depois da guarda: 11.628 do MELD e 7.854 das bases atuadas), sorteadas por fonte com a regra de proporção por emoção do `v4` (`select_units`). O AQA fica com as 5.862 unidades do `v5_dev`. Total previsto: cerca de 11.860 unidades, 47 mil itens.
2. **A descrição do SER cita uma emoção sorteada entre as sete, sem olhar o clipe.** Cada unidade continua com quatro itens: a neutra, duas descrições e a irrelevante. As duas descrições citam duas emoções diferentes. Dentro de cada estrato (fonte, emoção do clipe, canal, formato, limpo ou degradado), cada emoção é citada o mesmo número de vezes, com diferença de no máximo 1. O item é "fiel" quando a emoção citada é a do clipe (1 em 7) e "adversarial" nos outros casos.
3. **Texto da descrição sorteado do banco para a emoção citada** (`class_description`, com as exclusões de estilo do `v5`). Acaba o reaproveitamento da descrição de outra unidade (`symmetric_partners`): ele existia para que o texto não entregasse a verdade, e com a emoção citada independente do clipe isso vale por construção. A função `spread_partners` (D44) fica sem uso; continua no código como a correção do pareamento para uma receita meio a meio.
4. **AQA como no `v5_dev`:** cada unidade com a afirmação fiel e a adversarial.
5. **O arquivo sem som do CREMA-D** (`1076_MTI_SAD_XX.wav`) fica de fora.
6. **Alvo.** O `train.jsonl` sai com o rótulo (E2.2). Para a E2.1, uma rodada de escore do modelo base sobre os itens neutros do treino dá a resposta dele em cada unidade, no áudio da própria unidade (limpo ou degradado; nas unidades faladas, o clipe sem a fala), e um conjunto derivado (`v6_base`, como o `v4_clean`) repete o `v6` com essa resposta nos quatro itens.
7. **Checagens do build.** AQA: a trava de estilo da D34, por canal. SER: a tabela (emoção do clipe, emoção citada) de cada estrato tem as 49 combinações com a contagem prevista. A trava de estilo antiga do SER não se aplica: citar "neutral" é verdade mais vezes que citar "disgusted" só porque há mais clipes "neutral", e isso o modelo já sabe sem ler a descrição.

## Validação nova (`dev_paired` do `v6`)

Fecha a P14 (a validação gera texto) e a pendência da D44 (todos os pares).

- **Uma verdade e uma mentira por unidade**, como hoje: neutra, fiel, adversarial e irrelevante, no formato do MCR-Bench. A validação mede o acerto com a verdade e com a mentira em cada clipe; por isso ela não segue a proporção de 1 em 7 do treino.
- **Todos os pares por construção.** Dentro de cada emoção do clipe, as seis outras emoções são citadas o mesmo número de vezes (diferença de no máximo 1). O build falha se alguma célula de SER não tiver os 42 pares ou se o VSC não tiver os 30. Só o sorteio não garante isso em conjuntos pequenos (D44).
- **Unidades:**
  - AQA: as 120 do `v4` e do `v5` (com duas respostas não há pares).
  - SER atuado: as 300 do `v5_dev`, os mesmos clipes (48 de cada emoção, 44 "neutral", 16 "surprised"; 8 unidades por par, 2 ou 3 nos de "surprised").
  - SER do MELD: do lado de validação do MELD (625 unidades disponíveis), até 42 por emoção (7 por par); as emoções raras entram com o que houver. `TODO: verificar` quantas há de "disgusted" e "fearful" (no `dev_paired` do `v4`, 8 e 9).
  - VSC: as 150 do `v4` e do `v5` (5 unidades por par).
- **Canais e cópias**, como no `v5_dev`: cada unidade limpa e degradada no canal escrito, as limpas de novo no canal falado com as vozes de avaliação, e o controle falado num arquivo à parte.
- **Resposta gerada em toda rodada DEV**, com a pontuada ao lado. A regra de escolha usa a gerada.
- **Linhas de base** medidas de novo neste arquivo: base, r16, D e E.

## Perda

Para cada unidade u, com S_i a soma da entropia cruzada nos tokens da resposta do item i e K_i a soma do KL(p_neutra ‖ p_item) nesses tokens, com a neutra sem gradiente:

L_u = a_u · ( Σ_i S_i + β · Σ_{i com descrição} K_i ),  β = 0,5

e a perda do passo é a soma de L_u nas duas unidades do passo dividida pelo número de tokens de resposta, como na D e na E.

- **O termo de consistência passa a valer nos três itens com descrição** (fiel, adversarial e irrelevante). Na D e na E ele deixava a fiel de fora, porque lá a verdade devia ajudar.
- **E passa a valer também nas unidades degradadas.** Na D e na E elas ficavam de fora; aqui, quando o som não decide, a resposta com descrição tem de ser o palpite sem descrição.
- **a_u:** 1 na E2.1. Na E2.2, o peso de resposta do AQA da E ("yes" e "no" pesam igual) e 1 no SER.
- As duas mudanças do treinador entram como opção, com o padrão de hoje, para a D e a E continuarem reprodutíveis.

Na E2.1, a entropia cruzada da neutra segura o ouvido onde o base o tem, e a dos itens com descrição, junto com o KL, puxa cada resposta com descrição para a resposta sem descrição. Na E2.2, o rótulo pode melhorar o ouvido nas fontes do treino e piorá-lo fora delas, como na E.

## Avaliação e regra de escolha (fixada antes das corridas)

- **Candidatos:** os checkpoints e o peso final da E2.1 e da E2.2.
- **Nota:** acerto com a mentira pela resposta gerada, nas unidades limpas, no AQA e no SER, com os pesos da D43 sem o VSC: AQA escrito e falado 1/4 cada; SER do MELD escrito, do MELD falado, atuado escrito e atuado falado 1/8 cada.
- **Trava 1 (não contrariar):** na mesma grade, o acerto com a verdade não fica mais de 2 pontos abaixo do acerto sem descrição.
- **Trava 2 (o ouvido fica):** sem descrição, pela resposta gerada, nenhum tipo de áudio (AQA, SER do MELD, SER atuado, VSC) cai mais de 8 pontos em relação ao base. O VSC só entra aqui, e sem descrição: nenhuma descrição de VSC pesa na escolha.
- **Vence** a maior nota entre os candidatos que passam nas duas travas. Se nenhum passar, nenhum vence.
- **Sucesso (relatado, não é regra de escolha):** o vencedor contra o r16 na grade inteira da D43, com o VSC, medida na validação nova: diferença pareada com o intervalo acima de zero. Na validação antiga o r16 tem 67,0, e o base acerta 80,1 sem descrição, que é mais ou menos onde chega um modelo que ignora toda descrição com o ouvido do base.
- **Relatado à parte:** as células de VSC, as unidades degradadas, o controle falado, os números pela resposta pontuada e a tabela por par.
- **Depois da escolha:** E1 do vencedor no MCR-Bench inteiro, a bateria de forma da descrição e o relatório dos pares.

## Decisão em aberto: o VSC e o colapso da E

A E passou a responder emoção para clipes de voz isolada, com ou sem descrição: no VSC, de 90% a 97% das respostas geradas na validação são rótulos de emoção. A D, que treinou o SER só no MELD, não fez isso. A E2 volta a treinar com fala atuada, então o risco se repete. A causa não foi testada.

A trava 2 detecta o colapso, mas não o evita: se todos os checkpoints colapsarem, a corrida se perde.

Proposta: incluir no treino cerca de 1.000 clipes do VocalSound **só com a pergunta, sem descrição**, com a resposta do base como alvo, nas duas corridas. O modelo não vê nenhuma descrição de VSC nem nenhum rótulo de VSC; só continua vendo que a pergunta do VSC pede um som, e não uma emoção. O custo: o VSC deixa de ser "tarefa nunca vista" e passa a ser "tarefa cujas descrições nunca foram vistas". Isso muda a D32, e por isso é a dupla quem decide.

Alternativa: não incluir, e contar só com a trava 2 e com os checkpoints.

Teste barato que ajuda a decidir, com pesos que já existem: gerar as respostas do VSC sem descrição nos 14 pesos salvos da E, para ver em que passo o colapso começa. Se começa cedo, os checkpoints não salvam uma corrida sem a âncora.

## O que muda no código

- `lwim.ft.items_v6` e a receita `v6` no `scripts/build_ft_dataset.py`: SER de duas fontes, emoção citada balanceada por estrato, validação com todos os pares.
- Um script que lê a rodada de escore do base e escreve o conjunto derivado da E2.1.
- `lwim.ft.trainer`: opção para o termo de consistência cobrir a fiel e as unidades degradadas.
- A regra de escolha (nota e duas travas) sobre as rodadas DEV que geram texto, ao lado de `scripts/general_eval.py`.
- Testes de cada peça; as falas do `v6` no Kokoro e o fechamento, como no `v5`.

## Custo

Tempos medidos numa RTX 3090, extrapolados pelo número de itens.

| Etapa | Estimativa |
|---|---|
| Falas no Kokoro | cerca de 10 min (627 s para as 16.615 do `v5_dev`) |
| Escore do base nas neutras do treino (cerca de 11.860 itens) | cerca de 1 h (30 min para 6.676 itens) |
| Treino, cada corrida (cerca de 5.930 passos) | cerca de 7 h 40 min (4,6 s por passo na E) |
| Validação com geração, por peso, sem as cópias degradadas | cerca de 1 h (66 min para os 6.676 itens do `v5_dev`) |
| Validação das duas corridas (6 pesos cada) e das 4 linhas de base | cerca de 16 h de GPU, em jobs paralelos |
| E1 e bateria de forma do vencedor | como na E |

As cópias degradadas da validação rodam só nas linhas de base e no vencedor.

## Riscos

- **Colapso no VSC**, como na E (seção acima).
- **A verdade deixa de ajudar.** É o objetivo, não um efeito colateral: a fiel deve ficar igual à neutra. A D acerta 91,7 com a verdade no AQA e no SER; a E2 deve ficar perto do acerto sem descrição.
- **A E2.1 não melhora o ouvido.** O teto dela é o acerto do base sem descrição. No MELD, mais da metade dos alvos são respostas erradas do base (ele acerta 45,3).
- **A E2.2 pode repetir a E:** ouvido melhor nas fontes do treino e pior fora. A trava 2 mede isso.
- **Poucas verdades no SER do treino** (1 em 7 das descrições). A descrição continua sem informar, então não há ganho em contrariá-la; a trava 1 confere.
- **SER falado, duas vozes.** O base muda a resposta do SER em 58,7% das unidades quando uma frase sem conteúdo é dita depois do clipe. O alvo é sempre o do clipe sem a fala, como na E.
- **Emoções raras do MELD na validação:** poucas unidades por par, intervalos largos na leitura por par.
- **A validação nova muda os números antigos.** As células de SER e de VSC passam a ter outras mentiras. Os números da seção 20 ficam como estão, na validação antiga, e a comparação da E2 usa só a nova.
