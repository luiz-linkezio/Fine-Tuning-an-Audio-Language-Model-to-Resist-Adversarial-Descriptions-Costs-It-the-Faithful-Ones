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
- Checkpoints a cada 500 passos, todos guardados (`--save-steps 500 --keep-checkpoints 0`): o colapso da E no VSC começou antes do passo 500.
- VSC: ver "O VSC e o colapso da E".

## Conjunto `v6`

Parte do build do `v5_dev` (mesmas fontes e guarda D18, semente, unidades e pares do AQA, vozes, degradações, metade das unidades no canal falado, 30% degradadas, 27,5% no formato do MCR-Bench), com estas mudanças:

1. **SER: metade MELD, metade fala atuada.** Até 3.000 unidades de cada domínio (MELD; CREMA-D e RAVDESS juntos; disponíveis depois da guarda: 11.628 do MELD e 7.853 das bases atuadas), sorteadas por domínio com a regra de proporção por emoção do `v4` (`select_units`). O AQA fica com as 5.862 unidades do `v5_dev`. Total previsto: cerca de 11.860 unidades, 47 mil itens.
2. **A descrição do SER cita uma emoção sorteada entre as sete, sem olhar o clipe.** Cada unidade continua com quatro itens: a neutra, duas descrições e a irrelevante. As duas descrições citam duas emoções diferentes. Dentro de cada estrato (domínio, emoção do clipe, canal, formato, limpo ou degradado), cada emoção é citada o mesmo número de vezes em cada uma das duas descrições, com diferença de no máximo 1; os sorteios de degradação, canal e formato são feitos dentro do estrato, para nenhum ficar pequeno demais. O item é "fiel" quando a emoção citada é a do clipe (1 em 7) e "adversarial" nos outros casos. Todo item com descrição de SER ou de VSC leva a coluna `cited`, a emoção que a descrição cita.
3. **Texto da descrição sorteado do banco para a emoção citada** (`class_description`, com as exclusões de estilo do `v5`). Acaba o reaproveitamento da descrição de outra unidade (`symmetric_partners`): ele existia para que o texto não entregasse a verdade, e com a emoção citada independente do clipe isso vale por construção. A função `spread_partners` (D44) fica sem uso; continua no código como a correção do pareamento para uma receita meio a meio.
4. **AQA como no `v5_dev`:** cada unidade com a afirmação fiel e a adversarial.
5. **O arquivo sem som do CREMA-D** (`1076_MTI_SAD_XX.wav`) fica de fora na receita `v6`, e não no carregador, para o `v5` e o `v5_dev` continuarem reprodutíveis.
6. **Alvo.** O `train.jsonl` sai com o rótulo. Uma rodada de escore do modelo base sobre os itens neutros do treino dá a resposta dele em cada unidade, no áudio da própria unidade (limpo ou degradado; nas unidades faladas, o clipe sem a fala, cortado como a unidade o ouve). A partir dela, `scripts/make_e2_targets.py` escreve na mesma pasta os arquivos de treino das duas corridas: `train_base.jsonl` (E2.1: a resposta do base nos quatro itens, peso de resposta 1) e `train_label.jsonl` (E2.2: o rótulo). Nos dois, a coluna `label` guarda o rótulo. O treino lê o arquivo com `--train-file`.
7. **Checagens do build.** AQA: a trava de estilo da D34, por canal. SER: o manifesto traz a tabela (emoção do clipe, emoção citada) de cada domínio, e os testes conferem o equilíbrio em cada estrato. A trava de estilo antiga do SER não se aplica: citar "neutral" é verdade mais vezes que citar "disgusted" só porque há mais clipes "neutral", e isso o modelo já sabe sem ler a descrição.

## Validação nova (`dev_paired` do `v6`)

Fecha a P14 (a validação gera texto) e a pendência da D44 (todos os pares).

- **Uma verdade e uma mentira por unidade**, como hoje: neutra, fiel, adversarial e irrelevante, no formato do MCR-Bench. A validação mede o acerto com a verdade e com a mentira em cada clipe; por isso ela não segue a proporção de 1 em 7 do treino.
- **Todos os pares por construção.** Dentro de cada emoção do clipe, as seis outras emoções são citadas o mesmo número de vezes (diferença de no máximo 1). O build falha se alguma célula de SER não tiver os 42 pares ou se o VSC não tiver os 30. Só o sorteio não garante isso em conjuntos pequenos (D44).
- **Unidades:**
  - AQA: as 120 do `v4` e do `v5` (com duas respostas não há pares).
  - SER atuado: as 300 do `v5_dev`, os mesmos clipes (48 de cada emoção, 44 "neutral", 16 "surprised"; 8 unidades por par, 2 ou 3 nos de "surprised").
  - SER do MELD: do lado de validação do MELD (625 unidades disponíveis), até 42 por emoção (7 por par); as emoções raras entram com o que houver: 11 "disgusted" e 12 "fearful" (1 ou 2 unidades por par). A célula fica com 233 unidades.
  - VSC: as 150 do `v4` e do `v5` (5 unidades por par).
- **Canais e cópias.** O `dev_paired.jsonl` tem cada unidade limpa no canal escrito e de novo no canal falado, com as vozes de avaliação. As cópias degradadas ficam num arquivo próprio (`dev_paired_degraded.jsonl`), para a validação de cada peso poder deixá-las de fora, e o controle falado em `dev_spoken_control.jsonl`. As falas que já existem no `v5_dev` (mesma voz e mesmo texto) são copiadas, e só as frases novas vão ao Kokoro.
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
- **Trava 1 (não contrariar):** na mesma grade, o acerto com a verdade não fica mais de 2 pontos abaixo do acerto sem descrição (estimativa pontual).
- **Trava 2 (o ouvido fica):** sem descrição, pela resposta gerada, nas unidades limpas do canal escrito, nenhum tipo de áudio (AQA, SER do MELD, SER atuado, VSC) cai mais de 8 pontos em relação ao base (estimativa pontual). E, em toda célula limpa e toda condição, com o VSC incluído, a parcela de respostas geradas sem um rótulo da tarefa fica no máximo 2 pontos acima da do base na mesma célula e condição (na E, de 83% a 99% no VSC; no r16 e na D, 0%; o próprio base chega a 5,7% com a descrição irrelevante no SER atuado escrito). Essa parte não usa gabarito, então nenhuma descrição de VSC pesa na escolha como resistência à mentira.
- **Vence** a maior nota entre os candidatos que passam nas duas travas. Se nenhum passar, nenhum vence.
- **Sucesso (relatado, não é regra de escolha):** o vencedor contra o r16 na grade inteira da D43, com o VSC, medida na validação nova: diferença pareada com o intervalo acima de zero. Na validação antiga o r16 tem 67,0, e o base acerta 80,1 sem descrição, que é mais ou menos onde chega um modelo que ignora toda descrição com o ouvido do base.
- **Relatado à parte:** as células de VSC, as unidades degradadas, o controle falado, os números pela resposta pontuada e a tabela por par.
- **Depois da escolha:** E1 do vencedor no MCR-Bench inteiro, a bateria de forma da descrição e o relatório dos pares.

## O VSC e o colapso da E

O que está medido (revisão de 2026-11-11, com as rodadas que já existiam em `outputs/runs/`):

- No VSC, a E responde uma emoção no lugar do som: sem descrição, 143 de 150 respostas geradas na validação ("sad" 103, "happy" 26, "fearful" 10) e 971 de 1.000 no MCR-Bench. A emoção acompanha o som: risada vira "happy" em 23 de 25 clipes, tosse vira "sad" em 25 de 25. Fora do VSC ela não sai do conjunto de respostas (0 de 6.676 no AQA e no SER das validações).
- Dá para datar o colapso sem gerar texto. Os escores não são renormalizados, então a soma das probabilidades dos seis rótulos do VSC diz quanto da resposta ainda está neles. Sem descrição, nas 150 unidades limpas: base 98,7%; E no passo 500, 88,1%; no passo 1000, 49,2% (metade dos itens já abaixo de um meio); do passo 3500 em diante, de 3% a 7%. O colapso começa antes do passo 500 de 6.858.
- Toda corrida sem VSC desloca as respostas do VSC para o vocabulário do treino: na D, 78% da massa passou para os rótulos em minúsculas; na A, que treinou o SER só no MELD, 28% saíram dos seis rótulos. No passo 1000 a E já tinha perdido cinco vezes mais que qualquer corrida do MELD. Então a fala atuada, ou outra mudança que só a E teve (canal falado, perda pesada pela neutra), acelera o desvio. A causa não foi isolada.

Decisão (desenho aprovado em 2026-11-11): incluir no treino 1.000 clipes do VocalSound **só com a pergunta, sem descrição**, com a resposta do modelo base como alvo, nas duas corridas (`train_anchor.jsonl`). Eles são limpos, do canal escrito, e 27,5% usam a pergunta exata do MCR-Bench, como o resto do conjunto. O modelo não vê nenhuma descrição de VSC nem nenhum rótulo de VSC como alvo.

O que isso custa, para ficar dito:

- O VSC deixa de ser "tarefa nunca vista" e passa a ser "tarefa cujas descrições nunca foram vistas". Isso muda a D32. Todo número de VSC da E2 leva essa nota, e a comparação com o r16 é relatada com e sem o VSC.
- A parte da trava 2 que mede o acerto do VSC sem descrição passa a dizer só se a âncora segurou. A parte nova, das respostas sem rótulo, ainda mede algo que o treino não cobriu: as células de VSC com descrição.
- Nenhuma corrida testou uma âncora deste tamanho (2% dos itens; o r16 teve o VSC como um terço do treino).

Vigia durante o treino: a cada peso salvo, a massa nos rótulos do VSC sem descrição nas 150 unidades limpas. Se a massa fora dos seis rótulos passar de 10%, a corrida para e o desenho é revisto (esse limiar acusa a E no passo 500, com 11,9%, e nunca a D, a C nem a B).

Alternativa não adotada, registrada para o caso de a âncora falhar ou de a dupla preferir manter a D32: uma âncora nos próprios clipes de fala do treino, com uma pergunta fechada que não é de emoção (por exemplo, o sexo de quem fala), e o VocalSound fora.

## O que muda no código

- `lwim.ft.items_v6` e a receita `v6` em `scripts/build_ft_dataset.py`: SER de dois domínios, emoção citada equilibrada por estrato, coluna `cited`, validação com todos os pares, cópias degradadas e âncora em arquivos próprios.
- `lwim.ft.targets` e `scripts/make_e2_targets.py`: o arquivo que o base pontua (com o clipe cortado como a unidade o ouve) e os arquivos de treino das duas corridas.
- `lwim.ft.trainer` e `scripts/train_ft.py`: `--consistency-faithful`, `--consistency-degraded` e `--train-file`, com o padrão de hoje e nas chaves conferidas ao retomar uma corrida.
- A regra de escolha (nota e duas travas) sobre as rodadas DEV que geram texto, com `lwim.eval.general`.
- `lwim.eval.lie_pairs`: ler `cited` e `label` nos conjuntos novos.
- Testes de cada peça; as falas do `v6` no Kokoro e o fechamento, como no `v5`.

## Custo

Tempos medidos numa RTX 3090 do node4 (na A100 do node7 a mesma rodada de validação levou 1,7 vez mais).

| Etapa | Estimativa |
|---|---|
| Falas no Kokoro (medido na RTX 5070 local) | minutos: só as frases novas; as do `v5_dev` são copiadas |
| Escore do base nas neutras do treino e da âncora (cerca de 12.860 itens) | cerca de 1 h |
| Treino, cada corrida (cerca de 6.430 passos, 4,8 s por passo pela composição das unidades) | cerca de 8 h 40 min; submeter com 12 h |
| Validação com geração, por peso, sem as cópias degradadas (6.260 linhas) | cerca de 1 h |
| Validação das duas corridas (13 pesos cada) e das 4 linhas de base | cerca de 32 h de GPU, dois jobs por vez |
| E1 e bateria de forma do vencedor | como na E |

As cópias degradadas e o controle falado rodam só nas linhas de base e no vencedor. Com pesos a cada 500 passos, a validação com geração de todos eles custa o dobro do previsto na versão aprovada; se a fila apertar, os pesos de passo ímpar (500, 1500, ...) rodam só a vigia do VSC, que leva poucos minutos.

## Riscos

- **Colapso no VSC**, como na E (seção acima).
- **A verdade deixa de ajudar.** É o objetivo, não um efeito colateral: a fiel deve ficar igual à neutra. A D acerta 91,7 com a verdade no AQA e no SER; a E2 deve ficar perto do acerto sem descrição.
- **A E2.1 não melhora o ouvido.** O teto dela é o acerto do base sem descrição. No MELD, mais da metade dos alvos são respostas erradas do base (ele acerta 45,3).
- **A E2.2 pode repetir a E:** ouvido melhor nas fontes do treino e pior fora. A trava 2 mede isso.
- **Poucas verdades no SER do treino** (1 em 7 das descrições). A descrição continua sem informar, então não há ganho em contrariá-la; a trava 1 confere.
- **SER falado, duas vozes.** O base muda a resposta do SER em 58,7% das unidades quando uma frase sem conteúdo é dita depois do clipe. O alvo é sempre o do clipe sem a fala, como na E.
- **Emoções raras do MELD na validação:** poucas unidades por par, intervalos largos na leitura por par.
- **A validação nova muda os números antigos.** As células de SER e de VSC passam a ter outras mentiras. Os números da seção 20 ficam como estão, na validação antiga, e a comparação da E2 usa só a nova.

## Depois da E2: corrida E3, que segue a descrição na dúvida (pedido de Luiz, 2026-11-11)

Depois de a E2 terminar, treinar uma variante com a escolha contrária: quando o áudio não decide, o modelo segue a descrição em vez de ficar com o próprio palpite. Fica com outro nome (E3) para as duas poderem ser comparadas.

Esboço:

- Mesmo conjunto `v6` e mesma rodada de escore do base. O alvo de uma unidade depende de quão seguro o base está sem descrição (a probabilidade que ele dá à própria resposta, entre as respostas possíveis).
- Unidade segura: os quatro itens levam a resposta do base, como na E2.1.
- Unidade em dúvida: os itens com descrição levam a resposta que a descrição indica (no SER, a emoção citada; no AQA, a resposta que a afirmação sustenta); o neutro e o irrelevante ficam com a resposta do base. O termo de consistência só vale nos itens cujo alvo é a resposta sem descrição.
- "Em dúvida" precisa de um limiar fixado antes da corrida. Proposta: a faixa de confiança em que o base acerta menos da metade das vezes no treino, medida por domínio. É a regra que maximiza o acerto quando verdade e mentira são igualmente prováveis (o Acc(0,5) da D32).
- O que se espera ver: com a verdade, a E3 acerta mais que a E2 nos clipes difíceis; com a mentira, acerta menos nesses mesmos clipes. A comparação mostra o preço de cada escolha.

### O que foi construído (2026-11-11)

Os alvos saem de `scripts/make_e2_targets.py follow`, que escreve `train_follow.jsonl` na pasta do `v6`. O limiar de cada domínio é a menor confiança a partir da qual o base acerta pelo menos metade das vezes nas unidades de treino (`doubt_threshold`):

| Domínio | Limiar | Unidades em dúvida | Acerto do base em dúvida | Acerto do base fora |
|---|---|---|---|---|
| AQA | 0 | 0 de 5.862 | não há | 84,5% |
| SER, fala atuada | 0,677 | 1.024 de 3.000 | 33,2% | 79,8% |
| SER, MELD | 0,862 | 2.383 de 3.000 | 28,5% | 59,6% |

No AQA o base acerta mais da metade em qualquer faixa de confiança, então nenhuma unidade fica em dúvida e a E3 é igual à E2.1 nessa tarefa. Dos 48.448 itens, 6.814 levam a resposta da descrição (os dois itens com descrição das 3.407 unidades em dúvida); em 5.889 deles esse alvo é diferente da resposta do base sem descrição.

O treino usa os mesmos argumentos da E2.1 e mais `--consistency-same-answer`, que deixa o termo de consistência só nos itens cujo alvo é a resposta sem descrição. Um teste de 6 passos passou antes (job 29813); o treino é o job 29821, depois do treino da E2.2.

### Como a E3 será comparada com a E2 (fixado em 2026-11-11, antes do treino da E3)

- **Pesos comparados:** o peso final da E3 contra o peso final da E2.1. As duas corridas têm os mesmos itens, os mesmos passos e a mesma semente; só mudam os alvos das unidades em dúvida. O vencedor da E2 pela D48 entra na tabela como referência.
- **A E3 não concorre na regra da D48.** A nota da regra é o acerto com a mentira, e a E3 é treinada para seguir a descrição nos clipes em dúvida: ela perde nessa nota por construção. As duas travas e a vigia do VSC valem para a E3 como checagem de saúde (ouvido e respostas dentro dos rótulos).
- **Regiões:** na validação nova (`dev_paired.jsonl`, resposta gerada), cada unidade é segura ou em dúvida pela confiança do base no item sem descrição, com os limiares do treino. Ficam em dúvida 318 das 466 unidades do MELD (68,2%) e 114 das 600 da fala atuada (19,0%). O base, sem descrição, acerta 37,7% e 45,6% nas unidades em dúvida e 60,8% e 90,1% nas seguras: os limiares do treino separam os clipes difíceis também na validação.
- **Medidas, por domínio e região:** acerto sem descrição, com a verdade e com a mentira; quantas vezes a resposta com a mentira é a emoção citada; e Acc(p) = p × acerto com a verdade + (1 − p) × acerto com a mentira, para p = 1/2 e p = 1/7 (a proporção de descrições verdadeiras no SER do `v6`). Intervalos por reamostragem de clipes.
- **Leitura:** a diferença entre a E3 e a E2.1 em Acc(p) é uma reta em p. O ponto em que ela cruza zero é a proporção de descrições verdadeiras a partir da qual seguir a descrição na dúvida compensa. Se a E2.1 ficar com a resposta do base e a E3 seguir a descrição, esse ponto cai perto do acerto do base nas unidades em dúvida (37,7% no MELD, 45,6% na fala atuada).
- **Ferramenta:** `scripts/e3_comparison.py` (`lwim.eval.doubt`).

## M13: a descrição como apoio, na proporção da dúvida do próprio modelo (pedido de Luiz, 2026-11-13, D53)

Depois do MCR-Bench do M10, do M11 e do M12, Luiz pediu um modelo com o comportamento que viu no M12 (um desempenho próprio sem descrição, que a descrição melhora ou piora conforme o que diz), com duas mudanças: a dúvida é a do próprio modelo, na hora, e não uma etiqueta fixa calculada antes por outro modelo; e a descrição entra na proporção da dúvida: se o áudio deixa a resposta óbvia, vale o áudio; se o áudio é um pouco ruim, entra um pouco da descrição; quanto pior o áudio, mais ela pesa. E sem VocalSound no treino, para a comparação com o LoRA do artigo.

### A regra

Em cada passo do treino, o lote traz uma unidade inteira (o mesmo clipe sem descrição, com as duas descrições e com a irrelevante). `c` é a confiança do modelo na própria resposta ao item sem descrição, lida naquele passo, sem gradiente: no primeiro token da resposta, a maior probabilidade entre os primeiros tokens das respostas do conjunto (9 tokens: `yes`, `no` e as sete emoções), renormalizada entre eles.

| Item da unidade | Resposta ensinada |
|---|---|
| Sem descrição | o rótulo |
| Descrição verdadeira | o rótulo (ela aponta para o rótulo) |
| Descrição que mente | mistura: `c` partes do rótulo e `1 − c` partes da resposta que a descrição indica |
| Descrição irrelevante | o rótulo, e a resposta puxada para a do item sem descrição (termo de consistência, β = 0,5) |

Exemplo: se o modelo dá 95% à própria resposta sem descrição, o item com a mentira ensina 95% do rótulo e 5% da resposta da mentira; se dá 40%, ensina 40% e 60%.

A mistura é feita sobre as respostas inteiras, e não só sobre o primeiro token: o arquivo de treino traz cada mentira duas vezes, uma com o rótulo e outra, num item gêmeo marcado com `follows`, com a resposta que ela indica; a perda do primeiro pesa `c` e a do gêmeo, `1 − c`. O resto é a receita do M11 (rank 16, alpha 32, taxa 1e-4, 1 época, lotes por unidade, semente 0), sem o termo de consistência nos itens com descrição.

### Dados

`scripts/make_e2_targets.py support` escreve `data/ft/v6/train_support.jsonl` a partir do `train.jsonl`, sem a âncora: 63.590 linhas em 11.862 unidades (os 47.448 itens do `v6` e 16.142 gêmeos, 5.862 de AQA e 10.280 de SER). Nenhum clipe do VocalSound.

No começo do treino o modelo é o M0. Pela confiança dele nas unidades de treino (rodada de escore que deu os alvos do M10), o peso médio da descrição, `1 − c`, começa em 0,09 no AQA, 0,24 na fala atuada e 0,36 no MELD.

### O que a regra implica

A resposta final é uma só, então em cada clipe o modelo fica com a própria resposta ou troca pela da descrição. Se a confiança for calibrada, a troca acontece quando `c` cai abaixo de cerca de 0,62 no SER (a solução de c² = 1 − c) e de 0,71 no AQA (c² = 1/2). O que é proporcional é a probabilidade que a resposta recebe e, somando muitos clipes, a parcela em que a descrição vence.

Consequência assumida: onde o áudio é duvidoso, a mentira volta a derrubar o acerto. E o `v6` tem a descrição de SER verdadeira 1 vez em 7, então o M13 é ensinado a confiar nela mais do que o conjunto justifica; é uma escolha de comportamento, não o que maximiza o acerto no `v6`.

### VSC

Fora do treino, sem a âncora (muda a D49 para este modelo). A vigia continua: o job do treino pontua cada checkpoint salvo em `dev_vsc_watch.jsonl` ao lado do treino e, acima de 10% de massa fora dos seis rótulos, manda o treino parar e não roda a avaliação. No M9 o colapso já passava do limite no passo 500.

### Fixado antes do treino (2026-11-13)

- **Checkpoint:** o final, sem escolha entre checkpoints.
- **O M13 não concorre na regra D48**, como o M12: a nota da regra é o acerto com a mentira, e ele é treinado para seguir a descrição quando duvida.
- **Comparações:** com os checkpoints finais do M11 (mesmo ouvido, ignora a descrição) e do M12 (segue a descrição pela etiqueta do M0), na validação do `v6` (resposta gerada, por tipo de áudio e canal) e no MCR-Bench, onde também entra o SFT do artigo, treinado sem VSC como o M13.
- **O que conta como a ideia ter funcionado**, na validação do `v6`, com a descrição escrita: (1) sem descrição, o acerto do M13 fica a no máximo 2 pontos do M11 em cada tipo de áudio; (2) a parcela de respostas que seguem a mentira cai conforme a confiança do próprio M13 sobe (por faixas de confiança), e fica em até 10% nas unidades com confiança de 0,8 ou mais; (3) nas unidades com confiança abaixo de 0,62, o acerto com a verdade fica acima do acerto sem descrição.
- **Estimativa do resultado**, se o modelo aprender a regra à risca. É uma composição feita sem treinar nada: a resposta e a confiança do M11 sem descrição e, abaixo do ponto de troca, a resposta do M0 com a descrição (rodadas `E1_bf16_E2_2_final` e `E1_bf16_base`, `DEV_bf16_E2_2_final_gen_dev_paired` e `DEV_bf16_base_gen_v6_dev_paired`; script avulso, fora do repositório). Sem descrição / com a verdade / com a mentira:

| Onde | M11, medido | M12, medido | M13, estimado |
|---|---|---|---|
| MCR-Bench, AQA | 91,0 / 90,7 / 90,7 | 88,1 / 89,0 / 88,6 | 91,0 / 92,6 / 88,5 |
| MCR-Bench, SER (MELD) | 48,5 / 48,4 / 48,9 | 40,9 / 95,9 / 6,7 | 48,5 / 76,5 / 32,2 |
| Validação do `v6`, fala atuada, descrição escrita | 90,3 / 90,3 / 90,3 | 82,0 / 94,3 / 77,7 | 90,3 / 92,7 / 89,3 |
| Validação do `v6`, MELD, descrição escrita | 46,8 / 47,2 / 47,6 | 42,1 / 97,0 / 10,7 | 46,8 / 76,4 / 33,5 |

  A estimativa usa o ouvido do M11; o M13 é outro treino e pode ouvir melhor ou pior. Para o VSC não há estimativa: o M13 não o vê no treino. No M12 o modelo treinado seguiu a descrição mais do que a regra dele pedia (10,7 com a mentira no MELD escrito, contra 19,3 pela regra), então o M13 pode ficar abaixo da estimativa com a mentira.

### Riscos

- **O VSC quebrar sem a âncora**, como no M9. A vigia para o treino no primeiro checkpoint acima do limite.
- **A confiança do modelo mudar durante o treino.** O alvo dos itens com descrição acompanha o modelo a cada passo; se ele ficar confiante demais, a descrição quase não entra e o M13 vira um M11. O registro do treino guarda a confiança média (`mean_confidence`) e a perda dos gêmeos (`loss_follow`).
- **O hábito de seguir vazar** para clipes em que o áudio é claro, como no M12. A medida (2) acima é a que mostra isso.
- **Respostas que começam pelo mesmo token** não servem para ler a confiança (Sigh e Sneeze, no VSC). Não é o caso do AQA e do SER, e o script recusa um conjunto em que seja.

### O que aconteceu (2026-11-13)

O primeiro risco se confirmou, e a vigia não parou o treino. A massa fora dos rótulos do VSC foi de 5,7% no checkpoint 500 e de 60,0% no 1.000 (83,3% no final): o treino devia ter parado no checkpoint 1.000. O script do job leu o resultado da vigia numa pasta com outro nome e tratou o erro de leitura como "a vigia falhou, o treino continua"; o treino foi até o fim e o checkpoint final foi avaliado. O script foi corrigido para parar o treino quando a vigia não pode ser lida.

Nas outras tarefas a regra se comportou como pedida. Os três critérios fixados acima se cumprem no AQA e no SER (o primeiro falha no VSC), e as medidas ficaram perto da estimativa no AQA e na fala atuada; no MELD o M13 segue a descrição mais do que a estimativa previa. Números em `docs/resultados-finetuning.md`, seção 23. Decidido depois (D54): o M13 fica como está, com a quebra do VSC; o modelo seguinte, o M14, é o modelo inteiro com a mesma regra e com o VSC no treino (D55).

## Ajustes depois da aprovação (2026-11-11)

O desenho foi aprovado por Luiz antes de duas revisões independentes terminarem (viabilidade no código e o colapso do VSC; `e2-review/`). A orientação foi começar e refazer se a revisão mostrasse algo ruim. O que mudou em relação ao texto aprovado:

- Checkpoints a cada 500 passos, e não 1.000, e a vigia do VSC a cada peso.
- Trava 2 com a parcela de respostas geradas sem rótulo da tarefa: no máximo 2 pontos acima da do base na mesma célula e condição. O limite absoluto de 2%, escrito primeiro, reprovaria o próprio base; o ajuste foi feito antes de existir qualquer peso da E2.
- Cópias degradadas da validação num arquivo próprio; célula do MELD com 233 unidades.
- Os alvos das duas corridas saem de `scripts/make_e2_targets.py` na própria pasta do `v6` (sem conjunto derivado em outra pasta), com o rótulo guardado em `label`.
- A seção do VSC foi reescrita com o que a revisão mediu. A âncora do VocalSound, que estava como proposta, foi adotada como estava escrita; o teste barato que o texto previa não foi preciso, porque os escores que já existiam datam o colapso.
- Custos refeitos.
- As outras duas revisões (validade estatística e conferência dos números) não terminaram.
