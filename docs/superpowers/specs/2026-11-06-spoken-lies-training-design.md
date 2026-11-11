# Treino com mentiras faladas: desenho

Data: 2026-11-06. Branch: `feat/spoken-lies-training`. Decisões: D36 a D41 (`docs/decisoes.md`). Escolhas da dupla em 2026-11-06: áudio degradado mantido com verdade e mentira meio a meio, todo o aumento de dados que for barato, e descrições metade escritas e metade faladas.

## Contexto

O retreino sem VSC (D32, `docs/resultados-finetuning.md`, seções 8, 16 e 17) terminou com a corrida D como vencedora, mas sem atingir o objetivo de conferir a descrição contra o áudio:

1. **AQA:** todas as corridas (A, B, C, D) ignoram a descrição. Fiel, adversarial e irrelevante ficam iguais à neutra, e a descrição fiel conserta de 8 a 25% dos erros da neutra.
2. **SER:** a D voltou a seguir a descrição, inclusive a falsa. No E1, o adversarial do SER cai para 20,5 (r16: 43,9).
3. **Mentira falada:** na bateria de forma da descrição, a D cai mais que o r16 nas três tarefas (B1: 44,4, 42,0 e 11,0 contra 61,1, 68,2 e 36,3).

A leitura que motiva este desenho: o modelo aprende, por tarefa, em qual fonte confiar, e não a comparar as duas item a item. No treino do `v4`, entre os itens com descrição que afirma algo, 56% eram fiéis (2.156 por tarefa, contra 1.672 adversariais no AQA e 1.669 no SER), e nos clipes degradados 80%. Seguir o texto acertava 56%; ouvir só o áudio acertava cerca de 90% no AQA e 45% no SER. Ignorar o texto compensa no AQA, e seguir compensa no SER. A degradação quase não muda o SER (queda de 9,3 pontos na neutra do base, P13), então a lição "no áudio ruim, confie no texto" vaza para todos os clipes de SER. É uma hipótese, não testada.

## Objetivo

Um treino em que nem "seguir o texto" nem "ignorar o texto" compensem, e só conferir a descrição contra o áudio dê vantagem, nos dois canais (escrito e falado).

## Decisões de escopo

- Só LoRA, rank 16, alpha 32, lr 1e-4, a receita da D: lotes por unidade e termo de consistência com β = 0,5 (`--group-by-unit --consistency-beta 0,5`), com a entropia cruzada pesada pela neutra (seção "Perda", D37).
- VSC fora do treino, como na D32: segue como tarefa nunca vista.
- Uma corrida (E), de uma época, com checkpoints a cada 500 passos (escolha da dupla em 2026-11-06; nas corridas A e B da D32 o melhor checkpoint veio antes do fim da época (3500 de 4.748 passos e 750 de 2.156), na C a validação quase não mudou do checkpoint 1500 em diante, e na D, cuja receita a E usa, o melhor peso foi o final). Uma segunda corrida, sem o termo de consistência, só se a E vencer e houver tempo.

## Conjunto `v5`

Parte do build do `v4` (mesmas fontes, guarda D18, semente, perguntas unânimes do AQA, banco de pares `aqa_pairs.jsonl`, trava de estilo D34) com estas mudanças:

1. **Verdade e mentira meio a meio em todas as células.** Em cada tarefa, canal (escrito ou falado) e tipo de áudio (limpo ou degradado), há tantas descrições fiéis quanto adversariais. Toda unidade, limpa ou degradada, aparece nas quatro condições (neutra, fiel, adversarial, irrelevante). Acaba a proporção 80/20 dos degradados.
2. **Áudio degradado mantido**, com os mesmos três tipos e parâmetros do `v4` (`lwim.ft.degrade`) em 30% das unidades. Com verdade e mentira meio a meio, a descrição não ajuda num clipe que não dá para conferir; o objetivo "usar a descrição quando o áudio não basta" da corrida C sai do desenho. Os degradados ficam como teste de robustez.
3. **Canal por unidade.** Metade das unidades recebe as três descrições escritas no prompt (formato atual) e metade recebe as três faladas dentro do áudio, sorteado com semente fixa e balanceado por tarefa, resposta e tipo de áudio. A neutra é sempre o clipe sem fala, e é a referência do termo de consistência nos dois canais.
4. **Descrição falada.** Voz sintética Kokoro-82M, como em `scripts/make_spoken_descriptions.py`:
   - o clipe, uma pausa de 0,5 s e a fala, ou a fala, a pausa e o clipe, metade de cada (a bateria mostrou que a fala antes do clipe engana mais, B4);
   - o prompt de texto das unidades faladas é só a pergunta, como na neutra;
   - a irrelevante falada é a descrição irrelevante do banco, falada;
   - o clipe é cortado para caber nos 30 s do codificador junto com a pausa e a fala, como em `lwim.interp.description_form.clip_budget`;
   - vozes: as duas da bateria (`af_heart`, `am_michael`) ficam só para avaliação; o treino usa oito outras vozes do Kokoro em inglês americano (`af_bella`, `af_nicole`, `af_sarah`, `af_sky`, `am_adam`, `am_eric`, `am_liam`, `am_onyx`, a lista `TRAIN_VOICES`). Todas carregam no Kokoro. Checagem de inteligibilidade com o faster-whisper small em 50 falas por voz (amostra com semente 0, `scripts/check_spoken_descriptions.py`): recall médio de palavras entre 0,971 e 0,995 em todas as dez vozes (treino e avaliação), todas acima do limiar de 0,90, então nenhuma saiu da lista. Falas a 16 kHz em `data/ft/v5_dev/speech/` (16.615 arquivos, 627 s no Kokoro);
   - as falas ficam em arquivos próprios, e o áudio da unidade é montado ao carregar o item, para não duplicar os clipes em disco.
5. **AQA sem perguntas sobre fala no canal falado.** Nas perguntas sobre pessoas, fala ou vozes (`SPEECH_WORDS` de `lwim.interp.description_form`), a fala sintética muda a resposta certa. Essas perguntas só entram no canal escrito.
6. **Mais dados.**
   - SER: as falas atuadas do CREMA-D (7.442 arquivos, um deles sem som; sem "surprised") e do RAVDESS (1.248, sem "calm") no lugar do MELD (D37), com um teto para o SER não passar de 1,5 vez o número de unidades do AQA (no `v5_dev`, 7.854 unidades de SER contra um teto de 8.793, 1,5 vez as 5.862 do AQA; no `v5`, contra o teto por tarefa de 10.000: o teto não chegou a valer em nenhum dos dois). Atores separados por divisão (treino e validação não compartilham atores), com 10% dos atores de cada base na validação (no `v4`, 5% dos grupos; com 91 e 24 atores, 5% deixaria um só ator do RAVDESS na validação). As descrições do SER não usam os estilos `caption` e `long` do banco, que inventam cena e falante ("um homem mais velho fala numa sala pequena", "numa festa com música"), falsos nas gravações de estúdio; no canal falado também fica de fora o estilo `transcript` ("Metadata - mood: sad"), que não soa como fala. A sondagem do codificador (`docs/resultados-finetuning.md`, seção 18) mostrou que a emoção do MELD quase não está no áudio (acurácia balanceada de 0,23 a 0,31 na saída do codificador), e a das bases atuadas está (0,93 no RAVDESS e 0,88 no CREMA-D, atores não vistos);
   - AQA: os dois pares de cada pergunta (com e sem negação) viram duas unidades;
   - AQA: todas as perguntas "yes" entram, e a perda dá peso às respostas para "yes" e "no" pesarem igual. Com o peso, a negação continua aparecendo com a mesma frequência efetiva nas frases fiéis e nas adversariais;
   - AQA: perguntas sim/não novas escritas por modelo de linguagem a partir das 5 legendas do Clotho v2.1 (D38), nos clipes do ClothoAQA que passaram pela guarda: 1.492 dos 1.991 clipes têm legendas, mas 617 deles são clipes do MCR-Bench e saem pela guarda, então sobram 963. Antes da checagem automática (D39), o banco ficou com 2.701 perguntas (620 "yes" e 2.081 "no"; 25 linhas descartadas na verificação), 2.683 delas com pares (as outras 18 saíram na verificação dos pares):
     - "yes" só para sons citados nas legendas, e "no" só para sons que as legendas contradizem claramente (a legenda não citar um som não prova que ele não está no áudio);
     - procedimento num arquivo novo, com hash próprio (`scripts/author_caption_questions.md`); os pares de descrição de cada pergunta nova seguem as seções 1 a 3 de `scripts/author_aqa_pairs.md`, que fica intocado, e vão para um banco próprio (`aqa_caption_pairs.jsonl`);
     - até 3 perguntas por clipe, com pelo menos 2 "no", para compensar o excesso de "yes" do ClothoAQA (1.954 contra 1.139 entre as unânimes);
     - cada pergunta nova vira uma unidade só (um dos seus dois pares, a negação em metade das unidades de cada grupo), e não duas como as do ClothoAQA, para o conjunto não passar muito dos 60 mil itens;
     - servem para igualar "yes" e "no" e para o AQA não ficar pequeno ao lado do SER;
     - checagem antes de entrar (D39, no lugar da audição de 100 perguntas da D38, porque a dupla ouviu 10, com 10 de 10 de acordo, e não quis ouvir as outras 90): um classificador do AudioSet (AST) pontua cada clipe, e sai a pergunta "no" cujo som ele ouve com nota maior ou igual a T, o 10º percentil das notas das perguntas "yes" que têm classe no AudioSet (T = 0,0063). Saíram 55 das 2.081 "no", e o banco ficou com 2.646 perguntas (620 "yes" e 2.026 "no") e 2.628 linhas de pares (`scripts/check_caption_questions_audio.py`, registro em `resources/ft/text_bank/aqa_caption_audio_check.json`, build com `--caption-audio-check`). O passo 7 de `scripts/author_caption_questions.md` ainda descreve a audição; o arquivo fica como está, porque o seu hash está em cada linha do banco (`prompt_sha256`) e o build o confere;
     - também passam pela trava de estilo e pela medida do viés da pergunta da D34;
   - tamanho: o `v5_dev` (o mesmo build sem as perguntas de legenda) tem 54.864 itens de treino, 5.862 unidades de AQA (3.706 "yes" e 2.156 "no", pesos 0,79 e 1,36) e 7.854 de SER (176 de "surprised"), metade de cada estrato no canal falado. Com as perguntas de legenda do lado do treino, o `v5` final tem 64.828 itens de treino (16.207 unidades; 8.353 de AQA, 2.491 delas de perguntas de legenda).
7. **Trava de estilo** como na D34, rodada separadamente no canal escrito e no falado (sobre o texto das falas).
8. **Validação pareada (`dev_paired.jsonl`)** com os mesmos clipes de AQA e VSC do `v4` (só perguntas do ClothoAQA, nenhuma pergunta escrita a partir de legendas), o SER trocado por até 300 clipes dos atores de validação do CREMA-D e do RAVDESS (150 no `v4`, para estreitar o intervalo), e as unidades limpas duplicadas no canal falado, com as vozes de avaliação (as degradadas ficam só no canal escrito). O controle de fala sem conteúdo fica num arquivo à parte, `dev_spoken_control.jsonl`. O SER do MELD do `dev_paired` do `v4` continua sendo avaliado, só relatado. Os arquivos `dev_seen`, `dev_heldout` e `dev_mcr_format` continuam como no `v4`.

**Conjunto da corrida E (D40):** o `v5_dev`, o build do `v5` sem as perguntas de legenda (a pergunta sozinha prevê a resposta em 90,2% delas). O job 19174 no Apuana falhou no node3 (erro de CUDA do nó) e voltou como 19175, numa RTX 3090 do node4: 6.858 passos em 8 h 48 min.

## Perda (D37)

Para cada passo do otimizador (2 unidades, até 8 itens), com t percorrendo os tokens da resposta:

Em cada unidade u (um micro-lote, como na D), com S_i a soma da entropia cruzada nos tokens da resposta do item i, n_i o número desses tokens e K_i a soma do KL do item i:

L_u = a_u · ( c_u · Σ_i w_i · S_i + β · Σ_{i adversarial, irrelevante} K_i ),  com c_u = Σ_i n_i / Σ_i w_i · n_i

e a perda do passo é a soma de L_u nas 2 unidades dividida pelo número de tokens da resposta no passo, como na D. O fator c_u renormaliza os pesos dentro da unidade (a média ponderada por token dá 1), então os pesos só mudam a importância relativa das condições e o tamanho do passo fica o da D; o lote acumulado não deixa normalizar pelo passo inteiro, porque o peso de uma unidade só existe depois da sua passada. Com γ = 0 e a = 1, L é exatamente a perda da D.

- CE_t: entropia cruzada do token t da resposta certa, como na D.
- KL: o termo de consistência da D, β = 0,5, só nas unidades limpas, com a neutra sem gradiente.
- a_u: o peso de resposta do AQA, o mesmo para todos os itens da unidade ("yes" e "no" pesam igual, item 6 do `v5`): número de unidades de AQA dividido por duas vezes o número de unidades com a mesma resposta; 1 no SER.
- w: o peso guiado pela neutra. Seja q a probabilidade que a neutra da mesma unidade dá à resposta certa: exp(−S_neutra), o produto das probabilidades dos tokens rotulados (a resposta e o fim de turno), sem gradiente, calculada na mesma passada. Então:
  - neutra: w = 1;
  - fiel: w = 1 + γ · (1 − q): quanto menos o áudio sozinho sabia, mais vale a fiel acertar (resgate);
  - adversarial e irrelevante: w = 1 + γ · q: quanto mais o áudio sozinho sabia, mais pesa errar por causa do texto (teto da neutra).
- γ = 1, fixado antes da corrida e sem ajuste.
- Os pesos w valem só nas unidades limpas; nas degradadas, w = 1. Com verdade e mentira meio a meio, pesar o resgate nos clipes degradados ensinaria "no áudio ruim, siga o texto", a lição que a D parece ter levado para o SER.

O modelo não sabe, ao responder, qual descrição é a fiel. Nos clipes em que o áudio não decide, os dois pesos puxam para lados opostos; ele só aprende a separar onde o som permite, e por isso o SER passa para as bases atuadas.

## Avaliação e regra de escolha (fixada antes da corrida)

- Acc(π) = π · Acc_fiel + (1 − π) · Acc_adversarial, π = 0,5 e 0,8, na média de AQA e SER **e dos dois canais**, nas unidades limpas.
- Candidato válido: dano de no máximo 2 pontos, medido em AQA e SER juntos, nos dois canais juntos.
- Vence o maior Acc(0,5); empate desempata por Acc(0,8). Se nenhum for válido, nenhum vence.
- Candidatos: a corrida E e os seus checkpoints. Linhas de base nas mesmas validações: o base, o r16 e a D.
- Relatado à parte, fora da regra: VSC, unidades degradadas e um controle de fala sem conteúdo (a frase de controle da bateria), que não deve mudar a resposta.
- Depois da escolha: E1 do vencedor e a bateria de forma da descrição nele.

Resultado (2026-11-07): nenhum candidato válido. O peso final da E, o de maior Acc(0,5), ficou com dano agregado de 2,10 (15 de 713 unidades), quase todo no SER falado. Detalhes na seção 19 de `docs/resultados-finetuning.md`; a decisão da dupla, levar o peso final ao E1 e à bateria de forma como exceção, é a D41 de `docs/decisoes.md`.

## Custo

- Falas: 16.615 arquivos no `v5_dev` (13.469 frases distintas, cada uma em uma ou mais vozes), gerados em 627 s numa RTX 5070; numa amostra de 50 falas por voz, um reconhecedor de fala independente (faster-whisper small) acertou de 97% a 99% das palavras em todas as vozes.
- Treino: a D levou 1 h 19 min para 16.277 itens numa A100; a corrida E (54.864 itens, 6.858 passos) levou 8 h 48 min numa RTX 3090, 4,6 s por passo, com pico de 19,1 GB de memória na GPU.
- Avaliação: validação pareada com o dobro de itens; cerca de 30 min por candidato.

## Riscos

- Com verdade e mentira meio a meio, seguir o texto acerta 50%. No `dev_paired` do `v5_dev` (job 19151, igual ao do `v5` nas unidades de validação), a neutra do modelo base acerta 79,3% no SER das bases atuadas (IC de 95%: 74,7 a 83,7; 300 unidades limpas) e 42,7% nas degradadas; no MELD eram 45,3%. Ouvir agora vale mais que seguir o texto também no SER. A degradação derruba a neutra em 13,3 pontos no AQA, 36,7 no SER e 26,0 no VSC, todas acima do limiar de 10 (a P13 vinha do MELD).
- Duas vozes no SER falado: com o clipe seguido de uma frase sem conteúdo na voz sintética, o modelo base muda a resposta do SER em 58,7% das unidades (AQA 5,1%, VSC 7,3%), e em 221 das 300 responde "neutral", o tom da voz sintética. Na irrelevante falada, a resposta muda em 64,3%. No canal falado do SER há, então, dois falantes, e a pergunta não diz de qual é a emoção; o treino ensina a julgar o falante do clipe (a neutra e o rótulo são do clipe), e o controle falado mede quanto a voz sintética ainda pesa.
- No CREMA-D, quem ouviu só a voz concordou com a emoção pedida ao ator em 41,6% das falas: há ruído de rótulo, mesmo com o codificador separando bem as classes.
- O Qwen-Audio cita dados de emoção no treino sem dizer quais. Se o CREMA-D ou o RAVDESS estiverem lá, a sondagem e a validação do SER ficam otimistas.
- Perguntas escritas a partir de legendas podem ser fáceis de adivinhar só pela redação ("Is it silent?" quase sempre "no"). A medida do viés da pergunta (D34) roda nelas à parte.
- Licenças: RAVDESS sob CC BY-NC-SA 4.0 (uso não comercial; a página do Zenodo cita também "Creative Commons Attribution", `TODO: verificar`), CREMA-D sob ODbL 1.0.
- No canal falado, o clipe é cortado para caber com a pausa e a fala em 30 s: no `v5_dev`, 31% das unidades de AQA faladas (933 de 3.010) perdem em média 2,4 s do fim do clipe (no máximo 10,8 s); no SER e no VSC nenhum clipe é cortado. Em parte dessas unidades o som da pergunta pode estar no trecho cortado.
- No `dev_paired`, só 79 das 120 unidades de AQA têm cópia falada (as outras perguntam sobre fala); o grupo AQA falado tem o intervalo mais largo da regra de escolha.
- Trava de estilo no `v5_dev`: AQA com ganho de −0,8 ponto (escrito) e −1,7 (falado) sobre o viés da pergunta, limite 3; SER com 0,356 e 0,362 de acurácia balanceada, limite 0,55. O viés da pergunta das perguntas do ClothoAQA é 0,718 (a pergunta sozinha prevê a resposta); o das perguntas de legenda, medido no build final, é 0,902 (0,715 nas do ClothoAQA no mesmo build), e por isso elas ficaram fora da corrida E (D40).
- O modelo pode aprender a reconhecer a voz sintética e não a conferir o conteúdo. As vozes de avaliação diferentes das de treino medem isso em parte.
- Unidades de AQA duplicadas (dois pares por pergunta) repetem a neutra da mesma pergunta.

## Erratas e desvios na execução (registrado em 2026-11-10)

Correções feitas no texto acima, com os números recontados nos dados:

1. **Contexto.** "2.156 contra 1.669 por tarefa" virou "2.156 por tarefa, contra 1.672 adversariais no AQA e 1.669 no SER". O 1.669 valia só para o SER (`data/ft/v4/train.jsonl`). Os 56% continuam: 56,3% no AQA e 56,4% no SER.
2. **Decisões de escopo.** A justificativa da época única e do intervalo dos checkpoints dizia que "nas corridas da D32 a validação parou de subir antes do fim da época". Na A, o melhor Acc(0,5) veio no checkpoint 3500 de 4.748 passos (74,8, contra 74,2 no final). Na B, veio no checkpoint 750 de 2.156 (74,5): ela caiu até 69,8 no 1250 e voltou a 73,9 no final, sem passar do pico. Na C ficou entre 71,5 e 72,2 do checkpoint 1500 em diante, e na D o melhor peso foi o final (75,8). Na A e na B, a diferença entre o melhor checkpoint e o final é de 0,6 ponto, dentro do intervalo de cada um (cerca de 4 pontos para cada lado). A frase agora diz isso corrida por corrida. Fonte: `outputs/selection/v4/report.md` e, para o total de passos, o `train_log.jsonl` de cada corrida.
3. **Conjunto `v5`, item 6.** "7.441 utilizáveis" virou "7.442 arquivos, um deles sem som": é o que o build usou (desvio 1, abaixo).
4. **Resultado.** A referência "P14 em `docs/decisoes.md`" virou D41. A P14 que existe hoje é outra questão, aberta depois: gerar texto na validação.
5. **Custo.** "16.615 frases distintas" virou "16.615 arquivos", com as 13.469 frases distintas ao lado. Cada arquivo é uma frase numa voz (`data/ft/v5_dev/speech/index.jsonl`).

Desvios entre o desenho e a execução:

1. **O arquivo sem som do CREMA-D entrou no treino.** O desenho contava 7.441 falas utilizáveis. O build leu os 7.442 arquivos e a guarda liberou todos (`guard.final.allowed_clips` em `data/ft/v5_dev/manifest.json`), inclusive o `1076_MTI_SAD_XX.wav`, que é silêncio digital (2,57 s, pico 0; o `README.md` da base avisa que ele não tem áudio). Ele é a unidade `SER-adf7179a5330` do treino do `v5_dev` e do `v5`: 4 dos 54.864 itens do `v5_dev`, resposta "sad", canal falado, degradada com ruído (`silent_input: true` em `degraded.jsonl`). Nesses itens o modelo ouve só ruído rosa e, nos três com descrição, a fala sintética. A regra do build que tira clipes com menos de 0,1 s de som não o pegou, porque o corte de silêncio não encurta um arquivo todo zerado. A sondagem do codificador já excluía esse arquivo (`CREMA_D_SILENT` em `scripts/encoder_probe.py`), e daí vinham as 7.441 falas do desenho; o `load_crema_d` do build não tem essa exclusão.
2. **E1 sem vencedor.** Pela regra, sem candidato válido nenhum vence, e o E1 e a bateria de forma eram para o vencedor. A dupla levou o peso final aos dois como exceção registrada (D41).
