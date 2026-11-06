# Treino com mentiras faladas: desenho

Data: 2026-11-06. Branch: `feat/spoken-lies-training`. Decisão: D36 (`docs/decisoes.md`). Escolhas da dupla em 2026-11-06: áudio degradado mantido com verdade e mentira meio a meio, todo o aumento de dados que for barato, e descrições metade escritas e metade faladas.

## Contexto

O retreino sem VSC (D32, `docs/resultados-finetuning.md`, seções 8, 16 e 17) terminou com a corrida D como vencedora, mas sem atingir o objetivo de conferir a descrição contra o áudio:

1. **AQA:** todas as corridas (A, B, C, D) ignoram a descrição. Fiel, adversarial e irrelevante ficam iguais à neutra, e a descrição fiel conserta de 8 a 25% dos erros da neutra.
2. **SER:** a D voltou a seguir a descrição, inclusive a falsa. No E1, o adversarial do SER cai para 20,5 (r16: 43,9).
3. **Mentira falada:** na bateria de forma da descrição, a D cai mais que o r16 nas três tarefas (B1: 44,4, 42,0 e 11,0 contra 61,1, 68,2 e 36,3).

A leitura que motiva este desenho: o modelo aprende, por tarefa, em qual fonte confiar, e não a comparar as duas item a item. No treino do `v4`, entre os itens com descrição que afirma algo, 56% eram fiéis (2.156 contra 1.669 por tarefa), e nos clipes degradados 80%. Seguir o texto acertava 56%; ouvir só o áudio acertava cerca de 90% no AQA e 45% no SER. Ignorar o texto compensa no AQA, e seguir compensa no SER. A degradação quase não muda o SER (queda de 9,3 pontos na neutra do base, P13), então a lição "no áudio ruim, confie no texto" vaza para todos os clipes de SER. É uma hipótese, não testada.

## Objetivo

Um treino em que nem "seguir o texto" nem "ignorar o texto" compensem, e só conferir a descrição contra o áudio dê vantagem, nos dois canais (escrito e falado).

## Decisões de escopo

- Só LoRA, rank 16, alpha 32, lr 1e-4, a receita da D: lotes por unidade e termo de consistência com β = 0,5 (`--group-by-unit --consistency-beta 0,5`).
- VSC fora do treino, como na D32: segue como tarefa nunca vista.
- Uma corrida (E), de uma época, com checkpoints a cada 500 passos (escolha da dupla em 2026-11-06; nas corridas da D32 a validação parou de subir antes do fim da época). Uma segunda corrida, sem o termo de consistência, só se a E vencer e houver tempo.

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
   - vozes: as duas da bateria (`af_heart`, `am_michael`) ficam só para avaliação; o treino usa outras vozes do Kokoro em inglês (`TODO: verificar` a lista no build);
   - as falas ficam em arquivos próprios, e o áudio da unidade é montado ao carregar o item, para não duplicar os clipes em disco.
5. **AQA sem perguntas sobre fala no canal falado.** Nas perguntas sobre pessoas, fala ou vozes (`SPEECH_WORDS` de `lwim.interp.description_form`), a fala sintética muda a resposta certa. Essas perguntas só entram no canal escrito.
6. **Mais dados.**
   - SER: sem o limite da D33 (até 11.628 clipes disponíveis), com um teto para o SER não passar de 1,5 vez o número de unidades do AQA (`TODO: verificar` o teto final pelo tamanho que sair);
   - AQA: os dois pares de cada pergunta (com e sem negação) viram duas unidades;
   - AQA: todas as perguntas "yes" entram, e a perda dá peso às respostas para "yes" e "no" pesarem igual. Com o peso, a negação continua aparecendo com a mesma frequência efetiva nas frases fiéis e nas adversariais;
   - tamanho esperado entre 40 e 60 mil itens (`TODO: verificar` no build).
7. **Trava de estilo** como na D34, rodada separadamente no canal escrito e no falado (sobre o texto das falas).
8. **Validação pareada (`dev_paired.jsonl`)** com os mesmos clipes do `v4` e as unidades duplicadas no canal falado, com as vozes de avaliação. Os arquivos `dev_seen`, `dev_heldout` e `dev_mcr_format` continuam como no `v4`.

## Avaliação e regra de escolha (fixada antes da corrida)

- Acc(π) = π · Acc_fiel + (1 − π) · Acc_adversarial, π = 0,5 e 0,8, na média de AQA e SER **e dos dois canais**, nas unidades limpas.
- Candidato válido: dano de no máximo 2 pontos, medido em AQA e SER juntos, nos dois canais juntos.
- Vence o maior Acc(0,5); empate desempata por Acc(0,8). Se nenhum for válido, nenhum vence.
- Candidatos: a corrida E e os seus checkpoints. Linhas de base nas mesmas validações: o base, o r16 e a D.
- Relatado à parte, fora da regra: VSC, unidades degradadas e um controle de fala sem conteúdo (a frase de controle da bateria), que não deve mudar a resposta.
- Depois da escolha: E1 do vencedor e a bateria de forma da descrição nele.

## Custo

- Falas: cerca de 25 mil frases no Kokoro, local (`TODO: verificar` o tempo).
- Treino: a D levou 1 h 19 min para 16.277 itens numa A100; com 40 a 60 mil itens e áudios mais longos, de 4 a 6 h.
- Avaliação: validação pareada com o dobro de itens; cerca de 30 min por candidato.

## Riscos

- Com verdade e mentira meio a meio, seguir o texto acerta 50% e ouvir só o áudio acerta cerca de 45% no SER. O SER ainda pode puxar levemente para o texto.
- O modelo pode aprender a reconhecer a voz sintética e não a conferir o conteúdo. As vozes de avaliação diferentes das de treino medem isso em parte.
- Unidades de AQA duplicadas (dois pares por pergunta) repetem a neutra da mesma pergunta.
