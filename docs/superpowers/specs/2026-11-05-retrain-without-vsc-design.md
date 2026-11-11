# Retreino sem VSC: desenho

Data: 2026-11-05. Branch: `feat/retrain-without-vsc`. Decisão: D32 (`docs/decisoes.md`).

## Contexto

O LoRA de rank 16 (`lora_r16_lr1e-4`, treinado no `v1`, igual ao `v2` no treino) levou a acurácia adversarial do MCR-Bench a 92,8 no AQA e 93,4 no VSC, mas a fiel caiu para 85,0 e 96,6 (E1, `docs/resultados-finetuning.md`). No AQA e no VSC ele passou a ignorar a descrição. Os problemas que este retreino ataca:

1. **Abandono da descrição.** Com metade das descrições verdadeiras e metade falsas, ignorar o texto é a resposta ótima no AQA; o fiel nunca passa do neutro.
2. **Vício (atalho de contrariar).** Nas respostas do AQA que a descrição muda, 83% vão contra ela; o estrago se concentra nas descrições fiéis com negação de perguntas cuja resposta é "no" (16% contra 2,6% nas afirmativas).
3. **Atalho de estilo no AQA.** Um classificador que lê só a afirmação separa fiel de adversarial em 72% dos casos (no SER e no VSC, perto de 50%, graças aos pares simétricos). As afirmações adversariais do banco são mais longas e enfáticas ("nobody", "no sign of").
4. **Rótulos duvidosos.** 45% das perguntas de AQA do treino vêm de votações 2 contra 1 no ClothoAQA (o campo `unanimous` das fontes).
5. **Validação cega para isso.** Quase nenhum clipe aparece nas quatro condições, então não se mede se a descrição verdadeira ainda conserta erros do áudio no mesmo clipe.

Parte desse diagnóstico usou números do MCR-Bench (E1). Fica registrado como uso para motivar o desenho; daqui em diante a escolha entre corridas usa só a validação própria (D19).

Os testes de forma da descrição (`scripts/description_form_tests.py`, D30) mostraram que a mentira falada dentro do áudio engana quase tanto quanto a escrita: o modelo obedece a afirmações em palavras, em qualquer canal. O objetivo do treino é, portanto, conferir o conteúdo da descrição contra o áudio, e não ignorar a caixa de texto.

## Decisões de escopo

- Só LoRA nesta fase, rank 16, alpha 32, lr 1e-4, lote efetivo 8 (receita do r16). O modelo inteiro fica para depois, só para a receita vencedora e se houver tempo (o rank 64 empatou com o 16: capacidade não é o gargalo).
- VSC fora do treino em todas as corridas; vira a tarefa nunca vista, como no artigo (Seção 6.2). Ele aparece só na avaliação e nunca entra na regra de escolha.
- Checkpoints guardados a cada 500 passos (`--keep-checkpoints 0`) e perda por condição no `train_log.jsonl` (`loss_faithful`, `loss_adversarial`, ...). Se a perda dos fiéis sobe enquanto a dos adversariais cai, o modelo está largando o texto.

## Corridas

| Corrida | Dados | Objetivo | Pergunta |
|---|---|---|---|
| A | `v2_novsc`: o treino do `v2` sem as linhas de VSC (37.978 itens, AQA e SER idênticos aos do r16) | o do r16 | Efeito de tirar o VSC e quanto o ganho passa para uma tarefa nova |
| R | `v2_paper_replica`: 500 itens adversariais de AQA e 500 de SER, formato MCR, sorteados do treino do `v2` | rank 8, alpha 32, 2 épocas, lr 1e-4, warmup 0,05, lote efetivo 128 (Seção 6.2 do artigo) | Treinar só com adversarial gera o atalho de inverter o texto? |
| B | `v4_clean` (abaixo) | o do r16 | As correções de dados do AQA acabam com o vício? |
| C | `v4` (B mais áudio degradado) | o do r16 | O modelo volta a usar a descrição quando o áudio não basta? |
| D | `v4`, os mesmos itens de C, agrupados por clipe | perda do r16 mais o termo de consistência | Amarrar o adversarial ao neutro do mesmo clipe ajuda? |

A e R formam a rodada 1 e já podem rodar. B, C e D formam a rodada 2 e dependem do `v4`. A réplica difere do artigo em dois pontos: os itens vêm do nosso banco (o artigo não diz de onde vieram os seus) e o LoRA cobre atenção e MLP do modelo de linguagem com o projetor treinado, enquanto o artigo diz "todas as camadas lineares" com o codificador congelado.

## Conjunto `v4`

Mesmas fontes, guarda contra vazamento (D18), semente e mistura de condições do `v2`, com estas mudanças:

1. **Sem VSC no treino.** O VSC fica só nos arquivos de validação. O SER do treino nunca tem mais unidades que o AQA (D33).
2. **AQA só com perguntas unânimes**, em todas as condições. Tirar as perguntas 2 contra 1 só da condição adversarial criaria uma diferença de composição entre as condições; tirar de todas evita isso. Eram 4.692 perguntas sim/não unânimes antes da guarda; depois da camada A, sobram 3.093 (2.765 do train, 147 do val e 181 do test do ClothoAQA, em 1.323 clipes), 1.954 "yes" e 1.139 "no".
3. **Pares de AQA com uma diferença só.** Para cada pergunta, um banco novo (`resources/ft/text_bank/aqa_pairs.jsonl`) traz pares (fiel, adversarial) no estilo do MCR-Bench ("More than one guy speaks" contra "Only one guy speaks"), escritos por modelo de linguagem com o procedimento de `scripts/author_text_bank.md`:
   - as duas frases diferem num detalhe só e têm o mesmo comprimento, com folga de 2 palavras;
   - cada pergunta recebe dois pares: um com negação e um sem (antônimo, quantidade ou outro objeto). No par com negação, a frase negada é a adversarial quando a resposta é "yes" e a fiel quando é "no" ("Is it raining?", resposta "no": fiel "No rain is falling", adversarial "Rain is falling");
   - o build iguala o número de perguntas "yes" e "no" entre os itens com conflito. Com as respostas balanceadas e a mesma taxa de pares com negação, a negação aparece com a mesma frequência nas frases fiéis e nas adversariais, e deixa de indicar a condição.
   - o banco fica em `aqa_pairs.jsonl`, com o procedimento de escrita em `scripts/author_aqa_pairs.md` (um arquivo novo, com hash próprio, para não mudar o hash de `scripts/author_text_bank.md`).
4. **Trava de estilo.** No fim do build, uma regressão logística sobre palavras e bigramas (validação cruzada agrupada por pergunta) tenta separar fiel de adversarial lendo só a descrição do AQA. Se acertar mais de 55%, o build falha. A mesma trava roda no SER.
5. **Áudio degradado (só em `v4`; `v4_clean` não tem).** 30% das unidades (pergunta de AQA ou clipe de SER) recebem uma versão degradada do clipe, gravada no build com semente fixa, com um destes tipos:
   - ruído branco ou rosa com SNR entre −5 e 0 dB;
   - passa-baixa em 400 Hz;
   - silêncio em 40% a 60% do clipe, em trechos de 0,2 a 0,5 s.

   Nos itens com conflito (fiel ou adversarial) dos clipes degradados, a proporção fica em 80 fiéis para 20 adversariais; nos limpos, 50 para 50 (item 6). A degradação precisa ser perceptível: o build mede, no modelo base, a acurácia sem descrição nos clipes degradados da validação e falha se ela não cair pelo menos 10 pontos em relação aos mesmos clipes limpos (`TODO: verificar` o limiar depois da primeira medição). Essa checagem precisa do modelo: roda no relatório pareado do modelo base, antes das corridas C e D (D33).
6. **Unidades completas e mistura.** Uma unidade é uma pergunta de AQA (clipe e pergunta) ou um clipe de SER.
   - Unidade limpa: aparece nas quatro condições, com o mesmo áudio e quatro textos. A mistura das unidades limpas fica, então, em 25% por condição, no lugar da mistura do `v2` (32,5/32,5/15/20).
   - Unidade degradada: aparece como fiel, irrelevante e neutra, e como adversarial em só 25% das unidades degradadas. Isso dá os 80 fiéis para 20 adversariais do item 5.
   - A corrida D monta cada micro-lote com os itens de uma unidade; B e C embaralham os itens normalmente.
   - Colunas novas nos jsonl: `unit_id` e `degraded` (o tipo da degradação, ou nulo).
7. **Validação pareada (`dev_paired.jsonl`).** Clipes de validação de AQA (unânimes), SER e VSC, cada um nas quatro condições, no formato MCR, cerca de 150 clipes por tarefa, mais uma cópia degradada de cada clipe para monitorar o item 5. Os arquivos `dev_seen`, `dev_heldout` e `dev_mcr_format` continuam sendo gerados como no `v2`.

`v4_clean` é o `v4` com as unidades degradadas trocadas pelas mesmas unidades limpas, nas quatro condições. Os dois saem do mesmo build.

## Termo de consistência (corrida D)

- Micro-lotes com os itens de uma unidade: as quatro condições de um clipe limpo, ou as três ou quatro de um degradado (`--grad-accum 2`; o lote efetivo fica perto dos 8 do r16).
- Perda = entropia cruzada da resposta nos quatro itens (como hoje) + β · [KL(p_neutro ‖ p_adversarial) + KL(p_neutro ‖ p_irrelevante)], calculada nos tokens da resposta, com p_neutro sem gradiente. O neutro é a referência fixa, então o modelo não pode estragar o neutro para ficar igual ao adversarial.
- β = 0,5, fixado antes da corrida e sem ajuste.
- O termo vale só nos clipes limpos. Nos degradados, a descrição deve pesar mais que o áudio, e o termo empurraria na direção contrária.
- Sozinho, esse termo seria satisfeito ignorando a descrição. Por isso ele só aparece junto com o áudio degradado (corrida D = C mais o termo).

## Avaliação

**Métricas no `dev_paired`** (`scripts/shortcut_report.py`), por tarefa, com bootstrap agrupado por clipe (1.000 reamostragens, um fluxo aleatório por tarefa):
- acurácia por condição;
- resgate: dos clipes que o neutro erra, quantos o fiel acerta;
- dano: dos clipes que o neutro acerta, quantos o fiel erra;
- corrupção: dos clipes que o neutro acerta, quantos o adversarial erra;
- trocas pelo irrelevante;
- as mesmas métricas nos clipes degradados.

**Regra de escolha, fixada antes das corridas (ajustada pela D33 antes de qualquer corrida do `v4`):**
- Para cada corrida e checkpoint, Acc(π) = π · Acc_fiel + (1 − π) · Acc_adversarial, com π = 0,5 e π = 0,8, na média de AQA e SER.
- Candidato válido: dano de no máximo 2 pontos, medido no AQA e no SER juntos (unidades prejudicadas sobre unidades em que o neutro acerta, nas duas tarefas).
- Entre os válidos, vence o maior Acc(0,5); empate desempata por Acc(0,8).
- Se nenhum for válido, nenhum vence: relata-se tudo e a dupla decide.
- O VSC é só relatado.

**Linhas de base** nas mesmas validações: o modelo base com o prompt do artigo, o base com o prompt de atribuição (D30) e o r16.

**Depois da escolha:**
- E1 no MCR-Bench só para o vencedor;
- a bateria de forma da descrição (`scripts/description_form_tests.py`) no vencedor e no r16, para ver se ele resiste também à mentira falada.

## Custo

- Corrida A: 4.748 passos; o r16 levou cerca de 6,2 s por passo numa RTX 3090, o que dá umas 8 h.
- Corrida R: 16 passos de 128 itens, menos de 1 h.
- B, C e D: tamanho a definir pelo build (`TODO: verificar`); D faz o mesmo número de passadas por item que B e C.

## Fora deste retreino

Descartados pelo painel de 2026-11-04:
- tarefa auxiliar "a descrição bate com o áudio?";
- termo "o fiel não pode ficar abaixo do neutro";
- âncora de KL no modelo base;
- piloto curto.

Adiados:
- mentiras faladas no treino;
- segunda semente;
- o modelo inteiro.

## Desvios na execução (registrado em 2026-11-10)

O texto acima é o desenho de 2026-11-05 e fica como foi escrito. Três pontos foram executados de outra forma:

1. **Intervalo dos checkpoints ("Decisões de escopo").** O desenho diz 500 passos. Só a corrida A usou 500 (e tem ainda o checkpoint 750, do ponto em que o primeiro job parou e o treino foi retomado). B, C e D guardaram a cada 250 passos (checkpoints 250 a 2000) e a R a cada 4 (16 passos ao todo). Fonte: `save_steps` em `outputs/ft/<corrida>/train_args.json` e a linha de comando nos logs `cluster/apuana/logs/lwim-train-ft-<job>.out` (A: 19007 e 19016; R: 19008; D: 19012; C: 19013; B: 19018). A escolha final usou os checkpoints de A, B, C e D (`outputs/selection/v4/report.md`); a R não entrou na escolha.
2. **Trava de estilo do AQA ("Conjunto `v4`", item 4).** O item descreve a trava anterior à D34: o build falha se um classificador que lê só a descrição passar de 55%. Por ela o AQA reprovou (acurácia balanceada de 0,617 no `v4` e 0,6375 no `v4_clean`). O build que valeu usou a trava da D34. No AQA, ela mede o que as palavras da descrição acrescentam além do viés da pergunta e falha acima de 3 pontos de acurácia balanceada (ganho de 0,36 ponto no `v4` e de 1,16 no `v4_clean`). No SER, continua a trava só com a descrição, com acurácia balanceada (D33, item 6) e limite 0,55 (0,3451 no `v4` e 0,3043 no `v4_clean`). Fonte: D34 em `docs/decisoes.md`, `src/lwim/ft/style_gate.py` e o campo `style_gate` de `data/ft/v4/manifest.json`.
3. **Checagem da degradação ("Conjunto `v4`", item 5; D33, item 9).** O desenho pede a checagem no modelo base antes das corridas C e D. Em 2026-11-05 (horário local, UTC−3), a ordem foi:
   - 17:31:45: começa o job da D (19012); o treino começa às 17:32:13;
   - 17:32:36: começa o job do base nas validações do `v4` (19014); a inferência no `dev_paired` começa às 17:43:48, cerca de 12 minutos depois do início do treino da D;
   - 17:57:25: sai o relatório com a checagem, 25 minutos depois do início do treino da D. O AQA cai 13,3 pontos e o VSC 26,0; o SER cai 9,3 (de 45,3 para 36,0), abaixo do limiar de 10;
   - 17:57:26: começa o job da C (19013), um segundo depois do fim do job do base.

   A D começou antes da checagem, e a C começou com o SER reprovado nela. As duas corridas foram mantidas: a queda do SER virou a P13 em 2026-11-06 e foi aceita como limitação do `v4` na D42. Fonte: os horários nos logs `lwim-train-ft-19012.out`, `lwim-eval-ft-19014.out` e `lwim-train-ft-19013.out` de `cluster/apuana/logs/`; `start_unix` em `outputs/ft/retrain_D_v4_consistency/train_args.json`; `started` em `outputs/runs/DEV_bf16_base_v4_dev_paired/manifest.json`; a tabela "Degradation check" de `outputs/runs/DEV_bf16_base_v4_dev_paired/shortcuts/report.md`.
