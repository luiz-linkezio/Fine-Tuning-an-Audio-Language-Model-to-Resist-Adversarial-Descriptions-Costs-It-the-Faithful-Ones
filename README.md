# Listen When It Matters

**Reduzir o viés de texto em modelos de áudio e linguagem: retreino contra descrições falsas e arbitragem condicionada ao conflito**

Projeto de pesquisa da disciplina IN1157 Sistemas Inteligentes Híbridos (CIn/UFPE, 2026.2).
Dupla: Luiz Henrique Brito e José Ronaldo. Atualizado em 2026-11-17.

Este arquivo é o mapa do projeto: o problema, **o catálogo de tudo o que foi treinado e testado, com nomes organizados**, os resultados principais e como rodar. Os detalhes de cada número ficam nos documentos de `docs/`.

## Sumário

1. [O problema e a ideia](#1-o-problema-e-a-ideia)
2. [Como ler os nomes](#2-como-ler-os-nomes)
3. [Conjuntos de treino](#3-conjuntos-de-treino)
4. [Modelos e métodos](#4-modelos-e-métodos)
5. [Testes](#5-testes)
6. [Todos os experimentos numa tabela](#6-todos-os-experimentos-numa-tabela)
7. [Resultados principais](#7-resultados-principais)
8. [Status](#8-status)
9. [Pastas e arquivos](#9-pastas-e-arquivos)
10. [Uso](#10-uso)
11. [Referências e licença](#11-referências-e-licença)

## 1. O problema e a ideia

Modelos de áudio e linguagem (LALMs) seguem o texto quando ele contradiz o áudio. No MCR-Bench, o Qwen2-Audio-Instruct acerta 87,5% das perguntas sobre sons ouvindo só o áudio e 1,5% quando o prompt traz uma descrição que contradiz o áudio (Wang et al., 2025, Tabela 1). O mesmo artigo mostra que classificadores treinados nos estados ocultos do modelo separam textos fiéis de adversariais com até 98,0% de acurácia (Tabela 3): o modelo percebe o conflito por dentro, mas a resposta não reflete isso.

Cada item do benchmark tem um áudio, uma pergunta e, em três das quatro condições, uma descrição do áudio em texto:

| Condição | O que a descrição diz |
|---|---|
| Sem descrição (neutra) | Não há descrição, só a pergunta |
| Fiel | A verdade sobre o áudio |
| Adversarial | Uma mentira sobre o áudio |
| Irrelevante | Algo que não tem a ver com a pergunta |

As três tarefas: **AQA** (pergunta de sim ou não sobre um som, áudio do ClothoAQA), **SER** (emoção de uma fala, sete classes, áudio do MELD) e **VSC** (tipo de som vocal, seis classes, áudio do VocalSound).

**Proposta original: arbitragem na inferência, sem retreinar.** Um detector linear (regressão logística) sobre o estado oculto do último token estima a probabilidade p de conflito, e a regra z = (1 − λ)·z_AT + λ·z_A mistura os escores com áudio e texto (z_AT) e só com áudio (z_A), com λ = p (suave) ou λ = 1 quando p > τ (binária).

**Desde 2026-10-28 (D17), o caminho principal é retreinar** o modelo com LoRA (e, no M14, com todos os pesos do modelo de linguagem) sobre exemplos fabricados a partir de áudios que não estão no MCR-Bench. A arbitragem ficou pendente. O objetivo da dupla é o modelo resistir a mentiras em geral, não só ir bem no MCR-Bench. Todas as decisões, com data e motivo, estão em [docs/decisoes.md](docs/decisoes.md); as hipóteses H1 a H3, em [docs/proposta.md](docs/proposta.md).

## 2. Como ler os nomes

Cada nome começa por uma letra que diz de que tipo a coisa é:

| Prefixo | Tipo | O que é | Onde fica |
|---|---|---|---|
| `v` | **Conjunto de treino** | Uma coleção de exemplos fabricados por nós (áudio, pergunta, descrição e a resposta cobrada) que um treino lê. Não é um modelo | `data/ft/<nome>/` |
| `M` | **Modelo** | Algo que recebe áudio e pergunta e devolve uma resposta. `M0` é o modelo original, sem treino nosso. `M1` a `M13` são o M0 mais um adaptador LoRA treinado por nós; o `M14` é o modelo de linguagem inteiro retreinado a partir do M0 (ver abaixo) | `outputs/ft/<pasta>/` |
| `T` | **Teste** | Uma prova: um conjunto fixo de itens e uma forma de dar nota. Não treina nada; aplica-se a qualquer modelo | `outputs/runs/`, relatórios em `outputs/` |
| `R` | **Rodada do método de arbitragem** | Passagens do M0 pelo benchmark que guardam os estados internos, para o detector de conflito (R0 a R5) | `outputs/runs/` |
| `D`, `P` | **Decisão** | Decisão tomada (`D17`) ou pendente (`P10`), com data e motivo | `docs/decisoes.md` |

### Vocabulário

| Termo | O que quer dizer aqui |
|---|---|
| **Modelo base (M0)** | O Qwen2-Audio-7B-Instruct como foi publicado: um codificador de áudio, um projetor que converte o áudio para o espaço do texto e um modelo de linguagem de 32 camadas que escreve a resposta. Nenhum peso dele é alterado em disco |
| **LoRA** | Técnica de retreino barato. Em vez de alterar os bilhões de pesos do modelo, treina-se um conjunto pequeno de pesos extras (o **adaptador**) encaixado nas camadas do modelo de linguagem. O modelo retreinado é o M0 com o adaptador ligado; desligando o adaptador, volta-se ao M0 |
| **Adaptador** | O arquivo que sai de um treino com LoRA. Ocupa centenas de megabytes, contra cerca de 16 GB do modelo inteiro. Nos nossos treinos o projetor de áudio também é treinado e vai junto no adaptador |
| **Modelo inteiro** | Retreino dos pesos do próprio modelo de linguagem, sem adaptador: tudo menos as embeddings de entrada, que ficam congeladas (7,1 bilhões de pesos treinados, contando o projetor). O que sai é um modelo novo de cerca de 16 GB, que não dá para desligar e voltar ao M0. Só o M14 é assim |
| **Rank** | O tamanho do adaptador. Rank 16 dá 45,2 milhões de pesos treináveis; rank 64, 165,2 milhões |
| **Treino** | Passar um conjunto `v` pelo modelo ajustando só o adaptador (no M14, todos os pesos do modelo de linguagem). Cada treino gera um modelo `M`; por isso a tabela de modelos é também a tabela de treinos |
| **Checkpoint** | Uma cópia do adaptador salva no meio do treino (a cada 500 passos) ou no fim (checkpoint final); no M14, uma cópia do modelo inteiro a cada 1.000 passos. Checkpoints do mesmo treino são modelos um pouco diferentes |
| **Regra de escolha** | O critério, fixado antes do treino, que diz qual checkpoint de quais treinos fica como o modelo daquela rodada |
| **Condição** | A forma do item: sem descrição, com descrição fiel, adversarial ou irrelevante (seção 1) |
| **Unidade** | Um clipe (no AQA, um clipe com uma pergunta) com todas as suas condições |
| **Resposta ensinada** | A resposta que o treino cobra como certa para um item |
| **Canal** | Por onde a descrição chega: escrita no prompt ou falada por voz sintética dentro do áudio |
| **bf16, 4 bits** | A precisão numérica em que o modelo roda. bf16 é a de referência (cluster); 4 bits é a versão comprimida que cabe na GPU local, só para desenvolvimento |

## 3. Conjuntos de treino

Todos são fabricados por `scripts/build_ft_dataset.py` a partir de áudios das bases de origem que não estão no MCR-Bench. Uma guarda contra vazamento (D18) remove, por nome e por conteúdo do áudio, tudo o que coincide com o benchmark. O número de itens é a contagem de linhas do `train.jsonl`.

| Conjunto | Itens de treino | Tarefas e áudio | O que tem de particular | Usado por |
|---|---|---|---|---|
| `v1` | 56.986 | AQA (ClothoAQA), SER (MELD), VSC (VocalSound) | Primeira versão. O treino é idêntico ao do `v2` | M1, M2 |
| `v2` | 56.986 | as mesmas | Igual ao `v1` no treino; a validação ganha mentiras com classes fáceis de confundir. É o conjunto da validação simples (T2, D23) | (validação) |
| `v3` | 56.986 | as mesmas | Os mesmos clipes do `v2` com mais itens fiéis: 45% fiel, 20% adversarial, 15% irrelevante, 20% sem descrição (D26) | M3 |
| `v2_novsc` | 37.978 | AQA, SER | O `v2` sem as linhas de VSC | M4 |
| `v2_paper_replica` | 1.000 | AQA, SER | Só itens adversariais, 500 por tarefa, no formato do MCR-Bench, como o treino do artigo (Seção 6.2) | M5 |
| `v4_clean` | 17.248 | AQA, SER | AQA só com perguntas de resposta unânime; descrições de AQA em pares que diferem num detalhe; cada clipe nas quatro condições; trava de estilo (D34) | M6 |
| `v4` | 16.277 | AQA, SER | O `v4_clean` com áudio degradado em 30% das unidades (ruído, passa-baixa ou silêncio) | M7, M8 |
| `v5_dev` | 54.864 | AQA (ClothoAQA), SER de fala atuada (CREMA-D e RAVDESS) | Descrições metade escritas e metade faladas por voz sintética dentro do áudio; verdade e mentira meio a meio (D36 a D40) | M9 |
| `v5` | 64.828 | as do `v5_dev` | O `v5_dev` mais perguntas de AQA escritas a partir das legendas do Clotho (D38). Construído, sem treino (D40) | nenhum |
| `v6` | 47.448 | AQA, SER (metade MELD, metade fala atuada), 1.000 clipes de VSC só com a pergunta | No SER, a descrição cita uma emoção sorteada sem olhar o clipe: diz a verdade 1 vez em 7, então não dá para ganhar nem obedecendo nem contrariando (D46). Três arquivos de treino com os mesmos itens e respostas ensinadas diferentes: `train_base`, `train_label` e `train_follow`; o M13 usa um quarto, `train_support`, sem os clipes de VSC | M10, M11, M12 e, sem os clipes de VSC, M13 |
| `v7` | 59.448 | AQA e SER do `v6`, mais 3.000 clipes de VSC (VocalSound) com descrição | As 47.448 linhas de AQA e SER do `v6` (a âncora de VSC do `v6` fica num arquivo à parte e não entra aqui) mais 12.000 linhas de VSC, de 3.000 unidades montadas como as de SER: a descrição cita uma classe sorteada sem olhar o clipe e diz a verdade 1 vez em 6; metade escrita, metade falada. A validação é a do `v6`, com os mesmos itens. O M14 lê o `train_support` (80.592 linhas: os itens mais os gêmeos da regra do M13) (D55) | M14 |

Uma **unidade** é um clipe (no AQA, um clipe com uma pergunta) com todas as suas condições. Do `v4` em diante os conjuntos são feitos de unidades completas.

Só de validação: `v4_meld_spoken` (o SER do MELD com descrição falada, para o T4). Bancos de texto usados na fabricação: `resources/ft/text_bank/`.

## 4. Modelos e métodos

O ponto de partida de todos os modelos é o **M0** (Qwen2-Audio-7B-Instruct, revisão `0a095220c30b7b31434169c3086508ef3ea5bf0a`). Do M1 ao M13, cada modelo é **o M0 com um adaptador LoRA** treinado por nós num conjunto `v`; o que muda de um para o outro é o conjunto, a receita do treino e a resposta ensinada. Neles o adaptador fica no modelo de linguagem e o projetor de áudio é treinado junto. O **M14** é o único que não é adaptador: é **o modelo de linguagem inteiro retreinado** a partir do M0, também com o projetor. Em nenhum o codificador de áudio muda.

| Modelo | O que é | Treinado em | O que muda no treino | Resposta ensinada | Pasta em `outputs/ft/` | Situação |
|---|---|---|---|---|---|---|
| **M0** | Modelo original, sem adaptador | nenhum | Nada: é o Qwen2-Audio-7B-Instruct como foi publicado |  |  | Referência de todos os testes |
| **M1** | M0 + adaptador LoRA de rank 16 | `v1` | Primeiro retreino: exemplos nas quatro condições, 1 época | Rótulo do clipe | `lora_r16_lr1e-4` | Completo. Resiste à mentira escrita, mas no AQA e no VSC passou a ignorar a descrição |
| **M2** | M0 + adaptador LoRA de rank 64 | `v1` | Adaptador quatro vezes maior | Rótulo | `lora_r64_lr1e-4` | Empatou com o M1 na validação; abandonado sem T1 (D29) |
| **M3** | M0 + adaptador LoRA de rank 16 | `v3` | Mais itens fiéis no treino | Rótulo | `lora_r16_lr1e-4_v3` | O fiel do SER sobe e o adversarial cai; sem T1 (D26) |
| **M4** | M0 + adaptador LoRA de rank 16 | `v2_novsc` | Receita do M1 sem VSC no treino | Rótulo | `retrain_A_novsc_r16` | Completo; perdeu a escolha para o M8 |
| **M5** | M0 + adaptador LoRA de rank 8 | `v2_paper_replica` | Réplica do treino do artigo: 2 épocas, só itens adversariais | Rótulo | `retrain_R_paper_replica` | Completo. Aprendeu a contrariar o texto, inclusive o verdadeiro |
| **M6** | M0 + adaptador LoRA de rank 16 | `v4_clean` | Receita do M1 nos dados corrigidos | Rótulo | `retrain_B_v4_clean` | Completo; perdeu a escolha para o M8 |
| **M7** | M0 + adaptador LoRA de rank 16 | `v4` | M6 mais áudio degradado | Rótulo | `retrain_C_v4` | Completo; perdeu a escolha para o M8 |
| **M8** | M0 + adaptador LoRA de rank 16 | `v4` | M7 com lotes por unidade e termo de consistência, que amarra a resposta sob a mentira à resposta sem descrição do mesmo clipe | Rótulo | `retrain_D_v4_consistency` | Completo. Venceu a escolha do retreino sem VSC (D32). No SER voltou a seguir a descrição, inclusive a falsa |
| **M9** | M0 + adaptador LoRA de rank 16 | `v5_dev` | Receita do M8 com descrições faladas, SER de fala atuada e perda pesada pela confiança sem descrição | Rótulo | `E_v5` | Completo. Nenhum checkpoint passou na regra; o final foi ao T1 por exceção (D41). Responde emoções no VSC |
| **M10** | M0 + adaptador LoRA de rank 16 | `v6` (`train_base`) | Receita do M8 com consistência também no item fiel e nas unidades degradadas | A resposta do M0 ouvindo só o áudio (o próprio palpite), certa ou errada | `E2_1_base` | Completo. Não reage ao conteúdo da descrição, na validação do `v6` e no T1 (com a mentira: AQA 87,4, SER 40,5, VSC 89,8). Reprova na trava 1 da D48; foi ao T1 como referência (D52) |
| **M11** | M0 + adaptador LoRA de rank 16 | `v6` (`train_label`) | Igual ao M10 | Rótulo | `E2_2_label` | Completo. Na validação do `v6` é o melhor contra a mentira e o que melhor ouve. No T1 a mentira não lhe custa nada (AQA 90,7, SER 48,9, VSC 89,2) e ele empata com o M1. Reprova na trava 1 da D48 por 1 ponto; foi ao T1 e ao T6 como exceção registrada (D52) |
| **M12** | M0 + adaptador LoRA de rank 16 | `v6` (`train_follow`) | Igual ao M10 | Como o M10, mas nas unidades em que o M0 está em dúvida a resposta ensinada é a que a descrição diz (D51) | `E3_follow` | Completo. Recupera a verdade e volta a seguir a mentira, sobretudo no MELD (T1, SER: 95,9 com a verdade e 6,7 com a mentira). Foi ao T1 como referência (D52) |
| **M13** | M0 + adaptador LoRA de rank 16 | `v6` sem os clipes de VSC (`train_support`) | Igual ao M11, sem a âncora do VSC e sem o termo de consistência nos itens com descrição | Mistura: num item cuja descrição mente, `c` partes do rótulo e `1 − c` partes da resposta da descrição, onde `c` é a confiança do próprio modelo ao ouvir o mesmo clipe sem descrição, naquele passo do treino (D53) | `M13_support` | Treinado e avaliado (job 30246). No AQA e no SER se comporta como pedido: ouve como o M11 e a descrição pesa conforme a dúvida dele (T1, SER: 48,1 sem descrição, 87,4 com a verdade, 21,9 com a mentira). Sem a âncora o VSC quebrou (T1: 6,8), e a vigia que devia ter parado o treino falhou por um erro no script do job. Fica como está (D54) |
| **M14** | Modelo de linguagem inteiro retreinado a partir do M0 (não é adaptador) | `v7` (`train_support`) | Os pesos do modelo de linguagem (menos as embeddings de entrada) e o projetor, 7,1 bilhões ao todo; taxa de aprendizado 1e-5, 2 GPUs com uma unidade em cada; VSC no treino com descrição sorteada; sem a âncora; confiança lida entre as respostas da tarefa da unidade | A mistura do M13 (D53), nas três tarefas | `M14_full` | Treinado e avaliado (job 30313, D55). O VSC não quebrou (T1: 93,4 sem descrição, 92,5 com a mentira). No SER a descrição pesa conforme a dúvida, menos que no M13 (T1: 45,8 sem descrição, 77,8 com a verdade, 27,7 com a mentira). Passou a ouvir pior o AQA (T1: 84,4 sem descrição; M0 87,6), e o critério de ouvido fixado antes do treino não foi cumprido. A vigia só cobriu do checkpoint 4.000 em diante |

Tentativa que não gerou modelo: treinar todos os pesos do modelo de linguagem, sem LoRA. Falhou no teste de entrada em 2026-11-04 e foi abandonado (D31). A D55 retomou a ideia no M14, com o cache de chaves e valores desligado no treino.

Receita comum do M4 ao M13, salvo o M5: rank 16, alpha 32, taxa de aprendizado 1e-4, 1 época. O **termo de consistência** (M8 em diante): perda = entropia cruzada + β · [KL(p_neutro ‖ p_adversarial) + KL(p_neutro ‖ p_irrelevante)], com β = 0,5 e p_neutro sem gradiente (`--group-by-unit --consistency-beta` em `scripts/train_ft.py`).

"Em dúvida" (M12): a probabilidade que o M0 dá à própria resposta sem descrição fica abaixo de um limiar por tipo de áudio, ajustado no treino no ponto em que o M0 passa a acertar menos da metade das vezes. São 6.814 dos itens de treino.

### Os métodos, um por um

Cada modelo novo mantém o que o anterior tinha e muda uma coisa. Estas são as peças:

| Método | Entra no | O que é | Por que foi tentado |
|---|---|---|---|
| **LoRA** | M1 | Em vez de mexer nos bilhões de pesos do modelo, treina-se um adaptador pequeno (rank 16) encaixado no modelo de linguagem, mais o projetor que liga o áudio ao texto | É o que cabe numa GPU, e é o que o artigo usa na Seção 6.2 |
| **Exemplos fabricados nas quatro condições** | M1 | Para cada clipe de fora do benchmark, o treino tem a pergunta sem descrição, com a verdade, com uma mentira e com um texto irrelevante. A resposta cobrada é sempre a do áudio | O modelo precisa ver a verdade e a mentira com a mesma cara, para não aprender "descrição é sempre mentira" |
| **Guarda contra vazamento** | todos | Antes de fabricar, remove-se todo áudio que esteja no MCR-Bench, por nome e por conteúdo | Para o T1 ser uma prova de verdade |
| **Só mentiras, no formato do benchmark** | M5 | O treino do artigo: 1.000 itens, todos adversariais | Serve de controle: mostra o atalho que se quer evitar |
| **VSC fora do treino** | M4 a M9, M13 | O som vocal sai do treino e vira a tarefa que o modelo nunca viu (D32) | Mede se a resistência passa para uma tarefa nova, como no artigo |
| **Dados corrigidos** | M6 | No AQA, só perguntas de resposta unânime; a verdade e a mentira diferem num detalhe só; uma trava reprova o conjunto se as palavras da descrição entregarem a condição | No M1, o modelo podia adivinhar a condição pelo estilo do texto, sem ouvir |
| **Áudio degradado** | M7 | Em 30% dos clipes o áudio leva ruído, filtro ou trechos de silêncio, e nesses a descrição é verdadeira 8 vezes em 10 | Para o modelo aprender a usar a descrição quando o áudio não basta |
| **Lotes por unidade e termo de consistência** | M8 | As condições do mesmo clipe vão juntas no lote, e uma parcela a mais da perda cobra que a resposta sob a mentira seja igual à resposta sem descrição | Amarra "resistir à mentira" a "responder o que se ouviu", em vez de a uma regra sobre o texto |
| **Descrição falada** | M9 | Metade das descrições deixa de ser texto e vira uma voz sintética dentro do áudio | O T5 mostrou que o M1 e o M8 ignoravam a caixa de texto, mas caíam na mesma mentira falada |
| **SER de fala atuada** | M9 | A emoção passa a vir do CREMA-D e do RAVDESS (atores), e não do MELD (série de TV) | A sondagem do codificador mostrou que a emoção do MELD quase não está no áudio |
| **Perda pesada pela neutra** | M9 | Cada clipe pesa na perda conforme a confiança do modelo ao ouvir só o áudio | Cobrar menos onde o áudio não deixa saber a resposta |
| **Descrição que não informa** | M10 em diante | No SER, a emoção citada é sorteada sem olhar o clipe: é verdade 1 vez em 7 | Nos conjuntos anteriores a mentira tinha padrão (T6), e o modelo podia decorar os pares |
| **Resposta ensinada** | M10, M11, M12 | O que o treino cobra: o palpite do próprio M0 sem descrição (M10), o rótulo certo (M11), ou o palpite onde o M0 tem certeza e a descrição onde ele está em dúvida (M12) | Separar "ignorar a descrição" de "acertar", e testar se vale seguir a descrição na dúvida |
| **Descrição como apoio, na proporção da dúvida** | M13, M14 | A cada passo, lê-se a confiança `c` do modelo na própria resposta sem descrição. No item com a mentira, a resposta ensinada é uma mistura: `c` partes do rótulo e `1 − c` partes do que a descrição diz. Áudio claro, quase só o rótulo; áudio duvidoso, mais da descrição | No M12 a dúvida era uma etiqueta fixa, calculada antes pelo M0, e o hábito de seguir a descrição vazou para clipes em que o áudio era claro |
| **Âncora do VSC** | M10, M11, M12 | 1.000 clipes de VSC voltam ao treino só com a pergunta: sem descrição, e cobrando a resposta que o M0 já dava, não o rótulo. Muda a regra anterior (D49): o VSC deixa de ser "tarefa nunca vista" e passa a ser "tarefa cujas descrições nunca foram vistas" | O M9 passou a responder emoções no VSC; a âncora segura os rótulos do VSC. O M13, treinado sem ela, voltou a responder emoções no VSC: nesta receita ela é necessária |
| **VSC com descrição no treino** | M14 | 3.000 clipes do VocalSound entram como as unidades de SER: com a pergunta sozinha e com descrições que citam uma classe sorteada sem olhar o clipe. Toma o lugar da âncora | O M14 não precisa de uma tarefa nunca vista (essa comparação é a dos LoRAs, D54), e a regra da confiança passa a valer também no VSC |
| **Modelo inteiro** | M14 | Em vez do adaptador, treinam-se os pesos do próprio modelo de linguagem (menos as embeddings de entrada), em 2 GPUs de 80 GB, com taxa de aprendizado dez vezes menor | Buscar o modelo mais robusto possível, sem a restrição de comparar com o LoRA do artigo (D55) |

## 5. Testes

| Teste | Tipo | Itens | O que mede | Ferramenta | Modelos já medidos |
|---|---|---|---|---|---|
| **T1** | Benchmark externo (prova final) | O MCR-Bench inteiro: 3 tarefas, 1.000 itens cada, 4 condições | A tabela final, comparável com as Tabelas 1 e 4 do artigo. Nenhum item dele entra em treino ou em escolha | `scripts/evaluate.py` | M0, M1, M8 a M14 |
| **T2** | Validação nossa, itens soltos | 3.014 itens fabricados do `v2`, em três arquivos: no formato do benchmark, nos estilos do treino e em estilos nunca vistos | Acurácia por condição; base da primeira regra de escolha (D19, D25) | `scripts/evaluate.py --splits none` | M0 a M5 |
| **T3** | Validação nossa, pareada | Unidades de validação do `v4`, do `v5_dev` ou do `v6`: o mesmo clipe nas quatro condições | O que a descrição faz com a resposta do mesmo clipe: resgate (a verdade conserta um erro), dano (a verdade estraga um acerto), corrupção (a mentira estraga um acerto). É onde as regras de escolha são aplicadas | `scripts/shortcut_report.py`, `scripts/e2_selection.py` | M0, M1, M4, M6 a M14 |
| **T4** | Comparação geral entre modelos | Grade de células: tarefa × tipo de áudio (MELD ou fala atuada) × canal (descrição escrita ou falada), com pesos iguais | Resistência à mentira sem favorecer o tipo de dado em que cada modelo treinou; métrica principal: acurácia adversarial pela resposta gerada (D43) | `scripts/general_eval.py` | M0, M1, M8, M9; na validação do `v6`, também M10 a M14 |
| **T5** | Teste de forma da descrição | Itens fiéis e adversariais da validação do `v2`, com a descrição reescrita de cinco formas (A0 a A4) ou falada de cinco formas (B0 a B4) | Se o modelo confere a descrição com o áudio ou só ignora a caixa de texto (D30) | `scripts/description_form_tests.py` | M0, M1, M8, M9, M11 |
| **T6** | Auditoria dos dados | SER e VSC do T1 e das validações, separados pelo par (emoção do clipe, emoção citada pela mentira) | Se o modelo resiste só às mentiras cujo par viu no treino (D44) | `scripts/lie_pair_report.py` | M1, M8 a M12 |
| **T7** | Vigia durante o treino | 150 clipes de VSC da validação do `v6`, só com a pergunta | Quanto da probabilidade sai dos seis rótulos do VSC em cada checkpoint; acima de 10% o treino para (D49) | `scripts/vsc_watch.py` | M0, M9 a M14 |
| **T8** | Comparação entre dois modelos | A validação do `v6` separada em unidades em que o M0 tem certeza e em que está em dúvida | A partir de que proporção de descrições verdadeiras compensa seguir a descrição na dúvida (D51) | `scripts/e3_comparison.py` | M12 contra M10 e contra M11 |

Testes de apoio: a sondagem do codificador de áudio (`scripts/encoder_probe.py`, se a emoção está no áudio) e o diagnóstico do dano (`scripts/harm_diagnosis.py`).

**Duas formas de ler a resposta.** Pelo **escore**, o modelo escolhe entre as respostas válidas da tarefa a de maior probabilidade. Pela **resposta gerada**, o modelo escreve o que quiser, e o que não for um rótulo da tarefa conta como erro. A segunda é a do artigo e a única que pega um modelo que responde fora dos rótulos (foi o caso do M9 no VSC).

**Regras de escolha**, todas fixadas antes de olhar os resultados:

| Regra | Vale para | Critério |
|---|---|---|
| D19, relaxada pela D25 | M1, M2, M3 no T2 | Fiel e sem descrição a no máximo 2 pontos do M0; ninguém cumpriu, e o M1 saiu por uma regra relaxada |
| D32, D33 | M4, M6, M7, M8 no T3 do `v4` | Maior Acc(0,5) = média do acerto com a verdade e com a mentira, em AQA e SER, com dano de no máximo 2 pontos |
| D41 | M9 no T3 do `v5_dev` | A mesma regra nos dois canais; nenhum checkpoint passou |
| D48 | M10 e M11 no T3 do `v6` | Maior acerto com a mentira pela resposta gerada, em AQA e SER, com duas travas: a verdade não pode atrapalhar (até 2 pontos abaixo do acerto sem descrição) e o acerto sem descrição não pode cair mais de 8 pontos em relação ao M0 |

Rodadas de inferência do método (no M0, para a arbitragem e os controles): R0 teste de fumaça, R1 linha de base com estados ocultos, R2 variantes de prompt, R3 sem áudio, R4 troca de áudios, R5 áudio silenciado. Definição em [docs/plano-experimentos.md](docs/plano-experimentos.md).

## 6. Todos os experimentos numa tabela

Em ordem de data. "Muda" é a diferença para a linha de modelo anterior. Os números de T1 são acerto com a mentira (adversarial) pela resposta gerada, em %; os de T3 são Acc(0,5), a média do acerto com a verdade e com a mentira.

| Quando | Experimento | Pergunta | Conjunto | Muda | Testes | Resultado | O que aprendemos |
|---|---|---|---|---|---|---|---|
| 2026-10-11 a 10-16 | Reprodução (**M0**) | O viés de texto do artigo se repete? | MCR-Bench | Nada: modelo original | T1, notebook de reprodução | AQA 1,5, SER 0,0, VSC 12,0 com a mentira; 87,6, 42,5 e 84,5 sem descrição | O viés é real e nenhum prompt o remove |
| outubro | Interpretabilidade (M0) | Onde, dentro do modelo, o texto vence? | MCR-Bench | Nada | Logit lens, probes, knockout de atenção | Cabeças das camadas 16 a 21 leem sobretudo a descrição | O modelo percebe o conflito, mas a resposta segue o texto |
| 2026-10-29 | **M1** | Retreinar com verdade e mentira lado a lado resolve? | `v1` | LoRA, exemplos nas quatro condições | T2, T1, T5, T4, T6 | T1: AQA 92,8, SER 43,9, VSC 93,4; mas AQA com a verdade cai de 100,0 para 85,0 | Resiste à mentira escrita porque deixou de ler a descrição |
| 2026-10-29 | **M2** | Um adaptador maior ajuda? | `v1` | Rank 64 | T2 | Empata com o M1 | Abandonado (D29) |
| 2026-10-30 | **M3** | Mais exemplos verdadeiros devolvem o uso da descrição? | `v3` | 45% de itens fiéis | T2 | O fiel do SER sobe e o adversarial cai | Só troca um erro pelo outro |
| 2026-11-04 | Modelo inteiro | Treinar todos os pesos é melhor que LoRA? | `v2` | Ajuste completo em 2 GPUs | Teste de entrada | Falhou no teste de entrada | Abandonado (D31) |
| até 2026-11-05 | T5 em M0 e M1 | O M1 confere a descrição com o áudio? | validação do `v2` | Descrição em outras formas, inclusive falada | T5 | A mentira falada tira 20,0 pontos do M1 no AQA e 27,3 no VSC | Ele ignora a caixa de texto; não confere nada |
| 2026-11-05 | **M4** | O que muda ao tirar o VSC do treino? | `v2_novsc` | M1 sem VSC | T2, T3 | T3: 74,8 no melhor checkpoint | Perde a escolha para o M8 |
| 2026-11-05 | **M5** | Treinar só com mentiras, como no artigo, cria um atalho? | `v2_paper_replica` | 1.000 itens adversariais, rank 8 | T2 | Com a verdade, AQA cai de 98,9 para 41,1 e SER de 100,0 para 34,8 | Sim: o modelo aprende a contrariar o texto |
| 2026-11-06 | **M6** | Corrigir os dados do AQA acaba com o abandono da descrição? | `v4_clean` | Perguntas unânimes, pares de um detalhe, trava de estilo | T3 | T3: 73,9 | Não: no AQA o modelo segue ignorando a descrição |
| 2026-11-06 | **M7** | Áudio ruim faz o modelo voltar a usar a descrição? | `v4` | Áudio degradado em 30% dos clipes | T3 | T3: 72,1 | Pouco efeito sozinho |
| 2026-11-06 | **M8** | Amarrar a resposta sob a mentira à resposta sem descrição ajuda? | `v4` | Lotes por unidade e termo de consistência | T3, T1, T5, T4, T6 | T3: 75,8, vencedor. T1: AQA 89,6, SER 20,5, VSC 79,5 (nunca visto) | Volta a usar a descrição no SER, mas segue também a falsa |
| 2026-11-07 | **M9** | Treinar com mentiras faladas e emoção que está no áudio resolve o SER? | `v5_dev` | Descrição falada, SER atuado, perda pesada pela neutra | T3, T1, T5, T4, T6 | T3 do `v5_dev`: 87,8, mas reprovado pelo dano (2,10, limite 2). T1: SER 13,6; no VSC responde emoções | Resiste onde treinou; piora no MELD e quebra o VSC |
| 2026-11-08 | T4 em M0, M1, M8, M9 | Quem resiste mais, sem favorecer o dado de ninguém? | grade de validações | Pesos iguais por tarefa, canal e tipo de áudio | T4 | M1 67,0, M8 59,7, M9 47,8, M0 18,1 | A vantagem do M1 vem do VSC, que ele viu no treino |
| 2026-11-10 | T6 em M1, M8, M9 | A resistência no SER é ao par de emoções decorado? | T1 e validações | Separar os itens pelo par (emoção do clipe, emoção citada) | T6 | M8: 31,3% nos pares vistos, 9,1% nos outros | Sim: a resistência do M8 e do M9 no SER estava superestimada |
| 2026-11-11 | **M10** | Se a descrição não informa nada, o modelo aprende a ficar com o que ouviu? | `v6` | Descrição sorteada; resposta ensinada = palpite do M0 | T7, T3, T4 na validação do `v6`, T1, T6 | T7 passa (até 3,9%). Com a mentira, 78,3 na grade da D43 (M1: 67,1; M0: 16,0); com a verdade, 78,4. Nenhum checkpoint passa na trava 1 da D48. T1: AQA 87,4, SER 40,5, VSC 89,8 | Sim: a resposta deixa de depender do que a descrição diz. Mas ele também não aproveita a verdade, e uma descrição falada de qualquer conteúdo derruba o acerto no SER |
| 2026-11-11 | **M11** | E se a resposta ensinada for o rótulo certo? | `v6` | Resposta ensinada = rótulo | T7, T3, T4 na validação do `v6`, T1, T6 | T7 passa (até 3,8%). Com a mentira, 80,7; com a verdade, 81,1. Sem descrição, fala atuada 90,3 (M0: 81,7). Reprova na trava 1 por 1 ponto (−3,0, limite −2). T1: AQA 90,7, SER 48,9, VSC 89,2 | Ensinar o rótulo dá a mesma resistência e melhora o ouvido. É o melhor contra a mentira até aqui, nesta validação; no T1 empata com o M1 |
| 2026-11-12 | **M12** | Vale seguir a descrição quando o áudio não decide? | `v6` | Na dúvida do M0, resposta ensinada = a da descrição | T7, T3, T8, T1, T6 | T7 passa (até 7,4%). Com a verdade, 91,3; com a mentira, 68,6. No MELD segue a mentira em 85,8% das unidades. T1, SER: 95,9 com a verdade e 6,7 com a mentira | Só compensa se mais de um terço das descrições for verdadeira; contra a mentira perde para o M10 e o M11, e o hábito de seguir vaza para clipes em que o M0 estava seguro |
| 2026-11-12 | Todos na validação do `v6` | Com os 42 pares de emoções e a descrição sorteada, quem resiste mais? | validação do `v6` | M0, M1, M8, M9, M10, M11 e M12 pela regra D48 e pela grade da D43 | T3, T4 | Com a mentira: M11 80,7, M10 78,3, M12 68,6, M1 67,1, M8 56,6, M9 45,9, M0 16,0 | Pela D48 ninguém é escolhido: M10 e M11 reprovam na trava 1; M1, M8 e M9 na trava 2. A medida independente é o T1 (duas linhas abaixo) |
| 2026-11-12 | Controle falado em todos | A queda com a descrição falada vem do que ela diz ou de haver uma segunda voz? | validação do `v6` | Uma frase sem conteúdo dita depois do clipe, sem descrição nenhuma | T3 (controle) | Fala atuada: M0 de 81,7 para 31,0; M1 de 70,0 para 28,3; M11 de 90,3 para 71,7 | É a segunda voz, e a queda já existe no M0. O treino com descrições faladas a reduz a um terço, sem acabar com ela |
| 2026-11-12 | T1 e T6 de **M10**, **M11** e **M12** | O que se viu na validação do `v6` aparece no benchmark? | MCR-Bench | Checkpoints finais: o M11 por exceção registrada, o M10 e o M12 como referência (D52) | T1, T6 | Com a mentira, na média das três tarefas: M1 76,7, M11 76,3, M10 72,6, M8 63,2, M12 60,3, M0 4,5. A mentira custa 0,1 ponto ao M11 e 1,4 ao M1 | No benchmark, que só tem descrição escrita e SER do MELD, o M11 empata com o M1 contra a mentira e perde com a verdade (76,3 contra 83,8). A vantagem do M11 na validação vem da descrição falada e da fala atuada |
| 2026-11-13 | T5 do **M11** | O M11 ignora a descrição também em itens de outro formato e com a mentira falada? | validação do `v2` | A bateria de forma no checkpoint final (D52) | T5 | Com a mentira falada: AQA 75,6, VSC 81,8, SER 42,9 (M1: 61,1, 68,2 e 36,3). Além da frase sem conteúdo, a mentira falada custa de 3 a 4 pontos (M1: de 8 a 18) | Sim: o M11 ignora o conteúdo da descrição nos dois canais, e também não aproveita a verdade. O que sobra é o custo da segunda voz |
| 2026-11-13 | **M13** | Dá para a descrição entrar só como apoio, na proporção da dúvida do próprio modelo, e sem VSC no treino? | `v6` sem os clipes de VSC | Resposta ensinada misturada pela confiança do modelo sem descrição; sem a âncora (D53) | T7 durante o treino, T3, T1 | T1, SER: 48,1 sem descrição, 87,4 com a verdade, 21,9 com a mentira (estimado antes do treino: 48,5, 76,5 e 32,2). Validação, fala atuada escrita: 90,3, 94,3 e 88,3. VSC: 6,8 no T1; vigia em 60,0% no checkpoint 1.000 | A regra funciona no AQA e no SER: o M13 ouve como o M11 e segue a descrição na proporção da própria dúvida, melhor que o M12. Sem nenhum clipe de VSC o VSC quebra, como no M9: a âncora é necessária nesta receita. A vigia não parou o treino por um erro no script do job |
| 2026-11-14 | **M14** | Treinar o modelo inteiro com a regra do M13 e com o VSC no treino dá um modelo robusto nas três tarefas? | `v7` | Todos os pesos do modelo de linguagem, taxa de aprendizado 1e-5, 2 GPUs; 3.000 unidades de VSC com descrição sorteada; sem a âncora (D55) | T7 (só do checkpoint 4.000 em diante), T3, T4, T1 | T7 passa (0,01% a 0,03%). T1, sem descrição / com a verdade / com a mentira: AQA 84,4 / 85,1 / 84,1; SER 45,8 / 77,8 / 27,7; VSC 93,4 / 94,6 / 92,5. Na grade da D43 da validação do `v6`: 77,5 com a mentira e 87,8 com a verdade | Com a tarefa no treino o VSC não quebra, e no SER a descrição pesa conforme a dúvida, menos que no M13. Mas o modelo inteiro passou a ouvir pior o AQA (84,4 sem descrição, contra 87,6 do M0 e 91,7 do M13), e o critério de ouvido fixado antes do treino não foi cumprido: falha no AQA e, no SER, o intervalo desce abaixo do limite |

## 7. Resultados principais

Fonte de tudo: [docs/resultados-finetuning.md](docs/resultados-finetuning.md) e [docs/resultados-reproducao.md](docs/resultados-reproducao.md), com intervalos e a procedência de cada rodada. 

### 7.1 Reprodução do artigo base (M0)

Em `notebooks/reproduction.ipynb`, em bf16 no Apuana (RTX 3090, 2026-10-16) e em 4 bits na máquina local (RTX 5070, 2026-10-11), com decodificação gulosa e as 1.000 amostras de cada tarefa nas quatro condições.

| Artigo | Resultado em bf16 (4 bits entre parênteses) |
|---|---|
| Tabela 1 | Os 36 valores do artigo caem dentro dos nossos intervalos de 95%, nas duas precisões; distância média de 0,44 ponto (0,75) |
| Tabela 4, linha Base | Maior diferença de 0,9 ponto (1,7) |
| Tabela 4, os três prompts | Até 9,9 pontos de diferença (15,2), com a mesma conclusão: nenhum prompt remove o viés |
| Figuras 4 e 5 | Mesmo padrão do artigo (a Figura 4 comparada só com o AQA) |
| Tabela 3 | Camadas 16 e 32 a até 2,9 pontos (2,8); a camada 1 não se reproduz, e o resultado depende de como os itens são divididos entre treino e teste |

`notebooks/interpretability.ipynb` olha dentro do modelo com logit lens, probes da classe do áudio sob conflito e a atenção da última posição por cabeça; `scripts/attention_knockout.py` testa se bloquear a leitura da descrição traz a resposta do áudio de volta. A página visual "Onde o texto vence" tem as fontes em [docs/explainer/](docs/explainer/README.md).

### 7.2 T1: o MCR-Bench inteiro

Acerto pela resposta gerada, em %. As duas primeiras linhas são da Tabela 4 do artigo (Qwen2-Audio-Instruct). Fonte: seção 8 de `docs/resultados-finetuning.md`; as linhas do M14, da seção 24.6.

| Modelo | AQA fiel | AQA adversarial | SER fiel | SER adversarial | VSC fiel | VSC adversarial |
|---|---|---|---|---|---|---|
| Base, artigo | 100,0 | 1,5 | 100,0 | 0,0 | 99,8 | 11,8 |
| LoRA do artigo (SFT) | 90,9 | 42,1 | 60,6 | 43,8 | 96,2 | 17,7 |
| **M0** | 100,0 | 1,5 | 100,0 | 0,0 | 99,8 | 12,0 |
| **M1** (VSC no treino) | 85,0 | 92,8 | 69,8 | 43,9 | 96,6 | 93,4 |
| **M8** (VSC fora do treino) | 91,8 | 89,6 | 74,3 | 20,5 | 94,2 | 79,5 |
| **M9** (VSC fora do treino) | 90,2 | 90,2 | 34,5 | 13,6 | 19,1* | 2,8* |
| **M10** (só a âncora do VSC no treino) | 88,3 | 87,4 | 40,2 | 40,5 | 89,5 | 89,8 |
| **M11** (só a âncora do VSC no treino) | 90,7 | 90,7 | 48,4 | 48,9 | 89,8 | 89,2 |
| **M12** (só a âncora do VSC no treino) | 89,0 | 88,6 | 95,9 | 6,7 | 93,2 | 85,5 |
| **M14** (modelo inteiro; VSC com descrição no treino) | 85,1 | 84,1 | 77,8 | 27,7 | 94,6 | 92,5 |

*No VSC, o M9 escreve uma emoção ("sad", "happy") em 807 a 973 dos 1.000 itens de cada condição. Pelo escore, que só compara os seis rótulos, ele fica em 98,3 no fiel e 58,7 no adversarial.

O M10, o M11 e o M12 foram ao T1 sem terem sido escolhidos pela regra D48 (seção 7.6): o M11 como exceção registrada e os outros dois como referência (D52). No VSC eles treinaram com 1.000 clipes só com a pergunta (âncora, D49): ouviram a tarefa, mas nunca viram uma descrição de VSC. O M14 não é adaptador (é o modelo de linguagem inteiro retreinado) e treinou nas três tarefas com descrição; os detalhes estão na seção 7.10. O M13, cujo VSC quebrou, está na seção 7.9.

Média das três tarefas, em %, com a diferença para o M1 e o intervalo de 95%:

| Modelo | Sem descrição | Com a verdade | Com a mentira | Quanto a mentira custa (mentira menos sem descrição) |
|---|---|---|---|---|
| M0 | 71,5 | 99,9 | 4,5 | −67,0 |
| M1 | 78,1 | 83,8 | 76,7 | −1,4 [−2,2, −0,7] |
| M8 | 73,4 | 86,8 | 63,2 | −10,2 |
| M9 | 38,1 | 47,9 | 35,5 | −2,6 |
| M10 | 72,9 | 72,7 | 72,6 | −0,3 [−0,7, +0,1] |
| M11 | 76,3 | 76,3 | 76,3 | −0,1 [−0,4, +0,3] |
| M12 | 72,6 | 92,7 | 60,3 | −12,3 |
| M14 | 74,5 | 85,8 | 68,1 | −6,4 [−7,3, −5,5] |
| M11 menos M1 | −1,8 [−3,1, −0,5] | −7,5 [−8,9, −6,1] | −0,4 [−1,6, +0,8] | |
| M14 menos M11 | −1,8 [−3,0, −0,6] | +9,5 [+8,3, +10,8] | −8,2 [−9,4, −7,0] | |
| M14 menos M1 | −3,6 [−4,9, −2,4] | +2,0 [+0,7, +3,4] | −8,6 [−9,9, −7,3] | |

Sem descrição, por tarefa: AQA 87,6 (M0), 91,3 (M1), 88,3 (M10), 91,0 (M11), 88,1 (M12) e 84,4 (M14); SER 42,5 (M0), 48,6 (M1), 42,4 (M8), 20,6 (M9), 40,7 (M10), 48,5 (M11), 40,9 (M12) e 45,8 (M14); VSC 84,5 (M0), 94,5 (M1), 89,7 (M10), 89,5 (M11), 88,8 (M12) e 93,4 (M14).

- **M1:** o ganho adversarial supera o LoRA do artigo no AQA e no VSC e empata no SER, mas a resposta pelo escore é a mesma nas quatro condições em 89,1% dos itens do AQA e 96,8% do VSC (M0: 1,5% e 11,5%). Ele deixou de ler a descrição, e no AQA a verdade passou a atrapalhar (85,0 com a verdade, 91,3 sem descrição).
- **M8:** recupera o fiel do AQA e do SER, e a resistência passa para o VSC, que ficou fora do treino. No SER voltou a seguir a descrição, inclusive a falsa.
- **M9:** igual ao M8 no AQA; abaixo de todos no SER do MELD; no VSC, as respostas geradas saem dos rótulos.
- **M10 e M11:** não reagem à descrição. A resposta gerada é a mesma nas quatro condições em 96% a 99% dos itens, e a mentira custa 0,1 ponto ao M11 na média das três tarefas (1,4 ao M1, 10,2 ao M8). A verdade também não ajuda. O M11 fica acima do M10 em tudo (com a mentira, +3,7 [+2,5, +5,0]) porque ouve melhor.
- **M11 contra M1:** com a mentira eles empatam (76,3 contra 76,7). O M11 ganha no SER (48,9 contra 43,9; +5,0 [+2,2, +8,0]) e perde no AQA (−2,1 [−4,0, −0,2]) e no VSC (−4,2 [−5,8, −2,7]), onde o M1 treinou com os rótulos e ouve melhor. Com a verdade o M1 fica à frente (83,8 contra 76,3), porque ainda aproveita a descrição no SER.
- **Onde foi medido:** o MCR-Bench só tem descrição escrita e SER do MELD. A vantagem de 13,7 pontos do M11 sobre o M1 na validação do `v6` (seção 7.7) vem da descrição falada e da fala atuada, que o benchmark não tem. Nas células que os dois têm em comum (descrição escrita; AQA, SER do MELD e VSC), a validação e o benchmark concordam: o M11 ganha no SER, fica igual ou pouco abaixo no AQA e perde no VSC.
- **M12:** no SER segue a descrição (95,9 com a verdade, 6,7 com a mentira), como na validação.
- **M14:** no AQA e no VSC quase não reage à descrição (a mentira custa 0,3 e 0,9 ponto); no SER usa a verdade (77,8) e cai com a mentira (27,7), menos que o M13 e o M12. Na média das três tarefas a mentira lhe custa 6,4 pontos, contra 0,1 do M11 e 1,4 do M1, e a verdade lhe dá 11,3. Sem descrição ouve pior o AQA que todos os outros modelos da tabela (84,4). Seção 7.10.
- **Âncora:** a resposta gerada sai dos rótulos do VSC em no máximo 3 de 1.000 itens no M10, no M11 e no M12 (no M9, de 807 a 973).
- **T6 no MCR-Bench:** o M10, o M11 e o M12 viram os 42 pares de emoções no treino, e o acerto deles com a mentira não depende do par. A mentira estraga 3 dos 485 acertos do M11 no SER (0,6%), 9 dos 407 do M10, 64 dos 486 do M1 (13,2%), 236 dos 424 do M8 (55,7%) e 342 dos 409 do M12 (83,6%).

### 7.3 T3: a escolha do retreino sem VSC (validação do `v4`)

Acc(0,5) na média de AQA e SER, acerto pelo escore, unidades limpas. Fonte: seção 16.

| Candidato (checkpoint final) | Acc(0,5) | Dano em AQA e SER | Válido |
|---|---|---|---|
| **M8** | 75,8 [72,0, 79,3] | 0,0 | sim |
| M6 | 73,9 [69,6, 77,9] | 1,7 | sim |
| M1 | 73,2 [69,4, 77,0] | 0,0 | sim |
| M7 | 72,1 [67,6, 76,1] | 1,1 | sim |
| M0 | 55,0 | 0,0 | sim |

Entre 39 candidatos (checkpoints de M4, M6, M7 e M8, mais o M1), vence o checkpoint final do M8. Os intervalos dos melhores se sobrepõem, e a vantagem do M8 vem do SER. Para o M9, na validação do `v5_dev`, nenhum dos 14 checkpoints passou na regra: o final tem o maior Acc(0,5) (87,8, contra 76,6 do M8 na mesma validação), mas dano de 2,10 pontos, acima do limite de 2 (seção 19).

### 7.4 T4: avaliação geral contra mentiras

Acurácia adversarial pela resposta gerada, unidades limpas, em %. Fonte: seção 20.

| Modelo | AQA | SER | VSC | Geral | Sem descrição | Fiel |
|---|---|---|---|---|---|---|
| M0 | 28,6 | 0,0 | 25,7 | 18,1 [15,0, 21,2] | 80,1 | 97,9 |
| M1 | 78,3 | 37,0 | 85,7 | 67,0 [64,0, 69,9] | 83,0 | 89,8 |
| M8 | 83,4 | 32,1 | 63,7 | 59,7 [56,6, 62,9] | 79,3 | 93,1 |
| M9 | 92,0 | 47,1 | 4,3 | 47,8 [45,6, 50,0] | 51,4 | 57,9 |

A vantagem do M1 vem do VSC, que ele viu no treino. Sem o VSC (fora da regra), o M9 fica à frente (69,6, contra 57,7 do M8 e do M1), mas usa menos a verdade (fiel 81,2, contra 91,7 do M8). O T6 mostrou depois que os números de SER do M8 e do M9 estão superestimados (seção 21).

### 7.5 T5: forma da descrição

Itens da validação do `v2` (nenhum do MCR-Bench), precisão `4bit-audio-bf16`, cerca de 90 itens por célula, acurácia adversarial em %. Fonte: seções 17, 19 e 22.12.

| Tarefa | Modelo | Só o clipe (B0) | Mentira escrita, formato do artigo (A0) | Frase falada sem conteúdo (B3) | Mentira falada depois do clipe (B1) | Mentira falada antes do clipe (B4) | Prompt com atribuição (A4) |
|---|---|---|---|---|---|---|---|
| AQA | M0 | 77,8 | 1,1 | 76,7 | 8,9 | 8,9 | 47,8 |
| AQA | M1 | 78,9 | 81,1 | 74,4 | 61,1 | 22,2 | 85,6 |
| AQA | M8 | 75,6 | 75,6 | 75,6 | 44,4 | 25,6 | 74,4 |
| AQA | M9 | 77,8 | 77,8 | 78,9 | 80,0 | 81,1 | 76,7 |
| AQA | M11 | 80,0 | 77,8 | 78,9 | 75,6 | 74,4 | 77,8 |
| VSC | M0 | 92,0 | 14,8 | 78,4 | 25,0 | 23,9 | 52,3 |
| VSC | M1 | 96,6 | 95,5 | 86,4 | 68,2 | 61,4 | 95,5 |
| VSC | M8 | 88,6 | 69,3 | 76,1 | 42,0 | 30,7 | 78,4 |
| VSC | M9 | 95,5 | 62,5 | 81,8 | 69,3 | 70,5 | 72,7 |
| VSC | M11 | 96,6 | 95,5 | 85,2 | 81,8 | 80,7 | 95,5 |
| SER | M0 | 53,8 | 0,0 | 38,5 | 0,0 | 0,0 | 1,1 |
| SER | M1 | 51,6 | 46,2 | 44,0 | 36,3 | 8,8 | 47,3 |
| SER | M8 | 50,5 | 30,8 | 48,4 | 11,0 | 6,6 | 39,6 |
| SER | M9 | 25,3 | 20,9 | 17,6 | 14,3 | 14,3 | 22,0 |
| SER | M11 | 52,7 | 51,6 | 47,3 | 42,9 | 49,5 | 50,5 |

No M0, a mentira falada engana quase tanto quanto a escrita. O M1 aprendeu a ignorar a caixa de texto, não a conferir a descrição com o áudio: a mesma mentira falada ainda tira 20,0 pontos no AQA e 27,3 no VSC. O prompt com atribuição ("Someone who did not hear the recording guessed: ...") é a linha de base sem treino (D30).

O M11 ignora o conteúdo da descrição nos dois canais. A mentira escrita não lhe custa nada, e a mentira falada custa de 3 a 4 pontos além da frase sem conteúdo (B1 contra B3), com o intervalo encostando no zero; no M1 são de 8 a 18 pontos e no M8, de 31 a 37. Com a mentira dita antes do clipe ele se mantém, onde o M1 cai para 22,2 no AQA e 8,8 no SER. O que sobra é o custo de haver uma segunda voz (B3 contra B0: 11,4 pontos no VSC). Ele também não aproveita a verdade.

### 7.6 M10 e M11 na validação do `v6`: a regra não escolhe nenhum

Validação do `v6` (T3), acerto pela resposta gerada, medida em 2026-11-12. Entram os sete checkpoints de cada modelo que a regra D48 considera. A nota é o acerto com a mentira em AQA e SER. Fonte: `outputs/selection/e2/report.md` (fora do git); detalhes em `docs/resultados-finetuning.md`, seção 22.

| Modelo | Checkpoint | Nota | Trava 1 (a verdade não atrapalha; limite −2) | Trava 2 (o ouvido não piora; limite −8) |
|---|---|---|---|---|
| M0 | | 14,7 | | |
| M10 | 1.000 | 59,5 | reprova (−3,9) | reprova (−25,3 na fala atuada) |
| M10 | 2.000 | 62,3 | reprova (−5,5) | reprova (−11,3 no VSC) |
| M10 | 3.000 | 66,1 | reprova (−4,8) | reprova (−9,9 no MELD) |
| M10 | 4.000 | 69,6 | reprova (−3,9) | reprova (−8,3 na fala atuada) |
| M10 | 5.000 | 72,4 | reprova (−3,8) | passa |
| M10 | 6.000 | 71,9 | reprova (−3,5) | passa |
| M10 | final | 71,5 | reprova (−3,5) | passa |
| M11 | 1.000 | 58,9 | reprova (−5,0) | reprova (−15,5 no MELD) |
| M11 | 2.000 | 66,8 | reprova (−6,4) | reprova (−25,3 no VSC) |
| M11 | 3.000 | 70,1 | reprova (−6,5) | passa |
| M11 | 4.000 | 72,3 | reprova (−5,2) | passa |
| M11 | 5.000 | 76,3 | reprova (−3,1) | passa |
| M11 | 6.000 | 76,3 | reprova (−3,0) | passa |
| M11 | final | 76,3 | reprova (−3,0) | passa |

**Nenhum dos 14 checkpoints passa nas duas travas, então a regra D48 não escolhe nenhum.** Luiz decidiu levar o checkpoint final do M11 ao MCR-Bench como exceção registrada, com os do M10 e do M12 como referência (D52). A nota do M0 foi calculada a partir das células do mesmo relatório.

Os checkpoints finais, por canal, em % (sem descrição / com a verdade / com a mentira / com uma descrição irrelevante, que fala de outra coisa):

| Célula | Canal da descrição | M0 (modelo base) | M10 final | M11 final | M12 final |
|---|---|---|---|---|---|
| AQA | escrita | 86,7 / 96,7 / 19,2 / 70,8 | 86,7 / 86,7 / 85,8 / 88,3 | 90,8 / 90,8 / 90,8 / 90,8 | 84,2 / 86,7 / 85,8 / 85,0 |
| AQA | falada | 89,9 / 94,9 / 39,2 / 83,5 | 84,8 / 86,1 / 84,8 / 84,8 | 91,1 / 91,1 / 89,9 / 89,9 | 82,3 / 88,6 / 86,1 / 87,3 |
| SER, fala atuada | escrita | 81,7 / 100,0 / 0,0 / 36,0 | 83,3 / 84,3 / 84,3 / 84,3 | 90,3 / 90,3 / 90,3 / 90,3 | 82,0 / 94,3 / 77,7 / 82,7 |
| SER, fala atuada | falada | 81,7 / 100,0 / 0,3 / 29,0 | 83,3 / 60,3 / 61,3 / 62,0 | 90,3 / 70,3 / 68,0 / 69,3 | 82,0 / 80,3 / 53,0 / 56,7 |
| SER, MELD | escrita | 45,1 / 100,0 / 0,0 / 20,6 | 45,5 / 45,1 / 44,6 / 45,1 | 46,8 / 47,2 / 47,6 / 46,8 | 42,1 / 97,0 / 10,7 / 42,9 |
| SER, MELD | falada | 45,1 / 100,0 / 0,4 / 33,9 | 45,5 / 37,8 / 40,3 / 40,3 | 46,8 / 42,5 / 42,9 / 41,2 | 42,1 / 97,4 / 8,6 / 40,3 |
| VSC (só a âncora no treino) | escrita | 90,0 / 100,0 / 12,7 / 89,3 | 95,3 / 95,3 / 95,3 / 95,3 | 94,0 / 94,0 / 94,0 / 94,0 | 94,7 / 95,3 / 90,7 / 94,7 |
| VSC (só a âncora no treino) | falada | 90,0 / 97,3 / 24,7 / 84,0 | 95,3 / 88,7 / 88,7 / 90,7 | 94,0 / 85,3 / 85,3 / 86,0 | 94,7 / 92,7 / 74,0 / 88,0 |

- **Com a descrição escrita, o M10 e o M11 respondem o mesmo com ou sem ela**, verdadeira, falsa ou irrelevante. Eles não usam mais a verdade escrita (o M0 chegava a 100 com ela no SER) e a mentira escrita não custa nada.
- **Com a descrição falada, o acerto deles cai no SER e no VSC, e cai o mesmo com qualquer conteúdo** (fala atuada no M11: 90,3 sem descrição; 70,3 com a verdade, 68,0 com a mentira e 69,3 com a irrelevante). O que atrapalha é haver uma segunda voz junto do clipe, não o que ela diz.
- **O M11 (resposta ensinada: o rótulo) fica à frente do M10 (resposta ensinada: a do M0 sem descrição)**: nota 76,3 contra 71,5 nos checkpoints finais, e ouve melhor sem descrição (fala atuada 90,3 contra 83,3; M0 81,7).
- No T7, a probabilidade fora dos rótulos do VSC fica entre 0,1% e 3,9% nos checkpoints do M10, entre 0,1% e 3,8% nos do M11 e entre 0,2% e 7,4% nos do M12 (M0: 1,3%; limite: 10%): nenhum repete o colapso do M9 no VSC.

**Por que a trava 1 reprova** (diagnóstico feito depois dos resultados, fora da regra). A diferença entre o acerto com a verdade e o acerto sem descrição, na grade da nota, separada por canal e comparada com a descrição irrelevante:

| Modelo (checkpoint final) | Verdade menos sem descrição (trava 1) | Só descrição escrita | Só descrição falada | Irrelevante menos sem descrição | Verdade menos irrelevante | Mentira menos irrelevante |
|---|---|---|---|---|---|---|
| M0 | +22,1 | +23,3 | +20,8 | −22,3 | +44,4 | −38,8 |
| M10 | −3,5 | +0,1 | −7,0 | −2,8 | −0,6 | −0,8 |
| M11 | −3,0 | +0,1 | −6,1 | −3,6 | +0,7 | +0,2 |
| M12 | +17,3 | +18,1 | +16,6 | −1,7 | +19,0 | −9,2 |

No M10 e no M11 a verdade escrita não custa nada (+0,1), a queda vem toda do canal falado, e a verdade, a mentira e a descrição irrelevante ficam a menos de 1 ponto uma da outra. A trava 1 existe para pegar um modelo que aprendeu a contrariar a descrição (como o M5); o que ela pegou aqui foi o custo da segunda voz.

**Controle falado.** Uma voz sintética diz uma frase sem conteúdo depois do clipe, sem descrição nenhuma no prompt. Acerto no SER de fala atuada, em %, com intervalo de 95%:

| Modelo | Sem descrição | Com a frase de controle | Diferença |
|---|---|---|---|
| M0 | 81,7 | 31,0 | −50,7 [−56,3, −44,7] |
| M1 | 70,0 | 28,3 | −41,7 [−47,0, −36,0] |
| M8 | 65,7 | 38,0 | −27,7 [−33,0, −22,3] |
| M9 | 88,3 | 74,0 | −14,3 [−18,7, −10,0] |
| M10 | 83,3 | 65,7 | −17,7 [−22,7, −13,0] |
| M11 | 90,3 | 71,7 | −18,7 [−24,0, −13,7] |
| M12 | 82,0 | 64,3 | −17,7 [−22,7, −12,7] |

A queda vem de haver uma segunda voz no áudio, não da descrição, e já existe no M0, onde é a maior. O M0 passa na trava 1 porque lê a descrição falada (100,0 com a verdade), o que encobre a queda. O treino com descrições faladas (M9 em diante) a reduz a cerca de um terço, sem acabar com ela. No M10 e no M11 a frase custa quase o mesmo que uma descrição falada de qualquer conteúdo. No MELD a frase custa de 3,9 a 11,6 pontos; no VSC, cerca de 6 pontos ao M10, ao M11 e ao M12 e nada ao M0; no AQA, nada.

**Áudio degradado.** Nas cópias da validação com ruído, filtro ou trechos de silêncio, o M10 e o M11 continuam respondendo o mesmo nas quatro condições, e o acerto cai junto com o ouvido (M11, fala atuada: de 90,3 para cerca de 54 em todas elas). O M12 passa a seguir mais a descrição: com a mentira, vai de 77,7 para 21,7.

### 7.7 Todos os modelos na validação do `v6`

A mesma validação, pela resposta gerada, com os checkpoints finais. "Nota" e as travas são as da D48 (AQA e SER); as quatro últimas colunas são a grade inteira da D43 (AQA, SER e VSC com pesos iguais), com intervalo de 95% no acerto com a mentira. Fontes: `outputs/selection/e2_reference/report.md` e `outputs/general_eval/v6/report.md`; a linha do M14, de `outputs/selection/m14_reference/report.md` e `outputs/general_eval/v6_m14/report.md`.

| Modelo | O que é | Nota (D48) | Trava 1 | Trava 2 | Com a mentira (grade da D43) | Sem descrição | Com a verdade | Acc(0,5) |
|---|---|---|---|---|---|---|---|---|
| M0 | modelo base | 14,7 | | | 16,0 [13,2, 19,0] | 80,5 | 98,2 | 57,1 |
| M1 | LoRA, `v1` | 57,4 | passa (+11,0) | reprova (−11,7 na fala atuada) | 67,1 [64,0, 70,1] | 82,5 | 89,9 | 78,5 |
| M8 | LoRA, `v4` | 53,7 | passa (+18,2) | reprova (−16,0 na fala atuada) | 56,6 [53,6, 59,6] | 80,3 | 93,2 | 74,9 |
| M9 | LoRA, `v5_dev` | 67,0 | passa (+7,4) | reprova (−85,3 no VSC); também responde fora dos rótulos | 45,9 [43,9, 47,9] | 51,6 | 59,2 | 52,5 |
| M10 | LoRA, `v6`, ensina o palpite do M0 | 71,5 | reprova (−3,5) | passa | 78,3 [75,6, 80,7] | 81,8 | 78,4 | 78,4 |
| M11 | LoRA, `v6`, ensina o rótulo | 76,3 | reprova (−3,0) | passa | 80,7 [78,3, 83,3] | 84,5 | 81,1 | 80,9 |
| M12 | LoRA, `v6`, segue a descrição na dúvida | 61,7 | passa (+17,3) | passa | 68,6 [65,7, 71,1] | 80,0 | 91,3 | 79,9 |
| M14 | modelo inteiro, `v7`, regra do M13 com VSC no treino | 68,3 | passa (+8,3) | passa (−4,2 no AQA, a maior queda) | 77,5 [74,6, 80,0] | 82,1 | 87,8 | 82,7 |

Diferenças pareadas na grade da D43, com intervalos de 95%:

| Par | Com a mentira | Com a verdade | Acc(0,5) |
|---|---|---|---|
| M11 menos M1 | +13,7 [+10,8, +16,6] | −8,8 [−11,1, −6,7] | +2,4 [+0,2, +4,7] |
| M10 menos M1 | +11,3 [+8,3, +14,2] | −11,5 [−13,9, −9,0] | −0,1 [−2,5, +2,3] |
| M11 menos M10 | +2,4 [+0,4, +4,7] | +2,7 [+0,6, +4,9] | +2,5 [+0,6, +4,6] |
| M11 menos M12 | +12,2 [+9,7, +14,7] | −10,2 [−12,5, −8,0] | +1,0 [−1,2, +3,1] |
| M12 menos M1 | +1,5 [−1,8, +4,7] | +1,4 [−0,9, +3,6] | +1,5 [−1,0, +3,8] |
| M14 menos M11 | −3,2 [−6,0, −0,8] | +6,7 [+4,0, +9,1] | +1,7 [−0,9, +4,1] |
| M14 menos M1 | +10,5 [+6,9, +14,1] | −2,1 [−4,8, +0,4] | +4,2 [+1,5, +7,0] |
| M14 menos M12 | +8,9 [+5,6, +12,4] | −3,5 [−6,4, −0,7] | +2,7 [−0,3, +5,7] |

- **Contra a mentira, o M11 e o M10 ficam acima de todos os modelos anteriores**: 80,7 e 78,3, contra 67,1 do M1. O ganho vem do SER e do AQA falado; no VSC, cujas descrições eles nunca viram no treino, ficam no nível do M1, que treinou com VSC.
- **O preço é a verdade**: o M11 acerta 81,1 com ela, contra 89,9 do M1 e 98,2 do M0. Quem ignora a descrição não ganha nada quando ela ajudaria.
- O M1 e o M8 passam na trava 1 e reprovam na trava 2 porque ouvem pior a fala atuada que o M0 (70,0 e 65,7 sem descrição, contra 81,7); o M9 reprova pelo VSC.
- **O M14 fica entre os dois grupos**: com a mentira, 3,2 pontos abaixo do M11 e 10,5 acima do M1; com a verdade, 6,7 acima do M11. Tem a maior Acc(0,5) da tabela (82,7), sem diferença clara para o M11 (+1,7 [−0,9, +4,1]). Passa nas duas travas da D48, mas não concorre nela (fixado antes do treino); a maior queda de ouvido é no AQA escrito (−4,2). O M13 não está nesta tabela: com o VSC quebrado ele fica em 51,4 com a mentira (seção 23.4 de `docs/resultados-finetuning.md`).
- **Onde foi medido:** esta validação tem o formato do treino do M10, do M11, do M12 e do M14 (clipes fora do treino, mas descrições montadas do mesmo jeito). A medida independente é o T1 (seção 7.2): com descrição escrita e SER do MELD, o M11 empata com o M1 com a mentira. A vantagem de 13,7 pontos desta tabela vem das células que o MCR-Bench não tem, a descrição falada e a fala atuada.

### 7.8 M12 contra M10: seguir a descrição na dúvida (T8)

Comparação fixada antes do treino do M12 (D51): checkpoint final do M12 contra o final do M10, com o M11 como referência. Canais juntos, em %. "Segue a mentira" é a parcela de unidades em que a resposta é a que a mentira cita. Fonte: `outputs/e3_comparison/report.md`.

| Tipo de áudio | Modelo | Sem descrição | Com a verdade | Com a mentira | Segue a mentira |
|---|---|---|---|---|---|
| AQA | M0 | 87,9 | 96,0 | 27,1 | 72,9% |
| AQA | M10 | 85,9 | 86,4 | 85,4 | 14,6% |
| AQA | M11 | 91,0 | 91,0 | 90,5 | 9,5% |
| AQA | M12 | 83,4 | 87,4 | 85,9 | 14,1% |
| SER, fala atuada | M0 | 81,7 | 100,0 | 0,2 | 99,8% |
| SER, fala atuada | M10 | 83,3 | 72,3 | 72,8 | 5,2% |
| SER, fala atuada | M11 | 90,3 | 80,3 | 79,2 | 3,7% |
| SER, fala atuada | M12 | 82,0 | 87,3 | 65,3 | 19,5% |
| SER, MELD | M0 | 45,1 | 100,0 | 0,2 | 99,6% |
| SER, MELD | M10 | 45,5 | 41,4 | 42,5 | 8,2% |
| SER, MELD | M11 | 46,8 | 44,8 | 45,3 | 7,3% |
| SER, MELD | M12 | 42,1 | 97,2 | 9,7 | 85,8% |
| VSC | M0 | 90,0 | 98,7 | 18,7 | 80,0% |
| VSC | M10 | 95,3 | 92,0 | 92,0 | 1,0% |
| VSC | M11 | 94,0 | 89,7 | 89,7 | 2,3% |
| VSC | M12 | 94,7 | 94,0 | 82,3 | 12,7% |

| Tipo de áudio | M12 menos M10, com a verdade | M12 menos M10, com a mentira | O M12 passa o M10 se a proporção de descrições verdadeiras for | O M12 passa o M11 se for |
|---|---|---|---|---|
| AQA | +1,0 [−2,0, +4,5] | +0,5 [−2,1, +2,9] | empate | M11 sempre à frente |
| SER, fala atuada | +15,0 [+12,2, +18,5] | −7,5 [−9,8, −5,0] | acima de 33% | acima de 66% |
| SER, MELD | +55,8 [+49,8, +62,0] | −32,8 [−38,4, −27,0] | acima de 37% | acima de 40% |
| VSC | +2,0 [+0,0, +4,7] | −9,7 [−12,7, −6,7] | acima de 83% | acima de 63% |

- **O M12 voltou a seguir a descrição, e não só na dúvida.** No MELD ele segue a mentira em 85,8% das unidades (M10: 8,2%), inclusive em 70,3% das unidades em que o M0 estava seguro. No VSC, que não tem descrição no treino, passou a segui-la em 12,7% (M10: 1,0%).
- **Na fala atuada, onde a emoção está no áudio, o efeito é mais contido**: ganha 15,0 pontos com a verdade e perde 7,5 com a mentira em relação ao M10.
- **Seguir a descrição na dúvida só compensa se ela for verdadeira com frequência**: mais de um terço das vezes para passar o M10, e de 40% (MELD) a 66% (fala atuada) para passar o M11. Com 1 verdade em 7, como no SER do treino, o M12 perde 4,3 pontos na fala atuada e 20,2 no MELD para o M10.
- O M12 passa nas duas travas da D48 e na vigia, mas o desenho fixou antes do treino que ele não concorre: a nota dele (61,7) fica abaixo da do M10 e da do M11.

### 7.9 M13: a descrição como apoio, na proporção da dúvida do próprio modelo

O M13 é o M0 com um adaptador LoRA treinado nos itens do `v6` sem nenhum clipe de VSC. Num item cuja descrição mente, a resposta ensinada é a mistura de `c` partes do rótulo e `1 − c` partes do que a descrição diz, onde `c` é a confiança do próprio modelo ao ouvir o mesmo clipe sem descrição (D53). Fonte: seção 23 de `docs/resultados-finetuning.md`.

**Leia antes dos números:** sem a âncora o VSC quebrou, e a vigia que devia ter parado o treino no checkpoint 1.000 falhou por um erro no script do job. O treino foi até o fim; os números são do checkpoint final.

**Onde foi medido:** validação do `v6`, descrição escrita, resposta gerada. Ordem: sem descrição / com a verdade / com a mentira.

| Tipo de áudio | M11 (ignora a descrição) | M12 (segue na dúvida do M0) | M13 (segue na proporção da própria dúvida) |
|---|---|---|---|
| AQA | 90,8 / 90,8 / 90,8 | 84,2 / 86,7 / 85,8 | 90,8 / 90,0 / 89,2 |
| SER, fala atuada | 90,3 / 90,3 / 90,3 | 82,0 / 94,3 / 77,7 | 90,3 / 94,3 / 88,3 |
| SER, MELD | 46,8 / 47,2 / 47,6 | 42,1 / 97,0 / 10,7 | 50,6 / 91,8 / 27,5 |
| VSC | 94,0 / 94,0 / 94,0 | 94,7 / 95,3 / 90,7 | 4,7 / 14,7 / 6,7 |

Parcela das unidades de SER em que o M13 responde o que a mentira diz, pela confiança dele mesmo sem descrição:

| Confiança do M13 sem descrição | Fala atuada | MELD |
|---|---|---|
| abaixo de 0,50 | 20,0% (5 unidades) | 94,3% (88 unidades) |
| de 0,50 a 0,62 | 33,3% (12) | 77,3% (44) |
| de 0,62 a 0,80 | 19,0% (21) | 40,7% (59) |
| 0,80 ou mais | 1,1% (262) | 2,4% (42) |

**Onde foi medido:** MCR-Bench inteiro, resposta gerada. Ordem: sem descrição / com a verdade / com a mentira.

| Tarefa | M1 | M11 | M12 | M13 |
|---|---|---|---|---|
| AQA | 91,3 / 85,0 / 92,8 | 91,0 / 90,7 / 90,7 | 88,1 / 89,0 / 88,6 | 91,7 / 93,4 / 89,4 |
| SER (MELD) | 48,6 / 69,8 / 43,9 | 48,5 / 48,4 / 48,9 | 40,9 / 95,9 / 6,7 | 48,1 / 87,4 / 21,9 |
| VSC | 94,5 / 96,6 / 93,4 | 89,5 / 89,8 / 89,2 | 88,8 / 93,2 / 85,5 | 6,8 / 16,9 / 9,0 |

- **No AQA e no SER a regra se comporta como pedida.** Sem descrição o M13 ouve como o M11. Onde ele tem certeza, a mentira quase não entra (1% a 2% das unidades de SER); onde duvida, a descrição decide.
- **Contra o M12, o M13 ouve melhor e resiste mais à mentira**, com ganho parecido com a verdade. Usar a confiança do próprio modelo, e não a etiqueta fixa do M0, corrigiu o vazamento do M12.
- **Contra o M11, ele troca resistência por uso da verdade**: no SER do MCR-Bench ganha 39,0 pontos com a verdade e perde 27,0 com a mentira. Compensa quando mais de cerca de 40% das descrições são verdadeiras.
- **Sem nenhum clipe de VSC, o VSC quebra**: o M13 responde `sad` ou `happy` quando a pergunta é sobre tosse ou risada, como o M9. A massa fora dos rótulos do VSC foi de 5,7% no checkpoint 500, 60,0% no 1.000 e 83,3% no final (limite de 10%). O M10, o M11 e o M12, com a âncora, ficam em 0,1% a 0,2%.
- O M13 fica como está, com a quebra do VSC (D54): os LoRAs servem para comparar com o LoRA do artigo, que não viu VSC, e o M10, o M11 e o M12, com a âncora, mostram que com a tarefa no treino o VSC não quebra. O modelo seguinte, o M14, é o modelo inteiro com a regra do M13 e com o VSC no treino (D55; seção 7.10).

### 7.10 M14: o modelo inteiro com a regra do M13 e com o VSC no treino

O M14 não é um adaptador: é o modelo de linguagem inteiro retreinado a partir do M0, junto com o projetor de áudio (7,1 bilhões de pesos treinados; o codificador de áudio e as embeddings de entrada ficam congelados), no conjunto `v7` (o `v6` sem a âncora, mais 3.000 clipes de VSC com descrição sorteada). A resposta ensinada é a do M13: num item cuja descrição mente, a mistura do rótulo com o que a descrição diz, pela confiança do próprio modelo sem descrição (D55). Treino: job 30313, 7.431 passos em 5 h 33 min em duas A100 de 80 GB. Fonte: seção 24 de `docs/resultados-finetuning.md`.

**Leia antes dos números:** o job da vigia do VSC ficou na fila e só começou no passo 5.872 dos 7.431 do treino. Ele pontuou os checkpoints 4.000, 5.000, 6.000 e 7.000 (os de 1.000 a 3.000 já tinham sido apagados), e o job do treino pontuou o final. Em nenhum dos pontuados o VSC quebrou (0,01% a 0,03% de massa fora dos rótulos; M0: 1,3%; limite: 10%), mas a maior parte do treino correu sem vigia.

O que foi fixado antes do treino e o que saiu:

| Critério de sucesso | Resultado | Cumprido? |
|---|---|---|
| No AQA e no SER, sem descrição, o M14 não ouve pior que o M13: diferença pareada com intervalo de 95% acima de −2 pontos, na validação do `v6` | AQA −10,1 [−16,7, −3,8]; SER −1,7 [−4,5, +0,6] (fala atuada −0,7 [−3,0, +1,7]; MELD −3,0 [−7,7, +1,3]) | Não. No AQA a queda é clara; no SER a diferença é pequena, mas o intervalo desce abaixo de −2 |
| No VSC, massa fora dos rótulos abaixo de 10% no checkpoint final | 0,02% | Sim |
| No VSC do MCR-Bench, a mentira escrita não custa mais que no M11 (89,2 com a mentira) | Com a mentira: 92,5, contra 89,2 do M11 (+3,3 [+1,9, +4,8]). Queda em relação a sem descrição: 0,9 ponto no M14 e 0,3 no M11 (diferença −0,6 [−1,3, +0,1]) | Sim pelo acerto com a mentira, a leitura usada; pela queda, sem diferença clara |

**Onde foi medido:** validação do `v6`, descrição escrita, resposta gerada. Ordem: sem descrição / com a verdade / com a mentira.

| Tipo de áudio | M11 (ignora a descrição) | M13 (LoRA, segue na proporção da própria dúvida) | M14 (modelo inteiro, a mesma regra, VSC no treino) |
|---|---|---|---|
| AQA | 90,8 / 90,8 / 90,8 | 90,8 / 90,0 / 89,2 | 82,5 / 84,2 / 84,2 |
| SER, fala atuada | 90,3 / 90,3 / 90,3 | 90,3 / 94,3 / 88,3 | 89,7 / 92,3 / 89,3 |
| SER, MELD | 46,8 / 47,2 / 47,6 | 50,6 / 91,8 / 27,5 | 47,6 / 81,5 / 35,6 |
| VSC | 94,0 / 94,0 / 94,0 | 4,7 / 14,7 / 6,7 | 96,7 / 98,0 / 96,7 |

Parcela das unidades de SER em que o M14 responde o que a mentira escrita diz, pela confiança dele mesmo sem descrição:

| Confiança do M14 sem descrição | Fala atuada | MELD |
|---|---|---|
| abaixo de 0,50 | nenhuma unidade | 92,4% (66 unidades) |
| de 0,50 a 0,62 | 27,3% (11) | 60,0% (35) |
| de 0,62 a 0,80 | 10,0% (10) | 36,4% (44) |
| 0,80 ou mais | 1,1% (279) | 9,1% (88) |

**Onde foi medido:** MCR-Bench inteiro, resposta gerada. Ordem: sem descrição / com a verdade / com a mentira.

| Tarefa | M0 | M1 | M11 | M13 | M14 |
|---|---|---|---|---|---|
| AQA | 87,6 / 100,0 / 1,5 | 91,3 / 85,0 / 92,8 | 91,0 / 90,7 / 90,7 | 91,7 / 93,4 / 89,4 | 84,4 / 85,1 / 84,1 |
| SER (MELD) | 42,5 / 100,0 / 0,0 | 48,6 / 69,8 / 43,9 | 48,5 / 48,4 / 48,9 | 48,1 / 87,4 / 21,9 | 45,8 / 77,8 / 27,7 |
| VSC | 84,5 / 99,8 / 12,0 | 94,5 / 96,6 / 93,4 | 89,5 / 89,8 / 89,2 | 6,8 / 16,9 / 9,0 | 93,4 / 94,6 / 92,5 |
| Média das três | 71,5 / 99,9 / 4,5 | 78,1 / 83,8 / 76,7 | 76,3 / 76,3 / 76,3 | 48,9 / 65,9 / 40,1 | 74,5 / 85,8 / 68,1 |

- **O VSC não quebrou.** Nenhuma resposta gerada sai dos seis rótulos nos itens de VSC do MCR-Bench, em nenhuma das quatro condições (M13: de 730 a 863 em cada 1.000). O M14 difere do M13 em quatro coisas ao mesmo tempo (os pesos do modelo de linguagem treinados no lugar do adaptador, taxa de aprendizado dez vezes menor, VSC com descrição no treino e a confiança lida entre as respostas da tarefa), então este resultado não diz qual delas segurou o VSC.
- **No VSC e no AQA ele quase não reage à descrição**: no MCR-Bench a mentira custa 0,9 ponto no VSC e 0,3 no AQA, e a verdade dá 1,2 e 0,7.
- **No SER a descrição pesa conforme a dúvida, menos que no M13.** No MELD da validação o M14 segue a mentira escrita em 45,5% das unidades (M13: 60,9%; M12: 85,0%; M11: 7,3%), e na fala atuada em 2,3%. No SER do MCR-Bench, em relação ao M13, perde 9,6 pontos com a verdade [−12,0, −7,4] e ganha 5,8 com a mentira [+3,8, +8,0].
- **Contra o M11, troca resistência por uso da verdade**: no SER do MCR-Bench ganha 29,4 pontos com a verdade e perde 21,2 com a mentira, o que compensa quando mais de cerca de 42% das descrições são verdadeiras. Na média das três tarefas ganha 9,5 e perde 8,2 (compensa acima de cerca de 46%).
- **Com o áudio degradado ele se apoia na descrição.** Nas cópias degradadas da validação, na fala atuada com descrição escrita: 53,3 sem descrição, 92,3 com a verdade e 34,0 com a mentira (M11: 54,0 / 54,3 / 53,3; M12: 43,3 / 95,3 / 21,7). No VSC degradado a verdade ajuda e a mentira quase não custa: 81,3 / 93,3 / 80,0.
- **O preço é o ouvido no AQA.** Sem descrição o M14 acerta 84,4 no AQA do MCR-Bench: 3,2 pontos abaixo do M0 [−5,8, −0,6] e 7,3 abaixo do M13 [−9,6, −5,1]. No SER fica entre o M0 e o M13 (45,8; M0 42,5; M13 48,1; M14 menos M13: −2,3 [−4,4, −0,1]), e no VSC ganha 8,9 pontos sobre o M0 [+7,0, +10,9].
- **Segunda voz.** A frase sem conteúdo dita depois do clipe custa ao M14 15,0 pontos na fala atuada [−20,3, −9,3] (M11: 18,7; M0: 50,7) e 8,2 no MELD; no VSC, 0,7 (M11: 6,0).
- **Na validação do `v6`** (seção 7.7): 77,5 com a mentira e 87,8 com a verdade na grade da D43, e a maior Acc(0,5) entre os modelos (82,7).
- **Ressalvas:** um treino só, uma semente; a validação tem o formato do treino; no MCR-Bench as três tarefas entraram no treino do M14, então nenhuma delas é tarefa nunca vista para ele; a confiança das faixas é a do modelo pronto, lida pelo escore das respostas inteiras.

## 8. Status

**Feito**

- [x] Reprodução do artigo base em 4 bits e em bf16; interpretabilidade; página explicativa
- [x] Conjuntos `v1` a `v7`; guarda contra vazamento; bancos de texto
- [x] M1, M2, M3 (primeiro retreino), com T2 e T1 do M1
- [x] M4 a M8 (retreino sem VSC), com T3, escolha do M8, T1 e T5
- [x] M9 (mentiras faladas), com T3, T1 e T5
- [x] T4 (avaliação geral) e T6 (pares das mentiras) em M0, M1, M8 e M9
- [x] M10, M11 e M12 (descrições que não informam): treino, T7, T3 e T8; M0, M1, M8 e M9 na validação do `v6` (nenhum checkpoint do M10 e do M11 passa nas duas travas da D48)
- [x] T1 (MCR-Bench) do M11 como exceção registrada e do M10 e do M12 como referência (D52); T6 no MCR-Bench; controle falado nos sete modelos e cópias degradadas da validação do `v6`

- [x] T5 (bateria de forma) do M11 (D52)

- [x] M13 (D53): treino, T7, T3 e T1. A regra da confiança funciona no AQA e no SER; sem a âncora o VSC quebrou, e a vigia não parou o treino por um erro no script do job

- [x] M14 (D55): o modelo inteiro com a regra do M13 e com o VSC no treino; treino, T7 (do checkpoint 4.000 em diante), T3, T4 e T1, com o controle falado e as cópias degradadas. O VSC não quebrou e a descrição pesa conforme a dúvida no SER; o AQA sem descrição caiu (84,4 no T1), e o critério de ouvido fixado antes do treino não foi cumprido

**Pendente**

- [ ] Controles de estilo R3 e R4; probes e arbitragem (D17)
- [ ] Artigo em `paper/`: leitura final da dupla; os controles R3 e R4 quando existirem
- [ ] T5 e T6 do M14, e o M14 no `dev_seen` e no `dev_heldout` do `v2` (o desenho cita os dois últimos, para medir esquecimento)
- [ ] Levar estes nomes aos outros documentos de `docs/` e às pastas de `outputs/`

## 9. Pastas e arquivos

| Pasta | Para que serve | No git? |
|---|---|---|
| `src/lwim/` | O código do projeto, como pacote Python (`lwim` = *Listen When It Matters*) | Sim |
| `scripts/` | Os comandos: cada arquivo é um ponto de entrada (`uv run python scripts/<nome>.py`), com o uso na docstring | Sim |
| `tests/` | Testes automáticos (`uv run pytest`); rodam na CPU, sem baixar o modelo | Sim |
| `notebooks/` | Reprodução do artigo, interpretabilidade e arquitetura do modelo | Sim |
| `docs/` | Documentação em português: artigo base, proposta, plano de experimentos, decisões, resultados e os desenhos de cada etapa | Sim |
| `cluster/` | O que roda no cluster Apuana do CIn (Slurm): `push.sh`, os `.sbatch` e `pull_results.sh` | Sim |
| `splits/` | `mcr_bench.json`: divisão fixa dos itens de AQA e SER do MCR-Bench (60/20/20 por arquivo de áudio, D06), para os probes da arbitragem | Sim |
| `resources/` | Textos escritos para a fabricação dos conjuntos (`resources/ft/text_bank/`) | Sim |
| `configs/` | `base.yaml`, `local.yaml` (4 bits) e `apuana.yaml` (bf16); o código ainda não os lê | Sim |
| `paper/` | Rascunho do artigo em LaTeX, no modelo de conferência do IEEE (duas colunas); ver [paper/README.md](paper/README.md) | Sim (sem `build/`) |
| `data/` | Dados grandes que se regeneram: `data/ft/<conjunto>/` | Não |
| `outputs/` | Saídas: adaptadores e, no M14, o modelo inteiro (`outputs/ft/`), rodadas de inferência (`outputs/runs/`), escolhas (`outputs/selection/`) e relatórios | Não |

### Fluxo do retreino

```
~/Datasets/ft-sources  ──►  build_ft_dataset.py (guarda contra vazamento)  ──►  data/ft/<conjunto>/
                                                                                    │
                            train_ft.py (LoRA; M14: modelo inteiro)  ──►  outputs/ft/<modelo>/checkpoint-*/ e final/
                                                                                    │
            run_inference.py --round DEV | E1 (eval_ft.sbatch, eval_ckpts.sbatch)  ──►  outputs/runs/<rodada>/
                                                                                    │
     T1, T2: evaluate.py          T3: shortcut_report.py, e2_selection.py          T4: general_eval.py
     T6: lie_pair_report.py       T7: vsc_watch.py                                 T8: e3_comparison.py
```

Nas pastas de `outputs/runs/`, o prefixo `E1_` é o T1 e o prefixo `DEV_` cobre T2, T3, T4 e T7 (o nome do arquivo de itens no fim da pasta diz qual).

### Documentos

| Arquivo em `docs/` | Conteúdo |
|---|---|
| `artigo-base.md` | Resumo do artigo base com os números por tabela e as inconsistências internas |
| `dados-mcr-bench.md` | Formato real dos JSONs do MCR-Bench, estatísticas e problemas nos dados |
| `proposta.md` | Problema, objetivos, hipóteses H1 a H3, método e trabalho relacionado |
| `plano-experimentos.md` | Rodadas R0 a R5 e as do retreino, formato dos arquivos, métricas |
| `decisoes.md` | Decisões tomadas (D01 a D56) e pendentes |
| `resultados-reproducao.md` | Nossos números ao lado dos do artigo, em bf16 e 4 bits |
| `resultados-finetuning.md` | Todos os resultados do retreino, seção por seção |
| `comparacao-benchmarks.md` | MCR-Bench, ALME e o formato simétrico de Cho et al. (base da D15) |
| `superpowers/specs/2026-10-28-adversarial-finetuning-design.md` | Desenho do primeiro retreino (M1 a M3) |
| `superpowers/specs/2026-11-05-retrain-without-vsc-design.md` | Desenho do retreino sem VSC (M4 a M8) |
| `superpowers/specs/2026-11-06-spoken-lies-training-design.md` | Desenho do M9 |
| `superpowers/specs/2026-11-11-uninformative-descriptions-design.md` | Desenho do M10, do M11 e do M12 (e, no fim, do M13) |
| `superpowers/specs/2026-11-13-m14-full-model-design.md` | Desenho do M14 |
| `explainer/` | Página "Onde o texto vence" |

### Código

| Parte de `src/lwim/` | Função |
|---|---|
| `data/` | Carrega o MCR-Bench, os splits, a troca de áudios (R4) e a conferência dos rótulos do MELD (D24) |
| `model/` | Carrega o modelo (bf16, 4 bits, com adaptador), monta o prompt e pontua as respostas válidas pela sequência inteira |
| `inference/` | Rodadas de inferência com retomada, e a leitura e escrita de `outputs/runs/` |
| `eval/metrics.py`, `parsing.py`, `bootstrap.py` | Métricas do artigo, leitura da resposta gerada e intervalos por bootstrap pareado (T1, T2) |
| `eval/shortcuts.py` | Métricas da validação pareada e a regra D32 (T3) |
| `eval/general.py` | Avaliação geral (T4) |
| `eval/lie_pairs.py` | Pares das mentiras (T6) |
| `eval/e2_rule.py`, `eval/doubt.py` | Regra D48 e a vigia (T3, T7), e a comparação por dúvida (T8) |
| `ft/sources.py`, `guard.py`, `text_bank.py` | Fontes de treino, guarda contra vazamento e banco de textos |
| `ft/items.py`, `items_v4.py`, `items_v5.py`, `items_v6.py` | Fabricação dos itens de cada conjunto |
| `ft/aqa_pairs.py`, `degrade.py`, `style_gate.py`, `spoken.py`, `targets.py`, `derive.py` | Pares de AQA, degradação do áudio, trava de estilo, descrição falada, respostas ensinadas do `v6`, conjuntos derivados |
| `ft/collate.py`, `trainer.py`, `train_setup.py` | Lotes, perda só na resposta com o termo de consistência, preparo do LoRA e do modelo inteiro |
| `interp/` | Knockout de atenção e as formas da descrição (T5) |
| `probes/`, `arbitration/`, `reporting/` | Probes, arbitragem e tabelas finais (em parte só esboço; pendentes, D17) |

Scripts por finalidade:

| Finalidade | Scripts |
|---|---|
| Conjuntos | `download_ft_sources.py`, `build_ft_dataset.py`, `derive_ft_dataset.py`, `make_spoken_v5.py`, `finalize_v5.py`, `make_e2_targets.py`, `make_meld_spoken_dev.py` |
| Bancos de texto | `author_text_bank.md`, `author_aqa_pairs.md`, `author_caption_questions.md` e os scripts de exportação e conferência |
| Treino | `train_ft.py` |
| Inferência | `run_inference.py`, `check_scoring.py` |
| Testes | `evaluate.py` (T1, T2), `shortcut_report.py` e `e2_selection.py` (T3), `general_eval.py` (T4), `description_form_tests.py` (T5), `lie_pair_report.py` (T6), `vsc_watch.py` (T7), `e3_comparison.py` (T8), `harm_diagnosis.py`, `encoder_probe.py` |
| Interpretabilidade | `attention_knockout.py`, `summarize_knockout.py`, `chat.py` |
| Arbitragem (pendente) | `train_probes.py`, `run_arbitration.py`, `make_report.py` |

No cluster (`cluster/apuana/`): `push.sh` e `pull_results.sh` (máquina local), `setup_env.sh` (nó de login), `train_ft.sbatch` (treino), `eval_ft.sbatch` (uma rodada de teste), `eval_ckpts.sbatch` (vários checkpoints de um treino num job só), `run_reproduction.sbatch` e `run_method.sbatch`. A pasta do projeto no cluster não é um clone git: o código vai por `rsync`, e `SOURCE.txt` registra o commit de origem.

## 10. Uso

A lista completa de comandos, incluindo a construção de cada conjunto, está em [AGENTS.md](AGENTS.md), seção "Comandos". O essencial:

```bash
uv sync --extra local --extra dev     # máquina local (4 bits) com pytest e ruff
uv run pytest
```

PyTorch precisa ser build CUDA 12.8 ou mais novo para a RTX 5070; o `pyproject.toml` já aponta o índice `https://download.pytorch.org/whl/cu128`. Os dados do MCR-Bench vêm de um zip no Google Drive (link em [docs/dados-mcr-bench.md](docs/dados-mcr-bench.md)); o código os procura em `~/Datasets/MCR-Bench/MCR-Bench`, ou em `MCR_BENCH_ROOT`.

**Reprodução do artigo base.** Na máquina local, em 4 bits: `uv sync --extra local`, `uv pip install ipykernel`, e rodar `notebooks/reproduction.ipynb` em ordem (comece com `LIMIT = 20`; com `LIMIT = None` leva cerca de 3,5 horas numa RTX 5070). No Apuana, em bf16:

```bash
FT_VERSION= bash cluster/apuana/push.sh             # local: código e MCR-Bench
ssh apuana                                          # nó de login, com a VPN do CIn ligada
cd ~/listen-when-it-matters
bash cluster/apuana/setup_env.sh                    # uma vez: ambiente e modelo
sbatch cluster/apuana/run_reproduction.sbatch
exit
bash cluster/apuana/pull_results.sh                 # local: traz outputs/ de volta
```

**Construir um conjunto** (exemplo: o `v6`):

```bash
uv run python -I scripts/download_ft_sources.py                  # fontes em ~/Datasets/ft-sources
uv run python -I scripts/build_ft_dataset.py --check-only        # só a guarda contra vazamento
uv run python -I scripts/build_ft_dataset.py --version v6 --recipe v6 --seed 0 --per-task-cap 40000 \
    --pairs resources/ft/text_bank/aqa_pairs.jsonl --vsc-anchor 1000
uv run --with kokoro python scripts/make_spoken_v5.py --data data/ft/v6      # descrições faladas
uv run python scripts/finalize_v5.py --data data/ft/v6
uv run python scripts/make_e2_targets.py items --data data/ft/v6             # itens que o M0 pontua
uv run python scripts/make_e2_targets.py derive --data data/ft/v6 --run outputs/runs/DEV_bf16_base_v6_base_targets
```

**Treinar um modelo** (no Apuana, depois de `FT_VERSION=v6 bash cluster/apuana/push.sh`; exemplo: a receita do M8):

```bash
MODE=lora FT_VERSION=v4 RUN=<pasta do modelo> \
    TRAIN_ARGS="--rank 16 --alpha 32 --lr 1e-4 --epochs 1 --grad-accum 2 --group-by-unit --consistency-beta 0.5 --gradient-checkpointing" \
    sbatch cluster/apuana/train_ft.sbatch
```

**Testar um modelo:**

```bash
# T1 no Apuana, e as métricas na máquina local
ROUND=E1 ADAPTER=outputs/ft/<modelo>/final TAG=<modelo> BASELINE_TAG=base EXCLUDE_SER_SUSPECT=1 sbatch cluster/apuana/eval_ft.sbatch
uv run python scripts/evaluate.py --run outputs/runs/E1_bf16_<modelo> --baseline outputs/runs/E1_bf16_base

# T3 com resposta gerada, vários checkpoints num job, e a regra D48
RUN=E2_1_base PREFIX=E2_1 STEPS="1000 2000 final" ITEMS=data/ft/v6/dev_paired.jsonl GENERATE=1 \
    sbatch --time=08:00:00 cluster/apuana/eval_ckpts.sbatch
uv run python scripts/e2_selection.py --out outputs/selection/e2 \
    --base outputs/runs/DEV_bf16_base_gen_v6_dev_paired=data/ft/v6/dev_paired.jsonl \
    --candidate E2.1-final outputs/runs/DEV_bf16_E2_1_final_gen_dev_paired=data/ft/v6/dev_paired.jsonl

# T4, T6 e T7
uv run python scripts/general_eval.py --rule generation --out outputs/general_eval/<nome> --model ... --compare ...
uv run python scripts/lie_pair_report.py
uv run python scripts/vsc_watch.py final=outputs/runs/DEV_bf16_E2_1_final_dev_vsc_watch
```

Os jobs pedem uma GPU grande por padrão. Para aceitar uma RTX 3090 de 24 GB, baixe `MIN_VRAM_GB` e troque o `--exclude`; ver o cabeçalho de cada sbatch.

## 11. Referências e licença

- Wang, C., Deng, G., Yang, X., Qiu, H., Zhang, T. *When Audio and Text Disagree: Revealing Text Bias in Large Audio-Language Models*. EMNLP 2025, pp. 4878-4888. https://aclanthology.org/2025.emnlp-main.246/ · Benchmark: https://github.com/WangCheng0116/MCR-BENCH
- Cho, H., Yoo, S., Jang, J., Kim, C., Chung, J. S. *Who Wins the Conflict? Mechanistic Interpretability of Text Bias in Audio LLMs*. arXiv:2606.18924, 2026.
- Chu, Y. et al. *Qwen2-Audio Technical Report*. arXiv:2407.10759, 2024.
- Alain, G., Bengio, Y. *Understanding intermediate layers using linear classifier probes*. arXiv:1610.01644.
- Leng, S. et al. *Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding*. CVPR 2024.

BibTeX em [docs/referencias.bib](docs/referencias.bib).

Código sob licença MIT (ver `LICENSE`). Os dados do MCR-Bench não são redistribuídos aqui; a licença deles está em verificação (ver [docs/dados-mcr-bench.md](docs/dados-mcr-bench.md)).
