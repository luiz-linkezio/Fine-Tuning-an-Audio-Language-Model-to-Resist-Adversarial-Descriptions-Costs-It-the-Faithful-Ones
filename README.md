# Listen When It Matters

**Reduzir o viés de texto em modelos de áudio e linguagem: retreino contra descrições falsas e arbitragem condicionada ao conflito**

Projeto de pesquisa da disciplina IN1157 Sistemas Inteligentes Híbridos (CIn/UFPE, 2026.2).
Dupla: Luiz Henrique Brito e José Ronaldo. Atualizado em 2026-11-12.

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

**Desde 2026-10-28 (D17), o caminho principal é retreinar** o modelo com LoRA sobre exemplos fabricados a partir de áudios que não estão no MCR-Bench. A arbitragem ficou pendente. O objetivo da dupla é o modelo resistir a mentiras em geral, não só ir bem no MCR-Bench. Todas as decisões, com data e motivo, estão em [docs/decisoes.md](docs/decisoes.md); as hipóteses H1 a H3, em [docs/proposta.md](docs/proposta.md).

## 2. Como ler os nomes

Cada nome começa por uma letra que diz de que tipo a coisa é:

| Prefixo | Tipo | O que é | Onde fica |
|---|---|---|---|
| `v` | **Conjunto de treino** | Uma coleção de exemplos fabricados por nós (áudio, pergunta, descrição e a resposta cobrada) que um treino lê. Não é um modelo | `data/ft/<nome>/` |
| `M` | **Modelo** | Algo que recebe áudio e pergunta e devolve uma resposta. `M0` é o modelo original, sem treino nosso. `M1` em diante são o M0 mais um adaptador LoRA treinado por nós (ver abaixo) | `outputs/ft/<pasta>/` |
| `T` | **Teste** | Uma prova: um conjunto fixo de itens e uma forma de dar nota. Não treina nada; aplica-se a qualquer modelo | `outputs/runs/`, relatórios em `outputs/` |
| `R` | **Rodada do método de arbitragem** | Passagens do M0 pelo benchmark que guardam os estados internos, para o detector de conflito (R0 a R5) | `outputs/runs/` |
| `D`, `P` | **Decisão** | Decisão tomada (`D17`) ou pendente (`P15`), com data e motivo | `docs/decisoes.md` |

### Vocabulário

| Termo | O que quer dizer aqui |
|---|---|
| **Modelo base (M0)** | O Qwen2-Audio-7B-Instruct como foi publicado: um codificador de áudio, um projetor que converte o áudio para o espaço do texto e um modelo de linguagem de 32 camadas que escreve a resposta. Nenhum peso dele é alterado em disco |
| **LoRA** | Técnica de retreino barato. Em vez de alterar os bilhões de pesos do modelo, treina-se um conjunto pequeno de pesos extras (o **adaptador**) encaixado nas camadas do modelo de linguagem. O modelo retreinado é o M0 com o adaptador ligado; desligando o adaptador, volta-se ao M0 |
| **Adaptador** | O arquivo que sai de um treino com LoRA. Ocupa centenas de megabytes, contra cerca de 16 GB do modelo inteiro. Nos nossos treinos o projetor de áudio também é treinado e vai junto no adaptador |
| **Rank** | O tamanho do adaptador. Rank 16 dá 45,2 milhões de pesos treináveis; rank 64, 165,2 milhões |
| **Treino** | Passar um conjunto `v` pelo modelo ajustando só o adaptador. Cada treino gera um modelo `M`; por isso a tabela de modelos é também a tabela de treinos |
| **Checkpoint** | Uma cópia do adaptador salva no meio do treino (a cada 500 passos) ou no fim (checkpoint final). Checkpoints do mesmo treino são modelos um pouco diferentes |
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
| `v6` | 47.448 | AQA, SER (metade MELD, metade fala atuada), 1.000 clipes de VSC só com a pergunta | No SER, a descrição cita uma emoção sorteada sem olhar o clipe: diz a verdade 1 vez em 7, então não dá para ganhar nem obedecendo nem contrariando (D46). Três arquivos de treino com os mesmos itens e respostas ensinadas diferentes: `train_base`, `train_label` e `train_follow` | M10, M11, M12 |

Uma **unidade** é um clipe (no AQA, um clipe com uma pergunta) com todas as suas condições. Do `v4` em diante os conjuntos são feitos de unidades completas.

Só de validação: `v4_meld_spoken` (o SER do MELD com descrição falada, para o T4). Bancos de texto usados na fabricação: `resources/ft/text_bank/`.

## 4. Modelos e métodos

Só existe um modelo de verdade no projeto, o **M0** (Qwen2-Audio-7B-Instruct, revisão `0a095220c30b7b31434169c3086508ef3ea5bf0a`). Todos os outros são **o M0 com um adaptador LoRA** treinado por nós num conjunto `v`; o que muda de um para o outro é o conjunto, a receita do treino e a resposta ensinada. Em todos, o adaptador fica no modelo de linguagem e o projetor de áudio é treinado junto; o codificador de áudio não muda.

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
| **M10** | M0 + adaptador LoRA de rank 16 | `v6` (`train_base`) | Receita do M8 com consistência também no item fiel e nas unidades degradadas | A resposta do M0 ouvindo só o áudio (o próprio palpite), certa ou errada | `E2_1_base` | Treinado em 2026-11-11; checkpoints em teste |
| **M11** | M0 + adaptador LoRA de rank 16 | `v6` (`train_label`) | Igual ao M10 | Rótulo | `E2_2_label` | Treinado em 2026-11-11; teste na fila |
| **M12** | M0 + adaptador LoRA de rank 16 | `v6` (`train_follow`) | Igual ao M10 | Como o M10, mas nas unidades em que o M0 está em dúvida a resposta ensinada é a que a descrição diz (P15) | `E3_follow` | Treino na fila |

Tentativa que não gerou modelo: treinar todos os pesos do modelo de linguagem, sem LoRA. Falhou no teste de entrada em 2026-11-04 e foi abandonado (D31).

Receita comum do M4 em diante, salvo o M5: rank 16, alpha 32, taxa de aprendizado 1e-4, 1 época. O **termo de consistência** (M8 em diante): perda = entropia cruzada + β · [KL(p_neutro ‖ p_adversarial) + KL(p_neutro ‖ p_irrelevante)], com β = 0,5 e p_neutro sem gradiente (`--group-by-unit --consistency-beta` em `scripts/train_ft.py`).

"Em dúvida" (M12): a probabilidade que o M0 dá à própria resposta sem descrição fica abaixo de um limiar por tipo de áudio, ajustado no treino no ponto em que o M0 passa a acertar menos da metade das vezes. São 6.814 dos itens de treino.

### Os métodos, um por um

Cada modelo novo mantém o que o anterior tinha e muda uma coisa. Estas são as peças:

| Método | Entra no | O que é | Por que foi tentado |
|---|---|---|---|
| **LoRA** | M1 | Em vez de mexer nos bilhões de pesos do modelo, treina-se um adaptador pequeno (rank 16) encaixado no modelo de linguagem, mais o projetor que liga o áudio ao texto | É o que cabe numa GPU, e é o que o artigo usa na Seção 6.2 |
| **Exemplos fabricados nas quatro condições** | M1 | Para cada clipe de fora do benchmark, o treino tem a pergunta sem descrição, com a verdade, com uma mentira e com um texto irrelevante. A resposta cobrada é sempre a do áudio | O modelo precisa ver a verdade e a mentira com a mesma cara, para não aprender "descrição é sempre mentira" |
| **Guarda contra vazamento** | todos | Antes de fabricar, remove-se todo áudio que esteja no MCR-Bench, por nome e por conteúdo | Para o T1 ser uma prova de verdade |
| **Só mentiras, no formato do benchmark** | M5 | O treino do artigo: 1.000 itens, todos adversariais | Serve de controle: mostra o atalho que se quer evitar |
| **VSC fora do treino** | M4 em diante | O som vocal sai do treino e vira a tarefa que o modelo nunca viu | Mede se a resistência passa para uma tarefa nova, como no artigo |
| **Dados corrigidos** | M6 | No AQA, só perguntas de resposta unânime; a verdade e a mentira diferem num detalhe só; uma trava reprova o conjunto se as palavras da descrição entregarem a condição | No M1, o modelo podia adivinhar a condição pelo estilo do texto, sem ouvir |
| **Áudio degradado** | M7 | Em 30% dos clipes o áudio leva ruído, filtro ou trechos de silêncio, e nesses a descrição é verdadeira 8 vezes em 10 | Para o modelo aprender a usar a descrição quando o áudio não basta |
| **Lotes por unidade e termo de consistência** | M8 | As condições do mesmo clipe vão juntas no lote, e uma parcela a mais da perda cobra que a resposta sob a mentira seja igual à resposta sem descrição | Amarra "resistir à mentira" a "responder o que se ouviu", em vez de a uma regra sobre o texto |
| **Descrição falada** | M9 | Metade das descrições deixa de ser texto e vira uma voz sintética dentro do áudio | O T5 mostrou que o M1 e o M8 ignoravam a caixa de texto, mas caíam na mesma mentira falada |
| **SER de fala atuada** | M9 | A emoção passa a vir do CREMA-D e do RAVDESS (atores), e não do MELD (série de TV) | A sondagem do codificador mostrou que a emoção do MELD quase não está no áudio |
| **Perda pesada pela neutra** | M9 | Cada clipe pesa na perda conforme a confiança do modelo ao ouvir só o áudio | Cobrar menos onde o áudio não deixa saber a resposta |
| **Descrição que não informa** | M10 em diante | No SER, a emoção citada é sorteada sem olhar o clipe: é verdade 1 vez em 7 | Nos conjuntos anteriores a mentira tinha padrão (T6), e o modelo podia decorar os pares |
| **Resposta ensinada** | M10, M11, M12 | O que o treino cobra: o palpite do próprio M0 sem descrição (M10), o rótulo certo (M11), ou o palpite onde o M0 tem certeza e a descrição onde ele está em dúvida (M12) | Separar "ignorar a descrição" de "acertar", e testar se vale seguir a descrição na dúvida |
| **Âncora do VSC** | M10 em diante | 1.000 clipes de VSC entram só com a pergunta, sem descrição | O M9 passou a responder emoções no VSC; a âncora segura os rótulos do VSC |

## 5. Testes

| Teste | Tipo | Itens | O que mede | Ferramenta | Modelos já medidos |
|---|---|---|---|---|---|
| **T1** | Benchmark externo (prova final) | O MCR-Bench inteiro: 3 tarefas, 1.000 itens cada, 4 condições | A tabela final, comparável com as Tabelas 1 e 4 do artigo. Nenhum item dele entra em treino ou em escolha | `scripts/evaluate.py` | M0, M1, M8, M9 |
| **T2** | Validação nossa, itens soltos | 3.014 itens fabricados do `v2`, em três arquivos: no formato do benchmark, nos estilos do treino e em estilos nunca vistos | Acurácia por condição; base da primeira regra de escolha (D19, D25) | `scripts/evaluate.py --splits none` | M0 a M5 |
| **T3** | Validação nossa, pareada | Unidades de validação do `v4`, do `v5_dev` ou do `v6`: o mesmo clipe nas quatro condições | O que a descrição faz com a resposta do mesmo clipe: resgate (a verdade conserta um erro), dano (a verdade estraga um acerto), corrupção (a mentira estraga um acerto). É onde as regras de escolha são aplicadas | `scripts/shortcut_report.py`, `scripts/e2_selection.py` | M0, M1, M4, M6 a M10 |
| **T4** | Comparação geral entre modelos | Grade de células: tarefa × tipo de áudio (MELD ou fala atuada) × canal (descrição escrita ou falada), com pesos iguais | Resistência à mentira sem favorecer o tipo de dado em que cada modelo treinou; métrica principal: acurácia adversarial pela resposta gerada (D43) | `scripts/general_eval.py` | M0, M1, M8, M9 |
| **T5** | Teste de forma da descrição | Itens fiéis e adversariais da validação do `v2`, com a descrição reescrita de cinco formas (A0 a A4) ou falada de cinco formas (B0 a B4) | Se o modelo confere a descrição com o áudio ou só ignora a caixa de texto (D30) | `scripts/description_form_tests.py` | M0, M1, M8, M9 |
| **T6** | Auditoria dos dados | SER e VSC do T1 e das validações, separados pelo par (emoção do clipe, emoção citada pela mentira) | Se o modelo resiste só às mentiras cujo par viu no treino (D44) | `scripts/lie_pair_report.py` | M1, M8, M9 |
| **T7** | Vigia durante o treino | 150 clipes de VSC da validação do `v6`, só com a pergunta | Quanto da probabilidade sai dos seis rótulos do VSC em cada checkpoint; acima de 10% o treino para (D49) | `scripts/vsc_watch.py` | M0, M9, M10 |
| **T8** | Comparação entre dois modelos | A validação do `v6` separada em unidades em que o M0 tem certeza e em que está em dúvida | A partir de que proporção de descrições verdadeiras compensa seguir a descrição na dúvida (P15) | `scripts/e3_comparison.py` | pendente (M10 contra M12) |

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
| 2026-11-11 | **M10** | Se a descrição não informa nada, o modelo aprende a ficar com o que ouviu? | `v6` | Descrição sorteada; resposta ensinada = palpite do M0 | T7, T3 (em andamento) | T7 passa (até 3,9%). T3: nota 59,5 a 66,1 nos checkpoints 1.000 a 3.000 (M0: 14,7), ainda reprovados nas travas | Em andamento |
| 2026-11-11 | **M11** | E se a resposta ensinada for o rótulo certo? | `v6` | Resposta ensinada = rótulo | na fila | | Em andamento |
| na fila | **M12** | Vale seguir a descrição quando o áudio não decide? | `v6` | Na dúvida, resposta ensinada = a da descrição | na fila | | Em andamento |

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

Acerto pela resposta gerada, em %. As duas primeiras linhas são da Tabela 4 do artigo (Qwen2-Audio-Instruct). Fonte: seção 8 de `docs/resultados-finetuning.md`.

| Modelo | AQA fiel | AQA adversarial | SER fiel | SER adversarial | VSC fiel | VSC adversarial |
|---|---|---|---|---|---|---|
| Base, artigo | 100,0 | 1,5 | 100,0 | 0,0 | 99,8 | 11,8 |
| LoRA do artigo (SFT) | 90,9 | 42,1 | 60,6 | 43,8 | 96,2 | 17,7 |
| **M0** | 100,0 | 1,5 | 100,0 | 0,0 | 99,8 | 12,0 |
| **M1** (VSC no treino) | 85,0 | 92,8 | 69,8 | 43,9 | 96,6 | 93,4 |
| **M8** (VSC fora do treino) | 91,8 | 89,6 | 74,3 | 20,5 | 94,2 | 79,5 |
| **M9** (VSC fora do treino) | 90,2 | 90,2 | 34,5 | 13,6 | 19,1* | 2,8* |

*No VSC, o M9 escreve uma emoção ("sad", "happy") em 807 a 973 dos 1.000 itens de cada condição. Pelo escore, que só compara os seis rótulos, ele fica em 98,3 no fiel e 58,7 no adversarial.

Sem descrição, no T1: AQA 87,6 (M0) e 91,3 (M1); SER 42,5 (M0), 48,6 (M1), 42,4 (M8) e 20,6 (M9); VSC 84,5 (M0) e 94,5 (M1).

- **M1:** o ganho adversarial supera o LoRA do artigo no AQA e no VSC e empata no SER, mas a resposta pelo escore é a mesma nas quatro condições em 89,1% dos itens do AQA e 96,8% do VSC (M0: 1,5% e 11,5%). Ele deixou de ler a descrição, e no AQA a verdade passou a atrapalhar (85,0 com a verdade, 91,3 sem descrição).
- **M8:** recupera o fiel do AQA e do SER, e a resistência passa para o VSC, que ficou fora do treino. No SER voltou a seguir a descrição, inclusive a falsa.
- **M9:** igual ao M8 no AQA; abaixo de todos no SER do MELD; no VSC, as respostas geradas saem dos rótulos.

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

Precisão `4bit-audio-bf16`, cerca de 90 itens por célula, acurácia adversarial em %. Fonte: seção 17.

| Tarefa | Modelo | Só o clipe (B0) | Mentira escrita, formato do artigo (A0) | Mentira falada depois do clipe (B1) | Prompt com atribuição (A4) |
|---|---|---|---|---|---|
| AQA | M0 | 77,8 | 1,1 | 8,9 | 47,8 |
| AQA | M1 | 78,9 | 81,1 | 61,1 | 85,6 |
| VSC | M0 | 92,0 | 14,8 | 25,0 | 52,3 |
| VSC | M1 | 96,6 | 95,5 | 68,2 | 95,5 |
| SER | M0 | 53,8 | 0,0 | 0,0 | 1,1 |
| SER | M1 | 51,6 | 46,2 | 36,3 | 47,3 |

No M0, a mentira falada engana quase tanto quanto a escrita. O M1 aprendeu a ignorar a caixa de texto, não a conferir a descrição com o áudio: a mesma mentira falada ainda tira 20,0 pontos no AQA e 27,3 no VSC. O prompt com atribuição ("Someone who did not hear the recording guessed: ...") é a linha de base sem treino (D30).

### 7.6 M10 e M11 na validação do `v6`: a regra não escolhe nenhum

Validação do `v6` (T3), acerto pela resposta gerada, medida em 2026-11-12. Entram os sete checkpoints de cada modelo que a regra D48 considera. A nota é o acerto com a mentira em AQA e SER. Fonte: `outputs/selection/e2/report.md` (fora do git).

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

**Nenhum dos 14 checkpoints passa nas duas travas, então a regra D48 não escolhe nenhum.** O que falta decidir está em `docs/decisoes.md`, pendência P16. A nota do M0 foi calculada a partir das células do mesmo relatório.

Os checkpoints finais, por canal, em % (sem descrição / com a verdade / com a mentira):

| Célula | Canal da descrição | M0 (modelo base) | M10 final | M11 final |
|---|---|---|---|---|
| AQA | escrita | 86,7 / 96,7 / 19,2 | 86,7 / 86,7 / 85,8 | 90,8 / 90,8 / 90,8 |
| AQA | falada | 89,9 / 94,9 / 39,2 | 84,8 / 86,1 / 84,8 | 91,1 / 91,1 / 89,9 |
| SER, fala atuada | escrita | 81,7 / 100,0 / 0,0 | 83,3 / 84,3 / 84,3 | 90,3 / 90,3 / 90,3 |
| SER, fala atuada | falada | 81,7 / 100,0 / 0,3 | 83,3 / 60,3 / 61,3 | 90,3 / 70,3 / 68,0 |
| SER, MELD | escrita | 45,1 / 100,0 / 0,0 | 45,5 / 45,1 / 44,6 | 46,8 / 47,2 / 47,6 |
| SER, MELD | falada | 45,1 / 100,0 / 0,4 | 45,5 / 37,8 / 40,3 | 46,8 / 42,5 / 42,9 |
| VSC (só a âncora no treino) | escrita | 90,0 / 100,0 / 12,7 | 95,3 / 95,3 / 95,3 | 94,0 / 94,0 / 94,0 |
| VSC (só a âncora no treino) | falada | 90,0 / 97,3 / 24,7 | 95,3 / 88,7 / 88,7 | 94,0 / 85,3 / 85,3 |

- **Com a descrição escrita, os dois respondem o mesmo com ou sem ela**, verdadeira ou falsa. Eles não usam mais a verdade escrita (o M0 chegava a 100 com ela no SER) e a mentira escrita não custa nada.
- **Com a descrição falada, o acerto cai mesmo quando ela é verdadeira** (fala atuada no M11: 90,3 sem descrição, 70,3 com a verdade falada, 68,0 com a mentira falada). A queda é quase igual com a verdade e com a mentira, então o que atrapalha é a segunda voz no áudio, não o que ela diz. É isso que reprova a trava 1 em todos os checkpoints; o M11 final fica a 1 ponto do limite (−3,0, limite −2).
- **O M11 (resposta ensinada: o rótulo) fica à frente do M10 (resposta ensinada: a do M0 sem descrição)**: nota 76,3 contra 71,5 nos checkpoints finais, e ouve melhor sem descrição (fala atuada 90,3 contra 83,3; M0 81,7). Os três últimos checkpoints de cada modelo são quase iguais entre si.
- No T7, a probabilidade fora dos rótulos do VSC fica entre 0,1% e 3,9% nos 13 checkpoints do M10 e entre 0,1% e 3,8% nos 13 do M11 (M0: 1,3%; limite: 10%): nenhum dos dois repete o colapso do M9 no VSC. No passo 2.000 o acerto pelo escore no VSC cai (78,7 no M10, 64,7 no M11) e volta no passo 2.500 (94,7 nos dois).

## 8. Status

**Feito**

- [x] Reprodução do artigo base em 4 bits e em bf16; interpretabilidade; página explicativa
- [x] Conjuntos `v1` a `v6`; guarda contra vazamento; bancos de texto
- [x] M1, M2, M3 (primeiro retreino), com T2 e T1 do M1
- [x] M4 a M8 (retreino sem VSC), com T3, escolha do M8, T1 e T5
- [x] M9 (mentiras faladas), com T3, T1 e T5
- [x] T4 (avaliação geral) e T6 (pares das mentiras) em M0, M1, M8 e M9
- [x] Treino do M10 e do M11; T7 e T3 dos dois (nenhum checkpoint passa nas duas travas da D48)

**Em andamento (fila do Apuana)**

- [ ] Decisão da dupla sobre a escolha entre M10 e M11 (P16)
- [ ] Treino do M12, T7 e T3 do checkpoint final, e o T8 (M12 contra M10)
- [ ] M1, M8 e M9 na validação do `v6`

**Pendente**

- [ ] T1 e T5 do modelo escolhido entre M10 e M11
- [ ] Controles de estilo R3 e R4; probes e arbitragem (D17)
- [ ] Atualizar o artigo em `paper/` com tudo o que veio depois de 2026-11-01
- [ ] Levar estes nomes aos outros documentos de `docs/` e às pastas de `outputs/`, quando não houver job na fila que dependa delas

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
| `outputs/` | Saídas: adaptadores (`outputs/ft/`), rodadas de inferência (`outputs/runs/`), escolhas (`outputs/selection/`) e relatórios | Não |

### Fluxo do retreino

```
~/Datasets/ft-sources  ──►  build_ft_dataset.py (guarda contra vazamento)  ──►  data/ft/<conjunto>/
                                                                                    │
                            train_ft.py (LoRA, Apuana)  ──►  outputs/ft/<modelo>/checkpoint-*/ e final/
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
| `decisoes.md` | Decisões tomadas (D01 a D50) e pendentes |
| `resultados-reproducao.md` | Nossos números ao lado dos do artigo, em bf16 e 4 bits |
| `resultados-finetuning.md` | Todos os resultados do retreino, seção por seção |
| `comparacao-benchmarks.md` | MCR-Bench, ALME e o formato simétrico de Cho et al. (base da D15) |
| `superpowers/specs/2026-10-28-adversarial-finetuning-design.md` | Desenho do primeiro retreino (M1 a M3) |
| `superpowers/specs/2026-11-05-retrain-without-vsc-design.md` | Desenho do retreino sem VSC (M4 a M8) |
| `superpowers/specs/2026-11-06-spoken-lies-training-design.md` | Desenho do M9 |
| `superpowers/specs/2026-11-11-uninformative-descriptions-design.md` | Desenho do M10, do M11 e do M12 |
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
| `ft/collate.py`, `trainer.py`, `train_setup.py` | Lotes, perda só na resposta com o termo de consistência, preparo do LoRA |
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
