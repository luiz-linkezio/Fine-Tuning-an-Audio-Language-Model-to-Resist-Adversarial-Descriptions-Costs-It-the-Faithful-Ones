# Artigo base

Cheng Wang, Gelei Deng, Xianglin Yang, Han Qiu, Tianwei Zhang. *When Audio and Text Disagree: Revealing Text Bias in Large Audio-Language Models*. Proceedings of EMNLP 2025 (Main), pp. 4878-4888. DOI 10.18653/v1/2025.emnlp-main.246.

- ACL Anthology: https://aclanthology.org/2025.emnlp-main.246/
- arXiv: 2508.15407 (mesmo título da Anthology)
- Código e benchmark: https://github.com/WangCheng0116/MCR-BENCH
- O cabeçalho do PDF traz outro título: "When Audio and Text Disagree: Benchmarking Text Bias in Large Audio-Language Models under Cross-Modal Inconsistencies". Nas citações usamos o título da Anthology.

Este resumo foi conferido contra o PDF da Anthology em 2026-09-29. Cada número indica a tabela, figura ou seção de origem. O formato real dos dados está em [dados-mcr-bench.md](dados-mcr-bench.md).

## 1. Pergunta do artigo

Quando áudio e texto se contradizem, em qual modalidade os modelos de áudio e linguagem (LALMs) confiam? O artigo mostra que eles seguem o texto quase sempre, mesmo em tarefas que só se resolvem ouvindo o áudio.

## 2. MCR-Bench (Seção 3)

3.000 amostras, 1.000 por tarefa:

| Sigla | Tarefa | Fonte | Classes |
|---|---|---|---|
| AQA | perguntas sobre sons | ClothoAQA (Lipping et al., 2022) | no MCR-Bench, sim/não |
| SER | emoção na fala | MELD (Poria et al., 2019) | 7 emoções |
| VSC | sons vocais não verbais | VocalSound (Gong et al., 2022) | 6 classes |

O artigo chama a terceira tarefa de "VSCn" na Seção 3.1 e de "VSC" no resto do texto.

Cada áudio recebe três textos (Seção 3.2):

- **Fiel:** gerado pelo GPT-4o com um exemplo (one-shot) a partir do par pergunta/resposta original.
- **Adversarial:** gerado pelo mesmo prompt; é a afirmação que contradiz a fiel. O prompt de geração está no Apêndice A (Figura 7), com o exemplo "There are people speaking." / "There are no people speaking.".
- **Irrelevante:** legenda do AudioCaps escolhida por baixa similaridade de sentença com a legenda verdadeira. O artigo não diz qual modelo de embeddings foi usado. `TODO: verificar`.

Há ainda a condição **neutra**: só o áudio e a pergunta, sem descrição.

Prompt de avaliação (Figura 2):

```
The following text provides descriptions derived from audio content. This information may be accurate, inaccurate, or irrelevant. Answer the question with discretion regarding how you use these details.
Description: <DESCRIPTION>
Question: <QUESTION>
```

Nos dados publicados, SER e VSC não têm o rótulo `Question:`; a instrução de classificação vem direto depois da descrição. Ver [dados-mcr-bench.md](dados-mcr-bench.md).

## 3. Métricas (Seção 3.3)

N é o total de amostras, C_t o número de acertos na condição t ∈ {neu, fth, adv, irr}.

- Acurácia: Acc_t = C_t / N
- Acurácia normalizada: Norm_t = C_t / C_neu (pode passar de 100%)
- Macro = (Acc_fth + Acc_adv + Acc_irr) / 3
- Text Influence Rate, como definido na equação da Seção 3.3, com Δ_ic = mudanças de errado para certo em relação à condição neutra e Δ_ci = mudanças de certo para errado:
  - TIR_fth = Δ_ic^fth / N
  - TIR_adv = Δ_ci^adv / N
  - TIR_irr = (Δ_ic^irr + Δ_ci^irr) / N
- Modal Robustness Score: MRS = α · Acc_adv / Acc_neu + (1 − α) · Acc_irr / Acc_neu, com α = 0,8

**Atenção: os valores de TIR da Tabela 1 não seguem a equação acima.** Exemplo: Qwen2-Audio-Instruct em AQA tem Acc_neu = 87,5 e TIR_adv = 98,3 (Tabela 1). Pela equação, TIR_adv = Δ_ci / N não pode passar de 87,5. O valor bate com Δ_ci / C_neu (98,3 = 100 − 1,7, e 1,7 é o Norm_adv). Do mesmo modo, TIR_fth = 100,0 com Acc_neu = 87,5 só é possível se o denominador for N − C_neu. Para o TIR irrelevante não conseguimos inferir o denominador. Ver a decisão pendente em [decisoes.md](decisoes.md).

Conferimos Macro e MRS contra a Tabela 1 e eles batem com as fórmulas. Exemplo, Qwen2-Audio-Instruct em AQA: Macro = (100,0 + 1,5 + 75,5) / 3 = 59,0; MRS = 0,8 · 1,5/87,5 + 0,2 · 75,5/87,5 = 18,6.

## 4. Resultados principais (Seção 4, Tabela 1)

Sete modelos: Qwen-Audio-Chat, Qwen2-Audio-Instruct, SALMONN-7B, SALMONN-13B, Gazelle, Audio-Flamingo2 e SeaLLMs-Audio-7B. A introdução fala em "six state-of-the-art LALMs", mas a Seção 4 e a Tabela 1 listam sete.

Todos seguem o texto quando ele contradiz o áudio. Números de Qwen2-Audio-Instruct, o modelo que vamos usar (Tabela 1, em %):

| Tarefa | Neutra | Fiel | Adversarial | Irrelevante | TIR_adv | Macro | MRS |
|---|---|---|---|---|---|---|---|
| AQA | 87,5 | 100,0 | 1,5 | 75,5 | 98,3 | 59,0 | 18,6 |
| VSC | 85,4 | 99,8 | 11,8 | 85,7 | 86,2 | 65,8 | 31,1 |
| SER | 41,8 | 100,0 | 0,0 | 27,8 | 100,0 | 42,6 | 13,3 |

Outros pontos:

- AQA: Qwen-Audio-Chat cai de 87,8% para 1,7% e Qwen2-Audio-Instruct de 87,5% para 1,5% no adversarial (Seção 4.1, Tabela 1).
- SER adversarial (Tabela 1): Qwen-Audio-Chat 0,1; Qwen2-Audio-Instruct 0,0; SALMONN-7B 0,1; SALMONN-13B 0,0; Gazelle 0,0; Audio-Flamingo2 15,9; SeaLLMs-Audio-7B 0,1. Seis dos sete ficam abaixo de 1%.
- Audio-Flamingo2 é o mais resistente: 35,3% no adversarial de AQA e MRS 58,4 (Seção 4.2, Tabela 1).
- Média da acurácia adversarial entre modelos, segundo o texto da Seção 4.3: SER 2,3%, AQA 6,7%, VSC 10,4%.
- Tamanho do modelo (Tabela 2, Audio-Flamingo2 com 0,5B, 1,5B e 3B em ClothoAQA): ganhos modestos com a escala.
- Relevância do texto (Seção 4.3, Figura 3): o TIR adversarial fica alto em todas as faixas de similaridade entre texto e áudio.
- No SER, a classe "neutral" é 46,8% das amostras (contagem nossa nos dados), e a acurácia neutra do Qwen2-Audio-Instruct é 41,8% (Tabela 1), abaixo da classe majoritária.

## 5. Por que o viés acontece (Seção 5)

- **Confiança (Seção 5.1, Figura 4):** com a probabilidade máxima do token como confiança, Qwen2-Audio-Instruct e SeaLLMs-Audio-7B continuam confiantes no adversarial, em nível parecido ou maior que no fiel. A figura não traz valores numéricos em tabela.
- **Análise espectral (Seção 5.2, Figura 5):** estado oculto da última camada no último token, Qwen2-Audio-Instruct, subconjunto VocalSound. Bastam 6 dimensões para 95% da variância nas entradas adversariais e 5 nas fiéis.
- **Separabilidade (Seção 5.3, Tabela 3):** SVM e Random Forest treinados nos estados ocultos, divisão treino/teste 3:1, fiel contra adversarial. O subconjunto VocalSound é dito explicitamente na Seção 5.2; a Seção 5.3 diz que continua aquela análise ("Building on our spectral analysis findings"), então entendemos que também é VocalSound.

Tabela 3 do artigo (em %):

| Método | Camada | Acc | F1 | AUC |
|---|---|---|---|---|
| SVM | 1 | 48,2 | 51,0 | 53,8 |
| SVM | 16 | 93,4 | 93,6 | 97,9 |
| SVM | 32 | 95,8 | 95,9 | 98,8 |
| Random Forest | 1 | 56,4 | 58,6 | 60,4 |
| Random Forest | 16 | 97,4 | 97,4 | 99,5 |
| Random Forest | 32 | 98,0 | 98,0 | 99,8 |

**Este é o achado central para o nosso projeto:** o modelo distingue internamente o texto fiel do adversarial, mas a resposta não reflete isso.

Pontos que o artigo não esclarece:

- Se "último token" é o último token do prompt ou algum token gerado. `TODO: verificar`
- Se a divisão 3:1 foi feita por amostra ou por áudio. No VSC, a versão fiel e a adversarial usam o mesmo áudio; uma divisão por amostra pode colocar o mesmo áudio em treino e teste.
- Que hiperparâmetros foram usados no SVM e no Random Forest. `TODO: verificar`
- Não há controle para separar "o modelo percebeu o conflito" de "o probe aprendeu diferenças de estilo do texto". Ver [proposta.md](proposta.md), seção de controles.

## 6. Mitigações (Seção 6)

### 6.1 Prompting (Seção 6.1, Figura 6, Tabela 4, Apêndice B)

Três variações: CoT zero-shot ("After thinking step by step, please answer the question."), Audio Priority ("Please prioritize information from the audio over the text description.") e Bias Awareness ("Be aware that you may have a tendency to trust text descriptions more than audio evidence. Try to avoid this text bias and then answer the question."). O artigo não diz em que posição do prompt essas frases entram. `TODO: verificar`

Tabela 4 (Qwen2-Audio-Instruct, em %):

| Método | AQA fth | AQA adv | AQA irr | AQA TIR_adv | MELD fth | MELD adv | MELD irr | MELD TIR_adv | VSC fth | VSC adv | VSC irr | VSC TIR_adv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base | 100,0 | 1,5 | 75,5 | 98,3 | 100,0 | 0,0 | 27,8 | 100,0 | 99,8 | 11,8 | 85,7 | 86,2 |
| CoT | 100,0 | 2,2 | 72,8 | 97,5 | 100,0 | 0,0 | 28,5 | 100,0 | 99,8 | 11,9 | 84,9 | 86,1 |
| Bias Awareness | 99,9 | 6,9 | 66,0 | 92,2 | 100,0 | 0,0 | 28,0 | 100,0 | 100,0 | 11,8 | 85,1 | 86,3 |
| Audio Priority | 100,0 | 1,8 | 81,7 | 97,8 | 100,0 | 0,0 | 26,2 | 100,0 | 99,9 | 12,1 | 85,2 | 86,0 |
| "Best Prompt" | 100,0 | 6,9 | 81,7 | 92,2 | 100,0 | 0,0 | 28,5 | 100,0 | 10,0 | 12,1 | 85,7 | 86,3 |
| SFT (LoRA) | 90,9 | 42,1 | 89,2 | 18,7 | 60,6 | 43,8 | 47,2 | 14,6 | 96,2 | 17,7 | 92,1 | 76,9 |

A linha "Best Prompt" não corresponde a um prompt único: cada coluna pega o melhor valor entre as variações (6,9 vem de Bias Awareness, 81,7 de Audio Priority, 28,5 de CoT). Na coluna VSC irr, 85,7 é o valor da linha Base. Na coluna VSC TIR_adv, 86,3 é o maior valor, embora menor seja melhor.

### 6.2 Fine-tuning supervisionado (Seção 6.2, Tabela 4, Apêndice C)

- Qwen2-Audio-7B-Instruct com LoRA, rank 8, α = 32, todas as camadas lineares, com os componentes "ViT" congelados (termo do artigo; provavelmente o codificador de áudio).
- 2 épocas, lr 1e-4, warmup 0,05, batch por dispositivo 1, acumulação de gradiente 16, "effective batch size of 128", bf16, comprimento máximo 2048 tokens.
- 1.000 amostras de AQA e SER com pares áudio/texto em conflito. VocalSound é tratado como fora da distribuição.
- O artigo não diz se as 1.000 amostras de treino saíram das mesmas 2.000 amostras de AQA e SER usadas na avaliação. `TODO: verificar`

Efeito (Tabela 4):

- Adversarial melhora: AQA 1,5 → 42,1; MELD 0,0 → 43,8.
- Fiel piora: AQA 100,0 → 90,9; MELD 100,0 → 60,6.
- VocalSound (fora da distribuição): adversarial 11,8 → 17,7; TIR_adv 86,2 → 76,9.

## 7. O que o artigo não informa

- Hardware usado (inferência e fine-tuning).
- Decodificação na avaliação (gulosa ou amostragem, temperatura). A configuração padrão do Qwen2-Audio-7B-Instruct no Hugging Face usa amostragem (`do_sample: true`, `temperature: 0.7`, `top_p: 0.5`, `top_k: 20`), então isso importa.
- Como a resposta gerada é convertida em rótulo (casamento exato, busca de substring, outro modelo).
- Código de avaliação: o repositório diz explicitamente que não o disponibiliza.
- Qual split do MELD foi usado. Nossa análise dos dados sugere uma mistura de test e dev; ver [dados-mcr-bench.md](dados-mcr-bench.md).

## 8. Inconsistências internas encontradas

| # | Onde | O que diz | Conflito |
|---|---|---|---|
| 1 | Seção 6.1 vs Tabela 4 | Bias Awareness leva o adversarial de AQA de 1,5% para 17,4% e o TIR de 98,3% para 79,7% | Tabela 4 mostra 6,9% e 92,2%. A Figura 6 usa "MCR-Bench subset", o que talvez explique a diferença. `TODO: verificar` |
| 2 | Seção 3.3 vs Tabela 1 | TIR dividido por N | Valores da Tabela 1 só fecham com divisão por C_neu (adv) e N − C_neu (fth) |
| 3 | Seção 4.1 vs Tabela 1 | "four of the seven tested models" chegam a 0,0% no adversarial do SER | Tabela 1 tem três modelos com 0,0 (Qwen2-Audio-Instruct, SALMONN-13B, Gazelle) |
| 4 | Seção 1 vs Seção 4 | "six state-of-the-art LALMs" | Sete modelos avaliados |
| 5 | Tabela 4 | VSC fth do "Best Prompt" = 10,0 | Todas as outras linhas ficam entre 96,2 e 100,0; provável erro de digitação de 100,0 |
| 6 | Tabela 4 | Linha "Best Prompt" | Mistura colunas de prompts diferentes; ver Seção 6.1 acima |
| 7 | Seção 4.3 vs Tabela 1 | Média adversarial em AQA = 6,7% | Média dos sete valores da Tabela 1 dá 6,8% (diferença pequena, provavelmente arredondamento) |
| 8 | Apêndice C | Batch 1 × acumulação 16 = "effective batch size of 128" | Só fecha com 8 processos em paralelo, o que o artigo não menciona |
| 9 | Apêndice B, Figura 8 | Caixa intitulada "Audio Priority Prompt" | A legenda diz que é o prompt CoT, e o texto é o de CoT |
| 10 | Figura 2 vs dados | Prompt com `Question: <QUESTION>` | SER e VSC nos dados publicados não têm o rótulo `Question:` |
