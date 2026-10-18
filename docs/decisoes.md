# Registro de decisões

Toda decisão de método, escopo ou engenharia entra aqui com data e motivo. Decisões pendentes ficam na segunda tabela até alguém da dupla decidir; ao decidir, mover para a primeira tabela com a data da decisão.

## Decisões tomadas

| ID | Data | Decisão | Motivo |
|---|---|---|---|
| D01 | 2026-09-29 | Modelo único: Qwen2-Audio-7B-Instruct | É o modelo usado no artigo base para separabilidade (Tabela 3), prompting e fine-tuning (Tabela 4), o que permite comparação direta |
| D02 | 2026-09-29 | Não retreinar o LALM; corrigir apenas na inferência | Evitar a queda na condição fiel e a má generalização do fine-tuning (Tabela 4) |
| D03 | 2026-09-29 | Detector: regressão logística por camada sobre o estado oculto do último token; rótulo 0 = fiel, 1 = adversarial ou irrelevante; camada e τ escolhidos na validação; relatar AUC e F1 | Probe linear é leve, interpretável e suficiente se o sinal for linearmente separável, como sugere a Tabela 3 |
| D04 | 2026-09-29 | Arbitragem z = (1 − λ)·z_AT + λ·z_A, com λ = p (suave) ou λ = 1[p > τ] (binária); em produção a passagem só áudio roda apenas se p > τ | Regra explícita e barata, com custo proporcional ao número de conflitos detectados |
| D05 | 2026-09-29 | Uma única rodada de inferência por condição, salvando resposta gerada, escores das respostas válidas e estados ocultos do último token em todas as camadas; o resto é offline; z_A vem da condição neutra | Reduz tempo de GPU e garante que todas as análises usem as mesmas saídas |
| D06 | 2026-09-29 | Divisão por áudio 60/20/20; até 1.000 itens de treino de AQA e SER; VocalSound reservado como tarefa não vista | Evitar vazamento de áudio entre treino e teste; mesmo volume do fine-tuning do artigo (Seção 6.2); mesma tarefa fora da distribuição usada pelo artigo |
| D07 | 2026-09-29 | Fine-tuning LoRA entra como comparação pelos valores reportados na Tabela 4, sem reprodução | Prazo de 4 semanas |
| D08 | 2026-09-29 | Controles de estilo: probe sem áudio e troca de áudios (MELD e VocalSound) | O artigo não separa detecção de conflito de diferenças de estilo do texto |
| D09 | 2026-09-29 | Intervalos de confiança por bootstrap com 1.000 reamostragens; 3 sementes nos probes | Quantificar a incerteza com conjuntos de teste pequenos |
| D10 | 2026-09-29 | Desenvolvimento local na RTX 5070 com quantização em 4 bits; experimentos finais em bf16 no Apuana; plano B: tudo em 4 bits local, declarado como limitação | O modelo em bf16 não cabe em 12 GB |
| D11 | 2026-09-29 | Documentação em português; código, nomes de arquivos e comentários em inglês | Convenção da dupla |
| D12 | 2026-09-29 | AQA usado inteiro, sem restrição de tipo de pergunta | A inspeção dos dados mostrou que as 1.000 perguntas de AQA do MCR-Bench já são de sim/não (ver [dados-mcr-bench.md](dados-mcr-bench.md)); a restrição prevista no plano original não é necessária |
| D13 | 2026-09-29 | Citar o artigo base pelo título da ACL Anthology | O cabeçalho do PDF usa um título diferente |
| D14 | 2026-09-30 | Ambiente com uv e Python 3.12 (`.python-version`), versões fixadas em `uv.lock`; `requires-python = ">=3.11,<3.13"` | Testado na RTX 5070: torch 2.11.0+cu128 (`cuda.is_available()` verdadeiro, matmul bf16 e forward em 4 bits com bitsandbytes 0.50.2 funcionam), transformers 5.17.0 importa `Qwen2AudioForConditionalGeneration`. O Python 3.14 do sistema não foi testado. Falta carregar o modelo de fato e repetir no Apuana (P12) |
| D15 | 2026-10-18 | O método usa o MCR-Bench (P13, opção a); o formato de Cho fica como teste extra de H1 só se sobrar tempo | A linha de base já está reproduzida nele em bf16 e 4 bits, com os estados ocultos salvos; trocar de benchmark custaria a maior parte do prazo restante ([comparacao-benchmarks.md](comparacao-benchmarks.md)) |
| D16 | 2026-10-18 | O código do método fica no pacote `src/lwim` (splits, probes, arbitragem, métricas, com testes), usado pelos scripts de GPU e por um notebook de análise que só chama o pacote | Evita duplicar código entre o job do cluster e a análise, e permite testar as partes; a reprodução do artigo base continua inteira no seu notebook |

## Decisões pendentes

| ID | Aberta em | Questão | Opções | Recomendação |
|---|---|---|---|---|
| P01 | 2026-09-29 | Qual definição de TIR usar nas tabelas | (a) a equação da Seção 3.3 (divide por N); (b) a que reproduz a Tabela 1 (adv / C_neu, fiel / (N − C_neu)) | Calcular as duas; usar (b) nas tabelas comparativas com o artigo e declarar a discrepância |
| P02 | 2026-09-29 | Qual é o "melhor prompt do artigo" | (a) Bias Awareness, melhor adversarial em AQA na Tabela 4; (b) rodar os três prompts; (c) usar a linha "Best Prompt" reportada, que mistura prompts por coluna | (a), com (b) se sobrar tempo; não usar (c) como método único |
| P03 | 2026-09-29 | O que fazer com os rótulos suspeitos do SER | (a) manter tudo; (b) excluir os 53 pares com arquivo repetido (106 itens); (c) verificar duração dos `.wav` contra os tempos do MELD e excluir só os itens com áudio errado | (c), e reportar também o resultado com todos os itens para comparar com o artigo |
| P04 | 2026-09-29 | Decodificação na geração | (a) gulosa; (b) configuração padrão do modelo (amostragem, temperatura 0,7) | (a), por reprodutibilidade |
| P05 | 2026-09-29 | Como pontuar as respostas candidatas | (a) logits do primeiro token; (b) log-probabilidade da sequência inteira | (b), porque `Sigh` e `Sneeze` compartilham o primeiro token; decidir também a grafia usada |
| P06 | 2026-09-29 | Desbalanceamento no treino do probe (2 positivos para cada negativo) | (a) peso por classe; (b) subamostrar positivos; (c) deixar como está e escolher τ na validação | (a) |
| P07 | 2026-09-29 | Recorte de avaliação de H1 | (a) só fiel vs (adv + irr); (b) também fiel vs adv, sem irrelevantes | (b), porque irrelevantes são detectáveis pelo estilo do texto |
| P08 | 2026-09-29 | Troca de áudios no VocalSound, que é a tarefa reservada para H3 | (a) fazer, como análise de H1 à parte; (b) fazer só no SER | (a), sem usar esses probes para escolher camada ou τ |
| P09 | 2026-09-29 | O que as 3 sementes controlam | (a) só a subamostra de treino do probe; (b) também o split | (a), com split fixo |
| P10 | 2026-09-29 | Critérios de aceitação | Limiar de AUC para H1; margem mínima para H2; o que é "próximo" na reprodução da linha de base | Definir antes da semana 2 |
| P12 | 2026-09-29 | Configuração do Apuana | Escalonador, GPUs disponíveis, limites de fila, armazenamento, versão do driver CUDA | Levantar na semana 1 |
