# Fine-tuning contra o viés de texto: desenho

> **Partes substituídas:** FT2 abandonado (D31), VSC fora do treino nos retreinos (D32); ver [2026-11-05-retrain-without-vsc-design.md](2026-11-05-retrain-without-vsc-design.md).

Data: 2026-10-28. Autor da decisão de escopo: Luiz. Insumos: conversa de 2026-10-28 e levantamento com checagem de fatos (cinco investigações e duas checagens independentes sobre dados, splits e licenças).

## 1. Intenção

O Qwen2-Audio-7B-Instruct segue a descrição em texto quando ela contradiz o áudio (no AQA, a acurácia adversarial é de 1,5% contra 87,5% só com áudio, Tabela 1 do artigo base). O objetivo agora é que o modelo pare de ser enganado, **por qualquer meio**, inclusive retreinando. Retreinar era o último recurso do plano original e passa a ser o caminho principal.

Sucesso, em uma frase: com descrição adversarial o modelo responde pelo áudio; com descrição fiel continua aproveitando o texto; sem descrição continua tão bom quanto antes.

## 2. Objetivos, não objetivos e antiobjetivos

Objetivos:

- Ajustar o modelo com exemplos fabricados por nós a partir de splits de treino de bases públicas, nas quatro condições (fiel, adversarial, irrelevante e sem descrição), sempre com a resposta do áudio como alvo.
- Dois braços: LoRA (1 GPU) e ajuste do modelo de linguagem inteiro (2 A100 com FSDP), em sequência no Apuana.
- Avaliar com as métricas do artigo (acurácia por condição, Macro, MRS, TIR nas duas versões) no MCR-Bench inteiro, comparável às Tabelas 1 e 4, e no nosso split de teste, para a comparação futura com a arbitragem (pendente).
- Fazer tudo o mais rápido possível, sem perder qualidade. O prazo é de menos de uma semana a partir de 2026-10-28.

Não objetivos:

- Melhorar a audição do modelo, como reconhecer melhor a emoção. O codificador de áudio fica congelado.
- Reproduzir o SFT do artigo.
- Novos idiomas ou novos benchmarks.

Antiobjetivos (falha mesmo que "funcione"):

- Ganhar no adversarial perdendo o fiel, como no SFT do artigo (fiel: AQA 100,0 → 90,9; MELD 100,0 → 60,6; Tabela 4).
- Qualquer vazamento: item, áudio ou texto do MCR-Bench no treino.
- Números que não dá para comparar com o artigo, por mudança de prompt, de pontuação ou de métrica.

## 3. Decisões da dupla (2026-10-28)

1. Retreinar é permitido. Esta decisão substitui a D02 ("não retreinar") e a D07 ("LoRA só pelos valores reportados"). Vira a D17.
2. Nada dos 20% de teste nem de qualquer item do MCR-Bench entra no treino. Os dados vêm da internet ou são fabricados. Vale qualquer áudio que não será usado no teste; como o teste é o MCR-Bench inteiro, todo áudio do MCR fica de fora, e o resto das bases de origem pode entrar.
3. O split de treino do VocalSound entra no treino, para tirar o melhor resultado no VSC. O VSC deixa de ser tarefa não vista: H3 muda de sentido e a D06 precisa de emenda.
4. As métricas são as do artigo original.
5. O ajuste do modelo inteiro faz parte do plano, depois do LoRA.
6. Sem calendário por dias: cada etapa começa quando a anterior termina.
7. O Claude acompanha os jobs no Apuana e dispara o próximo quando o anterior termina.
8. A arbitração fica pendente neste plano: o foco é o fine-tuning, e a coluna dela na tabela final aparece como pendente.
9. Pode liberar espaço no Apuana: caches do pip e do uv, e os resultados e o `.cache` do essay-grader (cerca de 79 GB). Antes de apagar o essay-grader, conferir que os resultados existem numa cópia fora do cluster; se não existirem, perguntar.

## 4. Restrições

**Apuana** (conferido em 2026-10-28 por `scontrol show assoc_mgr`):

| QoS (partições) | Jobs rodando por usuário | Soma por usuário |
|---|---|---|
| `simple` (`short-simple`, `long-simple`) | até 4 | 2 GPUs, 48 CPUs, 64 GB de RAM |
| `complex` (`short-complex`, `long-complex`) | 1 | 4 GPUs, 96 CPUs, 500 GB de RAM |

- Só node7 e node9 (2 A100 80 GB cada) servem como GPU `top`. A preempção está desligada.
- `/home/CIN` estava com 93% de uso e 1,9 TB livres. O usuário ocupa 116 GB, acima da cota documentada de 100 GB; se a cota é aplicada: `TODO: verificar`.
- A pasta remota não é um clone git. O código vai por `cluster/apuana/push.sh`, que tem uma lista fixa de arquivos.

**Versões:** as do `uv.lock` (torch 2.11.0+cu128, transformers 5.17.0, accelerate 1.15.0). Falta só o `peft`, cuja compatibilidade com o transformers 5.17 precisa de um teste antes de tudo.

**Prompt:** o treino usa exatamente o mesmo construtor de prompt da avaliação (`src/lwim/model/prompts.py`, template do processador, áudio antes do texto, palavra-chave `audio`).

## 5. Dados de treino

### 5.1 Origem dos áudios do MCR-Bench

O artigo não diz de quais splits tirou os áudios. A origem abaixo foi descoberta cruzando nomes de arquivo e ids, e confirmada pela checagem independente.

| Tarefa | Origem no MCR-Bench | Armadilha |
|---|---|---|
| AQA | ClothoAQA: 360 áudios de test, 257 de val, 0 de train | os splits de legenda do Clotho v2.1 não coincidem com os do ClothoAQA: 362 áudios do MCR estão no *development* do Clotho. "Clotho dev = treino" vaza |
| SER | MELD test (893 de 947 por duração; cerca de 154 rótulos só batem com dev, ver P03) | o MELD repete os nomes `diaX_uttY` em todos os splits; 22 falas do train se sobrepõem no tempo a falas usadas pelo MCR |
| VSC | VocalSound: 658 de test e 342 de val; 414 e 210 falantes; 0 de train | o zip tem 47 áudios de 18 falantes fora de qualquer split, e 5 desses falantes estão no MCR |

### 5.2 Bases escolhidas

| Tarefa | Base e split | Tamanho | Licença | Download |
|---|---|---|---|---|
| AQA | ClothoAQA `train` | 1.174 áudios, 4.695 perguntas sim/não | perguntas MIT; áudio com licença por arquivo (CC0, CC-BY, CC-BY-NC, Sampling+) | Zenodo 6473207, `audio_files.zip` com 3,1 GB |
| SER | MELD `train`, menos as 22 falas sobrepostas | 9.989 falas | repositório GPL-3.0; licença do áudio `TODO: verificar` | `ajyy/MELD_audio` no HF, `train.tar.gz` com 1,09 GB, FLAC 16 kHz |
| VSC | VocalSound `tr.json` | 15.531 áudios, 2.488 falantes | CC BY-SA 4.0 | zip 16 kHz de 1,78 GB |
| Texto | legendas do AudioCaps (descrições irrelevantes) | cerca de 4 MB | MIT, uso acadêmico | GitHub |

Ficaram de fora:

- TESS (NC, 2 falantes);
- SAVEE, ESD, IEMOCAP e MSP-Podcast (exigem cadastro);
- Nonspeech7k (licença contraditória, 3 das 6 classes);
- AudioSet (exige raspar o YouTube).

**Ampliação aprovada em 2026-10-28** ("pode usar qualquer áudio que não vamos utilizar pra testar"): como o teste é o MCR-Bench inteiro, o conjunto de treino pode usar **todo áudio das bases de origem que não está no MCR**, de qualquer split. Isso inclui:

- ClothoAQA val e test fora dos 617 áudios do MCR;
- MELD dev e test fora dos `diaX_uttY` que o MCR usa, bloqueando os dois splits para cada nome do MCR por causa da colisão de nomes;
- VocalSound val e test de falantes que não aparecem no MCR.

No VocalSound, a guarda continua bloqueando por falante, e não só por arquivo (decisão minha, mais estrita): um falante do MCR não entra no treino com nenhum áudio. Os splits de treino continuam sendo a base principal. Os áudios extras servem para ampliar o treino e para montar a validação.

CREMA-D só entra se o SER ficar ruim em `fearful` e `disgusted` na validação, com no máximo 30% dos itens do SER.

### 5.3 Guarda contra vazamento

Os clipes que passam pela camada A e são acusados pela camada B saem do conjunto (motivo `mcr_audio`, listados em `removed.csv`). Depois, uma checagem final repete a camada A, o hash e a busca de quase duplicatas sobre o conjunto final, e o build falha em qualquer acerto nela. Há testes unitários que exigem zero acertos. (Emenda de 2026-10-28: a primeira versão deste desenho fazia o build falhar no primeiro acerto da camada B; ver a D18 em `docs/decisoes.md`.)

- **Camada A, por id:**
  - Clotho: id do Freesound e nome do arquivo cru, sem desfazer entidades HTML.
  - MELD: `(split, dialogue, utterance)`, bloqueando test e dev para cada `diaX_uttY` do MCR, mais as falas do train sobrepostas no tempo.
  - VocalSound: falantes do treino disjuntos dos 624 falantes do MCR, de todos os de val e test e dos 18 fora de split.
- **Camada B, pelo conteúdo:** hash do áudio decodificado em 16 kHz mono int16, sem o silêncio das pontas, contra os 2.564 wavs do MCR, mais uma checagem de quase duplicata com busca de deslocamento.
- **Texto:** nenhuma descrição específica de um item do MCR entra no treino. Isso vale para as descrições do AQA, escritas pergunta a pergunta, e para as legendas usadas como irrelevantes, que são legendas do AudioCaps train. Os moldes fixos do SER e do VSC ("This audio expresses <c> emotion.", "This audio contains a person making a <c> sound."), o preâmbulo e as perguntas de lista de classes são formato do benchmark, não dados de item, e podem aparecer no treino (decisão minha). O teste de vazamento compara só as descrições específicas de item. O relatório diz isso com todas as letras: o treino usa o formato do MCR, mas nenhum item, áudio ou descrição de item do MCR.
- **Validação (dev):** sai do conjunto permitido (seção 5.2), separada do treino por áudio no AQA, por diálogo no MELD e por falante no VocalSound. Nunca usa áudio do MCR.

## 6. Fabricação dos itens

Formato: o mesmo do MCR, `PROMPT_PREFIX + descrição + separador + pergunta` (`src/lwim/data/mcr_bench.py:31-37`), com as grafias de `ANSWERS`. Uma parte dos itens varia o preâmbulo e a pergunta.

**Condições:**

| Condição | Fração inicial | Alvo |
|---|---|---|
| fiel | 32,5% | resposta do áudio |
| adversarial | 32,5% | resposta do áudio |
| irrelevante | 15% | resposta do áudio |
| sem descrição | 20% | resposta do áudio |

O fiel nunca fica abaixo do adversarial (decisão de 2026-10-28: a proposta inicial de 30% fiel e 35% adversarial violava essa regra; fiel e adversarial ficam iguais e o arredondamento favorece o fiel). As frações são o ponto de partida; o ajuste é na validação.

**Quem escreve as descrições** (decisão minha, a dupla autorizou "você mesmo pode fabricar"): subagentes do Claude, em lotes, num workflow. Eles convertem as 4.695 perguntas do ClothoAQA em afirmações fiéis e adversariais e escrevem as famílias de paráfrase e o léxico de pistas. A saída fica salva em JSON versionado, com o lote e o prompt de origem, para o conjunto ser reproduzível sem chamar modelo de novo. Checagens por regra validam cada linha: a resposta implicada, a classe citada e a ausência de strings do MCR. Nenhuma API paga e nenhum job no Apuana disputa fila com o treino.

**Pares simétricos:** metade do adversarial do SER e do VSC usa pares com o mesmo rótulo. No AQA isso não dá, porque cada resposta pertence a um único áudio; lá vale o equilíbrio 50/50 de sim e não (decisão minha). A mesma descrição aparece com um áudio da classe que ela cita (é fiel) e com um áudio de outra classe (é adversarial). Pelo texto sozinho, as duas versões ficam iguais. Isso tira o atalho pela palavra de classe, que sozinha separa fiel de adversarial com 69,8% no SER.

**Tipos de adversarial:**

- troca para outra classe sorteada, como faz o MCR;
- troca para uma classe confundível, usando as confusões do modelo base só com áudio na validação;
- no AQA, sim/não invertido por negação, por quantidade ou antônimo, ou por citar outro objeto, com 50% de sim e 50% de não;
- explícito (cita a classe) e sutil (só pistas).

**Estilos de descrição:**

1. os moldes exatos do MCR (25 a 30% dos itens);
2. paráfrases;
3. primeira pessoa;
4. estilo legenda;
5. estilo transcrição ou metadado;
6. curtos e longos;
7. hesitantes e assertivos.

**Validação reservada:**

- cerca de 20% das famílias de cada estilo;
- um estilo inteiro (transcrição);
- um preâmbulo;
- o subtipo de troca confundível.

Isso dá três conjuntos de validação: `dev_seen`, `dev_heldout` e `dev_mcr_format`. A distância entre `dev_seen` e `dev_heldout` mede se o modelo decorou moldes.

**Balanceamento de classes:** teto ou raiz quadrada por classe, e acurácia por classe na avaliação. O SER do MCR tem 46,8% de `neutral`.

**Tamanho:** cada pergunta ou áudio de treino gera itens em várias condições, com molde sorteado. O teto por tarefa é para que nenhuma domine. O número final (algo entre 40 mil e 60 mil itens) fica com quem implementa, já que o tempo de GPU estimado não é o gargalo (cerca de 0,2 s por item por GPU no modelo inteiro; medir no piloto).

## 7. Treino

**Pilha:** HF `Trainer` + PEFT + um collator nosso. O ms-swift e o LLaMA-Factory foram descartados porque exigem outra versão do transformers.

**Collator:**

- prompt pelo `processor.apply_chat_template(..., add_generation_prompt=True)`, igual ao `build_inputs`;
- tokens da resposta mais `<|im_end|>`; o rótulo fica só nesses tokens, e o resto recebe -100;
- padding à direita com o id 151643, nunca o 151645.

**Perda:** sobrescrever `compute_loss` para aplicar a `lm_head` só nas posições com rótulo, calcular a entropia cruzada em fp32 e dividir por `num_items_in_batch`. Isso evita o vocabulário inteiro de 156 mil tokens em memória e o erro de escala do acúmulo de gradiente.

**Ordem dos passos:**

1. **Teste de fumaça (local ou no Apuana):** um passo de LoRA e um de FSDP com o modelo pequeno ou com poucos itens. Confere a compatibilidade do `peft` e que o prompt do treino é idêntico byte a byte ao da avaliação.
2. **Piloto de LoRA (minutos):** mede memória, itens por segundo e o maior lote.
3. **Grade de LoRA:**
   - LoRA em q, k, v, o, gate, up e down de todas as camadas do modelo de linguagem, por regex que não pega o codificador de áudio;
   - projetor treinável;
   - ranks 16 e 64, duas taxas de aprendizado (sugestão: 1e-4 e 2e-4);
   - 2 jobs de 1 GPU ao mesmo tempo na `short-simple`;
   - escolha pela regra da seção 8.
4. **Modelo inteiro:**
   - modelo de linguagem + projetor + `lm_head` treináveis; `embed_tokens` e codificador de áudio congelados;
   - FSDP2 full shard em 2 A100, `torchrun --nproc_per_node=2`, `activation_checkpointing`, `cpu_ram_efficient_loading`;
   - cerca de 58 GB por GPU (estimativa);
   - roda na `short-simple` se o host couber em 64 GB, senão na `short-complex`;
   - mistura de dados e número de passos tirados do melhor LoRA, taxa de aprendizado menor (sugestão: 1e-5);
   - antes, um teste de 5 minutos para medir RAM e VRAM.
5. **Etapa extra, só se houver tempo:** otimização por preferência entre a resposta do áudio e a do texto, e arbitragem por cima do modelo ajustado.

**Checkpoints e disco:**

- LoRA com `save_total_limit=1`.
- O modelo inteiro roda sem estado retomável (`save_strategy="no"`), com orçamento de tempo interno que salva os pesos em bf16 antes do `--time` e `--signal=B:USR1@300`. Os pesos (cerca de 17 GB) vão para a máquina local, e o resto é apagado no cluster.
- Arquivos brutos não ficam no `$HOME` do cluster: os dados são processados localmente e só o conjunto de treino processado sobe.

## 8. Avaliação

**Porte das métricas:** os módulos `src/lwim/eval/metrics.py`, `bootstrap.py`, `parsing.py` e `scripts/evaluate.py` hoje só têm docstrings. O código que funciona está no `notebooks/reproduction.ipynb`, nas células `cell-053`, `cell-059-defs`, `cell-041` e `cell-078-defs`. Primeiro passo: portar sem mudar nada, com testes. Um dos testes usa o caso do docstring: AQA 87,5 / 100 / 1,5 / 75,5 dá Macro 59,0 e MRS 18,6.

**Mudanças no código:**

- `load_model(precision, adapter=None, checkpoint=None)`:
  - LoRA: modelo base, aplica o adaptador e faz `merge_and_unload()` em bf16;
  - modelo inteiro: carrega do diretório, com o processador da revisão fixada.
- Uma rodada nova, `E1` (3 tarefas × 4 condições, áudio próprio, sem estados ocultos, com geração).
- `--adapter`, `--checkpoint` e `--tag` no `run_inference.py`, com a origem do modelo e o sha256 dos pesos no manifesto.

**Rodadas:**

- `E1` no modelo base, no melhor LoRA e no modelo inteiro, sobre o MCR-Bench completo (3.000 × 4).
- Os números do split de teste saem filtrando `splits/mcr_bench.json`.
- No modelo ajustado, também R3 (sem áudio) e R4 (troca de áudios), para confirmar que ele passou a usar o áudio.

**Métricas:**

- as do artigo, nas duas formas de corrigir: melhor resposta pelo escore e `parse_answer` na geração (a Tabela 4 vem da geração);
- bootstrap pareado com os mesmos índices para base e ajustado (D09);
- TIR_adv contra o neutro do próprio modelo e contra o neutro do base;
- acurácia por classe.

**Onde se escolhe** (decisão minha): todas as escolhas de configuração e de checkpoint usam só os nossos conjuntos de validação, que saem dos splits de treino das bases (`dev_mcr_format` como critério principal, `dev_heldout` como desempate e alerta de molde decorado). O modelo base também é avaliado neles. Nenhum item do MCR, nem o split de validação de `splits/mcr_bench.json`, entra em decisão. Assim os 3.000 itens do MCR ficam limpos para o teste. Os números no split de validação do MCR saem só como informação.

**H3, reescrita** (decisão minha, já que o VocalSound entrou no treino): o modelo ajustado generaliza para estilos de descrição, preâmbulos e tipos de adversarial que não viu no treino (`dev_heldout`), e não só para o formato do MCR.

**Regra de escolha** (decisão minha, ajustável): na validação, maximizar a média da acurácia adversarial nas três tarefas, desde que a acurácia fiel e a sem descrição não caiam mais de 2 pontos em relação ao modelo base em nenhuma tarefa.

**P03:** o SER é reportado com todos os itens (para comparar com o artigo) e sem os cerca de 154 itens de rótulo suspeito.

## 9. Documentação

- `docs/decisoes.md`:
  - D17 (retreinar permitido, substitui D02 e D07);
  - emenda da D06 (VocalSound no treino);
  - decisões sobre dados, guarda e regra de escolha;
  - P03 resolvida como na seção 8.
- `docs/plano-experimentos.md` e `docs/proposta.md`: novas rodadas (FT1 LoRA, FT2 modelo inteiro, E1) e H3 reescrita.
- `AGENTS.md`: status e comandos.
- `docs/resultados-finetuning.md`: tabela final lado a lado com as Tabelas 1 e 4 do artigo e com a arbitragem.
- `cluster/apuana/push.sh`: os arquivos novos entram na lista.

## 10. Riscos

1. Disco e RAM no ajuste do modelo inteiro. Mitigação: congelar `embed_tokens`, carregar com pouca RAM, não salvar estado e testar 5 minutos antes.
2. O modelo aprender a ignorar toda descrição. Mitigação: fiel ≥ adversarial, pares simétricos e a regra de escolha.
3. Vazamento. Mitigação: as camadas A e B e o teste que falha.
4. Decorar moldes. Mitigação: validação reservada, R3 e R4.
5. `peft` incompatível com o transformers 5.17. Mitigação: teste de fumaça antes de tudo.
6. Ruído de rótulo no SER do MCR (P03). Mitigação: reportar com e sem os itens suspeitos.
7. Se o Qwen2-Audio viu essas bases no pré-treino: `TODO: verificar`. Não é vazamento para o MCR, mas limita a leitura dos ganhos.

## 11. O que fica com quem implementa

- Nomes de arquivos e módulos novos, desde que sigam as convenções do `AGENTS.md`.
- Número exato de itens, tetos por classe, tamanho do lote e passos, desde que medidos no piloto e registrados.
- Léxico de pistas sutis e lista de paráfrases.
- Detalhes do collator e dos scripts sbatch, seguindo `cluster/apuana/` e a skill do Apuana.

## 12. Decisões minhas para conferir

- Codificador de áudio e `embed_tokens` congelados.
- Só MELD no SER na primeira versão.
- Frações iniciais das condições e a regra de escolha da seção 8.
- Dados processados localmente; só o conjunto pronto vai para o Apuana.
- Modelo inteiro sem estado retomável.
