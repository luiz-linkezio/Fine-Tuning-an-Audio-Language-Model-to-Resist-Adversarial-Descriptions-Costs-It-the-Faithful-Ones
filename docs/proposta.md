# Proposta

**Listen When It Matters: arbitragem condicionada ao conflito para reduzir o viés de texto em modelos de áudio e linguagem**

IN1157 Sistemas Inteligentes Híbridos, CIn/UFPE, 2026.2. Dupla: Luiz Henrique Brito e José Ronaldo.

## 1. Problema

Modelos de áudio e linguagem (LALMs) seguem o texto quando ele contradiz o áudio. No MCR-Bench, o Qwen2-Audio-Instruct acerta 87,5% das perguntas de AQA só com o áudio e 1,5% quando recebe uma descrição adversarial (Wang et al., 2025, Tabela 1). As mitigações testadas no artigo têm limites claros:

- Prompting ajuda pouco: o melhor valor adversarial em AQA na Tabela 4 é 6,9%.
- Fine-tuning com LoRA melhora o adversarial (AQA 42,1%, MELD 43,8%), mas derruba o fiel (AQA 100,0 → 90,9; MELD 100,0 → 60,6) e quase não generaliza para VocalSound (adversarial 11,8 → 17,7) (Tabela 4).

Ao mesmo tempo, o artigo mostra que classificadores treinados nos estados ocultos separam entradas fiéis de adversariais com até 98,0% de acurácia (Random Forest, camada 32, Tabela 3). O modelo parece saber que há conflito, mas não usa isso na resposta.

## 2. Ideia

Usar esse sinal interno para corrigir o modelo **na inferência, sem retreiná-lo**, e só quando necessário. É um sistema híbrido com três partes:

1. o LALM neural (Qwen2-Audio-7B-Instruct), sem alteração de pesos;
2. um detector estatístico leve (probe linear) que lê os estados ocultos;
3. uma regra explícita de arbitragem que decide quanto confiar na passagem só com áudio.

### 2.1 Mudança de escopo: fine-tuning (2026-10-28, D17)

Em 2026-10-28 a dupla definiu um objetivo mais amplo: que o modelo pare de ser enganado pelo texto por qualquer meio, inclusive retreinando. Retreinar passou a ser o caminho principal (a D17 substitui a D02 e a D07) e a arbitragem ficou pendente. O plano novo:

- fabricar exemplos de treino a partir de áudios das bases de origem que não estão no MCR-Bench (ClothoAQA, MELD, VocalSound), nas quatro condições (fiel, adversarial, irrelevante e sem descrição), sempre com a resposta do áudio como alvo (D18, D20);
- ajustar o modelo com LoRA (rodada FT1) e depois o modelo de linguagem inteiro (FT2). O FT2 foi abandonado em 2026-11-05 (D31), e os retreinos sem VSC são só com LoRA (D32);
- escolher a configuração só em conjuntos de validação próprios, sem item do MCR-Bench (rodada DEV, D19);
- avaliar o modelo base e os ajustados no MCR-Bench inteiro com as métricas do artigo (rodada E1), ao lado das Tabelas 1 e 4.

Desenho em [superpowers/specs/2026-10-28-adversarial-finetuning-design.md](superpowers/specs/2026-10-28-adversarial-finetuning-design.md), rodadas na seção 2.5 do [plano de experimentos](plano-experimentos.md) e resultados em [resultados-finetuning.md](resultados-finetuning.md).

## 3. Objetivos

- **O1.** Verificar se o conflito entre áudio e texto é detectável linearmente nas três tarefas do MCR-Bench, e se o sinal sobrevive a controles que eliminam diferenças de estilo do texto.
- **O2.** Construir uma arbitragem condicionada ao detector e medir se ela melhora a condição adversarial sem prejudicar a fiel.
- **O3.** Medir a generalização para uma tarefa não vista (VocalSound) e comparar com o fine-tuning do artigo. Reescrito em 2026-10-28 (D06a): medir se o modelo ajustado generaliza para estilos de descrição, preâmbulos e tipos de adversarial fora do treino.
- **O4.** Medir o custo: fração de amostras que exigem a passagem extra e latência.
- **O5.** Ajustar o modelo (LoRA e modelo inteiro; o modelo inteiro foi abandonado, D31) para que responda pelo áudio quando a descrição contradiz o áudio, sem perder a condição fiel nem a sem descrição (D17).

Desde 2026-10-28, O1, O2 e O4 ficam pendentes junto com a arbitragem.

## 4. Hipóteses

- **H1.** O conflito é detectável linearmente nos estados ocultos das três tarefas, e o sinal se mantém nos controles de estilo.
- **H2** (reescrita em 2026-10-28, D17). O fine-tuning com exemplos fabricados nas quatro condições eleva a acurácia adversarial nas três tarefas acima do SFT do artigo (AQA 42,1; MELD 43,8; VSC 17,7, Tabela 4), sem a queda na condição fiel que ele teve (AQA 100,0 → 90,9; MELD 100,0 → 60,6, Tabela 4): fiel e sem descrição a no máximo 2 pontos do modelo base em cada tarefa, o mesmo limite da regra de escolha (D19). A versão anterior, sobre a arbitragem, fica pendente.
- **H3** (reescrita em 2026-10-28, D06a). O modelo ajustado generaliza para estilos de descrição, preâmbulos e tipos de adversarial que não viu no treino (`dev_heldout`), e não só para o formato do MCR-Bench. A versão anterior (generalizar para o VocalSound como tarefa não vista) deixou de ser testável porque o VocalSound entrou no treino. Nos retreinos da D32 o VSC volta a ficar fora do treino e é de novo tarefa não vista; rever a H3 fica com a dupla (`TODO: verificar`).

H1 fica pendente junto com a arbitragem, e o limiar de AUC para aceitá-la ainda não foi fixado (`TODO: definir`). A margem de H2 é a da D19.

## 5. Método

### 5.1 Detector (probe)

- Entrada: na passagem com áudio e texto, o estado oculto do último token do prompt (a posição que gera o primeiro token da resposta), em cada camada.
- Modelo: uma regressão logística por camada.
- Rótulo: 0 = texto fiel; 1 = texto adversarial ou irrelevante.
- Seleção: camada e limiar τ escolhidos no conjunto de validação.
- Relato: AUC e F1 por camada, média e desvio em 3 sementes.

Observação: com esse rótulo, cada amostra gera um exemplo positivo a mais que negativo (adversarial e irrelevante contra fiel). Precisamos decidir entre pesos por classe ou reamostragem. Ver [decisoes.md](decisoes.md).

### 5.2 Arbitragem

Notação:

- z_AT: escores das respostas válidas na passagem com áudio e texto;
- z_A: escores das respostas válidas na passagem só com áudio (a condição neutra);
- p: probabilidade de conflito dada pelo probe.

Regra:

```
z = (1 − λ) · z_AT + λ · z_A
```

- versão suave: λ = p
- versão binária: λ = 1 se p > τ, senão λ = 0

Resposta final: argmax de z sobre o conjunto fechado de respostas da tarefa.

Em produção, a passagem só com áudio roda apenas quando p > τ (na versão binária). Nos experimentos, tudo é simulado offline com os escores salvos, e a fração de amostras com p > τ mede o custo.

Escores: como algumas respostas têm mais de um token e, no VSC, `Sigh` e `Sneeze` compartilham o primeiro token, o escore de cada resposta será a log-probabilidade da sequência inteira, normalizada sobre o conjunto de respostas. Ver [dados-mcr-bench.md](dados-mcr-bench.md), seção 6.

### 5.3 Controles de estilo (o artigo não faz)

Um probe pode separar fiel de adversarial só pelo texto, sem olhar o áudio. Nos dados, a palavra de classe da descrição sozinha já separa fiel de adversarial com 69,8% no SER (ver [dados-mcr-bench.md](dados-mcr-bench.md), seção 5.2). Dois controles:

1. **Probe sem áudio.** Mesmos prompts (fiel, adversarial, irrelevante), sem o áudio. Se esse probe acertar tanto quanto o original, o sinal vem do texto e não do conflito. O que interessa é a diferença entre o probe com áudio e o probe sem áudio.
2. **Troca de áudios** nas tarefas com rótulo de classe (MELD e VocalSound). Mantém o texto fixo (por exemplo, "This audio expresses happy emotion.") e muda só o áudio: com um áudio da classe citada o par é fiel; com um áudio de outra classe é conflito. Como o texto é idêntico nos dois casos, o probe só acerta se usar a relação entre áudio e texto.

Pontos em aberto nos controles:

- Descrições irrelevantes são detectáveis pelo texto (estilo AudioCaps). Propomos medir H1 também no recorte fiel contra adversarial, sem os irrelevantes.
- O controle de troca de áudios no VocalSound usa a tarefa reservada para H3. Propomos tratá-lo como análise de H1 à parte, sem nunca usá-lo para escolher camada ou τ.

## 6. Protocolo

- Modelo: Qwen2-Audio-7B-Instruct.
- Divisão por áudio (60/20/20), para o mesmo áudio não aparecer em treino e teste. Itens que compartilham arquivo de áudio ficam no mesmo lado.
- Até 1.000 amostras de treino de AQA e SER (o mesmo volume do fine-tuning do artigo, Seção 6.2).
- VocalSound reservado como tarefa não vista (no fine-tuning ele entra no treino, D06a; nos retreinos da D32 sai de novo).
- Comparações:
  - modelo base;
  - melhor prompt do artigo (qual prompt exatamente está pendente, ver [decisoes.md](decisoes.md));
  - fine-tuning com LoRA do artigo: valores reportados na Tabela 4, sem reprodução;
  - nosso LoRA e nosso ajuste do modelo inteiro (D17), avaliados no MCR-Bench inteiro (E1); o modelo inteiro foi abandonado (D31) e os retreinos da D32 são só com LoRA;
  - "sempre só áudio" (λ = 1 em todas as amostras);
  - oráculo com o rótulo verdadeiro de conflito (limite superior);
  - opcional: decodificação contrastiva entre áudio real e áudio silenciado, no estilo VCD (Leng et al., 2024).
- Métricas: as do artigo, AUC e F1 do detector, fração de amostras com passagem extra, latência. Intervalos de confiança por bootstrap (1.000 reamostragens) e 3 sementes nos probes.

Limitação conhecida da comparação com o fine-tuning: os números do artigo foram medidos num conjunto de teste que o artigo não descreve; os nossos serão medidos no nosso split de teste de AQA e SER e no VocalSound inteiro. A comparação é indicativa, não pareada.

## 7. Diferencial em relação ao trabalho relacionado

- **Wang et al. (2025), o artigo base:** mostra o viés e a separabilidade (só em VocalSound, só fiel contra adversarial) e testa prompting e fine-tuning. Não usa o sinal interno para corrigir o modelo, e não controla estilo do texto.
- **Cho et al. (2026), *Who Wins the Conflict? Mechanistic Interpretability of Text Bias in Audio LLMs* (arXiv:2606.18924, EMNLP 2026 Main):** propõe back-patching, uma intervenção sem treino que leva ativações de áudio das camadas finais para as iniciais. Avalia Qwen2-Audio-7B-Instruct e Ultravox em conflitos construídos a partir do benchmark ALME com fala sintetizada por TTS. A própria seção de limitações diz que o estudo ficou em fala literal, sem atributos acústicos como emoção e prosódia. Ponto a considerar: a Tabela 12 deles mostra que o back-patching quase não altera o resultado quando áudio e texto concordam (Δ ≈ 0,00). Então o argumento "só intervir no conflito evita dano no caso fiel" precisa ser mostrado empiricamente no nosso cenário, e não assumido. Nosso diferencial: a intervenção é condicionada a um detector, é testada em sons e emoção, e a correção é na saída (escores) em vez de nas ativações.
- **Alain e Bengio (probes lineares), Leng et al. (VCD), Chu et al. (Qwen2-Audio):** base metodológica.

Referências completas em [referencias.bib](referencias.bib).
