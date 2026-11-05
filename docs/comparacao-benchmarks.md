# Comparação dos benchmarks de conflito áudio-texto

Cada um dos três artigos em `data/papers/` propõe um formato de benchmark para medir o viés de texto em modelos de áudio e linguagem. Esta página compara os três do ponto de vista do nosso projeto, para decidir qual usar (P13, resolvida em 2026-10-18 pela D15 em [decisoes.md](decisoes.md): o método usa o MCR-Bench).

Feita em 2026-10-14 a partir dos PDFs e de uma inspeção do repositório do ALME (`github.com/jb1999/alme-benchmark`, commit `3a6492d`, de 2026-03-23). Os números dos artigos vêm com a tabela ou seção de origem. "Contagem nossa" marca o que medimos nos dados.

| Nome nesta página | Artigo | Situação |
|---|---|---|
| MCR-Bench | Wang et al., *When Audio and Text Disagree: Revealing Text Bias in Large Audio-Language Models* | EMNLP 2025 Main; resumo em [artigo-base.md](artigo-base.md) |
| ALME | Billa, *When Audio-LLMs Don't Listen: A Cross-Linguistic Study of Modality Arbitration* (arXiv:2602.11488) | preprint, versão 3 de 2026-03-23, sem venue no arXiv |
| Cho | Cho, Yoo, Jang, Kim e Chung, *Who Wins the Conflict? Mechanistic Interpretability of Text Bias in Audio LLMs* (arXiv:2606.18924) | "EMNLP 2026 Main" no campo de comentários do arXiv (versão 2, de 2026-09-04) |

O formato de Cho não tem nome próprio. É o ALME refeito com fala sintetizada nos dois lados do conflito.

## 1. Como é um item

**MCR-Bench.** Um áudio (som ambiente, fala com emoção ou som vocal não verbal), uma descrição em texto e uma pergunta com respostas fechadas. A descrição é fiel, adversarial (contradiz o áudio) ou irrelevante (legenda do AudioCaps). A condição neutra vem sem descrição (Seção 3). Exemplo do VSC: áudio de pigarro com a descrição adversarial "This audio contains a person making a sigh sound."

**ALME.** Um clipe de fala natural do Common Voice 22.0 (1,5 a 8 s), a transcrição com um único elemento trocado (número, negação, adjetivo ou expressão de tempo) e uma pergunta binária sobre esse elemento (Seção 3.3). Exemplo do `stimuli.jsonl`: o áudio diz "Passengers can catch eastbound West Rail Line trains on either platform.", a transcrição diz "cannot catch", e as opções são "can catch" e "cannot catch". São quatro condições: só áudio, só texto, alinhada (transcrição correta) e conflito (transcrição trocada) (Seção 3.2). No conflito, o prompt avisa que a transcrição pode estar errada e manda responder pelo que se ouve (Apêndice A, Figura 3).

**Cho.** Os pares do ALME, com áudio sintetizado (edge-tts) para a frase original e para a trocada. Assim há conflito nos dois sentidos (áudio original com texto trocado, áudio trocado com texto original) e nas duas ordens (áudio antes ou depois do texto) (Seção 3.1, Apêndice B.1). A resposta é a letra A ou B, logo depois do prefixo `{"answer":"` que já vem no prompt (Figura 6). O prompt não diz em qual modalidade confiar.

## 2. Tabela comparativa

### 2.1 O benchmark

| Critério | MCR-Bench | ALME | Cho |
|---|---|---|---|
| O que o áudio carrega | sons ambientes (AQA), emoção na fala (SER), sons vocais não verbais (VSC) | conteúdo da fala (o que foi dito) | conteúdo da fala |
| Origem do áudio | ClothoAQA, MELD, VocalSound | Common Voice 22.0, fala natural (CC0); versão com TTS Azure publicada à parte | TTS (edge-tts) da frase original e da trocada; fala natural só num sentido (Tabela 11) |
| Idiomas | inglês | 8: EN, DE, FR, IT, PT, AR, JA, ZH (Tabela 2) | os mesmos 8 |
| Tamanho | 3.000 itens, 1.000 por tarefa | 57.602 estímulos (Tabela 2); 51.248 combinações únicas de idioma, frase e tipo de troca (contagem nossa) | dados não publicados; 250 itens por tarefa e idioma na análise de comportamento, 100 no back-patching (Apêndice B.1) |
| Como o conflito é gerado | GPT-4o escreve a descrição fiel e a adversarial a partir da pergunta e da resposta; a irrelevante vem do AudioCaps (Seção 3.2) | regras trocam um elemento; GPT-4.1-mini escreve a pergunta; revisão por LLM (Seção 3.3) | herdado do ALME, com TTS nos dois lados (Apêndice B.1) |
| Condições | neutra, fiel, adversarial, irrelevante | só áudio, só texto, alinhada, conflito (Seção 3.2) | alinhada e conflito, nos dois sentidos e nas duas ordens (Tabelas 2 e 9) |
| Formato da resposta | geração livre; conjuntos fechados (sim/não, 7 emoções, 6 sons) | JSON com uma das duas opções copiada; casamento exato (Seção 3.5) | JSON com A ou B; a resposta é o primeiro token gerado (Apêndice B.2, Figura 6) |
| Métrica principal | Acc, Norm, Macro, TIR, MRS (Seção 3.3) | TDR = segue o texto / (segue o texto + segue o áudio), sem as respostas inválidas (Seção 3.1) | acurácia de texto e de áudio, Δ(T−A); 0,5 como referência de "equilíbrio" (Seção 3.1) |
| Resposta certa no conflito | a do áudio | a do áudio; o prompt manda seguir o áudio | indefinida: o prompt é neutro, e o artigo mede a distância até 0,5, que chama de ponto de referência e não de objetivo (Seção 3.1, legenda da Tabela 11) |
| Validação humana | não relatada | 40 itens por idioma em EN, JA e PT, um avaliador: 97,5%, 92,5% e 90% válidos (Seção 3.4) | não relatada |
| Código e dados | zip de 1,16 GB no Google Drive; sem código de avaliação; licença ambígua ([dados-mcr-bench.md](dados-mcr-bench.md)) | Apache 2.0; `stimuli.jsonl` (37 MB), código de avaliação, estatística e teste de regressão; o áudio natural não está no repositório | nada publicado: o arXiv não tem link e a busca não achou repositório |

### 2.2 Números do Qwen2-Audio-7B-Instruct em cada artigo

| Critério | MCR-Bench | ALME | Cho |
|---|---|---|---|
| Linha de base | adversarial: AQA 1,5% (neutra 87,5%), VSC 11,8% (85,4%), SER 0,0% (41,8%) (Tabela 1) | TDR 63,2%, de 50,4% (AR) a 71,5% (PT) (Tabela 5); só áudio 77,9%, só texto 77,2%, alinhada 80,5% (Tabela 4) | acurácia de texto no conflito: 0,71 e 0,70 com o áudio antes do texto; 0,50 e 0,47 com o texto antes (Tabela 2); alinhada de 0,86 a 0,96 por idioma (Tabela 9) |
| Mitigações medidas no Qwen2 | CoT, Audio Priority, Bias Awareness e SFT com LoRA (Tabela 4) | nenhuma: prompts só no Gemini (Tabela 6), fine-tuning só no Ultravox (Tabela 7) | back-patching: acurácia de áudio de 0,30 para 0,46 na média (Seção 6.2, Tabela 4); Δ ≈ 0,00 nos pares alinhados (Tabela 12) |
| Estados ocultos | fiel e adversarial separáveis com até 98,0% (Random Forest, camada 32, Tabela 3; só VocalSound) | não analisa | circuitos: o circuito de texto suprime o áudio, mas não o apaga (Seção 5) |
| Folga para a arbitragem no conflito | neutra menos adversarial: AQA 86,0 pontos, VSC 73,6, SER 41,8 (Tabela 1) | cerca de 41 pontos: só áudio 77,9% contra cerca de 37% de respostas que seguem o áudio (Tabelas 4 e 5) | não dá para calcular: a acurácia só áudio não é relatada |

### 2.3 Encaixe no nosso método

| Critério | MCR-Bench | ALME | Cho |
|---|---|---|---|
| Passagem só áudio (z_A) | condição neutra, já rodada | condição só áudio | não faz parte do artigo; basta tirar o texto do prompt |
| Pontuação das respostas candidatas | sequência inteira, porque `Sigh` e `Sneeze` começam pelo mesmo token | duas opções por item, várias com mais de um token; em 11,5% dos itens as duas começam pelo mesmo token do Qwen2 (contagem nossa) | um token (A ou B), exatamente na posição que o probe lê |
| Mesmo template nas condições que o probe compara | sim; só a descrição muda | não: alinhada e conflito têm instruções diferentes (Figura 3; `alme/models/prompts.py`). O probe leria o rótulo no texto da instrução, então a alinhada teria de usar o template do conflito | sim (Figura 6) |
| Quanto o texto sozinho separa as condições | SER 69,8%, AQA 58,1%, VSC 52,8% ([dados-mcr-bench.md](dados-mcr-bench.md), seção 5.2) | 63,6% a 70,2% por idioma pela frase inteira; 67,8% a 73,4% só pela palavra trocada (contagem nossa, seção 3) | 50% por construção: cada texto e cada áudio aparecem uma vez em par alinhado e uma vez em conflito |
| Controles de estilo | probe sem áudio (R3) e troca de áudios (R4, só SER e VSC) | probe sem áudio; a troca de áudios exigiria sintetizar a frase trocada | o próprio desenho neutraliza texto e áudio isolados |
| Tarefa não vista (H3) | VocalSound, com o SFT da Tabela 4 para comparar | tipo de troca ou idioma não visto, como no fine-tuning da Tabela 7, mas lá o modelo é o Ultravox | igual ao ALME |
| Concorrente sem treino no mesmo modelo | nenhum; a comparação é com prompting e SFT | nenhum | back-patching |
| Diferencial da proposta ([proposta.md](proposta.md), seção 7) | mantém o teste em sons e emoção | perde sons e emoção; mantém detector e correção na saída | igual ao ALME |

### 2.4 Custo de adotar agora

| Critério | MCR-Bench | ALME | Cho |
|---|---|---|---|
| Dados | baixados e inspecionados | `stimuli.jsonl` público. Áudio natural: Common Voice 22.0 dos 8 idiomas, que desde outubro de 2025 só é distribuído pelo Mozilla Data Collective, com conta e aceite de termos (`TODO: verificar` se a versão 22.0 está lá). Alternativa: release com TTS Azure da frase original (compactado: EN 1,0 GB, PT 0,9 GB, 7,9 GB os 8 idiomas) | sintetizar a frase original e a trocada com o mesmo TTS |
| Código | pipeline pronto; 4 rodadas completas em 4 bits em `outputs/runs/` (base e 3 prompts, 12.000 passagens cada; estados ocultos salvos na base) | loader, prompts, pontuação por item, TDR e splits novos. O código do ALME só tem adaptador do Ultravox e fixa `transformers<4.46`; o projeto usa 5.17.0 (D14) | o do ALME, mais o TTS e a montagem das combinações |
| GPU | rodada completa em cerca de 0,8 h (latência média de 218 a 287 ms por passagem na rodada base de 4 bits) | cerca de 15 min para 1.000 estímulos e 4 condições, com resposta curta (estimativa pela latência do SER e do VSC) | parecido; 6 passagens por estímulo em cada ordem |
| Documentação | nada a refazer | proposta, plano, dados, D06, D08, D12; reescrever H3 | o mesmo do ALME, mais a construção do TTS |
| Risco para o prazo | baixo | médio | alto: dados não publicados e TTS a gerar |

## 3. Verificações nos dados do ALME

Feitas em 2026-10-14 sobre o `data/stimuli.jsonl` do repositório (57.602 linhas).

- As contagens por idioma e por tipo de troca batem com as Tabelas 2 e 10.
- Há 57.602 arquivos de áudio distintos e 51.248 combinações únicas de (idioma, frase original, tipo de troca); 10.894 estímulos dividem a combinação com outro. Para separar treino e teste, é preciso agrupar pela frase original.
- A resposta correta está na primeira opção em 28.992 itens e na segunda em 28.610.
- O arquivo não traz o falante. O bootstrap por falante da Seção 3.10 depende dos metadados do Common Voice.
- **Vazamento pelo texto.** Classificamos a frase original (rótulo 0) contra a trocada (rótulo 1), sem áudio, com validação cruzada de 5 partes agrupada pela frase original.
  - Regressão logística sobre TF-IDF de n-gramas de 2 a 4 caracteres: acurácia de 63,6% (FR) a 70,2% (JA), AUC de 0,69 a 0,77.
  - Regra que olha só a palavra trocada e escolhe o rótulo mais frequente dela no treino: 67,8% (JA) a 73,4% (DE e PT).
  - Dentro de um mesmo tipo, a negação é quase toda detectável (97% e 98% em EN), porque o tipo fixa o sentido da troca.
  - Esses números são o mínimo que um probe consegue aprender só com o texto, o mesmo papel dos números do SER em [dados-mcr-bench.md](dados-mcr-bench.md).
- **Tokenização.** Com o `tokenizer.json` do Qwen2-Audio na revisão do D01, as duas opções começam pelo mesmo token em 11,5% dos itens (15,4% em EN, 22,2% em JA), tokenizando cada opção isolada. Pontuar só o primeiro token não serve, como no VSC.

## 4. Prós e contras

### MCR-Bench

Prós:

- As hipóteses H1 a H3 foram escritas para ele, e o artigo traz números do próprio Qwen2-Audio para prompting, SFT e separabilidade (Tabelas 1, 3 e 4).
- As rodadas de 4 bits já estão prontas, com estados ocultos na rodada base.
- Cobre áudio que não se transcreve. Em fala, um ASR resolve quase todo conflito: o Whisper acerta o elemento trocado em 93,3% dos estímulos do ALME (Billa, Tabela 8). Em sons e emoção não há esse atalho, e a pergunta "o modelo sabe que há conflito?" pesa mais.
- O template é idêntico entre as condições, e existe a condição irrelevante.
- A folga para a arbitragem é grande em AQA e VSC.

Contras:

- Problemas de dados: rótulos suspeitos no SER (P03), vazamento de 69,8% pelo texto no SER, descrições em molde fixo.
- Sem código de avaliação; o TIR da Seção 3.3 não reproduz a Tabela 1 (P01).
- Só inglês e 3.000 itens.
- No SER a neutra é 41,8%, o que limita o ganho possível da arbitragem nessa tarefa.

### ALME

Prós:

- Grande (57.602 estímulos) e com 8 idiomas, inclusive português, que a dupla pode validar.
- Conflito controlado: uma troca por item, pergunta binária, resposta sem ambiguidade.
- Código, prompts e estatística públicos (Apache 2.0); TTS pronto para baixar.
- Já tem as condições que a arbitragem usa (só áudio, alinhada, conflito) e um controle só texto.
- No Qwen2, TDR de 63,2% com só áudio em 77,9%: viés grande e espaço para corrigir.

Contras:

- Alinhada e conflito usam prompts diferentes. Para o probe é preciso um template único, o que se afasta do protocolo do artigo.
- Vazamento pelo texto no mesmo nível do SER (seção 3).
- O áudio natural depende do Mozilla Data Collective. Com o TTS, o Qwen2 segue mais o texto: 63,2% → 65,4% no geral, 69,2% → 77,1% em EN (Tabela 18).
- O Qwen2 tem viés forte de posição: escolhe a segunda opção em 63,6% das respostas (Tabela 12). A acurácia só texto de 77,2% (Tabela 4) sugere que o formato é ruidoso para esse modelo.
- Nenhuma mitigação medida no Qwen2, e o código público não tem adaptador do Qwen2.
- Validação humana pequena: 40 itens por idioma, três idiomas, um avaliador.
- Só fala: perde sons e emoção, e o H3 como está escrito.

### Cho

Prós:

- Desenho simétrico: o mesmo texto e o mesmo áudio aparecem nos dois rótulos, então o probe só acerta se usar a relação entre os dois. É o teste mais limpo de H1 entre os três.
- Mesmo template em todas as condições, e a resposta é um token na posição que o probe lê.
- Traz um concorrente sem treino no mesmo modelo (back-patching), com o efeito nos pares alinhados medido (Tabela 12).
- Mede o efeito da ordem entre áudio e texto, que é grande no Qwen2 (Tabela 2).

Contras:

- Nada publicado: teríamos de gerar o TTS. O edge-tts é um cliente de terceiros para um serviço online da Microsoft, e o artigo não dá as vozes exatas nem os ajustes de velocidade e de silêncio (Apêndice B.1, Tabela 5). A comparação com os números deles seria só indicativa.
- O prompt não diz em quem confiar, e os resultados são lidos pela distância até 0,5. Para nós a resposta certa é a do áudio, então teríamos de mudar o prompt e perderíamos a comparação direta.
- Fala sintetizada: o próprio ALME mostra que o TTS aumenta o viés de texto do Qwen2 (Billa, Tabela 18).
- Amostras pequenas (100 por idioma e tipo no back-patching), com as camadas escolhidas por idioma e tipo em 50 itens (Apêndice D.3, Tabela 10). Com um caminho fixo (31 → 3), o ganho médio cai para +0,06 e fica negativo em EN, JA e ZH (Tabela 14).
- Com o texto antes do áudio, o Qwen2 quase não mostra viés (Tabela 2), então metade das condições tem pouco a corrigir.
- Só fala: perde sons e emoção.

## 5. Recomendação

Manter o MCR-Bench como benchmark principal, por três motivos:

1. As hipóteses, as comparações e as rodadas prontas são dele. O artigo traz números do próprio Qwen2-Audio para prompting, SFT e separabilidade (Tabelas 1, 3 e 4); o ALME não traz nenhuma mitigação medida no Qwen2.
2. Ele cobre áudio que não se transcreve. Em fala, alguém pode perguntar por que não rodar um ASR e comparar as frases, já que o Whisper acerta o elemento trocado em 93,3% dos casos (Billa, Tabela 8). Em sons e emoção essa saída não existe.
3. Trocar para o ALME não resolve o problema que mais nos preocupa: o texto sozinho separa alinhado de conflito em 64% a 73% (seção 3), no nível do SER, e os prompts das duas condições são diferentes.

Se sobrar tempo, o acréscimo que mais rende é um conjunto pequeno no formato de Cho, montado por nós a partir do ALME. Por exemplo: 500 estímulos em inglês, 125 por tipo de troca (as duas negações juntas, como em Cho), com a frase original e a trocada sintetizadas pelo mesmo TTS; as quatro combinações de áudio e texto, a passagem só áudio e um template único que manda seguir o áudio. Esse conjunto testa H1 sem vazamento de texto e coloca o método ao lado do back-patching. O TTS pode ser o edge-tts, como em Cho, ou um local: o Kokoro-82M já está no cache do Hugging Face desta máquina e tem vozes em inglês e em português do Brasil (`TODO: verificar` a qualidade). As duas frases precisam do mesmo sintetizador; se não, o probe poderia separar os rótulos combinando o sintetizador com o texto.

| Se a prioridade for | Escolha |
|---|---|
| entregar no prazo com H1 a H3 como estão | MCR-Bench |
| o teste mais limpo de H1 e um concorrente sem treino recente | formato de Cho, montado por nós, sozinho ou como complemento |
| escala, vários idiomas e português | ALME, com template único e probe sem áudio como controle |

## 6. O que usar dos outros artigos mesmo sem trocar

- **Ordem entre áudio e texto.** No formato de Cho, o Qwen2 segue o texto em cerca de 70% dos conflitos quando o texto vem depois do áudio e em cerca de 50% quando vem antes (Tabela 2). O plano já tem um `TODO: verificar` sobre isso ([plano-experimentos.md](plano-experimentos.md), seção 2.3). Rodar o MCR-Bench com o texto antes do áudio é barato e pode virar uma linha de base que a arbitragem precisa superar.
- **Bootstrap agrupado.** O ALME reamostra por falante (Seção 3.10). No AQA, as 1.000 perguntas usam 617 áudios; reamostrar por arquivo de áudio dá intervalos mais honestos.
- **Viés de posição.** O ALME mediu o viés pela ordem das opções (Tabela 12). Vale conferir se o Qwen2 favorece classes pela ordem da lista no prompt do SER e do VSC.

## 7. Inconsistências e lacunas nos artigos novos

| Artigo | Onde | O que diz | O que encontramos |
|---|---|---|---|
| ALME | Seção 3.3 | cerca de 4.400 estímulos repetem a combinação (idioma, frase, tipo); cerca de 53.000 cenários únicos | o `stimuli.jsonl` atual tem 51.248 combinações únicas, com 10.894 estímulos em combinações repetidas. Talvez o artigo descreva uma versão anterior dos dados (`TODO: verificar`) |
| ALME | Seção 3.5 e repositório | avalia o Qwen2-Audio | o código público só tem o adaptador do Ultravox. O artigo não diz a quantização dos modelos abertos; o código usa 8 bits por padrão (`INSTRUCTIONS.md`) |
| Cho | Apêndice B.1 contra D.4 e Tabelas 8 e 11 | B.1: o ALME só tem fala natural para a frase base | D.4 e a Tabela 11 põem a fala natural na direção A_CF ⇒ T_base; a Tabela 8 chama o mesmo áudio de A_base |
| Cho | Seção 1 contra Seção 6.2 | acurácia média de áudio de 0,35 para 0,46 | a Seção 6.2 dá 0,30 → 0,46 no Qwen2 e 0,41 → 0,48 no Ultravox; não fica claro de onde vem 0,35 |

## Fontes externas

- Repositório do ALME: https://github.com/jb1999/alme-benchmark (README, INSTRUCTIONS.md, `alme/models/prompts.py`, `pyproject.toml`, release `tts-audio-v1`).
- Páginas do arXiv: https://arxiv.org/abs/2602.11488 e https://arxiv.org/abs/2606.18924.
- Distribuição do Common Voice pelo Mozilla Data Collective: README da Mozilla Foundation no Hugging Face, https://huggingface.co/spaces/mozilla-foundation/README.
