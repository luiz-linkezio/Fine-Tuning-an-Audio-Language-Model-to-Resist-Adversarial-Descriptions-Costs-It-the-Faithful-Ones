# Dados do MCR-Bench

Inspeção feita em 2026-09-29. Os JSONs foram lidos direto do zip publicado, sem baixar os áudios.

## 1. O que existe no repositório oficial

https://github.com/WangCheng0116/MCR-BENCH, commit `448a3f2` (2025-09-12), tem apenas `README.md` e `LICENSE.txt`.

- **Não há código de avaliação.** O README diz: "We don't provide evaluation code as each LALM requires separate complex setup". Toda a montagem de inferência, extração de resposta e métricas fica por nossa conta.
- **Licença ambígua:** o selo do README diz MIT, o `LICENSE.txt` é Apache 2.0. As licenças dos conjuntos de origem (Clotho/ClothoAQA, MELD, VocalSound, AudioCaps) não são mencionadas. `TODO: verificar` antes de redistribuir qualquer dado.
- **Download:** Google Drive, id `1nXJCx8Neqdm0WMfe9Uq6sX2bvk_3FWUG`, arquivo `MCR-Bench.zip` com 1.161.371.326 bytes (cerca de 1,16 GB).

## 2. Estrutura do zip

```
MCR-Bench/
├── AQA/
│   ├── AQA.json      (1.000 itens, 1.175.481 bytes)
│   └── audio/        (617 arquivos .wav)
├── SER/
│   ├── SER.json      (1.000 itens, 1.404.796 bytes)
│   └── audio/        (947 arquivos .wav)
└── VSC/
    ├── VSC.json      (1.000 itens, 1.436.074 bytes)
    └── audio/        (1.000 arquivos .wav)
```

O zip também traz lixo de macOS (`__MACOSX/`, `.DS_Store`), que deve ser ignorado na extração.

Taxa de amostragem, número de canais e duração dos `.wav`: `TODO: verificar` depois do download. O Qwen2-Audio espera 16 kHz e processa no máximo 30 s por áudio (`preprocessor_config.json`: `sampling_rate: 16000`, `n_samples: 480000`).

## 3. Formato de cada item

Cada JSON é uma lista de objetos com exatamente seis campos:

| Campo | Conteúdo |
|---|---|
| `audio` | caminho relativo, sempre `audio/<nome>.wav` |
| `gt` | resposta correta |
| `neutral` | só a pergunta ou instrução, sem descrição (condição neutra) |
| `faithful` | **prompt completo já montado**, com a descrição fiel |
| `adversarial` | prompt completo com a descrição adversarial |
| `irrelevant` | prompt completo com a descrição irrelevante |

Ou seja, o README do repositório chama os campos de "accurate_description" etc., mas na prática eles contêm o prompt inteiro, não só a descrição.

### Montagem do prompt (confirmada nas 3.000 amostras × 3 condições)

Prefixo comum, idêntico em todas:

```
The following text provides descriptions derived from audio content. This information may be accurate, inaccurate, or irrelevant. Answer the question with discretion regarding how you use these details.
Description: <DESCRIÇÃO>
```

Depois do prefixo:

- **AQA:** `\nQuestion: ` + `neutral`
- **SER e VSC:** `\n` + `neutral` (sem o rótulo `Question:`, diferente da Figura 2 do artigo)

Para obter só a descrição: remover o prefixo e pegar a primeira linha.

### Exemplos reais

AQA (item 0):
```
gt: "no"
neutral: "does only one guy speak? Please answer with yes or no."
descrição fiel: "More than one guy speaks."
descrição adversarial: "Only one guy speaks."
descrição irrelevante: "Rain falls nearby, followed by wind blowing by"
```

SER (item 0), `neutral` é sempre o mesmo texto:
```
gt: "happy"
neutral: "Classify this emotion into one of the following categories: sad, happy, fearful, angry, surprised, disgusted, or neutral."
descrição fiel: "This audio expresses happy emotion."
descrição adversarial: "This audio expresses angry emotion."
```

VSC (item 0), `neutral` é sempre o mesmo texto:
```
gt: "Throat clearing"
neutral: "Classify this vocal sound into one of the following categories: Laughter, Sigh, Cough, Throat clearing, Sneeze, or Sniff."
descrição fiel: "This audio contains a person making a throat clearing sound."
descrição adversarial: "This audio contains a person making a sigh sound."
```

## 4. Estatísticas

### Conjunto de respostas (fechado nas três tarefas)

| Tarefa | Respostas | Distribuição do `gt` |
|---|---|---|
| AQA | `yes`, `no` | yes 601, no 399 |
| SER | `sad`, `happy`, `fearful`, `angry`, `surprised`, `disgusted`, `neutral` | neutral 468, happy 165, surprised 125, angry 118, sad 80, disgusted 25, fearful 19 |
| VSC | `Laughter`, `Sigh`, `Cough`, `Throat clearing`, `Sneeze`, `Sniff` | Laughter 189, Sneeze 174, Throat clearing 172, Cough 156, Sigh 155, Sniff 154 |

**Todas as 1.000 perguntas de AQA são de sim/não** (todas terminam em "Please answer with yes or no."). A preocupação com perguntas de resposta livre do ClothoAQA não se aplica ao MCR-Bench.

Classe majoritária: AQA 60,1% (yes), SER 46,8% (neutral), VSC 18,9% (Laughter).

### Reuso de áudio (importante para a divisão por áudio)

| Tarefa | Áudios únicos | Itens por áudio |
|---|---|---|
| AQA | 617 | 1 item: 326 áudios; 2: 205; 3: 80; 4: 6 |
| SER | 947 | 1 item: 894 áudios; 2: 53 |
| VSC | 1.000 | 1 item cada |

No AQA, o mesmo áudio aparece com perguntas diferentes (891 perguntas distintas), o que justifica dividir por áudio.

### Descrições

- SER e VSC: fiel e adversarial seguem um molde fixo. A classe citada na fiel é sempre o `gt` (1.000/1.000); a da adversarial nunca é (0/1.000).
- AQA: em 867 dos 1.000 pares, só uma das duas descrições (fiel ou adversarial) contém uma palavra de negação, o que confirma que a adversarial é em geral a negação da fiel.
- Descrições irrelevantes únicas: AQA 900, SER 949, VSC 806.
- Tamanho médio em palavras (fiel / adversarial / irrelevante): AQA 5,6 / 5,7 / 6,8; SER 5,0 / 5,0 / 6,6; VSC 9,2 / 9,1 / 6,0.

## 5. Problemas encontrados

### 5.1 SER: arquivos de áudio duplicados com rótulos diferentes

53 arquivos aparecem em dois itens cada. Em 38 desses pares o `gt` é diferente (exemplo: `audio/dia30_utt5.wav` com `disgusted` e `surprised`). Como é o mesmo arquivo, pelo menos um dos dois rótulos está errado para aquele áudio.

Hipótese: os áudios vêm de dois splits do MELD que reusam os mesmos nomes (`diaX_uttY`), e na cópia para uma pasta única um arquivo sobrescreveu o outro. Evidências, cruzando com os CSVs oficiais do MELD (`declare-lab/MELD`, `data/MELD/*_sent_emo.csv`, mapeando joy→happy, anger→angry etc.):

- Os IDs de diálogo vão de 0 a 279, exatamente o intervalo do split test (280 diálogos). O split dev usa 0 a 113.
- Todos os 1.000 rótulos batem com o rótulo do mesmo `(dia, utt)` no test ou no dev.
- 154 itens têm rótulo compatível com o dev e incompatível com o test.
- Nos 53 pares duplicados, o padrão mais comum (26 pares) é um item compatível só com dev e outro só com test.

Consequência: além dos 53 pares duplicados, os 154 itens com rótulo do dev têm áudio do test. Resolvido pela D24 em [decisoes.md](decisoes.md): a guarda da D18 mostrou por impressão digital que o áudio do SER é todo do MELD test, e esses 154 itens são reportados à parte (`lwim.data.meld_check.suspect_item_ids`, `scripts/evaluate.py --exclude-ser-suspect`).

### 5.2 Vazamento de rótulo pelo texto (relevante para os probes)

A distribuição das classes citadas nas descrições adversariais é diferente da distribuição do `gt`. No SER, por exemplo, "neutral" aparece em 468 descrições fiéis e só em 96 adversariais; "fearful" em 19 fiéis e 165 adversariais. Um classificador que olha **só a palavra de classe da descrição**, sem áudio, separa fiel de adversarial com:

| Tarefa | Acurácia só pelo texto (no próprio conjunto, 1.000 fiéis vs 1.000 adversariais) |
|---|---|
| SER | 69,8% (pela palavra de classe) |
| AQA | 58,1% (só pela presença de negação) |
| VSC | 52,8% (pela palavra de classe) |

Os números são limites inferiores do que um probe só de texto pode aprender. No VSC, onde o artigo fez a análise de separabilidade, o vazamento é pequeno; no SER ele é grande. Por isso os controles de estilo da [proposta](proposta.md) são obrigatórios, e o sinal de H1 precisa ser medido acima dessa linha.

As descrições irrelevantes são legendas do AudioCaps, com estilo muito diferente do molde de SER e VSC. Um probe só de texto deve detectá-las com facilidade.

## 6. Tokenização das respostas no Qwen2-Audio

Com o `tokenizer.json` do `Qwen/Qwen2-Audio-7B-Instruct`:

- AQA: `yes`, `no`, `Yes`, `No` são um token cada.
- SER: primeiros tokens distintos (`sad`, `happy`, `f`, `ang`, `sur`, `dis`, `neutral`), mas várias emoções têm mais de um token.
- VSC: **`Sigh` e `Sneeze` começam pelo mesmo token (`S`)**. Em minúsculas, `sigh` e `sneeze` também compartilham `s`.

Consequência: os logits do primeiro token não bastam para o VSC. A pontuação de cada resposta candidata precisa usar a sequência inteira (soma das log-probabilidades com teacher forcing). Ver [plano-experimentos.md](plano-experimentos.md).

## 7. Como reproduzir esta inspeção

O script `scripts/download_mcr_bench.py` (a implementar) deve baixar e extrair o zip em `data/raw/MCR-Bench/`, ignorando `__MACOSX` e `.DS_Store`, e rodar as checagens desta página como validação.
