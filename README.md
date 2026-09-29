# Listen When It Matters

**Arbitragem condicionada ao conflito para reduzir o viés de texto em modelos de áudio e linguagem**

Projeto de pesquisa da disciplina IN1157 Sistemas Inteligentes Híbridos (CIn/UFPE, 2026.2).
Dupla: Luiz Henrique Brito e José Ronaldo.

## Problema

Modelos de áudio e linguagem (LALMs) seguem o texto quando ele contradiz o áudio. No MCR-Bench, o Qwen2-Audio-Instruct acerta 87,5% das perguntas sobre sons ouvindo só o áudio e 1,5% quando o prompt traz uma descrição que contradiz o áudio (Wang et al., 2025, Tabela 1). O mesmo artigo mostra que classificadores treinados nos estados ocultos do modelo separam textos fiéis de adversariais com até 98,0% de acurácia (Tabela 3): o modelo percebe o conflito internamente, mas a resposta não reflete isso.

## Ideia

Usar esse sinal interno para corrigir o modelo na inferência, sem retreiná-lo. O sistema é híbrido:

1. **LALM** (Qwen2-Audio-7B-Instruct), sem alterar pesos;
2. **detector** linear (regressão logística) sobre o estado oculto do último token, que estima a probabilidade p de conflito entre áudio e texto;
3. **regra de arbitragem** explícita: z = (1 − λ)·z_AT + λ·z_A, em que z_AT são os escores das respostas com áudio e texto, z_A os escores só com áudio, e λ = p (versão suave) ou λ = 1 quando p > τ (versão binária). A passagem só com áudio roda apenas quando o detector acusa conflito.

## Hipóteses

- **H1.** O conflito é detectável linearmente nos estados ocultos das três tarefas, e o sinal se mantém em controles de estilo (probe sem áudio, troca de áudios).
- **H2.** A arbitragem eleva a acurácia adversarial e a macro acima de prompting e fine-tuning, sem a queda na condição fiel que o fine-tuning teve.
- **H3.** Com o detector treinado em AQA e SER, o método generaliza para VocalSound melhor que o fine-tuning do artigo (17,7% no adversarial, Tabela 4).

Detalhes em [docs/proposta.md](docs/proposta.md).

## Organização do repositório

```
.
├── README.md                 este arquivo
├── CLAUDE.md                 contexto para sessões do Claude Code
├── pyproject.toml            dependências (sem versões fixadas por enquanto)
├── configs/                  base.yaml + sobrescritas para local (4 bits) e Apuana (bf16)
├── docs/
│   ├── artigo-base.md        resumo do artigo base, com tabelas e inconsistências
│   ├── dados-mcr-bench.md    formato real dos dados e problemas encontrados
│   ├── proposta.md           objetivos, hipóteses, método e controles
│   ├── plano-experimentos.md rodadas, formato dos arquivos, matriz, métricas, cronograma
│   ├── decisoes.md           decisões tomadas e pendentes
│   └── referencias.bib
├── src/lwim/                 pacote Python
│   ├── data/                 MCR-Bench, splits por áudio, troca de áudios, checagem do MELD
│   ├── model/                carregamento do modelo, prompts, conjuntos de resposta
│   ├── inference/            rodada única com geração, escores e estados ocultos
│   ├── probes/               probes por camada e controles de estilo
│   ├── arbitration/          regra de arbitragem, só áudio, oráculo
│   ├── eval/                 extração de resposta, métricas, bootstrap
│   └── reporting/            tabelas e figuras
├── scripts/                  pontos de entrada (download, inferência, probes, arbitragem, avaliação, relatório)
├── cluster/apuana/           preparo do ambiente e job de inferência no cluster
├── tests/
├── splits/                   splits por áudio (versionados)
├── notebooks/
├── reports/                  figuras e tabelas finais
├── data/                     dados brutos (fora do git)
└── outputs/                  saídas das rodadas (fora do git)
```

## Status

- [x] Documentação inicial e estrutura do repositório (2026-09-29)
- [x] Inspeção do formato real do MCR-Bench ([docs/dados-mcr-bench.md](docs/dados-mcr-bench.md))
- [ ] Ambiente local e no Apuana
- [ ] Download dos áudios e validação
- [ ] Reprodução da linha de base (semana 1)
- [ ] Probes e controles (semana 2)
- [ ] Arbitragem e VocalSound (semana 3)
- [ ] Intervalos de confiança, figuras e relatório (semana 4)

Os módulos em `src/lwim/` ainda só têm docstrings descrevendo o papel de cada um.

## Uso (previsto)

```bash
uv sync --extra local --extra dev      # ambiente local com 4 bits
uv run python scripts/download_mcr_bench.py
uv run python scripts/run_inference.py --config configs/local.yaml --round R0 --limit 20
```

Os scripts ainda não estão implementados.

## Referências principais

- Wang, C., Deng, G., Yang, X., Qiu, H., Zhang, T. *When Audio and Text Disagree: Revealing Text Bias in Large Audio-Language Models*. EMNLP 2025, pp. 4878-4888. https://aclanthology.org/2025.emnlp-main.246/ · Benchmark: https://github.com/WangCheng0116/MCR-BENCH
- Cho, H., Yoo, S., Jang, J., Kim, C., Chung, J. S. *Who Wins the Conflict? Mechanistic Interpretability of Text Bias in Audio LLMs*. arXiv:2606.18924, 2026.
- Chu, Y. et al. *Qwen2-Audio Technical Report*. arXiv:2407.10759, 2024.
- Alain, G., Bengio, Y. *Understanding intermediate layers using linear classifier probes*. arXiv:1610.01644.
- Leng, S. et al. *Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding*. CVPR 2024.

BibTeX em [docs/referencias.bib](docs/referencias.bib).

## Licença

Código sob licença MIT (ver `LICENSE`). Os dados do MCR-Bench não são redistribuídos aqui; a licença deles está em verificação (ver [docs/dados-mcr-bench.md](docs/dados-mcr-bench.md)).
