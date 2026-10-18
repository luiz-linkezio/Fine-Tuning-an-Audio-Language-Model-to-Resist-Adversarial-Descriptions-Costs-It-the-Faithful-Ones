# AGENTS.md

Contexto para agentes de código (Claude Code, Codex e similares) que trabalham neste repositório.

## Projeto

**Listen When It Matters**: arbitragem condicionada ao conflito para reduzir o viés de texto em modelos de áudio e linguagem. Projeto da disciplina IN1157 (Sistemas Inteligentes Híbridos, CIn/UFPE, 2026.2), dupla Luiz Henrique Brito e José Ronaldo, prazo de cerca de 4 semanas a partir de 2026-09-29.

Artigo base: Wang et al., *When Audio and Text Disagree: Revealing Text Bias in Large Audio-Language Models*, EMNLP 2025 (MCR-Bench). Os LALMs seguem o texto quando ele contradiz o áudio, mas os estados ocultos separam texto fiel de adversarial (Tabela 3 do artigo). Nossa proposta usa esse sinal na inferência: um probe linear estima a probabilidade p de conflito e a regra z = (1 − λ)·z_AT + λ·z_A mistura os escores com áudio e texto e só com áudio. Sem retreinar o modelo.

## Onde está cada coisa

| Documento | Conteúdo |
|---|---|
| `docs/artigo-base.md` | Resumo do artigo com números por tabela e lista de inconsistências internas |
| `docs/dados-mcr-bench.md` | Formato real dos JSONs, estatísticas, problemas nos dados, tokenização das respostas |
| `docs/proposta.md` | Objetivos, hipóteses H1 a H3, método, controles, trabalho relacionado |
| `docs/plano-experimentos.md` | Rodadas R0 a R5, formato dos arquivos, matriz de experimentos, métricas, cronograma |
| `docs/decisoes.md` | Decisões tomadas (D01...) e pendentes (P01...) |
| `docs/resultados-reproducao.md` | Nossos números ao lado dos do artigo (Tabelas 1, 3 e 4, Figuras 4 a 6), bf16 e 4 bits, com intervalos e procedência das rodadas |
| `docs/referencias.bib` | BibTeX conferido |
| `configs/` | `base.yaml` + `local.yaml` (4 bits) + `apuana.yaml` (bf16) |
| `src/lwim/` | Pacote: data, model, inference, probes, arbitration, eval, reporting |

Leia `docs/decisoes.md` antes de mudar qualquer coisa de método.

## Decisões já tomadas (resumo; detalhes em docs/decisoes.md)

- Modelo: Qwen2-Audio-7B-Instruct, revisão HF `0a095220c30b7b31434169c3086508ef3ea5bf0a`.
- Probe: regressão logística por camada, último token do prompt; 0 = fiel, 1 = adversarial ou irrelevante; camada e τ na validação.
- Arbitragem suave (λ = p) e binária (λ = 1[p > τ]); z_A vem da condição neutra.
- **Uma rodada de inferência por condição** salva geração, escores das respostas válidas e estados ocultos de todas as camadas. Todo o resto é offline.
- Divisão por arquivo de áudio 60/20/20; até 1.000 itens de treino de AQA + SER; VocalSound só como teste (tarefa não vista).
- Fine-tuning LoRA: só valores reportados (Tabela 4), sem reproduzir.
- Controles de estilo: probe sem áudio (R3) e troca de áudios em SER e VSC (R4).
- Bootstrap com 1.000 reamostragens pareadas; 3 sementes nos probes.
- Local (RTX 5070, 12 GB, Blackwell): 4 bits, só desenvolvimento. Final: bf16 no Apuana. Plano B: tudo em 4 bits local, declarado como limitação.

## Fatos sobre os dados que evitam erros

- O repositório oficial do MCR-Bench não tem código de avaliação. Os dados vêm de um zip no Google Drive (ver `docs/dados-mcr-bench.md`).
- Os campos `faithful`, `adversarial`, `irrelevant` já contêm o **prompt completo**; `neutral` é só a pergunta. AQA usa `Question:` antes da pergunta; SER e VSC não.
- AQA é 100% sim/não. Os conjuntos de resposta das três tarefas são fechados.
- SER tem 53 arquivos de áudio repetidos, 38 com rótulos diferentes (provável colisão de nomes entre splits test e dev do MELD). Decisão pendente P03.
- Só a palavra de classe da descrição separa fiel de adversarial com 69,8% no SER. Por isso os controles de estilo são obrigatórios.
- No tokenizador do Qwen2-Audio, `Sigh` e `Sneeze` começam pelo mesmo token. Pontuar respostas pela sequência inteira, não pelo primeiro token.
- A configuração de geração padrão do modelo usa amostragem; usamos decodificação gulosa (pendente P04).
- A definição de TIR na Seção 3.3 do artigo não reproduz a Tabela 1. Calcular as duas versões (pendente P01).

## Convenções

- Documentação em português. Código, nomes de arquivos, identificadores e comentários em inglês.
- Nos textos, não usar travessão (caractere U+2014) nem clichês típicos de texto gerado por IA.
- Números do artigo sempre com a tabela ou seção de origem (por exemplo, "Tabela 4").
- Nunca inventar números, versões de biblioteca ou detalhes do artigo. O que não foi confirmado leva `TODO: verificar`.
- Nenhuma versão de dependência foi fixada ainda; fixar só depois de verificar (lock do uv).
- `data/` e `outputs/` ficam fora do git. `splits/` vai para o git.
- Item id: `<task>-<índice no JSON com 4 dígitos>`, por exemplo `AQA-0042`.
- Saídas de rodada em `outputs/runs/<run_id>/<task>/<condition>/{records.jsonl,scores.npy,hidden.npy}` + `manifest.json`.

## Regras de trabalho

- Antes de decisões de arquitetura ou mudanças de escopo, perguntar à dupla.
- Toda decisão nova entra em `docs/decisoes.md` com data e motivo.
- Não se colocar como autor ou coautor de commits, nem adicionar assinaturas de ferramenta em commits ou PRs.

## Comandos

Nenhum script está implementado ainda. Comandos previstos:

```bash
uv sync --extra local --extra dev                          # ambiente local (4 bits)
uv run python scripts/download_mcr_bench.py                # baixa e valida os dados
uv run python scripts/run_inference.py --config configs/local.yaml --round R0 --limit 20
uv run python scripts/train_probes.py --run outputs/runs/<run_id>
uv run python scripts/run_arbitration.py --run outputs/runs/<run_id> --probe outputs/probes/<probe_id>
uv run python scripts/evaluate.py --run outputs/runs/<run_id>
uv run pytest
sbatch cluster/apuana/run_inference.sbatch R1              # supõe SLURM, a confirmar
```

PyTorch precisa ser build CUDA 12.8 ou mais novo para a RTX 5070; o `pyproject.toml` aponta o índice `https://download.pytorch.org/whl/cu128`.

## Status

Semana 1 em andamento. Feito: documentação, estrutura, inspeção dos JSONs do MCR-Bench. Próximo: ambiente, download dos áudios, R0 local, R1.
