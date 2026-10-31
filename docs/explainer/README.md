# Onde o texto vence

Página visual que explica a investigação de interpretabilidade: por que o Qwen2-Audio segue a descrição escrita em vez do áudio (logit lens, probes, atenção por cabeça e o teste de bloqueio de atenção).

- Publicada em: https://claude.ai/artifact/JYopidYwQFBwR5qKaBw82S (privada; compartilhar pelo menu Share da página)
- `template.html`: a página, com um marcador onde entram os dados
- `attention_data.json`: atenção da última posição por trecho do prompt e por cabeça, tirada de `outputs/interpretability/attention_4bit-audio-bf16_n10.pt` (seção 5 de `notebooks/interpretability.ipynb`)
- `build.py`: junta os dois e gera `page.html` (o que se publica) e `index.html` (para abrir no navegador)

Os números do logit lens, dos probes, do bloqueio (AQA, 1.000 itens) e do LoRA estão escritos no próprio `template.html`. Fontes: `notebooks/interpretability.ipynb`, `scripts/summarize_knockout.py` sobre `outputs/interpretability/knockout_4bit-audio-bf16.jsonl`, e o adaptador `outputs/ft/lora_r16_lr1e-4/final`.
