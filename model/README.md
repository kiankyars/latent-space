# Model Export

Exports GPT-2 or **DistilGPT-2** to ONNX with all hidden states and attention weights for browser visualization. The app loads DistilGPT-2 first (smaller) if present, then falls back to GPT-2 Small.

## Setup

```bash
cd model
uv sync
```

## Export

**GPT-2 Small** (12 layers, ~623MB):

```bash
uv run python export_gpt2.py gpt2
```

**DistilGPT-2** (6 layers, ~310MB — recommended for faster load):

```bash
uv run python export_gpt2.py distilgpt2
```

Default with no argument is `gpt2`. Outputs:
- `../public/models/gpt2-small.onnx` or `distilgpt2.onnx`
- `../public/models/tokenizer.json` — BPE vocabulary + merges (shared)
- `../public/models/manifest_<stem>.json` — layer count and output names

The ONNX model includes:
- `logits` — final prediction logits
- `hidden_state_0` … `hidden_state_N` — embeddings at each layer (N = 12 or 6)
- `attention_0` … `attention_{N-1}` — attention weights per layer
