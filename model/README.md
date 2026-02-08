# Model Export

Exports GPT-2 Small to ONNX with all hidden states and attention weights for browser visualization.

## Setup

```bash
cd model
uv sync
```

## Export

```bash
uv run python export_gpt2.py
```

This creates:
- `../public/models/gpt2-small.onnx` — ONNX model (~500MB)
- `../public/models/tokenizer.json` — BPE vocabulary + merges

The ONNX model includes 26 outputs:
- `logits` — final prediction logits
- `hidden_state_0` through `hidden_state_12` — embeddings at each layer
- `attention_0` through `attention_11` — attention weights at each layer
