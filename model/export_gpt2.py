"""Export GPT-2 or DistilGPT-2 to ONNX with all hidden states and attention weights.

Usage:
  uv run python export_gpt2.py              # GPT-2 Small (12 layers, ~623MB)
  uv run python export_gpt2.py distilgpt2 # DistilGPT-2 (6 layers, ~310MB)
"""

import argparse
import json
import os
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from optimum.exporters.onnx import export
from optimum.exporters.onnx.config import TextDecoderOnnxConfig
from optimum.utils import NormalizedTextConfig
from transformers import AutoConfig, GPT2LMHeadModel, GPT2Tokenizer

# Model presets: (hf_id, output_stem)
MODELS = {
    "gpt2": ("gpt2", "gpt2-small"),
    "distilgpt2": ("distilbert/distilgpt2", "distilgpt2"),
}


class GPT2FullOutputOnnxConfig(TextDecoderOnnxConfig):
    """Custom ONNX config that includes hidden states and attentions."""

    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig

    @property
    def outputs(self) -> dict:
        config = getattr(self, "_config", None) or getattr(self, "config", None)
        n_layer = getattr(config, "n_layer", 12) if config else 12
        common = OrderedDict({"logits": {0: "batch", 1: "sequence"}})
        for i in range(n_layer + 1):
            common[f"hidden_state_{i}"] = {0: "batch", 1: "sequence"}
        for i in range(n_layer):
            common[f"attention_{i}"] = {0: "batch", 2: "sequence", 3: "sequence"}
        return common

    def generate_dummy_inputs(self, framework="pt", **kwargs):
        return super().generate_dummy_inputs(framework=framework, **kwargs)


class GPT2FullOutputModel(GPT2LMHeadModel):
    """Wrapper that returns hidden states and attentions alongside logits."""

    def forward(self, input_ids, attention_mask=None, **kwargs):
        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            output_attentions=True,
        )
        result = {"logits": outputs.logits}
        for i, hs in enumerate(outputs.hidden_states):
            result[f"hidden_state_{i}"] = hs
        for i, attn in enumerate(outputs.attentions):
            result[f"attention_{i}"] = attn
        return result


def main():
    parser = argparse.ArgumentParser(description="Export GPT-2 or DistilGPT-2 to ONNX")
    parser.add_argument(
        "model",
        nargs="?",
        default="gpt2",
        choices=list(MODELS),
        help="Model to export: gpt2 (12L) or distilgpt2 (6L, smaller)",
    )
    args = parser.parse_args()
    hf_id, stem = MODELS[args.model]

    out_dir = Path(__file__).parent.parent / "public" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {hf_id}...")
    tokenizer = GPT2Tokenizer.from_pretrained(hf_id)
    config = AutoConfig.from_pretrained(hf_id)
    model = GPT2FullOutputModel.from_pretrained(
        hf_id, config=config, attn_implementation="eager"
    )
    model.eval()

    n_layer = config.n_layer
    n_embd = config.n_embd
    n_head = config.n_head
    print(f"Architecture: {n_layer} layers, {n_embd}d, {n_head} heads")

    onnx_config = GPT2FullOutputOnnxConfig(
        config=model.config,
        task="text-generation",
    )

    onnx_path = out_dir / f"{stem}.onnx"
    print(f"Exporting to {onnx_path}...")

    # Export using Optimum's export function
    export(
        model=model,
        config=onnx_config,
        output=onnx_path,
        opset=14,
    )

    # Merge external data if present
    data_path = Path(str(onnx_path) + "_data")
    data_path2 = Path(str(onnx_path) + ".data")
    for dp in [data_path, data_path2]:
        if dp.exists():
            import onnx

            print("Merging external data...")
            m = onnx.load(str(onnx_path), load_external_data=True)
            onnx.save_model(m, str(onnx_path), save_as_external_data=False)
            dp.unlink()
            break

    size_mb = os.path.getsize(onnx_path) / 1e6
    print(f"ONNX model: {size_mb:.1f} MB")

    # Inspect outputs
    import onnx

    model_onnx = onnx.load(str(onnx_path), load_external_data=False)
    output_names = [o.name for o in model_onnx.graph.output]
    input_names = [i.name for i in model_onnx.graph.input]
    print(f"Inputs: {input_names}")
    print(f"Outputs ({len(output_names)}): {output_names[:5]}... ")

    # Export tokenizer
    export_tokenizer(tokenizer, out_dir)

    # Save manifest (per-model so frontend can pick correct one)
    manifest = {
        "model": stem,
        "input_names": input_names,
        "output_names": output_names,
        "num_layers": n_layer,
        "hidden_dim": n_embd,
        "num_heads": n_head,
        "has_attentions": any("attention" in n for n in output_names),
        "has_hidden_states": any("hidden_state" in n for n in output_names),
    }
    manifest_path = out_dir / f"manifest_{stem}.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest: {manifest_path}")

    # Verify
    verify(onnx_path, tokenizer, input_names, output_names)


def export_tokenizer(tokenizer, out_dir):
    print("\nExporting tokenizer...")
    tmp = tempfile.mkdtemp()
    tokenizer.save_pretrained(tmp)

    vocab = tokenizer.get_vocab()
    merges = []
    merges_path = Path(tmp) / "merges.txt"
    if merges_path.exists():
        with open(merges_path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("#") or not line:
                    continue
                merges.append(line)

    with open(out_dir / "tokenizer.json", "w") as f:
        json.dump({"vocab": vocab, "merges": merges}, f)
    print(f"Tokenizer: {len(vocab)} vocab, {len(merges)} merges")


def verify(onnx_path, tokenizer, input_names, output_names):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path))
    text = "The bank by the river"
    ids = tokenizer.encode(text)
    seq_len = len(ids)

    feeds = {}
    for inp in sess.get_inputs():
        if "input_ids" in inp.name:
            feeds[inp.name] = np.array([ids], dtype=np.int64)
        else:
            feeds[inp.name] = np.ones((1, seq_len), dtype=np.int64)

    print(f"\nVerifying: '{text}' ({seq_len} tokens)")
    results = sess.run(None, feeds)

    for name, val in zip(output_names, results):
        print(f"  {name}: {val.shape}")

    print("\nDone!")


if __name__ == "__main__":
    main()
