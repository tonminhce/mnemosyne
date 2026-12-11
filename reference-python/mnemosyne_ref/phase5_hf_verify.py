#!/usr/bin/env python3
"""Generate deterministic Hugging Face reference activations and greedy tokens for Phase 5 verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HF reference fixture for SmolLM2/Llama/Qwen2")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/SmolLM2-135M-Instruct"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("models/SmolLM2-135M-Instruct/hf_reference.json"),
    )
    parser.add_argument("--prompt", type=str, default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()

    model_dir = args.model_dir.resolve()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=torch.float32,
    )
    model.eval()

    prompt_ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            output_hidden_states=True,
            use_cache=False,
        )
        # hidden_states[0] = embed output; hidden_states[i+1] = layer i output (before final norm on last!)
        hidden_states = outputs.hidden_states
        num_layers = len(model.model.layers)
        sample_indices = sorted(set([0, max(0, num_layers // 2 - 1), num_layers - 1]))
        embed_out = hidden_states[0].squeeze(0).reshape(-1).tolist()

        # In HF LlamaModel, hidden_states[-1] is AFTER model.norm, whereas hidden_states[num_layers]
        #Wait: let's extract exact pre-final-norm last layer output by hooking model.norm or comparing!
        layer_outputs: dict[int, list[float]] = {}
        hooks = []
        for idx in sample_indices:
            def make_hook(layer_idx: int):
                def _hook(_mod, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    layer_outputs[layer_idx] = t.detach().squeeze(0).reshape(-1).tolist()
                return _hook
            hooks.append(model.model.layers[idx].register_forward_hook(make_hook(idx)))

        norm_captured: list[float] = []
        def _norm_hook(_mod, _inp, out):
            norm_captured.extend(out.detach().squeeze(0).reshape(-1).tolist())
        hooks.append(model.model.norm.register_forward_hook(_norm_hook))

        outputs = model(input_ids=input_ids, use_cache=False)
        for h in hooks:
            h.remove()

        prefill_last_logits = outputs.logits[0, -1, :].detach().tolist()

        gen_out = model.generate(
            input_ids=input_ids,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        greedy_ids = gen_out[0, len(prompt_ids):].tolist()
        greedy_text = tokenizer.decode(greedy_ids, skip_special_tokens=True)

    payload = {
        "model_name": str(args.model_dir),
        "prompt": args.prompt,
        "add_special_tokens": False,
        "prompt_ids": prompt_ids,
        "embed_out": embed_out,
        "layer_samples": [
            {"layer_idx": idx, "output": layer_outputs[idx]}
            for idx in sample_indices
        ],
        "final_norm_out": norm_captured,
        "prefill_last_logits": prefill_last_logits,
        "greedy_generated_ids": greedy_ids,
        "greedy_generated_text": greedy_text,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Wrote HF reference fixture to {args.out}")
    print(f"Prompt IDs: {prompt_ids}")
    print(f"Sample layers captured: {sample_indices}")
    print(f"Greedy 16 IDs: {greedy_ids}")
    print(f"Greedy text: {greedy_text!r}")


if __name__ == "__main__":
    main()
