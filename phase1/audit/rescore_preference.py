"""Frozen Qwen3-1.7B, MLX/BF16. Compare identical causal prefix scores at two lengths."""

from pathlib import Path
import json
import mlx.core as mx
import mlx_lm
from tokenizers import Tokenizer
from preference_exposure import ROOT, read, bucket


def score(model, prompt, completion):
    ids = mx.array(prompt + completion)
    h = model.model(ids[None, :-1])[0, len(prompt) - 1 :]
    # Bound vocabulary projection memory and keep log normalization in float32.
    total = []
    for i in range(0, h.shape[0], 256):
        logits = model.model.embed_tokens.as_linear(h[i : i + 256]).astype(mx.float32)
        target = mx.array(completion[i : i + 256])
        lp = logits[mx.arange(len(target)), target] - mx.logsumexp(logits, axis=1)
        total.extend(lp.tolist())
    return total


def main():
    mx.set_cache_limit(1024**3)
    paths = {
        "base": "week12_lora_cpt/50_50_fused",
        "dpo": "week15_dpo/beta_0.3_fused",
        "ipo": "week16_failmode/ipo_0.3_fused",
    }
    tok = Tokenizer.from_file(str(ROOT / "results" / paths["base"] / "tokenizer.json"))
    for arm, folder in paths.items():
        dest = Path(__file__).with_name("length_" + arm + ".json")
        if dest.exists():
            continue
        path = (ROOT / "results" / folder).resolve()
        config = json.loads((path / "config.json").read_text())
        rope = config.get("rope_parameters", config)
        assert rope.get("rope_type", "default") == "default"
        model, _ = mlx_lm.load(
            str(path), model_config={"rope_theta": rope["rope_theta"]}
        )
        assert model.args.tie_word_embeddings
        model.set_dtype(mx.bfloat16)
        model.eval()
        records = []
        for i, r in enumerate(read("holdout")):
            p, a, b = [
                t.ids
                for t in tok.encode_batch(
                    [r[k] for k in ("prompt", "chosen", "rejected")],
                    add_special_tokens=False,
                )
            ]
            x, y = score(model, p, a), score(model, p, b)
            row = dict(index=i, lengths=[len(p), len(a), len(b)])
            for name, k in (("prefix", 2048 - len(p)), ("full", max(len(a), len(b)))):
                u, v = x[:k], y[:k]
                row[name] = dict(
                    bucket=bucket(len(u), len(v)),
                    sum_margin=sum(u) - sum(v),
                    mean_margin=sum(u) / len(u) - sum(v) / len(v),
                )
            records.append(row)
            if (i + 1) % 20 == 0:
                print(arm, i + 1, flush=True)
        with dest.open("x") as out:
            json.dump(records, out, indent=2)
        del model


if __name__ == "__main__":
    main()
