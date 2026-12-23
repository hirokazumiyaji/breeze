"""Estimate optimistic ceilings for Breeze's dense, native Q4_K Muse Metal path."""
import argparse
import json
import math
import statistics
from pathlib import Path

PREFILL_BATCH = 512


def ceilings(config, prompt, bandwidth_gbs, fp32_tflops, generated=1):
    if min(prompt, generated) < 1 or not all(math.isfinite(x) and x > 0 for x in (bandwidth_gbs, fp32_tflops)):
        raise ValueError("expected positive token counts and finite positive peaks")
    h = config["hidden_size"]
    f = config["intermediate_size"]
    q = config["num_attention_heads"] * config["head_dim"]
    kv = config["num_key_value_heads"] * config["head_dim"]
    n = config["num_hidden_layers"]
    sliding = config["layer_types"].count("sliding_attention")
    full = config["layer_types"].count("full_attention")
    if (min(n, h, f, q, kv, config["vocab_size"], config["sliding_window"]) <= 0
            or full + sliding != n or any(d % 256 for d in (h, q, f))):
        raise ValueError("expected Muse layers with Q4_K-aligned projection widths")

    # The input embedding is a row lookup. The three Q-sized projections include the gate.
    body = n * h * (3 * q + 2 * kv + 3 * f)
    head = h * config["vocab_size"]
    body_bytes = body // 256 * 144
    head_bytes = head // 256 * 144
    bandwidth = bandwidth_gbs * 1e9
    compute = fp32_tflops * 1e12

    def seconds(size, flops):
        return max(size / bandwidth, flops / compute)

    def active_positions(t):
        return full * t + sliding * min(t, config["sliding_window"])

    # The next layer and the vocabulary projection depend on completed hidden states.
    last_tail = h * (3 * q + 3 * f)
    last_full = config["layer_types"][-1] == "full_attention"
    prefill_bytes = head_bytes
    prefill_s = seconds(head_bytes, 2 * head)
    prefill_flops = 2 * head
    for start in range(0, prompt, PREFILL_BATCH):
        end = min(start + PREFILL_BATCH, prompt)
        positions = range(start + 1, end + 1)
        pairs = sum(active_positions(t) for t in positions)
        weights = body
        if end < prompt:
            weights -= last_tail
            pairs -= sum(t if last_full else min(t, config["sliding_window"]) for t in positions)
        size = weights // 256 * 144
        work = 2 * weights * (end - start) + 4 * q * pairs
        prefill_bytes += size
        prefill_flops += work
        prefill_s += seconds(size, work)
    ideal = {
        "projection_weights": body + head,
        "decode_weight_bytes": body_bytes + head_bytes,
        "decode_tok_s": 1 / seconds(body_bytes + head_bytes, 2 * (body + head)),
        "prefill_min_weight_bytes": prefill_bytes,
        "prefill_flops": prefill_flops,
        "prefill_tok_s": prompt / prefill_s,
        "prefill_min_s": prefill_s,
    }
    # Prefill already predicts the first output. Assume perfect KV reuse across query heads.
    scan_s = 0.0
    if generated > 1:
        total_kv_bytes = 0
        for t in range(prompt + 1, prompt + generated):
            positions = active_positions(t)
            kv_bytes = 2 * 4 * kv * positions
            total_kv_bytes += kv_bytes
            scan_s += seconds(body_bytes + head_bytes + kv_bytes, 2 * (body + head) + 4 * q * positions)
        ideal["mean_kv_scan_bytes"] = total_kv_bytes / (generated - 1)
        ideal["decode_with_kv_tok_s"] = (generated - 1) / scan_s
    ideal["decode_min_s"] = scan_s
    ideal["total_min_s"] = prefill_s + scan_s
    return ideal


def report(config, rows, bandwidth_gbs, fp32_tflops):
    if not rows:
        raise ValueError("empty benchmark")
    first = rows[0]
    counts = first["counts"]
    prompt = counts["prompt_tokens"]
    for row in rows:
        c = row["counts"]
        if (row["status"] != "completed" or row["errors"]
                or row["manifest_hash"] != first["manifest_hash"]
                or c["prompt_tokens"] != prompt or c["prefill_tokens"] != prompt
                or c["committed_tokens"] != c["requested_tokens"]
                or c["requested_tokens"] != counts["requested_tokens"]):
            raise ValueError("use completed, equal-length runs of one artifact")
    peak = ceilings(config, prompt, bandwidth_gbs, fp32_tflops, counts["committed_tokens"])
    result = {
        "runs": len(rows),
        "prompt_tokens": prompt,
        "generated_tokens": counts["committed_tokens"],
        "bandwidth_gbs": bandwidth_gbs,
        "fp32_tflops": fp32_tflops,
        "ideal": peak,
    }
    for stage in ("prefill", "decode"):
        rates = [r["rates"][stage + "_tokens_per_second"] for r in rows]
        if stage == "decode" and counts["committed_tokens"] < 2:
            result[stage] = None
            continue
        if any(v is None or not math.isfinite(v) or v <= 0 for v in rates):
            raise ValueError("missing or invalid rate")
        rate = statistics.median(rates)
        result[stage] = {"median_tok_s": rate, "percent": 100 * rate / peak[stage + "_tok_s"]}
        if stage == "prefill":
            result[stage]["useful_tflops"] = peak["prefill_flops"] / prompt * rate / 1e12
        else:
            result[stage]["percent_with_kv"] = 100 * rate / peak["decode_with_kv_tok_s"]
            result[stage]["effective_weight_gbs"] = peak["decode_weight_bytes"] * rate / 1e9
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Muse config.json for the all-Q4_K projections")
    parser.add_argument("runs", nargs="*", type=Path, help="matching breeze bench --json outputs")
    parser.add_argument("--prompt-len", type=int, help="estimate a prompt without benchmark logs")
    parser.add_argument("--gen-len", type=int, help="number of outputs including the first prediction")
    parser.add_argument("--bandwidth-gbs", type=float, default=400, help="GB/s, M3 Max 40-core default")
    parser.add_argument("--fp32-tflops", type=float, default=14.1, help="FP32 TFLOP/s, estimated M3 Max default")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())["text_config"]
    if args.runs and args.prompt_len is None and args.gen_len is None:
        rows = [json.loads(line) for path in args.runs for line in path.read_text().splitlines() if line.strip()]
        result = report(config, rows, args.bandwidth_gbs, args.fp32_tflops)
    elif not args.runs and args.prompt_len is not None and args.gen_len is not None:
        result = ceilings(config, args.prompt_len, args.bandwidth_gbs, args.fp32_tflops, args.gen_len)
    else:
        parser.error("supply either benchmark logs or both --prompt-len and --gen-len")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
