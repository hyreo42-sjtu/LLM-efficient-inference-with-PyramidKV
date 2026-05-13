import argparse
import csv
import gc
import json
import math
import os
import random
import time
import urllib.request
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from transformers.cache_utils import DynamicCache


PastKV = Tuple[Tuple[torch.Tensor, torch.Tensor], ...]


@dataclass
class MethodConfig:
    name: str
    budget_ratio: float = 1.0
    recent_size: int = 128
    score_window: int = 128
    kernel_size: int = 5


@dataclass
class Metrics:
    dataset: str
    method: str
    budget_ratio: float
    run_id: int
    input_length: int
    generated_tokens: int
    ppl: float
    ttft_sec: float
    tpot_ms: float
    throughput_tok_s: float
    peak_memory_mb: float
    kv_cache_memory_mb: float
    estimated_attention_flops_g: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Baseline vs PyramidKV inference experiment for EleutherAI/pythia-70m.")
    parser.add_argument("--model_name", type=str, default="EleutherAI/pythia-70m")
    parser.add_argument("--datasets", nargs="+", default=["wikitext", "pg19"], choices=["wikitext", "pg19"])
    parser.add_argument("--input_length", type=int, default=2048, choices=[2048, 4096, 8192])
    parser.add_argument("--ppl_eval_tokens", type=int, default=256)
    parser.add_argument("--generate_length", type=int, default=256)
    parser.add_argument("--budget_ratios", nargs="+", type=float, default=[0.2, 0.3, 0.5])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--recent_size", type=int, default=128)
    parser.add_argument("--score_window", type=int, default=128)
    parser.add_argument("--kernel_size", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--trust_remote_code", action="store_true")
    return parser.parse_args()


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def dtype_from_arg(dtype_arg: str, device: torch.device):
    if dtype_arg == "float16":
        return torch.float16
    if dtype_arg == "bfloat16":
        return torch.bfloat16
    if dtype_arg == "float32":
        return torch.float32
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32
    return torch.float32


def synchronize_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / 1024 / 1024


def load_model_and_tokenizer(args: argparse.Namespace, device: torch.device):
    patch_gpt_neox_layerwise_attention_mask()
    dtype = dtype_from_arg(args.dtype, device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        trust_remote_code=args.trust_remote_code,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def patch_gpt_neox_layerwise_attention_mask() -> None:
    try:
        import transformers.models.gpt_neox.modeling_gpt_neox as modeling_gpt_neox
    except Exception:
        return
    if getattr(modeling_gpt_neox.eager_attention_forward, "_layerwise_patched", False):
        return
    original_forward = modeling_gpt_neox.eager_attention_forward

    def patched_eager_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        scaling,
        dropout=0.0,
        **kwargs,
    ):
        if attention_mask is not None and attention_mask.shape[-1] != key.shape[-2]:
            attention_mask = attention_mask[..., -key.shape[-2]:]
        return original_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            **kwargs,
        )

    patched_eager_attention_forward._layerwise_patched = True
    modeling_gpt_neox.eager_attention_forward = patched_eager_attention_forward


def cache_to_tuple(past_key_values) -> PastKV:
    if hasattr(past_key_values, "to_legacy_cache"):
        legacy_cache = past_key_values.to_legacy_cache()
        if not hasattr(legacy_cache, "layers"):
            return legacy_cache
    if hasattr(past_key_values, "layers"):
        return tuple(
            (layer.keys, layer.values)
            for layer in past_key_values.layers
            if getattr(layer, "keys", None) is not None and getattr(layer, "values", None) is not None
        )
    return past_key_values


def tuple_to_cache(past_key_values: PastKV):
    return DynamicCache(past_key_values)


def kv_cache_memory_mb(past_key_values) -> float:
    past_tuple = cache_to_tuple(past_key_values)
    total_bytes = 0
    for key, value in past_tuple:
        total_bytes += key.numel() * key.element_size()
        total_bytes += value.numel() * value.element_size()
    return total_bytes / 1024 / 1024


def iter_texts(dataset_name: str) -> Iterable[str]:
    if dataset_name == "wikitext":
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
        for row in dataset:
            text = row.get("text", "")
            if text and text.strip():
                yield text
    elif dataset_name == "pg19":
        try:
            dataset = load_dataset("deepmind/pg19", split="validation", streaming=True)
            for row in dataset:
                text = row.get("text", "")
                if text and text.strip():
                    yield text
        except Exception as exc:
            print(f"Falling back to official PG-19 download because HuggingFace loading failed: {exc}")
            yield from iter_pg19_official_validation()
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")


def iter_pg19_official_validation() -> Iterable[str]:
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "pg19_official")
    os.makedirs(cache_dir, exist_ok=True)
    split_file = hf_hub_download("deepmind/pg19", "data/validation_files.txt", repo_type="dataset")
    with open(split_file, encoding="utf-8") as f:
        validation_files = [line.strip() for line in f if line.strip()]
    for relative_path in validation_files:
        local_path = os.path.join(cache_dir, relative_path.replace("/", "_"))
        if not os.path.exists(local_path):
            url = f"https://storage.googleapis.com/deepmind-gutenberg/{relative_path}"
            print(f"Downloading PG-19 file from {url}")
            urllib.request.urlretrieve(url, local_path)
        with open(local_path, encoding="utf-8") as f:
            text = f.read()
        if text.strip():
            yield text


def build_token_sample(tokenizer, dataset_name: str, total_tokens: int) -> torch.Tensor:
    pieces: List[str] = []
    for text in iter_texts(dataset_name):
        pieces.append(text)
        joined = "\n\n".join(pieces)
        ids = tokenizer(joined, return_tensors="pt", add_special_tokens=False).input_ids[0]
        if ids.numel() >= total_tokens:
            return ids[:total_tokens].unsqueeze(0)
    raise RuntimeError(f"Dataset {dataset_name} did not provide enough tokens for {total_tokens} tokens.")


def layer_budgets(seq_len: int, num_layers: int, ratio: float) -> List[int]:
    if ratio >= 0.999:
        return [seq_len] * num_layers
    avg_budget = max(2, min(seq_len, int(round(seq_len * ratio))))
    min_budget = min(avg_budget, min(64, max(2, seq_len // 32)))
    max_budget = min(seq_len, 2 * avg_budget - min_budget)
    if num_layers == 1:
        return [avg_budget]
    step = (max_budget - min_budget) / (num_layers - 1)
    budgets = [max(2, min(seq_len, int(round(max_budget - layer_idx * step)))) for layer_idx in range(num_layers)]
    delta = avg_budget * num_layers - sum(budgets)
    budgets[-1] = max(2, min(seq_len, budgets[-1] + delta))
    return budgets


def attention_importance(attn: torch.Tensor, seq_len: int, score_window: int, kernel_size: int) -> torch.Tensor:
    attn = attn.detach().float()
    window = min(score_window, max(1, seq_len - 1))
    history_len = seq_len - window
    if history_len <= 0:
        return torch.ones(seq_len, dtype=attn.dtype, device=attn.device)
    scores = attn[..., -window:, :history_len].mean(dim=-2)
    if kernel_size > 1:
        scores = F.avg_pool1d(scores, kernel_size=kernel_size, padding=kernel_size // 2, stride=1)
        scores = scores[..., :history_len]
    max_score = scores.max().item()
    scores = F.pad(scores, (0, window), value=max_score)
    scores = scores.mean(dim=(0, 1))
    return scores


def select_keep_indices(scores: torch.Tensor, seq_len: int, budget: int, recent_size: int, device: torch.device) -> torch.Tensor:
    budget = min(seq_len, max(2, budget))
    if budget >= seq_len:
        return torch.arange(seq_len, device=device)
    recent_start = max(1, seq_len - min(recent_size, budget - 1))
    fixed = torch.cat([
        torch.tensor([0], device=device, dtype=torch.long),
        torch.arange(recent_start, seq_len, device=device, dtype=torch.long),
    ]).unique()
    remaining = budget - fixed.numel()
    if remaining <= 0:
        return fixed[-budget:].sort().values
    candidate_mask = torch.ones(seq_len, dtype=torch.bool, device=device)
    candidate_mask[fixed] = False
    candidate_idx = candidate_mask.nonzero(as_tuple=False).flatten()
    candidate_scores = scores.to(device)[candidate_idx]
    top = torch.topk(candidate_scores, k=min(remaining, candidate_scores.numel())).indices
    keep = torch.cat([fixed, candidate_idx[top]]).sort().values
    return keep


def compress_past_key_values(
    past_key_values: PastKV,
    attentions: Tuple[torch.Tensor, ...],
    budget_ratio: float,
    recent_size: int,
    score_window: int,
    kernel_size: int,
) -> PastKV:
    num_layers = len(past_key_values)
    seq_len = past_key_values[0][0].shape[-2]
    budgets = layer_budgets(seq_len, num_layers, budget_ratio)
    compressed = []
    for layer_idx, ((key, value), attn, budget) in enumerate(zip(past_key_values, attentions, budgets)):
        scores = attention_importance(attn, seq_len, score_window, kernel_size)
        keep_idx = select_keep_indices(scores, seq_len, budget, recent_size, key.device)
        new_key = key.index_select(dim=-2, index=keep_idx)
        new_value = value.index_select(dim=-2, index=keep_idx)
        compressed.append((new_key.contiguous(), new_value.contiguous()))
    return tuple(compressed)


def prefill(model, input_ids: torch.Tensor, method: MethodConfig):
    need_attn = method.name == "pyramidkv"
    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            use_cache=True,
            output_attentions=need_attn,
            return_dict=True,
        )
    past = outputs.past_key_values
    if need_attn:
        past_tuple = cache_to_tuple(past)
        compressed_tuple = compress_past_key_values(
            past_tuple,
            outputs.attentions,
            method.budget_ratio,
            method.recent_size,
            method.score_window,
            method.kernel_size,
        )
        past = tuple_to_cache(compressed_tuple)
    return outputs.logits, past, kv_cache_memory_mb(past)


def generate_and_measure(model, input_ids: torch.Tensor, method: MethodConfig, generate_length: int, device: torch.device):
    reset_peak_memory(device)
    synchronize_if_needed(device)
    start = time.perf_counter()
    logits, past, kv_mb = prefill(model, input_ids, method)
    next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    synchronize_if_needed(device)
    first_done = time.perf_counter()
    generated = [next_token]
    cur = next_token
    next_position = input_ids.shape[1]
    for _ in range(generate_length - 1):
        with torch.inference_mode():
            position_ids = torch.tensor([[next_position]], device=device, dtype=torch.long)
            outputs = model(
                input_ids=cur,
                past_key_values=past,
                position_ids=position_ids,
                use_cache=True,
                return_dict=True,
            )
        past = outputs.past_key_values
        cur = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        generated.append(cur)
        next_position += 1
    synchronize_if_needed(device)
    end = time.perf_counter()
    ttft = first_done - start
    rest_tokens = max(1, generate_length - 1)
    tpot_ms = (end - first_done) / rest_tokens * 1000
    throughput = generate_length / max(1e-9, end - start)
    return torch.cat(generated, dim=1), ttft, tpot_ms, throughput, peak_memory_mb(device), kv_mb


def evaluate_ppl(model, input_ids: torch.Tensor, method: MethodConfig, eval_tokens: int, device: torch.device) -> float:
    context = input_ids[:, :-eval_tokens]
    targets = input_ids[:, -eval_tokens:]
    logits, past, _ = prefill(model, context, method)
    losses = []
    prev_logits = logits[:, -1, :]
    for i in range(eval_tokens):
        target = targets[:, i]
        losses.append(F.cross_entropy(prev_logits.float(), target, reduction="none"))
        with torch.inference_mode():
            position_ids = torch.tensor([[context.shape[1] + i]], device=device, dtype=torch.long)
            outputs = model(
                input_ids=target.view(1, 1),
                past_key_values=past,
                position_ids=position_ids,
                use_cache=True,
                return_dict=True,
            )
        past = outputs.past_key_values
        prev_logits = outputs.logits[:, -1, :]
    loss = torch.cat(losses).mean().item()
    return float(math.exp(loss))


def estimate_attention_flops_g(model, input_len: int, generated_tokens: int, budget_ratio: float) -> float:
    config = model.config
    layers = getattr(config, "num_hidden_layers", 1)
    hidden = getattr(config, "hidden_size", 1)
    dense_prefill = 2 * layers * input_len * input_len * hidden
    effective_cache = max(1, int(input_len * budget_ratio))
    decode = 2 * layers * generated_tokens * effective_cache * hidden
    return (dense_prefill + decode) / 1e9


def method_list(args: argparse.Namespace) -> List[MethodConfig]:
    methods = [MethodConfig(name="baseline", budget_ratio=1.0, recent_size=args.recent_size, score_window=args.score_window, kernel_size=args.kernel_size)]
    for ratio in args.budget_ratios:
        methods.append(MethodConfig(name="pyramidkv", budget_ratio=ratio, recent_size=args.recent_size, score_window=args.score_window, kernel_size=args.kernel_size))
    return methods


def cleanup(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def save_results(rows: List[Metrics], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "results.json")
    csv_path = os.path.join(output_dir, "results.csv")
    data = [asdict(row) for row in rows]
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
        writer.writeheader()
        writer.writerows(data)


def print_summary(rows: List[Metrics]) -> None:
    groups: Dict[Tuple[str, str, float], List[Metrics]] = {}
    for row in rows:
        groups.setdefault((row.dataset, row.method, row.budget_ratio), []).append(row)
    print("\nAveraged results")
    print("dataset,method,budget,ppl,ttft_sec,tpot_ms,throughput_tok_s,peak_memory_mb,kv_cache_memory_mb,flops_g")
    for key, vals in sorted(groups.items()):
        avg = {field: sum(getattr(v, field) for v in vals) / len(vals) for field in [
            "ppl", "ttft_sec", "tpot_ms", "throughput_tok_s", "peak_memory_mb", "kv_cache_memory_mb", "estimated_attention_flops_g"
        ]}
        print(
            f"{key[0]},{key[1]},{key[2]:.2f},"
            f"{avg['ppl']:.4f},{avg['ttft_sec']:.4f},{avg['tpot_ms']:.2f},"
            f"{avg['throughput_tok_s']:.2f},{avg['peak_memory_mb']:.1f},"
            f"{avg['kv_cache_memory_mb']:.1f},{avg['estimated_attention_flops_g']:.3f}"
        )


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")
    model, tokenizer = load_model_and_tokenizer(args, device)
    required_tokens = args.input_length + args.ppl_eval_tokens
    samples = {name: build_token_sample(tokenizer, name, required_tokens).to(device) for name in args.datasets}
    rows: List[Metrics] = []
    for dataset_name, token_ids in samples.items():
        generation_input = token_ids[:, :args.input_length]
        ppl_input = token_ids[:, :required_tokens]
        for method in method_list(args):
            for run_id in range(args.runs):
                cleanup(device)
                print(f"Running dataset={dataset_name} method={method.name} budget={method.budget_ratio} run={run_id}")
                ppl = evaluate_ppl(model, ppl_input, method, args.ppl_eval_tokens, device)
                _, ttft, tpot, throughput, mem, kv_mb = generate_and_measure(
                    model, generation_input, method, args.generate_length, device
                )
                flops = estimate_attention_flops_g(
                    model,
                    args.input_length,
                    args.generate_length,
                    method.budget_ratio,
                )
                row = Metrics(
                    dataset=dataset_name,
                    method=method.name,
                    budget_ratio=method.budget_ratio,
                    run_id=run_id,
                    input_length=args.input_length,
                    generated_tokens=args.generate_length,
                    ppl=ppl,
                    ttft_sec=ttft,
                    tpot_ms=tpot,
                    throughput_tok_s=throughput,
                    peak_memory_mb=mem,
                    kv_cache_memory_mb=kv_mb,
                    estimated_attention_flops_g=flops,
                )
                rows.append(row)
                save_results(rows, args.output_dir)
    print_summary(rows)
    print(f"Saved results to {args.output_dir}/results.csv and {args.output_dir}/results.json")


if __name__ == "__main__":
    main()
