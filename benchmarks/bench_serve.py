"""Concurrent load-test benchmark for Arkhos OpenAI-compatible HTTP/SSE server."""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import httpx


async def run_one(client: httpx.AsyncClient, base_url: str, prompt: str, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    ttft = None
    tokens = 0
    async with client.stream(
        "POST",
        f"{base_url}/v1/chat/completions",
        json={
            "messages": [
                {"role": "system", "content": "You are a concise technical assistant."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        },
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[len("data: ") :]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk["choices"][0]["delta"].get("content"):
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000.0
                tokens += 1
    total_ms = (time.perf_counter() - t0) * 1000.0
    return {"ttft_ms": ttft or total_ms, "total_ms": total_ms, "tokens": tokens}


async def run_concurrency_level(base_url: str, concurrency: int, max_tokens: int) -> dict:
    prompts = [
        "Explain PagedAttention in one sentence.",
        "Explain continuous batching in one sentence.",
        "Explain 4-bit quantization in one sentence.",
        "Explain AVX2 SIMD in one sentence.",
    ]
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=120.0) as client:
        results = await asyncio.gather(
            *[
                run_one(client, base_url, prompts[i % len(prompts)], max_tokens)
                for i in range(concurrency)
            ]
        )
        metrics = (await client.get(f"{base_url}/metrics")).json()
    wall_s = time.perf_counter() - t0
    total_toks = sum(r["tokens"] for r in results)
    avg_ttft = sum(r["ttft_ms"] for r in results) / len(results)
    return {
        "concurrency": concurrency,
        "total_tokens": total_toks,
        "wall_s": wall_s,
        "agg_tok_s": total_toks / wall_s if wall_s > 0 else 0.0,
        "avg_ttft_ms": avg_ttft,
        "prefix_hits": metrics.get("prefix_cache_hits", 0),
        "preemptions": metrics.get("preemptions", 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark concurrent requests against Arkhos server.")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4])
    args = parser.parse_args()

    print(f"{'Conc':>4} {'Tokens':>8} {'Wall(s)':>8} {'Agg tok/s':>10} {'Avg TTFT(ms)':>13} {'PrefixHits':>11} {'Preempts':>9}")
    print("-" * 70)
    for c in args.levels:
        r = asyncio.run(run_concurrency_level(args.url, c, args.max_tokens))
        print(
            f"{r['concurrency']:>4} {r['total_tokens']:>8} {r['wall_s']:>8.2f} "
            f"{r['agg_tok_s']:>10.2f} {r['avg_ttft_ms']:>13.1f} {r['prefix_hits']:>11} {r['preemptions']:>9}"
        )


if __name__ == "__main__":
    main()
