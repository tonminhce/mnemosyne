#!/usr/bin/env python3
"""End-to-end Phase 5 release benchmark for Project Mnemosyne on SmolLM2-135M-Instruct.

Measures cold weight load, TTFT, prefill throughput, decode throughput (TPOT & tok/s),
MemoryLedger tracked bytes (weights, kv_cache, peak_tracked_bytes), and OS Peak RSS
across kernel tiers (scalar, blocked, simd) and thread counts.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def measure_cmd(cmd: list[str]) -> tuple[dict, int | None]:
    """Run CLI command outputting JSON telemetry and measure OS Peak Working Set (bytes)."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        stdout_data, stderr_data = proc.communicate()
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        ok = psapi.GetProcessMemoryInfo(
            wintypes.HANDLE(int(proc._handle)),
            ctypes.byref(pmc),
            pmc.cb,
        )
        peak_rss = int(pmc.PeakWorkingSetSize) if ok else None
    else:
        import resource

        before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        stdout_data, stderr_data = proc.communicate()
        after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        rss_bytes = after * (1 if sys.platform == "darwin" else 1024)
        peak_rss = rss_bytes if after >= before else None

    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{stderr_data}")

    lines = [ln.strip() for ln in stdout_data.splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"Expected JSON output from {' '.join(cmd)}, got:\n{stdout_data}")
    return json.loads(lines[-1]), peak_rss


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 SmolLM2-135M benchmarks")
    parser.add_argument(
        "--bin",
        type=Path,
        default=Path("target/release/mnemosyne.exe" if os.name == "nt" else "target/release/mnemosyne"),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/SmolLM2-135M-Instruct"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmarks/baselines/phase5_smollm2_135m_windows_x86_64.json"),
    )
    args = parser.parse_args()

    prompt_short = "The capital of France is a famous European city known for"
    prompt_64 = (
        "In systems engineering, memory hierarchy determines whether an autoregressive "
        "language model is bottlenecked by cache bandwidth or floating point arithmetic "
        "throughput. When decoding one token at a time with KV caching, each linear layer "
        "performs a matrix-vector multiplication whose bytes read vastly exceed its FLOP count, "
        "making"
    )

    configs = [
        {"label": "scalar_1t_short", "tier": "scalar", "threads": 1, "prompt": prompt_short, "max_tokens": 8},
        {"label": "blocked_1t_short", "tier": "blocked", "threads": 1, "prompt": prompt_short, "max_tokens": 32},
        {"label": "simd_1t_short", "tier": "simd", "threads": 1, "prompt": prompt_short, "max_tokens": 32},
        {"label": "simd_6t_short", "tier": "simd", "threads": 6, "prompt": prompt_short, "max_tokens": 32},
        {"label": "simd_auto_short", "tier": "simd", "threads": None, "prompt": prompt_short, "max_tokens": 32},
        {"label": "simd_auto_64tok", "tier": "simd", "threads": None, "prompt": prompt_64, "max_tokens": 32},
    ]

    rustc_ver = subprocess.check_output(["rustc", "--version"], text=True).strip()
    results = []
    for cfg in configs:
        cmd = [
            str(args.bin),
            "run",
            "--model-dir",
            str(args.model_dir),
            "--prompt",
            cfg["prompt"],
            "--max-tokens",
            str(cfg["max_tokens"]),
            "--temperature",
            "0.0",
            "--max-context",
            "512",
            "--tier",
            cfg["tier"],
            "--no-special-tokens",
            "--json",
        ]
        if cfg["threads"] is not None:
            cmd.extend(["--threads", str(cfg["threads"])])

        print(f"Running {cfg['label']}...", flush=True)
        # Warm OS page cache / verify once for simd_auto_short? No, single clean subprocess per config gives realistic load + RSS!
        metrics, peak_rss = measure_cmd(cmd)
        entry = {
            "label": cfg["label"],
            **metrics,
            "os_peak_rss_bytes": peak_rss,
        }
        results.append(entry)
        rss_mib = (peak_rss / (1024 * 1024)) if peak_rss else 0.0
        print(
            f"  -> prompt={metrics['prompt_tokens']} gen={metrics['generated_tokens']} "
            f"load={metrics['load_ms']:.1f}ms TTFT={metrics['ttft_ms']:.1f}ms "
            f"prefill={metrics['prefill_tok_per_sec']:.2f} tok/s "
            f"decode={metrics['decode_tok_per_sec']:.2f} tok/s ({metrics['tpot_ms']:.2f} ms/tok) "
            f"ledger_peak={metrics['peak_tracked_bytes']/(1024*1024):.1f} MiB os_rss={rss_mib:.1f} MiB",
            flush=True,
        )

    payload = {
        "schema_version": 1,
        "phase": "5",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(args.model_dir),
        "environment": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "cpu_count": os.cpu_count(),
            "rustc": rustc_ver,
            "profile": "release",
        },
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote Phase 5 benchmarks to {args.out}")


if __name__ == "__main__":
    main()
