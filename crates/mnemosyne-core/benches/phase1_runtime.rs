//! Release-mode microbenchmarks for Phase 1 tensor storage, views, and `MemoryLedger`.

use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use mnemosyne_core::{DType, MemoryBudget, MemoryCategory, MemoryLedger, Tensor};

#[derive(Debug, Clone)]
struct StatsNs {
    samples: usize,
    warmup: usize,
    min_ns: f64,
    median_ns: f64,
    p95_ns: f64,
    max_ns: f64,
}

#[allow(clippy::cast_precision_loss)]
fn summarize_ns(mut values: Vec<f64>, warmup: usize) -> StatsNs {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    let min_ns = values[0];
    let max_ns = values[n - 1];
    let median_ns = if n % 2 == 1 {
        values[n / 2]
    } else {
        f64::midpoint(values[n / 2 - 1], values[n / 2])
    };
    let p95_idx = ((n - 1) * 95) / 100;
    let p95_ns = values[p95_idx];
    StatsNs {
        samples: n,
        warmup,
        min_ns,
        median_ns,
        p95_ns,
        max_ns,
    }
}

#[allow(clippy::cast_precision_loss)]
fn bench_per_iter<F>(warmup: usize, samples: usize, mut f: F) -> StatsNs
where
    F: FnMut() -> Duration,
{
    for _ in 0..warmup {
        black_box(f());
    }
    let mut results = Vec::with_capacity(samples);
    for _ in 0..samples {
        results.push(f().as_secs_f64() * 1e9);
    }
    summarize_ns(results, warmup)
}

fn rustc_version() -> String {
    Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map_or_else(|| "unknown".to_string(), |s| s.trim().to_string())
}

fn detect_cpu_model() -> String {
    if cfg!(target_os = "windows") {
        if let Ok(out) = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
            ])
            .output()
            && out.status.success()
            && let Ok(name) = String::from_utf8(out.stdout)
        {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        if let Ok(id) = std::env::var("PROCESSOR_IDENTIFIER")
            && !id.trim().is_empty()
        {
            return id.trim().to_string();
        }
    } else if cfg!(target_os = "macos") {
        if let Ok(out) = Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            && out.status.success()
            && let Ok(name) = String::from_utf8(out.stdout)
        {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    } else if cfg!(target_os = "linux")
        && let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo")
        && let Some(line) = cpuinfo.lines().find(|l| l.starts_with("model name"))
        && let Some((_, val)) = line.split_once(':')
    {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    "unknown".to_string()
}

fn git_commit() -> (String, bool) {
    let commit = Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map_or_else(|| "uncommitted".to_string(), |s| s.trim().to_string());
    let dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .is_none_or(|o| !o.stdout.is_empty());
    (commit, dirty)
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let baseline_out = args
        .windows(2)
        .find(|w| w[0] == "--write-baseline")
        .map(|w| w[1].clone());

    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    let rustc = rustc_version();
    let cpu_model = detect_cpu_model();
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);

    println!("=== Project Mnemosyne Phase 1 Runtime Benchmarks ===");
    println!("OS / Arch:     {os} / {arch}");
    println!("CPU Model:     {cpu_model}");
    println!("Logical Cores: {cores}");
    println!("Rustc:         {rustc}");
    println!("Build Profile: {profile}");
    println!(
        "Timing Method: std::time::Instant around isolated op (setup/drop excluded unless noted)"
    );
    println!();

    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let shape_2d = [1024_usize, 1024_usize];
    let numel_2d = 1024 * 1024;
    let managed_bytes_2d = numel_2d * DType::F32.size_bytes();

    // 1. Tensor::from_vec wrapping an existing Vec<f32> (excludes Vec fill/drop).
    let alloc_from_vec = bench_per_iter(5, 30, || {
        let data = vec![1.0_f32; numel_2d];
        let start = Instant::now();
        let t = Tensor::from_vec(
            black_box(data),
            shape_2d,
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("from_vec");
        let elapsed = start.elapsed();
        black_box(&t);
        drop(t);
        elapsed
    });

    // 2. Tensor::zeros (allocates + zero-initializes + reserves ledger; drop excluded).
    let zero_init = bench_per_iter(5, 30, || {
        let start = Instant::now();
        let t = Tensor::zeros(
            black_box(shape_2d),
            DType::F32,
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("zeros");
        let elapsed = start.elapsed();
        black_box(&t);
        drop(t);
        elapsed
    });

    let base_2d =
        Tensor::zeros(shape_2d, DType::F32, MemoryCategory::Activations, &ledger).expect("base");

    // 3. Tensor::clone (batched 1000 ops/sample to avoid timer quantization).
    let clone_op = bench_per_iter(10, 40, || {
        let mut sink = Vec::with_capacity(1000);
        let start = Instant::now();
        for _ in 0..1000 {
            sink.push(black_box(&base_2d).clone());
        }
        let elapsed = start.elapsed();
        black_box(&sink);
        drop(sink);
        elapsed / 1000
    });

    // 4. Zero-copy transpose (batched 1000 ops/sample).
    let transpose_op = bench_per_iter(10, 40, || {
        let mut sink = Vec::with_capacity(1000);
        let start = Instant::now();
        for _ in 0..1000 {
            sink.push(black_box(&base_2d).transpose(0, 1).expect("transpose"));
        }
        let elapsed = start.elapsed();
        black_box(&sink);
        drop(sink);
        elapsed / 1000
    });

    // 5. Zero-copy narrow + strided slice (batched 1000 ops/sample).
    let slice_op = bench_per_iter(10, 40, || {
        let mut sink = Vec::with_capacity(1000);
        let start = Instant::now();
        for _ in 0..1000 {
            let n = black_box(&base_2d).narrow(0, 128, 512).expect("narrow");
            let s = n.slice(1, 0, 1024, 2).expect("slice");
            sink.push(s);
        }
        let elapsed = start.elapsed();
        black_box(&sink);
        drop(sink);
        elapsed / 1000
    });

    // 6. Non-contiguous to contiguous materialization (transposed [1024, 1024] F32 = 4 MiB).
    let transposed_2d = base_2d.transpose(0, 1).expect("transpose");
    let materialize_2d = bench_per_iter(5, 25, || {
        let start = Instant::now();
        let dense = black_box(&transposed_2d).contiguous().expect("contiguous");
        let elapsed = start.elapsed();
        black_box(&dense);
        drop(dense);
        elapsed
    });

    // 6b. 4D KV-cache transpose [2, 8, 64, 64] -> [2, 64, 8, 64] materialization (256 KiB).
    let kv_shape = [2_usize, 8, 64, 64];
    let kv_base =
        Tensor::zeros(kv_shape, DType::F32, MemoryCategory::KvCache, &ledger).expect("kv");
    let kv_t = kv_base.transpose(1, 2).expect("kv transpose");
    let kv_bytes = kv_base.logical_bytes();
    let materialize_4d_kv = bench_per_iter(5, 25, || {
        let start = Instant::now();
        let dense = black_box(&kv_t).contiguous().expect("kv contiguous");
        let elapsed = start.elapsed();
        black_box(&dense);
        drop(dense);
        elapsed
    });

    drop(kv_t);
    drop(kv_base);
    drop(transposed_2d);
    drop(base_2d);
    assert_eq!(ledger.snapshot().expect("snap").total_bytes, 0);

    // 7. MemoryLedger single-threaded reserve + drop overhead (1000 ops/sample).
    let ledger_single = bench_per_iter(10, 40, || {
        let start = Instant::now();
        for _ in 0..1000 {
            let guard = ledger
                .try_reserve(MemoryCategory::Scratch, 4096)
                .expect("reserve");
            black_box(&guard);
            drop(guard);
        }
        start.elapsed() / 1000
    });

    // 8. MemoryLedger concurrent reserve + drop overhead (4 threads & 8 threads, 5000 ops/thread/sample).
    let ledger_concurrent_4t = bench_concurrent_ledger(&ledger, 4, 5000, 3, 15);
    let ledger_concurrent_8t = bench_concurrent_ledger(&ledger, 8, 5000, 3, 15);

    let rows = [
        (
            "tensor_from_vec_1024x1024_f32",
            "[1024, 1024]",
            "f32",
            managed_bytes_2d,
            &alloc_from_vec,
        ),
        (
            "tensor_zeros_1024x1024_f32",
            "[1024, 1024]",
            "f32",
            managed_bytes_2d,
            &zero_init,
        ),
        (
            "tensor_clone_1024x1024_f32",
            "[1024, 1024]",
            "f32",
            0,
            &clone_op,
        ),
        (
            "tensor_transpose_zero_copy_1024x1024_f32",
            "[1024, 1024]",
            "f32",
            0,
            &transpose_op,
        ),
        (
            "tensor_narrow_slice_zero_copy_1024x1024_f32",
            "[1024, 1024]",
            "f32",
            0,
            &slice_op,
        ),
        (
            "tensor_contiguous_transpose_1024x1024_f32",
            "[1024, 1024]",
            "f32",
            managed_bytes_2d,
            &materialize_2d,
        ),
        (
            "tensor_contiguous_kv_2x8x64x64_f32",
            "[2, 8, 64, 64]",
            "f32",
            kv_bytes,
            &materialize_4d_kv,
        ),
        (
            "memory_ledger_reserve_drop_1t_4096B",
            "scalar_4096B",
            "bytes",
            4096,
            &ledger_single,
        ),
        (
            "memory_ledger_reserve_drop_4t_per_op",
            "4_threads_x_5000",
            "bytes",
            4096,
            &ledger_concurrent_4t,
        ),
        (
            "memory_ledger_reserve_drop_8t_per_op",
            "8_threads_x_5000",
            "bytes",
            4096,
            &ledger_concurrent_8t,
        ),
    ];

    println!(
        "{:<44} {:>10} {:>10} {:>10} {:>10} {:>8}",
        "Benchmark", "Min(ns)", "Med(ns)", "P95(ns)", "Max(ns)", "Samples"
    );
    println!("{}", "-".repeat(98));
    for (name, _shape, _dtype, _bytes, st) in &rows {
        println!(
            "{:<44} {:>10.1} {:>10.1} {:>10.1} {:>10.1} {:>8}",
            name, st.min_ns, st.median_ns, st.p95_ns, st.max_ns, st.samples
        );
    }

    if let Some(path_str) = baseline_out {
        let (commit, dirty) = git_commit();
        let mut json = String::from("{\n");
        json.push_str("  \"schema_version\": \"0.1.0\",\n");
        json.push_str("  \"phase\": \"Phase 1\",\n");
        let _ = writeln!(json, "  \"git_commit\": \"{commit}\",");
        let _ = writeln!(json, "  \"git_dirty\": {dirty},");
        json.push_str("  \"environment\": {\n");
        let _ = writeln!(json, "    \"os\": \"{os}\",");
        let _ = writeln!(json, "    \"arch\": \"{arch}\",");
        let _ = writeln!(
            json,
            "    \"cpu_model\": \"{}\",",
            cpu_model.replace('"', "\\\"")
        );
        let _ = writeln!(json, "    \"logical_cores\": {cores},");
        let _ = writeln!(json, "    \"rustc\": \"{}\",", rustc.replace('"', "\\\""));
        let _ = writeln!(json, "    \"build_profile\": \"{profile}\"");
        json.push_str("  },\n");
        json.push_str("  \"timing_methodology\": \"std::time::Instant; warmup iterations followed by independent timed samples; zero-copy ops and single-thread ledger reserve batched 1000x per sample; concurrent ledger reserve measured as barrier-synchronized wall time divided by total ops across all threads\",\n");
        json.push_str("  \"limitations\": [\n");
        json.push_str("    \"MemoryLedger tracks managed tensor buffer capacity only, not OS RSS or heap allocator metadata.\",\n");
        json.push_str("    \"Windows hybrid P+E core scheduling and background OS jitter can affect tail p95/max latencies.\",\n");
        json.push_str("    \"macOS ARM64 baseline has not been measured yet on this machine.\"\n");
        json.push_str("  ],\n");
        json.push_str("  \"benchmarks\": [\n");
        for (idx, (name, shape, dtype, bytes, st)) in rows.iter().enumerate() {
            let comma = if idx + 1 == rows.len() { "" } else { "," };
            let _ = writeln!(
                json,
                "    {{\n\
                 \x20     \"name\": \"{name}\",\n\
                 \x20     \"shape\": \"{shape}\",\n\
                 \x20     \"dtype\": \"{dtype}\",\n\
                 \x20     \"managed_allocated_bytes\": {bytes},\n\
                 \x20     \"warmup_iters\": {},\n\
                 \x20     \"timed_samples\": {},\n\
                 \x20     \"min_ns\": {:.2},\n\
                 \x20     \"median_ns\": {:.2},\n\
                 \x20     \"p95_ns\": {:.2},\n\
                 \x20     \"max_ns\": {:.2}\n\
                 \x20   }}{comma}",
                st.warmup, st.samples, st.min_ns, st.median_ns, st.p95_ns, st.max_ns
            );
        }
        json.push_str("  ]\n}\n");

        let out_path = Path::new(&path_str);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent).expect("create baseline dir");
        }
        fs::write(out_path, json).expect("write baseline json");
        println!("\nWrote measured baseline JSON to {}", out_path.display());
    }
}

#[allow(clippy::cast_precision_loss)]
fn bench_concurrent_ledger(
    ledger: &Arc<MemoryLedger>,
    threads: usize,
    ops_per_thread: usize,
    warmup: usize,
    samples: usize,
) -> StatsNs {
    let total_ops = (threads * ops_per_thread) as f64;
    let run_once = || -> Duration {
        let barrier = Arc::new(Barrier::new(threads + 1));
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let l = Arc::clone(ledger);
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                b.wait();
                for _ in 0..ops_per_thread {
                    let g = l.try_reserve(MemoryCategory::Scratch, 4096).expect("fit");
                    black_box(&g);
                    drop(g);
                }
            }));
        }
        barrier.wait();
        let start = Instant::now();
        for h in handles {
            h.join().expect("join");
        }
        start.elapsed()
    };

    for _ in 0..warmup {
        black_box(run_once());
    }
    let mut results = Vec::with_capacity(samples);
    for _ in 0..samples {
        let wall_ns = run_once().as_secs_f64() * 1e9;
        results.push(wall_ns / total_ops);
    }
    summarize_ns(results, warmup)
}
