//! Release-mode Phase 3B benchmark comparing `scalar` vs `blocked` vs `simd_1t` vs `simd_mt`.

use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, Tensor};
use mnemosyne_cpu::dispatch::{
    ExecutionConfig, KernelTier, active_kernel_tier, matmul_with_config_into,
    matvec_with_config_into, rmsnorm_with_config_into,
};

#[derive(Debug, Clone)]
struct BenchRow {
    name: String,
    variant: &'static str,
    threads: usize,
    shapes: String,
    warmup_iters: usize,
    timed_samples: usize,
    min_ns: f64,
    median_ns: f64,
    p95_ns: f64,
    max_ns: f64,
    effective_gflops: Option<f64>,
}

#[allow(clippy::cast_precision_loss)]
fn deterministic_vec(len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i % 251) as f32) - 125.0) * (scale / 125.0))
        .collect()
}

#[allow(clippy::cast_precision_loss)]
fn summarize_ns(mut values: Vec<f64>) -> (f64, f64, f64, f64) {
    values.sort_by(f64::total_cmp);
    let len = values.len();
    let median = if len % 2 == 1 {
        values[len / 2]
    } else {
        f64::midpoint(values[len / 2 - 1], values[len / 2])
    };
    let p95 = values[((len - 1) * 95) / 100];
    (values[0], median, p95, values[len - 1])
}

#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn measure<F>(
    name: &str,
    variant: &'static str,
    threads: usize,
    shapes: &str,
    flops: Option<f64>,
    warmup: usize,
    samples: usize,
    mut func: F,
) -> BenchRow
where
    F: FnMut(),
{
    for _ in 0..warmup {
        func();
    }
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        func();
        let elapsed: Duration = t0.elapsed();
        times.push(elapsed.as_secs_f64() * 1e9);
    }
    let (min_ns, median_ns, p95_ns, max_ns) = summarize_ns(times);
    let effective_gflops = flops.map(|fl| fl / median_ns);
    BenchRow {
        name: name.to_string(),
        variant,
        threads,
        shapes: shapes.to_string(),
        warmup_iters: warmup,
        timed_samples: samples,
        min_ns,
        median_ns,
        p95_ns,
        max_ns,
        effective_gflops,
    }
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn bench_matmul(rows: &mut Vec<BenchRow>, active: KernelTier, cores: usize) {
    let cases = [
        ("matmul_256x256x256", 256_usize, 256_usize, 256_usize, false),
        ("matmul_512x512x512", 512, 512, 512, false),
        ("matmul_128x576x1536_T", 128, 576, 1536, true),
    ];
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let variants = [
        (
            "scalar",
            ExecutionConfig {
                tier: Some(KernelTier::ScalarReference),
                num_threads: Some(1),
            },
            1_usize,
        ),
        (
            "blocked_1t",
            ExecutionConfig {
                tier: Some(KernelTier::BlockedSafe),
                num_threads: Some(1),
            },
            1,
        ),
        (
            "simd_1t",
            ExecutionConfig {
                tier: Some(active),
                num_threads: Some(1),
            },
            1,
        ),
        (
            "simd_6t",
            ExecutionConfig {
                tier: Some(active),
                num_threads: Some(6),
            },
            6,
        ),
        (
            "simd_all",
            ExecutionConfig {
                tier: Some(active),
                num_threads: None,
            },
            cores,
        ),
    ];

    for (name, m_rows, k_inner, n_cols, trans_rhs) in cases {
        let lhs = Tensor::from_vec(
            deterministic_vec(m_rows * k_inner, 0.02),
            [m_rows, k_inner],
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("lhs");
        let rhs_raw = if trans_rhs {
            Tensor::from_vec(
                deterministic_vec(n_cols * k_inner, -0.02),
                [n_cols, k_inner],
                MemoryCategory::Weights,
                &ledger,
            )
            .expect("rhs")
        } else {
            Tensor::from_vec(
                deterministic_vec(k_inner * n_cols, -0.02),
                [k_inner, n_cols],
                MemoryCategory::Weights,
                &ledger,
            )
            .expect("rhs")
        };
        let rhs = if trans_rhs {
            rhs_raw.transpose(0, 1).expect("t")
        } else {
            rhs_raw
        };
        let mut out_buf = vec![0.0_f32; m_rows * n_cols];
        let flops = (2 * m_rows * n_cols * k_inner) as f64;
        let shape_str = format!("[{m_rows},{k_inner}]x[{k_inner},{n_cols}]");

        for (v_name, cfg, t_count) in variants {
            rows.push(measure(
                name,
                v_name,
                t_count,
                &shape_str,
                Some(flops),
                2,
                10,
                || {
                    matmul_with_config_into(
                        black_box(&lhs),
                        black_box(&rhs),
                        black_box(&mut out_buf),
                        cfg,
                    )
                    .expect("mm");
                },
            ));
        }
    }
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn bench_matvec_and_rmsnorm(rows: &mut Vec<BenchRow>, active: KernelTier, cores: usize) {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let variants = [
        (
            "scalar",
            ExecutionConfig {
                tier: Some(KernelTier::ScalarReference),
                num_threads: Some(1),
            },
            1_usize,
        ),
        (
            "blocked_1t",
            ExecutionConfig {
                tier: Some(KernelTier::BlockedSafe),
                num_threads: Some(1),
            },
            1,
        ),
        (
            "simd_1t",
            ExecutionConfig {
                tier: Some(active),
                num_threads: Some(1),
            },
            1,
        ),
        (
            "simd_6t",
            ExecutionConfig {
                tier: Some(active),
                num_threads: Some(6),
            },
            6,
        ),
        (
            "simd_all",
            ExecutionConfig {
                tier: Some(active),
                num_threads: None,
            },
            cores,
        ),
    ];

    for &(m_out, k_in) in &[(1536_usize, 576_usize), (4096, 4096)] {
        let w = Tensor::from_vec(
            deterministic_vec(m_out * k_in, 0.01),
            [m_out, k_in],
            MemoryCategory::Weights,
            &ledger,
        )
        .expect("w");
        let x = Tensor::from_vec(
            deterministic_vec(k_in, 0.05),
            [k_in],
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("x");
        let mut out_buf = vec![0.0_f32; m_out];
        let flops = (2 * m_out * k_in) as f64;
        let shape_str = format!("[{m_out},{k_in}]x[{k_in}]");

        for (v_name, cfg, t_count) in variants {
            rows.push(measure(
                &format!("matvec_{m_out}x{k_in}"),
                v_name,
                t_count,
                &shape_str,
                Some(flops),
                3,
                12,
                || {
                    matvec_with_config_into(
                        black_box(&w),
                        black_box(&x),
                        black_box(&mut out_buf),
                        cfg,
                    )
                    .expect("mv");
                },
            ));
        }
    }

    let x_rms = Tensor::from_vec(
        deterministic_vec(32 * 4096, 0.02),
        [32, 4096],
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("x_rms");
    let w_rms = Tensor::from_vec(
        deterministic_vec(4096, 1.0),
        [4096],
        MemoryCategory::Weights,
        &ledger,
    )
    .expect("w_rms");
    let mut rms_out = vec![0.0_f32; 32 * 4096];
    for (v_name, cfg, t_count) in &variants[..3] {
        rows.push(measure(
            "rmsnorm_32x4096",
            v_name,
            *t_count,
            "[32,4096]",
            None,
            5,
            20,
            || {
                rmsnorm_with_config_into(
                    black_box(&x_rms),
                    Some(&w_rms),
                    1e-6,
                    black_box(&mut rms_out),
                    *cfg,
                )
                .expect("rms");
            },
        ));
    }
}

fn rustc_version() -> String {
    Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map_or_else(|| "unknown".to_string(), |s| s.trim().to_string())
}

fn write_json(path_str: &str, active: KernelTier, cores: usize, rows: &[BenchRow]) {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let rustc = rustc_version();
    let mut json =
        String::from("{\n  \"schema_version\": \"0.1.0\",\n  \"phase\": \"Phase 3B\",\n");
    let _ = writeln!(
        json,
        "  \"environment\": {{\n    \"os\": \"{os}\",\n    \"arch\": \"{arch}\",\n    \"logical_cores\": {cores},\n    \"active_tier\": \"{active}\",\n    \"rustc\": \"{}\",\n    \"build_profile\": \"release\"\n  }},",
        rustc.replace('"', "\\\"")
    );
    json.push_str("  \"benchmarks\": [\n");
    for (idx, r) in rows.iter().enumerate() {
        let comma = if idx + 1 == rows.len() { "" } else { "," };
        let gf = r
            .effective_gflops
            .map_or_else(|| "null".to_string(), |v| format!("{v:.4}"));
        let _ = writeln!(
            json,
            "    {{\"name\": \"{}\", \"variant\": \"{}\", \"threads\": {}, \"shapes\": \"{}\", \"warmup_iters\": {}, \"timed_samples\": {}, \"min_ns\": {:.2}, \"median_ns\": {:.2}, \"p95_ns\": {:.2}, \"max_ns\": {:.2}, \"effective_gflops\": {gf}}}{comma}",
            r.name,
            r.variant,
            r.threads,
            r.shapes,
            r.warmup_iters,
            r.timed_samples,
            r.min_ns,
            r.median_ns,
            r.p95_ns,
            r.max_ns,
        );
    }
    json.push_str("  ]\n}\n");
    let p = Path::new(path_str);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).expect("mkdir");
    }
    fs::write(p, json).expect("write json");
    println!("\nWrote Phase 3B baseline JSON to {}", p.display());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let baseline_out = args
        .windows(2)
        .find(|w| w[0] == "--write-baseline")
        .map(|w| w[1].clone());

    let active = active_kernel_tier();
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let mut rows = Vec::new();
    bench_matmul(&mut rows, active, cores);
    bench_matvec_and_rmsnorm(&mut rows, active, cores);

    println!(
        "{:<24} {:<12} {:>3} {:>11} {:>11} {:>9}",
        "Benchmark", "Variant", "Thr", "Med(us)", "P95(us)", "GFLOP/s"
    );
    println!("{}", "-".repeat(76));
    for r in &rows {
        let gf = r
            .effective_gflops
            .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
        println!(
            "{:<24} {:<12} {:>3} {:>11.2} {:>11.2} {:>9}",
            r.name,
            r.variant,
            r.threads,
            r.median_ns / 1000.0,
            r.p95_ns / 1000.0,
            gf
        );
    }
    if let Some(p) = baseline_out {
        write_json(&p, active, cores, &rows);
    }
}
