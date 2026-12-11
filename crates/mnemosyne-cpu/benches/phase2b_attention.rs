//! Release-mode Phase 2B scalar benchmarks: batched `matmul` & GQA/MHA `scaled_dot_product_attention`.

use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, Tensor};
use mnemosyne_cpu::kernels::scalar::{matmul_into, scaled_dot_product_attention_with_scratch_into};
use mnemosyne_cpu::{matmul, scaled_dot_product_attention};

#[derive(Debug, Clone)]
struct BenchRow {
    name: String,
    mode: &'static str,
    input_shapes: String,
    dtype: &'static str,
    managed_output_bytes: usize,
    peak_tracked_bytes: usize,
    warmup_iters: usize,
    timed_samples: usize,
    min_ns: f64,
    median_ns: f64,
    p95_ns: f64,
    max_ns: f64,
    effective_gflops: Option<f64>,
    effective_gb_s: Option<f64>,
    byte_formula: &'static str,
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

#[allow(clippy::cast_precision_loss)]
struct BenchSpec<'a> {
    name: &'a str,
    mode: &'static str,
    input_shapes: &'a str,
    managed_output_bytes: usize,
    flops: Option<f64>,
    bytes_moved: f64,
    byte_formula: &'static str,
    warmup: usize,
    samples: usize,
}

#[allow(clippy::cast_precision_loss)]
fn run_timed<F>(spec: &BenchSpec<'_>, ledger: &MemoryLedger, mut func: F) -> BenchRow
where
    F: FnMut(),
{
    for _ in 0..spec.warmup {
        func();
    }
    let mut times = Vec::with_capacity(spec.samples);
    for _ in 0..spec.samples {
        let t0 = Instant::now();
        func();
        let elapsed: Duration = t0.elapsed();
        times.push(elapsed.as_secs_f64() * 1e9);
    }
    let (min_ns, median_ns, p95_ns, max_ns) = summarize_ns(times);
    let effective_gflops = spec.flops.map(|fl| fl / median_ns);
    let effective_gb_s = if median_ns > 0.0 {
        Some(spec.bytes_moved / median_ns)
    } else {
        None
    };

    BenchRow {
        name: spec.name.to_string(),
        mode: spec.mode,
        input_shapes: spec.input_shapes.to_string(),
        dtype: "f32",
        managed_output_bytes: spec.managed_output_bytes,
        peak_tracked_bytes: ledger.snapshot().expect("snap").peak_bytes,
        warmup_iters: spec.warmup,
        timed_samples: spec.samples,
        min_ns,
        median_ns,
        p95_ns,
        max_ns,
        effective_gflops,
        effective_gb_s,
        byte_formula: spec.byte_formula,
    }
}

#[allow(clippy::cast_precision_loss)]
fn bench_batched_matmul(rows: &mut Vec<BenchRow>) {
    let cases = [
        (
            "bmm_8x64x64x64",
            8_usize,
            8_usize,
            64_usize,
            64_usize,
            64_usize,
            false,
        ),
        ("bmm_8x16x128x64_bcast", 8, 1, 16, 128, 64, false),
        ("bmm_4x64x128x256_T", 4, 4, 64, 128, 256, true),
    ];

    for (name, batch_lhs, batch_rhs, m_rows, k_inner, n_cols, trans_rhs) in cases {
        let rhs_b = batch_rhs;
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let lhs = Tensor::from_vec(
            deterministic_vec(batch_lhs * m_rows * k_inner, 0.02),
            [batch_lhs, m_rows, k_inner],
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("lhs");
        let rhs_raw = if trans_rhs {
            Tensor::from_vec(
                deterministic_vec(rhs_b * n_cols * k_inner, -0.02),
                [rhs_b, n_cols, k_inner],
                MemoryCategory::Weights,
                &ledger,
            )
            .expect("rhs")
        } else {
            Tensor::from_vec(
                deterministic_vec(rhs_b * k_inner * n_cols, -0.02),
                [rhs_b, k_inner, n_cols],
                MemoryCategory::Weights,
                &ledger,
            )
            .expect("rhs")
        };
        let rhs = if trans_rhs {
            rhs_raw.transpose(1, 2).expect("t")
        } else {
            rhs_raw
        };

        let out_numel = batch_lhs * m_rows * n_cols;
        let mut out_buf = vec![0.0_f32; out_numel];
        let flops = (2 * batch_lhs * m_rows * n_cols * k_inner) as f64;
        let bytes =
            ((batch_lhs * m_rows * k_inner + rhs_b * k_inner * n_cols + out_numel) * 4) as f64;
        let shapes = format!("[{batch_lhs}, {m_rows}, {k_inner}] x [{rhs_b}, {k_inner}, {n_cols}]");

        rows.push(run_timed(
            &BenchSpec {
                name,
                mode: "kernel_only",
                input_shapes: &shapes,
                managed_output_bytes: 0,
                flops: Some(flops),
                bytes_moved: bytes,
                byte_formula: "4 * (B_l*M*K + B_r*K*N + B_l*M*N)",
                warmup: 3,
                samples: 15,
            },
            &ledger,
            || {
                matmul_into(black_box(&lhs), black_box(&rhs), black_box(&mut out_buf))
                    .expect("bmm_into");
            },
        ));
        rows.push(run_timed(
            &BenchSpec {
                name,
                mode: "alloc_inclusive",
                input_shapes: &shapes,
                managed_output_bytes: out_numel * 4,
                flops: Some(flops),
                bytes_moved: bytes,
                byte_formula: "4 * (B_l*M*K + B_r*K*N + B_l*M*N)",
                warmup: 3,
                samples: 15,
            },
            &ledger,
            || {
                let out = matmul(
                    black_box(&lhs),
                    black_box(&rhs),
                    MemoryCategory::Activations,
                    &ledger,
                )
                .expect("bmm");
                black_box(&out);
            },
        ));
    }
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn bench_sdpa(rows: &mut Vec<BenchRow>) {
    let cases = [
        (
            "sdpa_mha_prefill_h8_s64_d64",
            8_usize,
            8_usize,
            64_usize,
            64_usize,
            64_usize,
            0_usize,
        ),
        ("sdpa_mha_prefill_h8_s128_d64", 8, 8, 128, 128, 64, 0),
        ("sdpa_gqa3_prefill_h9_s64_d64", 9, 3, 64, 64, 64, 0),
        ("sdpa_gqa7_decode_h14_k128_d64", 14, 2, 1, 128, 64, 127),
        ("sdpa_gqa7_decode_h14_k512_d64", 14, 2, 1, 512, 64, 511),
    ];

    for (name, h_q, h_kv, q_len, kv_len, head_dim, past_len) in cases {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let q = Tensor::from_vec(
            deterministic_vec(h_q * q_len * head_dim, 0.1),
            [1, h_q, q_len, head_dim],
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("q");
        let k = Tensor::from_vec(
            deterministic_vec(h_kv * kv_len * head_dim, 0.1),
            [1, h_kv, kv_len, head_dim],
            MemoryCategory::KvCache,
            &ledger,
        )
        .expect("k");
        let v = Tensor::from_vec(
            deterministic_vec(h_kv * kv_len * head_dim, -0.1),
            [1, h_kv, kv_len, head_dim],
            MemoryCategory::KvCache,
            &ledger,
        )
        .expect("v");

        let out_numel = h_q * q_len * head_dim;
        let mut out_buf = vec![0.0_f32; out_numel];
        let mut scratch = vec![0.0_f32; kv_len];
        let flops = (4 * h_q * q_len * kv_len * head_dim) as f64;
        let bytes = ((h_q * q_len * head_dim * 2 + 2 * h_kv * kv_len * head_dim) * 4) as f64;
        let shapes = format!("Q[1,{h_q},{q_len},{head_dim}] KV[1,{h_kv},{kv_len},{head_dim}]");

        rows.push(run_timed(
            &BenchSpec {
                name,
                mode: "kernel_only",
                input_shapes: &shapes,
                managed_output_bytes: 0,
                flops: Some(flops),
                bytes_moved: bytes,
                byte_formula: "4 * (Q + O + K + V elements read/written cleanly)",
                warmup: 3,
                samples: 15,
            },
            &ledger,
            || {
                scaled_dot_product_attention_with_scratch_into(
                    black_box(&q),
                    black_box(&k),
                    black_box(&v),
                    None,
                    true,
                    past_len,
                    None,
                    black_box(&mut scratch),
                    black_box(&mut out_buf),
                )
                .expect("sdpa_into");
            },
        ));
        rows.push(run_timed(
            &BenchSpec {
                name,
                mode: "alloc_inclusive",
                input_shapes: &shapes,
                managed_output_bytes: out_numel * 4,
                flops: Some(flops),
                bytes_moved: bytes,
                byte_formula: "4 * (Q + O + K + V elements read/written cleanly)",
                warmup: 3,
                samples: 15,
            },
            &ledger,
            || {
                let out = scaled_dot_product_attention(
                    black_box(&q),
                    black_box(&k),
                    black_box(&v),
                    None,
                    true,
                    past_len,
                    None,
                    MemoryCategory::Activations,
                    &ledger,
                )
                .expect("sdpa");
                black_box(&out);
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

fn write_json(path_str: &str, rows: &[BenchRow]) {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let rustc = rustc_version();
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);

    let mut json =
        String::from("{\n  \"schema_version\": \"0.1.0\",\n  \"phase\": \"Phase 2B\",\n");
    let _ = writeln!(
        json,
        "  \"environment\": {{\n    \"os\": \"{os}\",\n    \"arch\": \"{arch}\",\n    \"logical_cores\": {cores},\n    \"rustc\": \"{}\",\n    \"build_profile\": \"release\"\n  }},",
        rustc.replace('"', "\\\"")
    );
    json.push_str("  \"benchmarks\": [\n");
    for (idx, r) in rows.iter().enumerate() {
        let comma = if idx + 1 == rows.len() { "" } else { "," };
        let gf = r
            .effective_gflops
            .map_or_else(|| "null".to_string(), |v| format!("{v:.4}"));
        let gb = r
            .effective_gb_s
            .map_or_else(|| "null".to_string(), |v| format!("{v:.4}"));
        let _ = writeln!(
            json,
            "    {{\"name\": \"{}\", \"mode\": \"{}\", \"input_shapes\": \"{}\", \"dtype\": \"{}\", \"managed_output_bytes\": {}, \"peak_tracked_bytes\": {}, \"warmup_iters\": {}, \"timed_samples\": {}, \"min_ns\": {:.2}, \"median_ns\": {:.2}, \"p95_ns\": {:.2}, \"max_ns\": {:.2}, \"effective_gflops\": {gf}, \"effective_gb_s\": {gb}, \"byte_formula\": \"{}\"}}{comma}",
            r.name,
            r.mode,
            r.input_shapes,
            r.dtype,
            r.managed_output_bytes,
            r.peak_tracked_bytes,
            r.warmup_iters,
            r.timed_samples,
            r.min_ns,
            r.median_ns,
            r.p95_ns,
            r.max_ns,
            r.byte_formula
        );
    }
    json.push_str("  ]\n}\n");
    let p = Path::new(path_str);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).expect("mkdir");
    }
    fs::write(p, json).expect("write json");
    println!("\nWrote Phase 2B baseline JSON to {}", p.display());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let baseline_out = args
        .windows(2)
        .find(|w| w[0] == "--write-baseline")
        .map(|w| w[1].clone());

    let mut rows = Vec::new();
    bench_batched_matmul(&mut rows);
    bench_sdpa(&mut rows);

    println!(
        "{:<34} {:<15} {:>10} {:>10} {:>8} {:>8} {:>9}",
        "Benchmark", "Mode", "Med(us)", "P95(us)", "GFLOP/s", "GB/s", "Peak(B)"
    );
    println!("{}", "-".repeat(100));
    for r in &rows {
        let gf = r
            .effective_gflops
            .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
        let gb = r
            .effective_gb_s
            .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
        println!(
            "{:<34} {:<15} {:>10.2} {:>10.2} {:>8} {:>8} {:>9}",
            r.name,
            r.mode,
            r.median_ns / 1000.0,
            r.p95_ns / 1000.0,
            gf,
            gb,
            r.peak_tracked_bytes
        );
    }
    if let Some(p) = baseline_out {
        write_json(&p, &rows);
    }
}
