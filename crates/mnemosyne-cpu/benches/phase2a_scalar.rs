//! Release-mode scalar operator baselines for Project Mnemosyne (Phase 2A).
//!
//! Measures both isolated kernel-only (`kernels::scalar::*_into`) latency and
//! end-to-end ledger-backed allocation-inclusive (`ops::*`) latency.

use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, Tensor};
use mnemosyne_cpu::kernels::scalar::{
    RopeConfig, RopePositions, add_into, matmul_into, matvec_into, mul_into, rmsnorm_into,
    rope_into, silu_into, softmax_into,
};
use mnemosyne_cpu::{add, matmul, matvec, mul, rmsnorm, rope, silu, softmax};

#[derive(Debug, Clone)]
struct BenchRow {
    name: String,
    mode: &'static str,
    input_shapes: String,
    input_strides: String,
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
fn summarize_ns(mut values: Vec<f64>) -> (f64, f64, f64, f64) {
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
    (min_ns, median_ns, p95_ns, max_ns)
}

#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn measure_bench<F>(
    name: impl Into<String>,
    mode: &'static str,
    input_shapes: String,
    input_strides: String,
    managed_output_bytes: usize,
    peak_tracked_bytes: usize,
    flops: Option<f64>,
    logical_bytes_moved: f64,
    byte_formula: &'static str,
    warmup: usize,
    samples: usize,
    batch_inner: usize,
    mut f: F,
) -> BenchRow
where
    F: FnMut(),
{
    for _ in 0..warmup {
        for _ in 0..batch_inner {
            f();
        }
    }
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        for _ in 0..batch_inner {
            f();
        }
        let elapsed: Duration = start.elapsed();
        times.push((elapsed.as_secs_f64() * 1e9) / (batch_inner as f64));
    }

    let (min_ns, median_ns, p95_ns, max_ns) = summarize_ns(times);
    let effective_gflops = flops.map(|fl| fl / median_ns);
    let effective_gb_s = if logical_bytes_moved > 0.0 && median_ns > 0.0 {
        Some(logical_bytes_moved / median_ns)
    } else {
        None
    };

    BenchRow {
        name: name.into(),
        mode,
        input_shapes,
        input_strides,
        dtype: "f32",
        managed_output_bytes,
        peak_tracked_bytes,
        warmup_iters: warmup,
        timed_samples: samples,
        min_ns,
        median_ns,
        p95_ns,
        max_ns,
        effective_gflops,
        effective_gb_s,
        byte_formula,
    }
}

fn deterministic_vec(len: usize, seed_offset: f32) -> Vec<f32> {
    #[allow(clippy::cast_precision_loss)]
    (0..len)
        .map(|i| (((i % 97) as f32) - 48.0) * 0.02 + seed_offset)
        .collect()
}

fn format_strides(t: &Tensor) -> String {
    format!("{:?}", t.strides().as_slice())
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

#[allow(clippy::cast_precision_loss)]
fn push_binary_case(
    rows: &mut Vec<BenchRow>,
    op_name: &str,
    len: usize,
    kernel_fn: fn(&Tensor, &Tensor, &mut [f32]) -> mnemosyne_core::Result<()>,
    op_fn: fn(
        &Tensor,
        &Tensor,
        MemoryCategory,
        &std::sync::Arc<MemoryLedger>,
    ) -> mnemosyne_core::Result<Tensor>,
) {
    let case_ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let lhs = Tensor::from_vec(
        deterministic_vec(len, 0.1),
        [len],
        MemoryCategory::Activations,
        &case_ledger,
    )
    .expect("lhs");
    let rhs = Tensor::from_vec(
        deterministic_vec(len, -0.1),
        [len],
        MemoryCategory::Activations,
        &case_ledger,
    )
    .expect("rhs");
    let mut out_buf = vec![0.0_f32; len];
    let batch = if len <= 4_096 { 100 } else { 1 };
    let out_bytes = len * 4;
    let bin_bytes = (3 * len * 4) as f64;
    let shapes = format!("[{len}], [{len}]");
    let strides = format!("{}, {}", format_strides(&lhs), format_strides(&rhs));

    let mut kernel_row = measure_bench(
        format!("{op_name}_{len}"),
        "kernel_only",
        shapes.clone(),
        strides.clone(),
        0,
        0,
        Some(len as f64),
        bin_bytes,
        "3 * N * 4 (2 reads + 1 write)",
        5,
        25,
        batch,
        || {
            kernel_fn(black_box(&lhs), black_box(&rhs), black_box(&mut out_buf))
                .expect("binary kernel");
        },
    );
    kernel_row.peak_tracked_bytes = case_ledger.snapshot().expect("snap").peak_bytes;
    rows.push(kernel_row);

    let mut e2e_row = measure_bench(
        format!("{op_name}_{len}"),
        "alloc_inclusive",
        shapes,
        strides,
        out_bytes,
        0,
        Some(len as f64),
        bin_bytes,
        "3 * N * 4 (2 reads + 1 write)",
        5,
        25,
        batch,
        || {
            let out = op_fn(
                black_box(&lhs),
                black_box(&rhs),
                MemoryCategory::Activations,
                &case_ledger,
            )
            .expect("binary op");
            black_box(&out);
        },
    );
    e2e_row.peak_tracked_bytes = case_ledger.snapshot().expect("snap").peak_bytes;
    rows.push(e2e_row);
}

#[allow(clippy::cast_precision_loss)]
fn push_silu_case(rows: &mut Vec<BenchRow>, len: usize) {
    let case_ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let input = Tensor::from_vec(
        deterministic_vec(len, 0.1),
        [len],
        MemoryCategory::Activations,
        &case_ledger,
    )
    .expect("input");
    let mut out_buf = vec![0.0_f32; len];
    let batch = if len <= 4_096 { 50 } else { 1 };
    let out_bytes = len * 4;
    let unary_bytes = (2 * len * 4) as f64;
    let shape = format!("[{len}]");
    let stride = format_strides(&input);

    let mut kernel_row = measure_bench(
        format!("silu_{len}"),
        "kernel_only",
        shape.clone(),
        stride.clone(),
        0,
        0,
        None,
        unary_bytes,
        "2 * N * 4 (1 read + 1 write)",
        5,
        25,
        batch,
        || {
            silu_into(black_box(&input), black_box(&mut out_buf)).expect("silu_into");
        },
    );
    kernel_row.peak_tracked_bytes = case_ledger.snapshot().expect("snap").peak_bytes;
    rows.push(kernel_row);

    let mut e2e_row = measure_bench(
        format!("silu_{len}"),
        "alloc_inclusive",
        shape,
        stride,
        out_bytes,
        0,
        None,
        unary_bytes,
        "2 * N * 4 (1 read + 1 write)",
        5,
        25,
        batch,
        || {
            let out =
                silu(black_box(&input), MemoryCategory::Activations, &case_ledger).expect("silu");
            black_box(&out);
        },
    );
    e2e_row.peak_tracked_bytes = case_ledger.snapshot().expect("snap").peak_bytes;
    rows.push(e2e_row);
}

fn run_elementwise_benches(rows: &mut Vec<BenchRow>) {
    for &len in &[256_usize, 4_096, 65_536, 1_048_576] {
        push_binary_case(rows, "add", len, add_into, add);
        push_binary_case(rows, "mul", len, mul_into, mul);
        push_silu_case(rows, len);
    }
}

#[allow(clippy::cast_precision_loss)]
fn run_softmax_benches(rows: &mut Vec<BenchRow>) {
    for &(row_count, col_count) in &[(1_usize, 128_usize), (32, 128), (32, 2048), (8, 4096)] {
        let case_ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let numel = row_count * col_count;
        let input = Tensor::from_vec(
            deterministic_vec(numel, 0.05),
            [row_count, col_count],
            MemoryCategory::Activations,
            &case_ledger,
        )
        .expect("input");
        let mut out_buf = vec![0.0_f32; numel];
        let batch = if numel <= 4_096 { 50 } else { 1 };
        let out_bytes = numel * 4;
        let bytes_moved = (2 * numel * 4) as f64;
        let s_shape = format!("[{row_count}, {col_count}]");
        let s_stride = format_strides(&input);

        let mut kernel_row = measure_bench(
            format!("softmax_{row_count}x{col_count}"),
            "kernel_only",
            s_shape.clone(),
            s_stride.clone(),
            0,
            0,
            None,
            bytes_moved,
            "2 * M * N * 4 (logical 1 read + 1 write)",
            5,
            20,
            batch,
            || {
                softmax_into(black_box(&input), 1, black_box(&mut out_buf)).expect("softmax_into");
            },
        );
        kernel_row.peak_tracked_bytes = case_ledger.snapshot().expect("snap").peak_bytes;
        rows.push(kernel_row);

        let mut e2e_row = measure_bench(
            format!("softmax_{row_count}x{col_count}"),
            "alloc_inclusive",
            s_shape,
            s_stride,
            out_bytes,
            0,
            None,
            bytes_moved,
            "2 * M * N * 4 (logical 1 read + 1 write)",
            5,
            20,
            batch,
            || {
                let out = softmax(
                    black_box(&input),
                    1,
                    MemoryCategory::Activations,
                    &case_ledger,
                )
                .expect("softmax");
                black_box(&out);
            },
        );
        e2e_row.peak_tracked_bytes = case_ledger.snapshot().expect("snap").peak_bytes;
        rows.push(e2e_row);
    }
}

#[allow(clippy::cast_precision_loss)]
fn run_rmsnorm_benches(rows: &mut Vec<BenchRow>) {
    let row_count = 32_usize;
    for &hidden_dim in &[256_usize, 1024, 2048, 4096] {
        let case_ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let numel = row_count * hidden_dim;
        let input = Tensor::from_vec(
            deterministic_vec(numel, 0.03),
            [row_count, hidden_dim],
            MemoryCategory::Activations,
            &case_ledger,
        )
        .expect("input");
        let weight = Tensor::from_vec(
            deterministic_vec(hidden_dim, 1.0),
            [hidden_dim],
            MemoryCategory::Weights,
            &case_ledger,
        )
        .expect("weight");
        let mut out_buf = vec![0.0_f32; numel];
        let batch = if numel <= 8_192 { 25 } else { 1 };
        let out_bytes = numel * 4;
        let bytes_moved = ((2 * numel + hidden_dim) * 4) as f64;
        let shapes = format!("[{row_count}, {hidden_dim}], [{hidden_dim}]");
        let strides = format!("{}, {}", format_strides(&input), format_strides(&weight));

        let mut kernel_row = measure_bench(
            format!("rmsnorm_{row_count}x{hidden_dim}"),
            "kernel_only",
            shapes.clone(),
            strides.clone(),
            0,
            0,
            None,
            bytes_moved,
            "(2 * M * D + D) * 4 (read x + read w + write out)",
            5,
            20,
            batch,
            || {
                rmsnorm_into(
                    black_box(&input),
                    Some(&weight),
                    1e-6,
                    black_box(&mut out_buf),
                )
                .expect("rmsnorm_into");
            },
        );
        kernel_row.peak_tracked_bytes = case_ledger.snapshot().expect("snap").peak_bytes;
        rows.push(kernel_row);

        let mut e2e_row = measure_bench(
            format!("rmsnorm_{row_count}x{hidden_dim}"),
            "alloc_inclusive",
            shapes,
            strides,
            out_bytes,
            0,
            None,
            bytes_moved,
            "(2 * M * D + D) * 4 (read x + read w + write out)",
            5,
            20,
            batch,
            || {
                let out = rmsnorm(
                    black_box(&input),
                    Some(&weight),
                    1e-6,
                    MemoryCategory::Activations,
                    &case_ledger,
                )
                .expect("rmsnorm");
                black_box(&out);
            },
        );
        e2e_row.peak_tracked_bytes = case_ledger.snapshot().expect("snap").peak_bytes;
        rows.push(e2e_row);
    }
}

#[allow(clippy::cast_precision_loss)]
fn run_rope_benches(rows: &mut Vec<BenchRow>) {
    let (batch_size, num_heads) = (1_usize, 8_usize);
    for &(seq_len, head_dim) in &[(1_usize, 64_usize), (64, 64), (1, 128), (64, 128)] {
        let case_ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let numel = batch_size * num_heads * seq_len * head_dim;
        let input = Tensor::from_vec(
            deterministic_vec(numel, 0.2),
            [batch_size, num_heads, seq_len, head_dim],
            MemoryCategory::Activations,
            &case_ledger,
        )
        .expect("input");
        let cfg = RopeConfig::split_half(head_dim, 10_000.0);
        let mut out_buf = vec![0.0_f32; numel];
        let batch = if numel <= 1_024 { 50 } else { 1 };
        let out_bytes = numel * 4;
        let bytes_moved = (2 * numel * 4) as f64;
        let shape_s = format!("[{batch_size}, {num_heads}, {seq_len}, {head_dim}]");
        let stride_s = format_strides(&input);

        let mut kernel_row = measure_bench(
            format!("rope_s{seq_len}_d{head_dim}"),
            "kernel_only",
            shape_s.clone(),
            stride_s.clone(),
            0,
            0,
            None,
            bytes_moved,
            "2 * N * 4 (1 read + 1 write)",
            5,
            20,
            batch,
            || {
                rope_into(
                    black_box(&input),
                    RopePositions::Offset(16),
                    cfg,
                    black_box(&mut out_buf),
                )
                .expect("rope_into");
            },
        );
        kernel_row.peak_tracked_bytes = case_ledger.snapshot().expect("snap").peak_bytes;
        rows.push(kernel_row);

        let mut e2e_row = measure_bench(
            format!("rope_s{seq_len}_d{head_dim}"),
            "alloc_inclusive",
            shape_s,
            stride_s,
            out_bytes,
            0,
            None,
            bytes_moved,
            "2 * N * 4 (1 read + 1 write)",
            5,
            20,
            batch,
            || {
                let out = rope(
                    black_box(&input),
                    RopePositions::Offset(16),
                    cfg,
                    MemoryCategory::Activations,
                    &case_ledger,
                )
                .expect("rope");
                black_box(&out);
            },
        );
        e2e_row.peak_tracked_bytes = case_ledger.snapshot().expect("snap").peak_bytes;
        rows.push(e2e_row);
    }
}

#[allow(clippy::cast_precision_loss)]
fn run_matmul_benches(rows: &mut Vec<BenchRow>) {
    let matmul_cases = [
        (
            "matmul_64x64x64",
            64_usize,
            64_usize,
            64_usize,
            false,
            10_usize,
            20_usize,
        ),
        ("matmul_128x128x128", 128, 128, 128, false, 3, 15),
        ("matmul_256x256x256", 256, 256, 256, false, 2, 11),
        ("matmul_rect_16x256x512", 16, 256, 512, false, 3, 15),
        ("matmul_rect_32x512x256", 32, 512, 256, false, 2, 11),
        ("matmul_transposed_w_32x512x256", 32, 512, 256, true, 2, 11),
    ];

    for (name, m_rows, k_inner, n_cols, transpose_rhs, warmup, samples) in matmul_cases {
        let case_ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let lhs = Tensor::from_vec(
            deterministic_vec(m_rows * k_inner, 0.01),
            [m_rows, k_inner],
            MemoryCategory::Activations,
            &case_ledger,
        )
        .expect("lhs");
        let rhs_raw = if transpose_rhs {
            Tensor::from_vec(
                deterministic_vec(n_cols * k_inner, -0.02),
                [n_cols, k_inner],
                MemoryCategory::Weights,
                &case_ledger,
            )
            .expect("rhs_raw")
        } else {
            Tensor::from_vec(
                deterministic_vec(k_inner * n_cols, -0.02),
                [k_inner, n_cols],
                MemoryCategory::Weights,
                &case_ledger,
            )
            .expect("rhs_raw")
        };
        let rhs = if transpose_rhs {
            rhs_raw.transpose(0, 1).expect("t")
        } else {
            rhs_raw.clone()
        };

        let mut out_buf = vec![0.0_f32; m_rows * n_cols];
        let out_bytes = m_rows * n_cols * 4;
        let flops = (2 * m_rows * n_cols * k_inner) as f64;
        let bytes_moved = ((m_rows * k_inner + k_inner * n_cols + m_rows * n_cols) * 4) as f64;
        let shapes = format!("[{m_rows}, {k_inner}] x [{k_inner}, {n_cols}]");
        let strides = format!("{}, {}", format_strides(&lhs), format_strides(&rhs));

        let mut kernel_row = measure_bench(
            name,
            "kernel_only",
            shapes.clone(),
            strides.clone(),
            0,
            0,
            Some(flops),
            bytes_moved,
            "(M*K + K*N + M*N) * 4 (logical tensor traffic)",
            warmup,
            samples,
            1,
            || {
                matmul_into(black_box(&lhs), black_box(&rhs), black_box(&mut out_buf))
                    .expect("matmul_into");
            },
        );
        kernel_row.peak_tracked_bytes = case_ledger.snapshot().expect("snap").peak_bytes;
        rows.push(kernel_row);

        let mut e2e_row = measure_bench(
            name,
            "alloc_inclusive",
            shapes,
            strides,
            out_bytes,
            0,
            Some(flops),
            bytes_moved,
            "(M*K + K*N + M*N) * 4 (logical tensor traffic)",
            warmup,
            samples,
            1,
            || {
                let out = matmul(
                    black_box(&lhs),
                    black_box(&rhs),
                    MemoryCategory::Activations,
                    &case_ledger,
                )
                .expect("matmul");
                black_box(&out);
            },
        );
        e2e_row.peak_tracked_bytes = case_ledger.snapshot().expect("snap").peak_bytes;
        rows.push(e2e_row);
    }
}

#[allow(clippy::cast_precision_loss)]
fn run_matvec_benches(rows: &mut Vec<BenchRow>) {
    for &(out_features, in_features) in &[(1024_usize, 1024_usize), (2048, 2048), (4096, 4096)] {
        let case_ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let weights = Tensor::from_vec(
            deterministic_vec(out_features * in_features, 0.01),
            [out_features, in_features],
            MemoryCategory::Weights,
            &case_ledger,
        )
        .expect("weights");
        let vec_in = Tensor::from_vec(
            deterministic_vec(in_features, 0.05),
            [in_features],
            MemoryCategory::Activations,
            &case_ledger,
        )
        .expect("vec_in");
        let mut out_buf = vec![0.0_f32; out_features];
        let out_bytes = out_features * 4;
        let flops = (2 * out_features * in_features) as f64;
        let bytes_moved = ((out_features * in_features + in_features + out_features) * 4) as f64;
        let shapes = format!("[{out_features}, {in_features}] x [{in_features}]");
        let strides = format!("{}, {}", format_strides(&weights), format_strides(&vec_in));
        let (warmup, samples) = if out_features <= 2048 {
            (3, 15)
        } else {
            (2, 11)
        };

        let mut kernel_row = measure_bench(
            format!("matvec_{out_features}x{in_features}"),
            "kernel_only",
            shapes.clone(),
            strides.clone(),
            0,
            0,
            Some(flops),
            bytes_moved,
            "(M*K + K + M) * 4 (read weight + read vec + write out)",
            warmup,
            samples,
            1,
            || {
                matvec_into(
                    black_box(&weights),
                    black_box(&vec_in),
                    black_box(&mut out_buf),
                )
                .expect("matvec_into");
            },
        );
        kernel_row.peak_tracked_bytes = case_ledger.snapshot().expect("snap").peak_bytes;
        rows.push(kernel_row);

        let mut e2e_row = measure_bench(
            format!("matvec_{out_features}x{in_features}"),
            "alloc_inclusive",
            shapes,
            strides,
            out_bytes,
            0,
            Some(flops),
            bytes_moved,
            "(M*K + K + M) * 4 (read weight + read vec + write out)",
            warmup,
            samples,
            1,
            || {
                let out = matvec(
                    black_box(&weights),
                    black_box(&vec_in),
                    MemoryCategory::Activations,
                    &case_ledger,
                )
                .expect("matvec");
                black_box(&out);
            },
        );
        e2e_row.peak_tracked_bytes = case_ledger.snapshot().expect("snap").peak_bytes;
        rows.push(e2e_row);
    }
}

struct EnvMeta<'a> {
    os: &'a str,
    arch: &'a str,
    cpu_model: &'a str,
    cores: usize,
    rustc: &'a str,
    profile: &'a str,
}

fn write_baseline_json(path_str: &str, env: &EnvMeta<'_>, rows: &[BenchRow]) {
    let (commit, dirty) = git_commit();
    let mut json = String::from("{\n");
    json.push_str("  \"schema_version\": \"0.1.0\",\n");
    json.push_str("  \"phase\": \"Phase 2A\",\n");
    let _ = writeln!(json, "  \"git_commit\": \"{commit}\",");
    let _ = writeln!(json, "  \"git_dirty\": {dirty},");
    json.push_str("  \"environment\": {\n");
    let _ = writeln!(json, "    \"os\": \"{}\",", env.os);
    let _ = writeln!(json, "    \"arch\": \"{}\",", env.arch);
    let _ = writeln!(
        json,
        "    \"cpu_model\": \"{}\",",
        env.cpu_model.replace('"', "\\\"")
    );
    let _ = writeln!(json, "    \"logical_cores\": {},", env.cores);
    let _ = writeln!(
        json,
        "    \"rustc\": \"{}\",",
        env.rustc.replace('"', "\\\"")
    );
    let _ = writeln!(json, "    \"build_profile\": \"{}\"", env.profile);
    json.push_str("  },\n");
    json.push_str("  \"timing_methodology\": \"std::time::Instant in release profile; inputs allocated outside timed loop; kernel_only measures *_into into pre-allocated output slice while alloc_inclusive measures ops::* including MemoryLedger reservation, allocation, kernel, and output drop\",\n");
    json.push_str("  \"benchmarks\": [\n");
    for (idx, r) in rows.iter().enumerate() {
        let comma = if idx + 1 == rows.len() { "" } else { "," };
        let gflops_str = r
            .effective_gflops
            .map_or_else(|| "null".to_string(), |v| format!("{v:.4}"));
        let gbs_str = r
            .effective_gb_s
            .map_or_else(|| "null".to_string(), |v| format!("{v:.4}"));
        let _ = writeln!(
            json,
            "    {{\n\
             \x20     \"name\": \"{}\",\n\
             \x20     \"mode\": \"{}\",\n\
             \x20     \"input_shapes\": \"{}\",\n\
             \x20     \"input_strides\": \"{}\",\n\
             \x20     \"dtype\": \"{}\",\n\
             \x20     \"managed_output_bytes\": {},\n\
             \x20     \"peak_tracked_bytes\": {},\n\
             \x20     \"warmup_iters\": {},\n\
             \x20     \"timed_samples\": {},\n\
             \x20     \"min_ns\": {:.2},\n\
             \x20     \"median_ns\": {:.2},\n\
             \x20     \"p95_ns\": {:.2},\n\
             \x20     \"max_ns\": {:.2},\n\
             \x20     \"effective_gflops\": {gflops_str},\n\
             \x20     \"effective_gb_s\": {gbs_str},\n\
             \x20     \"byte_formula\": \"{}\"\n\
             \x20   }}{comma}",
            r.name,
            r.mode,
            r.input_shapes,
            r.input_strides,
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

    let out_path = Path::new(path_str);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("create baseline dir");
    }
    fs::write(out_path, json).expect("write baseline json");
    println!("\nWrote Phase 2A baseline JSON to {}", out_path.display());
}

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

    println!("=== Project Mnemosyne Phase 2A Scalar Benchmarks ===");
    println!("OS / Arch:     {os} / {arch}");
    println!("CPU Model:     {cpu_model}");
    println!("Logical Cores: {cores}");
    println!("Rustc:         {rustc}");
    println!("Build Profile: {profile}");
    println!(
        "Timing Method: std::time::Instant; inputs constructed outside timed region; \
         kernel_only vs alloc_inclusive reported separately"
    );
    println!();

    let mut rows = Vec::new();
    run_elementwise_benches(&mut rows);
    run_softmax_benches(&mut rows);
    run_rmsnorm_benches(&mut rows);
    run_rope_benches(&mut rows);
    run_matmul_benches(&mut rows);
    run_matvec_benches(&mut rows);

    println!(
        "{:<34} {:<15} {:>11} {:>11} {:>8} {:>8} {:>9}",
        "Benchmark", "Mode", "Med(us)", "P95(us)", "GFLOP/s", "GB/s", "Out(B)"
    );
    println!("{}", "-".repeat(102));
    for r in &rows {
        let gf = r
            .effective_gflops
            .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
        let gb = r
            .effective_gb_s
            .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
        println!(
            "{:<34} {:<15} {:>11.2} {:>11.2} {:>8} {:>8} {:>9}",
            r.name,
            r.mode,
            r.median_ns / 1000.0,
            r.p95_ns / 1000.0,
            gf,
            gb,
            r.managed_output_bytes
        );
    }

    if let Some(path_str) = baseline_out {
        let env = EnvMeta {
            os,
            arch,
            cpu_model: &cpu_model,
            cores,
            rustc: &rustc,
            profile,
        };
        write_baseline_json(&path_str, &env, &rows);
    }
}
