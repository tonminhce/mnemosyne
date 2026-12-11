//! Executed `PyTorch` numerical parity tests for Phase 2B operators
//! (`sub`, `div`, `scale`, `cat`, `linear`, batched `matmul`, `repeat_kv`,
//! `causal_mask`, and GQA/MHA `scaled_dot_product_attention`).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, Result, Tensor};
use mnemosyne_cpu::{
    causal_mask, div, linear, matmul, repeat_kv, scale, scaled_dot_product_attention, sub,
};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Phase2bOracleFixture {
    parity_cases: Vec<ParityCase>,
    error_cases: Vec<ErrorCase>,
}

#[derive(Debug, Deserialize)]
struct ParityCase {
    name: String,
    op: String,
    inputs: serde_json::Value,
    params: serde_json::Value,
    expected: ExpectedOutput,
}

#[derive(Debug, Deserialize)]
struct ErrorCase {
    name: String,
    op: String,
    inputs: serde_json::Value,
    params: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct ExpectedOutput {
    shape: Vec<usize>,
    strides: Vec<usize>,
    data: Vec<JsonFloat>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum JsonFloat {
    Number(f64),
    Special(String),
}

impl JsonFloat {
    #[allow(clippy::cast_possible_truncation)]
    fn to_f32(&self) -> f32 {
        match self {
            Self::Number(v) => *v as f32,
            Self::Special(s) => match s.as_str() {
                "NaN" => f32::NAN,
                "Infinity" => f32::INFINITY,
                "-Infinity" => f32::NEG_INFINITY,
                other => panic!("unknown special float token: {other}"),
            },
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum JsonElem {
    Int(i32),
    Float(JsonFloat),
}

#[derive(Debug, Deserialize)]
struct TensorSpec {
    dtype: String,
    base_shape: Vec<usize>,
    base_data: Vec<JsonElem>,
    view_ops: Vec<ViewOp>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum ViewOp {
    Transpose {
        dim0: usize,
        dim1: usize,
    },
    Permute {
        axes: Vec<usize>,
    },
    Narrow {
        axis: usize,
        start: usize,
        len: usize,
    },
    Slice {
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
    },
    View {
        shape: Vec<usize>,
    },
}

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("phase2b_attention_oracle.json")
}

fn build_tensor_from_spec(spec: &TensorSpec, ledger: &Arc<MemoryLedger>) -> Result<Tensor> {
    let mut t = match spec.dtype.as_str() {
        "f32" => {
            let data: Vec<f32> = spec
                .base_data
                .iter()
                .map(|e| match e {
                    #[allow(clippy::cast_precision_loss)]
                    JsonElem::Int(i) => *i as f32,
                    JsonElem::Float(jf) => jf.to_f32(),
                })
                .collect();
            Tensor::from_vec(
                data,
                spec.base_shape.clone(),
                MemoryCategory::Activations,
                ledger,
            )?
        }
        "i32" => {
            let data: Vec<i32> = spec
                .base_data
                .iter()
                .map(|e| match e {
                    JsonElem::Int(i) => *i,
                    JsonElem::Float(_) => panic!("unexpected float in i32 tensor spec"),
                })
                .collect();
            Tensor::from_vec_i32(
                data,
                spec.base_shape.clone(),
                MemoryCategory::Activations,
                ledger,
            )?
        }
        other => panic!("unsupported dtype in fixture: {other}"),
    };

    for op in &spec.view_ops {
        t = match op {
            ViewOp::Transpose { dim0, dim1 } => t.transpose(*dim0, *dim1)?,
            ViewOp::Permute { axes } => t.permute(axes)?,
            ViewOp::Narrow { axis, start, len } => t.narrow(*axis, *start, *len)?,
            ViewOp::Slice {
                axis,
                start,
                end,
                step,
            } => t.slice(*axis, *start, *end, *step)?,
            ViewOp::View { shape } => t.view(shape.clone())?,
        };
    }

    Ok(t)
}

fn get_tensor_field(obj: &serde_json::Value, key: &str, ledger: &Arc<MemoryLedger>) -> Tensor {
    let spec: TensorSpec = serde_json::from_value(obj[key].clone())
        .unwrap_or_else(|e| panic!("failed to parse tensor spec '{key}': {e}"));
    build_tensor_from_spec(&spec, ledger).expect("fixture input tensor must build")
}

#[allow(clippy::cast_possible_truncation)]
fn execute_op(
    op: &str,
    inputs: &serde_json::Value,
    params: &serde_json::Value,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    match op {
        "sub" => {
            let lhs = get_tensor_field(inputs, "lhs", ledger);
            let rhs = get_tensor_field(inputs, "rhs", ledger);
            sub(&lhs, &rhs, MemoryCategory::Activations, ledger)
        }
        "div" => {
            let lhs = get_tensor_field(inputs, "lhs", ledger);
            let rhs = get_tensor_field(inputs, "rhs", ledger);
            div(&lhs, &rhs, MemoryCategory::Activations, ledger)
        }
        "scale" => {
            let input = get_tensor_field(inputs, "input", ledger);
            let factor = params["factor"].as_f64().expect("factor") as f32;
            scale(&input, factor, MemoryCategory::Activations, ledger)
        }
        "cat" => {
            let specs: Vec<TensorSpec> =
                serde_json::from_value(inputs["tensors"].clone()).expect("tensors");
            let built: Vec<Tensor> = specs
                .iter()
                .map(|s| build_tensor_from_spec(s, ledger).expect("cat tensor"))
                .collect();
            let refs: Vec<&Tensor> = built.iter().collect();
            let axis = usize::try_from(params["axis"].as_u64().expect("axis")).expect("axis usize");
            Tensor::cat(&refs, axis, MemoryCategory::Activations, ledger)
        }
        "linear" => {
            let input = get_tensor_field(inputs, "input", ledger);
            let weight = get_tensor_field(inputs, "weight", ledger);
            let bias = if inputs["bias"].is_null() {
                None
            } else {
                Some(get_tensor_field(inputs, "bias", ledger))
            };
            linear(
                &input,
                &weight,
                bias.as_ref(),
                MemoryCategory::Activations,
                ledger,
            )
        }
        "matmul" => {
            let lhs = get_tensor_field(inputs, "lhs", ledger);
            let rhs = get_tensor_field(inputs, "rhs", ledger);
            matmul(&lhs, &rhs, MemoryCategory::Activations, ledger)
        }
        "repeat_kv" => {
            let kv = get_tensor_field(inputs, "kv", ledger);
            let n_rep =
                usize::try_from(params["n_rep"].as_u64().expect("n_rep")).expect("n_rep usize");
            repeat_kv(&kv, n_rep, MemoryCategory::Activations, ledger)
        }
        "causal_mask" => {
            let q_len =
                usize::try_from(params["q_len"].as_u64().expect("q_len")).expect("q_len usize");
            let kv_len =
                usize::try_from(params["kv_len"].as_u64().expect("kv_len")).expect("kv_len usize");
            let past_len = usize::try_from(params["past_len"].as_u64().expect("past_len"))
                .expect("past_len usize");
            causal_mask(q_len, kv_len, past_len, MemoryCategory::Activations, ledger)
        }
        "sdpa" => {
            let q = get_tensor_field(inputs, "q", ledger);
            let k = get_tensor_field(inputs, "k", ledger);
            let v = get_tensor_field(inputs, "v", ledger);
            let mask = if inputs["attn_mask"].is_null() {
                None
            } else {
                Some(get_tensor_field(inputs, "attn_mask", ledger))
            };
            let is_causal = params["is_causal"].as_bool().expect("is_causal");
            let past_len = usize::try_from(params["past_len"].as_u64().expect("past_len"))
                .expect("past_len usize");
            let scale_val = if params["scale"].is_null() {
                None
            } else {
                let jf: JsonFloat = serde_json::from_value(params["scale"].clone()).expect("scale");
                Some(jf.to_f32())
            };
            scaled_dot_product_attention(
                &q,
                &k,
                &v,
                mask.as_ref(),
                is_causal,
                past_len,
                scale_val,
                MemoryCategory::Activations,
                ledger,
            )
        }
        other => panic!("unknown operator: {other}"),
    }
}

fn tolerances_for(op: &str) -> (f32, f32) {
    match op {
        "sub" | "div" | "scale" => (1e-6, 1e-5),
        "cat" | "repeat_kv" | "causal_mask" => (0.0, 0.0),
        "linear" | "matmul" | "sdpa" => (1e-4, 1e-4),
        other => panic!("no tolerance documented for {other}"),
    }
}

#[test]
fn pytorch_phase2b_parity_cases() {
    let raw = fs::read_to_string(fixture_path()).expect("read phase2b_attention_oracle.json");
    let fixture: Phase2bOracleFixture = serde_json::from_str(&raw).expect("parse oracle JSON");
    assert!(fixture.parity_cases.len() >= 19);

    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let mut err_stats: BTreeMap<String, (f32, f32)> = BTreeMap::new();

    for case in &fixture.parity_cases {
        let out = execute_op(&case.op, &case.inputs, &case.params, &ledger)
            .unwrap_or_else(|e| panic!("[{}/{}] op failed: {e}", case.op, case.name));

        assert_eq!(
            out.shape().dims(),
            case.expected.shape.as_slice(),
            "[{}] shape mismatch",
            case.name
        );
        assert_eq!(
            out.strides().as_slice(),
            case.expected.strides.as_slice(),
            "[{}] strides mismatch",
            case.name
        );
        assert!(out.is_contiguous(), "[{}] output not contiguous", case.name);

        let actual = out.to_vec_f32().expect("to_vec_f32");
        let expected: Vec<f32> = case.expected.data.iter().map(JsonFloat::to_f32).collect();
        assert_eq!(actual.len(), expected.len(), "[{}] len mismatch", case.name);

        let (atol, rtol) = tolerances_for(&case.op);
        let entry = err_stats
            .entry(case.op.clone())
            .or_insert((0.0_f32, 0.0_f32));

        for (idx, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            if e.is_nan() {
                assert!(
                    a.is_nan(),
                    "[{}] elem {idx}: expected NaN, got {a}",
                    case.name
                );
                continue;
            }
            if e.is_infinite() {
                assert!(
                    a.is_infinite() && a.is_sign_positive() == e.is_sign_positive(),
                    "[{}] elem {idx}: expected {e}, got {a}",
                    case.name
                );
                continue;
            }
            assert!(
                a.is_finite(),
                "[{}] elem {idx}: expected finite {e}, got {a}",
                case.name
            );
            let abs_err = (a - e).abs();
            let rel_err = abs_err / e.abs().max(1e-12);
            entry.0 = entry.0.max(abs_err);
            entry.1 = entry.1.max(rel_err);

            assert!(
                abs_err <= atol || rel_err <= rtol,
                "[{}] elem {idx}: actual={a} expected={e} (abs={abs_err:e}, rel={rel_err:e}, atol={atol:e}, rtol={rtol:e})",
                case.name
            );
        }
    }

    for (op, (max_abs, max_rel)) in &err_stats {
        println!("[phase2b_parity] {op:<12} max_abs={max_abs:e}  max_rel={max_rel:e}");
    }
    assert_eq!(ledger.snapshot().expect("snap").total_bytes, 0);
}

#[test]
fn pytorch_phase2b_error_cases() {
    let raw = fs::read_to_string(fixture_path()).expect("read phase2b_attention_oracle.json");
    let fixture: Phase2bOracleFixture = serde_json::from_str(&raw).expect("parse oracle JSON");
    assert!(fixture.error_cases.len() >= 7);

    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    for case in &fixture.error_cases {
        let before = ledger.snapshot().expect("before").total_bytes;
        let res = execute_op(&case.op, &case.inputs, &case.params, &ledger);
        assert!(
            res.is_err(),
            "[{}] expected error for invalid Phase 2B inputs, got Ok",
            case.name
        );
        let after = ledger.snapshot().expect("after").total_bytes;
        assert_eq!(
            before, after,
            "[{}] error case leaked ledger bytes",
            case.name
        );
    }
}
