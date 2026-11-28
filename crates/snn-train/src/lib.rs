use std::fmt::Write as _;

use snn_core::{preprocess_28x28_to_8x8, HID_SIZE, IN_SIZE, OUT_SIZE, TIME_STEPS};

pub const BETA: f32 = 0.75;
pub const V_TH: f32 = 1.0;
pub const EPOCHS: usize = 20;
pub const BATCH_SIZE: usize = 64;
pub const LR: f32 = 0.003;
pub const WEIGHT_DECAY: f32 = 1e-4;

const IDX_IMAGE_MAGIC: u32 = 2051;
const IDX_LABEL_MAGIC: u32 = 2049;
const MNIST_DIM: u32 = 28;
const MNIST_PIXELS: usize = 784;

/// Deterministic Xorshift64 PRNG for reproducible weight initialization and shuffling.
pub struct Rng(pub u64);

impl Rng {
    /// Advances the PRNG state and returns the next 64-bit integer.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Samples a uniform `f32` in `[low, high)`.
    pub fn uniform(&mut self, low: f32, high: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        low + u * (high - low)
    }

    /// Performs an in-place Fisher-Yates shuffle on `slice`.
    pub fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Preprocessed MNIST sample containing both the packed 8x8 bitmap and float vector.
#[derive(Debug, Clone)]
pub struct Sample {
    pub packed: [u8; 8],
    pub x: [f32; IN_SIZE],
    pub label: usize,
}

/// Parses raw IDX image and label buffers into preprocessed `0..=9` samples.
pub fn parse_mnist_buffers(img_bytes: &[u8], lbl_bytes: &[u8]) -> Result<Vec<Sample>, String> {
    if img_bytes.len() < 16 {
        return Err(format!("image buffer too short: {} bytes", img_bytes.len()));
    }
    if lbl_bytes.len() < 8 {
        return Err(format!("label buffer too short: {} bytes", lbl_bytes.len()));
    }

    let img_magic = u32::from_be_bytes(img_bytes[0..4].try_into().unwrap());
    let img_count = u32::from_be_bytes(img_bytes[4..8].try_into().unwrap()) as usize;
    let rows = u32::from_be_bytes(img_bytes[8..12].try_into().unwrap());
    let cols = u32::from_be_bytes(img_bytes[12..16].try_into().unwrap());

    if img_magic != IDX_IMAGE_MAGIC {
        return Err(format!("invalid image magic: {img_magic}"));
    }
    if rows != MNIST_DIM || cols != MNIST_DIM {
        return Err(format!("unexpected image dimensions: {rows}x{cols}"));
    }

    let lbl_magic = u32::from_be_bytes(lbl_bytes[0..4].try_into().unwrap());
    let lbl_count = u32::from_be_bytes(lbl_bytes[4..8].try_into().unwrap()) as usize;
    if lbl_magic != IDX_LABEL_MAGIC {
        return Err(format!("invalid label magic: {lbl_magic}"));
    }
    if img_count != lbl_count {
        return Err(format!(
            "image/label count mismatch: {img_count} vs {lbl_count}"
        ));
    }

    let expected_img_len = img_count
        .checked_mul(MNIST_PIXELS)
        .and_then(|n| n.checked_add(16))
        .ok_or_else(|| "image buffer size overflow".to_string())?;
    let expected_lbl_len = lbl_count
        .checked_add(8)
        .ok_or_else(|| "label buffer size overflow".to_string())?;

    if img_bytes.len() < expected_img_len {
        return Err(format!(
            "truncated image buffer: expected {expected_img_len}, got {}",
            img_bytes.len()
        ));
    }
    if lbl_bytes.len() < expected_lbl_len {
        return Err(format!(
            "truncated label buffer: expected {expected_lbl_len}, got {}",
            lbl_bytes.len()
        ));
    }

    let mut samples = Vec::with_capacity(img_count);
    for i in 0..img_count {
        let digit = lbl_bytes[8 + i];
        if digit > 9 {
            continue;
        }
        let start = 16 + i * MNIST_PIXELS;
        let raw: &[u8; MNIST_PIXELS] = img_bytes[start..start + MNIST_PIXELS].try_into().unwrap();
        let packed = preprocess_28x28_to_8x8(raw);

        let mut x = [0.0f32; IN_SIZE];
        for r in 0..8 {
            for c in 0..8 {
                if (packed[r] & (0x80 >> c)) != 0 {
                    x[r * 8 + c] = 1.0;
                }
            }
        }
        samples.push(Sample {
            packed,
            x,
            label: digit as usize,
        });
    }
    Ok(samples)
}

#[inline]
fn surrogate_grad(v_pre: f32) -> f32 {
    let denom = 1.0 + 10.0 * (v_pre - V_TH).abs();
    1.0 / (denom * denom)
}

/// Floating-point two-layer LIF SNN (`64 -> 32 -> 10`) trained via BPTT.
pub struct FloatSnn {
    pub w1: [[f32; HID_SIZE]; IN_SIZE],
    pub b1: [f32; HID_SIZE],
    pub w2: [[f32; OUT_SIZE]; HID_SIZE],
    pub b2: [f32; OUT_SIZE],
}

impl FloatSnn {
    /// Initializes weights uniformly within `[-1/sqrt(fan_in), 1/sqrt(fan_in))` and zero biases.
    pub fn new(rng: &mut Rng) -> Self {
        let lim1 = (1.0 / IN_SIZE as f32).sqrt();
        let lim2 = (1.0 / HID_SIZE as f32).sqrt();
        let mut w1 = [[0.0; HID_SIZE]; IN_SIZE];
        let mut w2 = [[0.0; OUT_SIZE]; HID_SIZE];
        for row in &mut w1 {
            for v in row {
                *v = rng.uniform(-lim1, lim1);
            }
        }
        for row in &mut w2 {
            for v in row {
                *v = rng.uniform(-lim2, lim2);
            }
        }
        Self {
            w1,
            b1: [0.0; HID_SIZE],
            w2,
            b2: [0.0; OUT_SIZE],
        }
    }

    /// Runs forward LIF simulation and BPTT gradient accumulation for one sample, returning whether prediction matches `label`.
    pub fn forward_and_backward(
        &self,
        x: &[f32; IN_SIZE],
        label: usize,
        gw1: &mut [[f32; HID_SIZE]; IN_SIZE],
        gb1: &mut [f32; HID_SIZE],
        gw2: &mut [[f32; OUT_SIZE]; HID_SIZE],
        gb2: &mut [f32; OUT_SIZE],
    ) -> bool {
        let mut i1 = self.b1;
        for i in 0..IN_SIZE {
            if x[i] > 0.5 {
                for j in 0..HID_SIZE {
                    i1[j] += self.w1[i][j];
                }
            }
        }

        let mut u1_hist = [[0.0f32; HID_SIZE]; TIME_STEPS];
        let mut v1_pre_hist = [[0.0f32; HID_SIZE]; TIME_STEPS];
        let mut s1_hist = [[0.0f32; HID_SIZE]; TIME_STEPS];
        let mut u2_hist = [[0.0f32; OUT_SIZE]; TIME_STEPS];
        let mut v2_pre_hist = [[0.0f32; OUT_SIZE]; TIME_STEPS];
        let mut s2_hist = [[0.0f32; OUT_SIZE]; TIME_STEPS];

        let mut v1_post = [0.0f32; HID_SIZE];
        let mut v2_post = [0.0f32; OUT_SIZE];
        let mut out_spikes = [0.0f32; OUT_SIZE];

        for t in 0..TIME_STEPS {
            for j in 0..HID_SIZE {
                let u = BETA * v1_post[j] + i1[j];
                u1_hist[t][j] = u;
                let vp = if u > 0.0 { u } else { 0.0 };
                v1_pre_hist[t][j] = vp;
                let s = if vp >= V_TH { 1.0 } else { 0.0 };
                s1_hist[t][j] = s;
                v1_post[j] = vp * (1.0 - s);
            }

            let mut i2 = self.b2;
            for j in 0..HID_SIZE {
                if s1_hist[t][j] > 0.5 {
                    for k in 0..OUT_SIZE {
                        i2[k] += self.w2[j][k];
                    }
                }
            }

            for k in 0..OUT_SIZE {
                let u = BETA * v2_post[k] + i2[k];
                u2_hist[t][k] = u;
                let vp = if u > 0.0 { u } else { 0.0 };
                v2_pre_hist[t][k] = vp;
                let s = if vp >= V_TH { 1.0 } else { 0.0 };
                s2_hist[t][k] = s;
                v2_post[k] = vp * (1.0 - s);
                out_spikes[k] += s;
            }
        }

        let mut logits = [0.0f32; OUT_SIZE];
        let mut max_logit = f32::NEG_INFINITY;
        let mut pred = 0usize;
        for k in 0..OUT_SIZE {
            logits[k] = out_spikes[k] + 0.05 * v2_post[k];
            if logits[k] > max_logit {
                max_logit = logits[k];
                pred = k;
            }
        }

        let mut probs = [0.0f32; OUT_SIZE];
        let mut sum_exp = 0.0f32;
        for k in 0..OUT_SIZE {
            probs[k] = (logits[k] - max_logit).exp();
            sum_exp += probs[k];
        }
        let mut dlogits = [0.0f32; OUT_SIZE];
        for k in 0..OUT_SIZE {
            dlogits[k] = probs[k] / sum_exp - if k == label { 1.0 } else { 0.0 };
        }

        let mut dv2_next = [0.0f32; OUT_SIZE];
        for k in 0..OUT_SIZE {
            dv2_next[k] = 0.05 * dlogits[k];
        }
        let mut dv1_next = [0.0f32; HID_SIZE];
        let mut di1 = [0.0f32; HID_SIZE];

        for t in (0..TIME_STEPS).rev() {
            let mut du2 = [0.0f32; OUT_SIZE];
            for k in 0..OUT_SIZE {
                let dv_pre = dlogits[k] * surrogate_grad(v2_pre_hist[t][k])
                    + dv2_next[k] * (1.0 - s2_hist[t][k]);
                let du = if u2_hist[t][k] > 0.0 { dv_pre } else { 0.0 };
                du2[k] = du;
                gb2[k] += du;
                dv2_next[k] = BETA * du;
            }

            let mut ds1 = [0.0f32; HID_SIZE];
            for j in 0..HID_SIZE {
                let s1_active = s1_hist[t][j] > 0.5;
                let mut acc = 0.0f32;
                for k in 0..OUT_SIZE {
                    if s1_active {
                        gw2[j][k] += du2[k];
                    }
                    acc += du2[k] * self.w2[j][k];
                }
                ds1[j] = acc;
            }

            for j in 0..HID_SIZE {
                let dv_pre = ds1[j] * surrogate_grad(v1_pre_hist[t][j])
                    + dv1_next[j] * (1.0 - s1_hist[t][j]);
                let du = if u1_hist[t][j] > 0.0 { dv_pre } else { 0.0 };
                di1[j] += du;
                dv1_next[j] = BETA * du;
            }
        }

        for j in 0..HID_SIZE {
            gb1[j] += di1[j];
        }
        for i in 0..IN_SIZE {
            if x[i] > 0.5 {
                for j in 0..HID_SIZE {
                    gw1[i][j] += di1[j];
                }
            }
        }

        pred == label
    }

    /// Evaluates float model accuracy on a slice of samples.
    pub fn eval_float(&self, samples: &[Sample]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut dummy_gw1 = [[0.0; HID_SIZE]; IN_SIZE];
        let mut dummy_gb1 = [0.0; HID_SIZE];
        let mut dummy_gw2 = [[0.0; OUT_SIZE]; HID_SIZE];
        let mut dummy_gb2 = [0.0; OUT_SIZE];
        let mut correct = 0usize;
        for s in samples {
            if self.forward_and_backward(
                &s.x,
                s.label,
                &mut dummy_gw1,
                &mut dummy_gb1,
                &mut dummy_gw2,
                &mut dummy_gb2,
            ) {
                correct += 1;
            }
        }
        correct as f32 / samples.len() as f32
    }
}

/// Applies one Adam optimization step (with optional L2 weight decay).
pub fn adam_update(param: &mut f32, grad: f32, m: &mut f32, v: &mut f32, step: usize, decay: bool) {
    let g = if decay {
        grad + WEIGHT_DECAY * (*param)
    } else {
        grad
    };
    *m = 0.9 * (*m) + 0.1 * g;
    *v = 0.999 * (*v) + 0.001 * g * g;
    let m_hat = *m / (1.0 - 0.9f32.powi(step as i32));
    let v_hat = *v / (1.0 - 0.999f32.powi(step as i32));
    *param -= LR * m_hat / (v_hat.sqrt() + 1e-8);
}

/// Quantizes a layer's weights to `i8` (`[-127, 127]`) and biases/threshold to `i16` (`<= 8000` scale cap).
pub fn quantize_layer<const R: usize, const C: usize>(
    w: &[[f32; C]; R],
    b: &[f32; C],
) -> ([[i8; C]; R], [i16; C], i16) {
    let mut max_w = 1e-5f32;
    for row in w {
        for &v in row {
            max_w = max_w.max(v.abs());
        }
    }
    let mut scale = 127.0 / max_w;

    // Keep threshold and bias scaled safely within signed 16-bit arithmetic bounds on 8051.
    let mut max_aux = V_TH;
    for &v in b {
        max_aux = max_aux.max(v.abs());
    }
    if max_aux * scale > 8000.0 {
        scale = 8000.0 / max_aux;
    }

    let mut w_q = [[0i8; C]; R];
    for r in 0..R {
        for c in 0..C {
            w_q[r][c] = (w[r][c] * scale).round().clamp(-127.0, 127.0) as i8;
        }
    }
    let mut b_q = [0i16; C];
    for c in 0..C {
        b_q[c] = (b[c] * scale).round().clamp(-30000.0, 30000.0) as i16;
    }
    let vth_q = (V_TH * scale).round().clamp(1.0, 30000.0) as i16;
    (w_q, b_q, vth_q)
}

fn push_c_i8_matrix<const R: usize, const C: usize>(
    out: &mut String,
    code_kw: &str,
    name: &str,
    mat: &[[i8; C]; R],
) {
    writeln!(out, "const int8_t {code_kw} {name}[{R}][{C}] = {{").unwrap();
    for row in mat {
        out.push_str("    {");
        for (idx, val) in row.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            write!(out, "{val:4}").unwrap();
        }
        out.push_str("},\n");
    }
    out.push_str("};\n\n");
}

fn push_c_i16_array<const N: usize>(out: &mut String, code_kw: &str, name: &str, arr: &[i16; N]) {
    write!(out, "const int16_t {code_kw} {name}[{N}] = {{").unwrap();
    for (idx, val) in arr.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        write!(out, "{val}").unwrap();
    }
    out.push_str("};\n\n");
}

/// Formats quantized weights and thresholds as a C header compatible with SDCC/host GCC or Keil C51.
pub fn format_c_header(
    use_keil: bool,
    w1: &[[i8; HID_SIZE]; IN_SIZE],
    b1: &[i16; HID_SIZE],
    vth1: i16,
    w2: &[[i8; OUT_SIZE]; HID_SIZE],
    b2: &[i16; OUT_SIZE],
    vth2: i16,
) -> String {
    let code_kw = if use_keil { "code" } else { "__code" };
    let mut out = String::with_capacity(16 * 1024);

    out.push_str("#ifndef __SNN_WEIGHTS_H__\n");
    out.push_str("#define __SNN_WEIGHTS_H__\n\n");
    if use_keil {
        out.push_str("typedef unsigned char uint8_t;\n");
        out.push_str("typedef signed char   int8_t;\n");
        out.push_str("typedef int           int16_t;\n\n");
    } else {
        out.push_str("#include <stdint.h>\n\n");
    }

    writeln!(out, "#define SNN_IN_SIZE   {IN_SIZE}").unwrap();
    writeln!(out, "#define SNN_HID_SIZE  {HID_SIZE}").unwrap();
    writeln!(out, "#define SNN_OUT_SIZE  {OUT_SIZE}").unwrap();
    writeln!(out, "#define SNN_STEPS     {TIME_STEPS}").unwrap();
    writeln!(out, "#define SNN_VTH1      {vth1}").unwrap();
    writeln!(out, "#define SNN_VTH2      {vth2}\n").unwrap();

    if !use_keil {
        out.push_str("#ifndef __SDCC\n#ifndef __code\n#define __code\n#endif\n#endif\n\n");
    }

    push_c_i8_matrix(&mut out, code_kw, "SNN_W1", w1);
    push_c_i16_array(&mut out, code_kw, "SNN_B1", b1);
    push_c_i8_matrix(&mut out, code_kw, "SNN_W2", w2);
    push_c_i16_array(&mut out, code_kw, "SNN_B2", b2);
    out.push_str("#endif\n");
    out
}

fn push_rust_i8_matrix<const R: usize, const C: usize>(
    out: &mut String,
    name: &str,
    rows_const: &str,
    cols_const: &str,
    mat: &[[i8; C]; R],
) {
    writeln!(out, "pub static {name}: [[i8; {cols_const}]; {rows_const}] = [").unwrap();
    for row in mat {
        out.push_str("    [");
        for (idx, val) in row.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            write!(out, "{val}").unwrap();
        }
        out.push_str("],\n");
    }
    out.push_str("];\n");
}

fn push_rust_i16_array<const N: usize>(
    out: &mut String,
    name: &str,
    len_const: &str,
    arr: &[i16; N],
) {
    write!(out, "pub static {name}: [i16; {len_const}] = [").unwrap();
    for (idx, val) in arr.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        write!(out, "{val}").unwrap();
    }
    out.push_str("];\n");
}

/// Formats quantized weights and thresholds for `crates/snn-core/src/trained_weights.rs`.
pub fn format_rust_weights(
    w1: &[[i8; HID_SIZE]; IN_SIZE],
    b1: &[i16; HID_SIZE],
    vth1: i16,
    w2: &[[i8; OUT_SIZE]; HID_SIZE],
    b2: &[i16; OUT_SIZE],
    vth2: i16,
) -> String {
    let mut out = String::with_capacity(16 * 1024);
    out.push_str("use crate::{QuantizedSnn, HID_SIZE, IN_SIZE, OUT_SIZE};\n\n");

    push_rust_i8_matrix(&mut out, "W1", "IN_SIZE", "HID_SIZE", w1);
    push_rust_i16_array(&mut out, "B1", "HID_SIZE", b1);
    writeln!(out, "pub const VTH1: i16 = {vth1};\n").unwrap();

    push_rust_i8_matrix(&mut out, "W2", "HID_SIZE", "OUT_SIZE", w2);
    push_rust_i16_array(&mut out, "B2", "OUT_SIZE", b2);
    writeln!(out, "pub const VTH2: i16 = {vth2};\n").unwrap();

    out.push_str("pub static DEFAULT_MODEL: QuantizedSnn<'static> = QuantizedSnn {\n");
    out.push_str("    w1: &W1,\n");
    out.push_str("    b1: &B1,\n");
    out.push_str("    vth1: VTH1,\n");
    out.push_str("    w2: &W2,\n");
    out.push_str("    b2: &B2,\n");
    out.push_str("    vth2: VTH2,\n");
    out.push_str("};\n");
    out
}
