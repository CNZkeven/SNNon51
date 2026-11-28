# STC89C52RC SNN Digit Recognizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a 100% pure-Rust edge SNN training, quantization, and deployment pipeline for 1–9 digit recognition on the STC89C52RC (A2 board), complete with LED screen firmware (8×8 LED matrix + 7-segment display) and an interactive Rust mouse-drawing GUI frontend.

**Architecture:** A `#![no_std]` shared core (`snn-core`) guarantees bit-exact integer LIF inference and 8×8 preprocessing across PC training (`snn-train`), desktop GUI (`snn-gui`), and SDCC 8051 C firmware (`firmware-c51`). A CLI runner (`xtask`) automates MNIST dataset fetching, training, SDCC firmware compilation/limit-checking, `s51` simulation, flashing, and UART testing.

**Tech Stack:** Rust (`stable-x86_64-pc-windows-gnu` with `F:\mingw64\bin\gcc.exe`), `eframe`/`egui`, `serialport`, `flate2`, SDCC (`F:\SDCC\bin\sdcc.exe`), `packihx`, `s51` (`ucsim_51`).

**Spec:** `docs/superpowers/specs/2026-11-28-stc51-snn-digit-recognizer-design.md`

## Global Constraints

- Workspace root: `E:\51test\stc51-snn-rust` (executed inside isolated feature worktree during SDD, merged to `main` on completion).
- Network constants: `IN_SIZE = 64`, `HID_SIZE = 32`, `OUT_SIZE = 9`, `TIME_STEPS = 8`, `BETA = 0.75` (`v - (v >> 2)`), `V_TH = 1.0`.
- Quantization: `w` in `i8` (`[-127, 127]`), `b` in `i16` (`[-30000, 30000]`), `scale = min(127.0 / max_w, 8000.0 / max(V_TH, max_abs_b))`.
- Preprocessing: threshold `> 60`, tight bounding box, centered square pad, 4×4 subsampled area sum `> 896`, packed MSB-first (`0x80 >> ox`) in `[u8; 8]`.
- UART protocol: Image frame `[0xAA, b0..b7, 0x55]` (10 bytes) -> MCU replies ASCII `'1'..'9'`; Command frame `[0xAC, cmd, 0x55]` (`0x01` Matrix, `0x02` 7-Seg, `0x03` Toggle) -> MCU replies `'M'` or `'S'`.
- STC89C52RC resource caps: Flash ROM `<= 8192` bytes, XRAM `<= 256` bytes (`__xdata` SNN buffers = `155` bytes), IRAM `<= 256` bytes (`--model-small`).
- A2 hardware defaults: `12 MHz` crystal (`4800 bps`: `SCON=0x50, TMOD|=0x20, PCON|=0x80, TH1=TL1=0xF3`), optional `-DFOSC_110592` (`9600 bps`: `TH1=TL1=0xFD`). 8×8 LED Matrix (`P0` columns `0x7F..0xFE`, `74HC595` `SER=P3^4, RCLK=P3^5, SRCLK=P3^6` rows `0x01` top .. `0x80` bottom); 7-Segment (`P0` via `74HC245`, `LSA=P2^2, LSB=P2^3, LSC=P2^4`); Mode key `K3 = P3^2` (never use `K1/K2` on `P3.1/P3.0`).
- Build toolchain: `stable-x86_64-pc-windows-gnu` (do not require MSVC `link.exe`).

## Review Focus

1. Blank / all-zero image (`[0u8; 784]` or `[0u8; 8]`): `preprocess_28x28_to_8x8` must return `[0u8; 8]` without division by zero, and `predict_int` / `snn_predict` must return a valid digit in `1..=9` deterministically. (Pinned in Task 1 & Task 3)
2. Payload bytes equal to `0xAA`, `0xAC`, or `0x55` inside the 8-byte bitmap: UART frame parser must count 8 payload bytes rather than resetting mid-frame. (Pinned in Task 1 & Task 3)
3. Negative membrane potentials (`v < 0`) during LIF updates: `v` must clamp to `0` at step end so `v >> 2` only shifts non-negative `i16` values, preserving bit-exact C/Rust parity. (Pinned in Task 1 & Task 3)
4. Out-of-range MNIST labels (`0`, `> 9`) or invalid `0xAC` command opcodes: trainer loader must skip invalid labels cleanly, and MCU command handler must ignore unknown opcodes without corrupting display state. (Pinned in Task 2 & Task 3)
5. Disconnected / timed-out / unavailable serial port in `snn-gui`: serial worker must never panic or block the 60 FPS UI thread and must keep local `snn-core` prediction live. (Pinned in Task 5)

---

### Task 1: Workspace Skeleton & `#![no_std]` `snn-core`

**Files:**
- Create: `Cargo.toml`
- Create: `.cargo/config.toml`
- Create: `crates/snn-core/Cargo.toml`
- Create: `crates/snn-core/src/lib.rs`
- Create: `crates/snn-core/src/trained_weights.rs`
- Test: `crates/snn-core/tests/core_tests.rs`

**Interfaces:**
- Consumes: none
- Produces:
  - Constants `IN_SIZE: usize = 64`, `HID_SIZE: usize = 32`, `OUT_SIZE: usize = 9`, `TIME_STEPS: usize = 8`, `FRAME_HEAD: u8 = 0xAA`, `FRAME_TAIL: u8 = 0x55`, `CMD_HEAD: u8 = 0xAC`, `CMD_MODE_MATRIX: u8 = 0x01`, `CMD_MODE_SEG: u8 = 0x02`, `CMD_MODE_TOGGLE: u8 = 0x03`
  - `pub struct QuantizedSnn<'a> { pub w1: &'a [[i8; HID_SIZE]; IN_SIZE], pub b1: &'a [i16; HID_SIZE], pub vth1: i16, pub w2: &'a [[i8; OUT_SIZE]; HID_SIZE], pub b2: &'a [i16; OUT_SIZE], pub vth2: i16 }`
  - `pub fn pack_uart_frame(img: &[u8; 8]) -> [u8; 10]`
  - `pub fn pack_cmd_frame(cmd: u8) -> [u8; 3]`
  - `pub fn preprocess_28x28_to_8x8(img: &[u8; 784]) -> [u8; 8]`
  - `pub fn predict_int(model: &QuantizedSnn<'_>, img: &[u8; 8]) -> (u8, [u8; OUT_SIZE])`
  - `pub fn default_model() -> QuantizedSnn<'static>`

- [ ] **Step 1: Create initial Cargo workspace & `snn-core` stub files**

Create `Cargo.toml` (initially `members = ["crates/snn-core"]` so `snn-core` compiles and tests standalone), `.cargo/config.toml` (`xtask = "run --release --package xtask --"`), `crates/snn-core/Cargo.toml` (`edition = "2021"`, zero dependencies), an empty `crates/snn-core/src/lib.rs` (`#![no_std]`), and `crates/snn-core/src/trained_weights.rs` placeholder.

- [ ] **Step 2: Write the failing unit & edge-case tests in `crates/snn-core/tests/core_tests.rs`**

```rust
use snn_core::{
    default_model, pack_cmd_frame, pack_uart_frame, predict_int, preprocess_28x28_to_8x8,
    QuantizedSnn, CMD_HEAD, CMD_MODE_MATRIX, CMD_MODE_SEG, FRAME_HEAD, FRAME_TAIL, HID_SIZE,
    IN_SIZE, OUT_SIZE,
};

#[test]
fn test_blank_image_preprocess_and_predict_bounds() {
    let blank = [0u8; 784];
    let packed = preprocess_28x28_to_8x8(&blank);
    assert_eq!(packed, [0u8; 8]);

    let model = default_model();
    let (digit, _cnt) = predict_int(&model, &packed);
    assert!((1..=9).contains(&digit));
}

#[test]
fn test_preprocess_vertical_bar_centers_and_packs_msb() {
    let mut img = [0u8; 784];
    for r in 4..24 {
        for c in 2..5 {
            img[r * 28 + c] = 255;
        }
    }
    let packed = preprocess_28x28_to_8x8(&img);
    assert_ne!(packed, [0u8; 8]);
    // Centered horizontally -> middle columns (bits 3..4, 0x18 / 0x3C) lit, outer edges empty
    assert_eq!(packed[0] & 0x81, 0);
    assert_ne!(packed[3] & 0x3C, 0);
}

#[test]
fn test_pack_frames_preserve_marker_bytes_in_payload() {
    let payload = [0xAA, 0xAC, 0x55, 0x00, 0xFF, 0xAA, 0x55, 0xAC];
    let frame = pack_uart_frame(&payload);
    assert_eq!(frame[0], FRAME_HEAD);
    assert_eq!(&frame[1..9], &payload);
    assert_eq!(frame[9], FRAME_TAIL);

    assert_eq!(pack_cmd_frame(CMD_MODE_MATRIX), [CMD_HEAD, CMD_MODE_MATRIX, FRAME_TAIL]);
    assert_eq!(pack_cmd_frame(CMD_MODE_SEG), [CMD_HEAD, CMD_MODE_SEG, FRAME_TAIL]);
}

#[test]
fn test_predict_int_lif_clamp_negative_and_tie_break() {
    let mut w1 = [[0i8; HID_SIZE]; IN_SIZE];
    let mut b1 = [-500i16; HID_SIZE];
    let mut w2 = [[0i8; OUT_SIZE]; HID_SIZE];
    let mut b2 = [-10i16; OUT_SIZE];

    // Activate hidden neuron 0 strongly on pixel 0; negative bias tests <0 clamping on other neurons
    w1[0][0] = 120;
    b1[0] = 0;
    // Hidden neuron 0 fires into class 4 (digit 5) and weakly into class 2 (digit 3)
    w2[0][4] = 100;
    w2[0][2] = 40;
    b2[4] = 0;

    let model = QuantizedSnn {
        w1: &w1,
        b1: &b1,
        vth1: 100,
        w2: &w2,
        b2: &b2,
        vth2: 150,
    };
    let img = [0x80, 0, 0, 0, 0, 0, 0, 0];
    let (digit, cnt) = predict_int(&model, &img);
    assert_eq!(digit, 5);
    assert!(cnt[4] > 0);
    assert!(cnt[4] >= cnt[2]);

    // Tie-break test when counts are equal (0 spikes) but v2[7] > v2[0]
    let w1_zero = [[0i8; HID_SIZE]; IN_SIZE];
    let b1_zero = [0i16; HID_SIZE];
    let w2_zero = [[0i8; OUT_SIZE]; HID_SIZE];
    let mut b2_tie = [0i16; OUT_SIZE];
    b2_tie[7] = 10;
    let tie_model = QuantizedSnn {
        w1: &w1_zero,
        b1: &b1_zero,
        vth1: 1000,
        w2: &w2_zero,
        b2: &b2_tie,
        vth2: 1000,
    };
    let (tie_digit, tie_cnt) = predict_int(&tie_model, &[0u8; 8]);
    assert_eq!(tie_cnt, [0u8; OUT_SIZE]);
    assert_eq!(tie_digit, 8);
}
```

- [ ] **Step 3: Run test to verify it fails (RED)**

Run: `cargo test -p snn-core`
Expected: FAIL with unresolved imports / missing items in `snn_core`.

- [ ] **Step 4: Implement `crates/snn-core/src/lib.rs` and `crates/snn-core/src/trained_weights.rs`**

Implement `#![no_std]` `snn-core` with exact constants, `QuantizedSnn<'a>`, `pack_uart_frame`, `pack_cmd_frame`, `preprocess_28x28_to_8x8` (threshold `> 60`, bounding box, centered square pad, 4×4 subsampling, `sum > 896`), `predict_int` (`v = v - (v >> 2) + ...`, negative clamping `if v < 0 { v = 0; }`, spike reset, count + potential tie-break), and `trained_weights.rs` placeholder (`W1..VTH2`, `DEFAULT_MODEL`, `default_model()`).

- [ ] **Step 5: Run tests and check no_std cleanliness (GREEN)**

Run: `cargo test -p snn-core`
Expected: PASS (`4 passed; 0 failed`, zero warnings).

- [ ] **Step 6: Commit Task 1**

```bash
git add Cargo.toml .cargo/config.toml crates/snn-core
git commit -m "feat(snn-core): add no_std SNN inference, preprocessing, and UART codec"
```

---

### Task 2: Pure-Rust SNN Trainer (`crates/snn-train`)

**Files:**
- Modify: `Cargo.toml` (add `"crates/snn-train"` to workspace members)
- Create: `crates/snn-train/Cargo.toml`
- Create: `crates/snn-train/src/lib.rs`
- Create: `crates/snn-train/src/main.rs`
- Test: `crates/snn-train/tests/train_tests.rs`

**Interfaces:**
- Consumes: `snn_core::{predict_int, preprocess_28x28_to_8x8, QuantizedSnn, HID_SIZE, IN_SIZE, OUT_SIZE, TIME_STEPS}`
- Produces:
  - `pub struct Sample { pub packed: [u8; 8], pub x: [f32; IN_SIZE], pub label: usize }`
  - `pub struct Rng(pub u64)`
  - `pub struct FloatSnn { pub w1: [[f32; HID_SIZE]; IN_SIZE], pub b1: [f32; HID_SIZE], pub w2: [[f32; OUT_SIZE]; HID_SIZE], pub b2: [f32; OUT_SIZE] }`
  - `pub fn parse_mnist_buffers(img_bytes: &[u8], lbl_bytes: &[u8]) -> Result<Vec<Sample>, String>`
  - `pub fn quantize_layer<const R: usize, const C: usize>(w: &[[f32; C]; R], b: &[f32; C]) -> ([[i8; C]; R], [i16; C], i16)`
  - `pub fn format_c_header(use_keil: bool, w1: &[[i8; HID_SIZE]; IN_SIZE], b1: &[i16; HID_SIZE], vth1: i16, w2: &[[i8; OUT_SIZE]; HID_SIZE], b2: &[i16; OUT_SIZE], vth2: i16) -> String`
  - `pub fn format_rust_weights(w1: &[[i8; HID_SIZE]; IN_SIZE], b1: &[i16; HID_SIZE], vth1: i16, w2: &[[i8; OUT_SIZE]; HID_SIZE], b2: &[i16; OUT_SIZE], vth2: i16) -> String`
  - Training binary `snn-train` generating `firmware-c51/snn_weights.h` and `crates/snn-core/src/trained_weights.rs`.

- [ ] **Step 1: Add `crates/snn-train` to `Cargo.toml` and create `crates/snn-train/Cargo.toml` + empty `src/lib.rs` / `src/main.rs`**

- [ ] **Step 2: Write failing unit tests in `crates/snn-train/tests/train_tests.rs`**

```rust
use snn_core::{HID_SIZE, IN_SIZE, OUT_SIZE};
use snn_train::{
    adam_update, format_c_header, format_rust_weights, parse_mnist_buffers, quantize_layer,
    FloatSnn, Rng,
};

#[test]
fn test_parse_mnist_buffers_filters_zero_and_out_of_range_labels() {
    let mut imgs = vec![0u8; 16 + 4 * 784];
    imgs[0..4].copy_from_slice(&2051u32.to_be_bytes());
    imgs[4..8].copy_from_slice(&4u32.to_be_bytes());
    imgs[8..12].copy_from_slice(&28u32.to_be_bytes());
    imgs[12..16].copy_from_slice(&28u32.to_be_bytes());
    // Sample 1 (digit 1) and Sample 2 (digit 9) get bright pixels
    imgs[16 + 784 + 100] = 255;
    imgs[16 + 2 * 784 + 200] = 255;

    let mut lbls = vec![0u8; 8 + 4];
    lbls[0..4].copy_from_slice(&2049u32.to_be_bytes());
    lbls[4..8].copy_from_slice(&4u32.to_be_bytes());
    lbls[8..12].copy_from_slice(&[0, 1, 9, 10]); // 0 and 10 must be skipped

    let samples = parse_mnist_buffers(&imgs, &lbls).unwrap();
    assert_eq!(samples.len(), 2);
    assert_eq!(samples[0].label, 0); // digit 1 -> index 0
    assert_eq!(samples[1].label, 8); // digit 9 -> index 8
}

#[test]
fn test_quantize_layer_prevents_i16_overflow() {
    let mut w = [[0.0f32; HID_SIZE]; IN_SIZE];
    w[0][0] = 0.001; // tiny weights would cause huge scale without 8000 cap
    let mut b = [0.0f32; HID_SIZE];
    b[0] = 5.0;
    let (wq, bq, vth_q) = quantize_layer(&w, &b);
    for row in &wq {
        for &val in row {
            assert!((-127..=127).contains(&val));
        }
    }
    assert!(bq[0].abs() <= 8000);
    assert!(vth_q > 0 && vth_q <= 8000);
}

#[test]
fn test_float_snn_learns_toy_two_class_patterns() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let mut model = FloatSnn::new(&mut rng);
    let mut x1 = [0.0f32; IN_SIZE];
    let mut x2 = [0.0f32; IN_SIZE];
    for i in 0..8 {
        x1[i * 8 + 4] = 1.0; // vertical bar -> class 0
        x2[1 * 8 + i] = 1.0; // horizontal bar -> class 1
    }
    let (mut mw1, mut vw1) = ([[0.0f32; HID_SIZE]; IN_SIZE], [[0.0f32; HID_SIZE]; IN_SIZE]);
    let (mut mb1, mut vb1) = ([0.0f32; HID_SIZE], [0.0f32; HID_SIZE]);
    let (mut mw2, mut vw2) = ([[0.0f32; OUT_SIZE]; HID_SIZE], [[0.0f32; OUT_SIZE]; HID_SIZE]);
    let (mut mb2, mut vb2) = ([0.0f32; OUT_SIZE], [0.0f32; OUT_SIZE]);

    let mut both_ok = false;
    for step in 1..=120 {
        let mut gw1 = [[0.0f32; HID_SIZE]; IN_SIZE];
        let mut gb1 = [0.0f32; HID_SIZE];
        let mut gw2 = [[0.0f32; OUT_SIZE]; HID_SIZE];
        let mut gb2 = [0.0f32; OUT_SIZE];
        let ok1 = model.forward_and_backward(&x1, 0, &mut gw1, &mut gb1, &mut gw2, &mut gb2);
        let ok2 = model.forward_and_backward(&x2, 1, &mut gw1, &mut gb1, &mut gw2, &mut gb2);
        if ok1 && ok2 && step > 30 {
            both_ok = true;
            break;
        }
        for i in 0..IN_SIZE {
            for j in 0..HID_SIZE {
                adam_update(&mut model.w1[i][j], gw1[i][j] * 0.5, &mut mw1[i][j], &mut vw1[i][j], step, true);
            }
        }
        for j in 0..HID_SIZE {
            adam_update(&mut model.b1[j], gb1[j] * 0.5, &mut mb1[j], &mut vb1[j], step, false);
            for k in 0..OUT_SIZE {
                adam_update(&mut model.w2[j][k], gw2[j][k] * 0.5, &mut mw2[j][k], &mut vw2[j][k], step, true);
            }
        }
        for k in 0..OUT_SIZE {
            adam_update(&mut model.b2[k], gb2[k] * 0.5, &mut mb2[k], &mut vb2[k], step, false);
        }
    }
    assert!(both_ok);
}

#[test]
fn test_format_exports_contain_required_symbols() {
    let w1 = [[0i8; HID_SIZE]; IN_SIZE];
    let b1 = [0i16; HID_SIZE];
    let w2 = [[0i8; OUT_SIZE]; HID_SIZE];
    let b2 = [0i16; OUT_SIZE];
    let sdcc_h = format_c_header(false, &w1, &b1, 100, &w2, &b2, 200);
    assert!(sdcc_h.contains("__code SNN_W1[64][32]"));
    assert!(sdcc_h.contains("#define SNN_VTH1      100"));
    let keil_h = format_c_header(true, &w1, &b1, 100, &w2, &b2, 200);
    assert!(keil_h.contains("code SNN_W1[64][32]"));
    let rs = format_rust_weights(&w1, &b1, 100, &w2, &b2, 200);
    assert!(rs.contains("pub static DEFAULT_MODEL: QuantizedSnn<'static>"));
    assert!(rs.contains("pub const VTH2: i16 = 200;"));
}
```

- [ ] **Step 3: Run test to verify it fails (RED)**

Run: `cargo test -p snn-train`
Expected: FAIL with missing functions/structs in `snn_train`.

- [ ] **Step 4: Implement `crates/snn-train/src/lib.rs` and `crates/snn-train/src/main.rs`**

Implement BPTT + Fast-Sigmoid surrogate gradient (`1.0 / (1.0 + 10.0 * |v_pre - V_TH|)^2`) + Adam (`LR = 0.003`, `WEIGHT_DECAY = 1e-4`, `EPOCHS = 20`, `BATCH_SIZE = 64`), IDX validation in `parse_mnist_buffers`, `quantize_layer`, `format_c_header`, and `format_rust_weights`. `main.rs` trains on `data/*.ubyte`, prints float & `snn_core::predict_int` accuracy, and writes `firmware-c51/snn_weights.h` and `crates/snn-core/src/trained_weights.rs`.

- [ ] **Step 5: Run tests to verify they pass (GREEN)**

Run: `cargo test --workspace`
Expected: PASS (all `snn-core` and `snn-train` tests pass, zero warnings).

- [ ] **Step 6: Commit Task 2**

```bash
git add Cargo.toml crates/snn-train
git commit -m "feat(snn-train): add pure-Rust BPTT trainer, quantizer, and C/Rust exporters"
```

---

### Task 3: STC89C52RC Firmware (`firmware-c51`) & C/Rust Parity Verification

**Files:**
- Create: `firmware-c51/snn_weights.h`
- Create: `firmware-c51/snn_infer.h`
- Create: `firmware-c51/snn_infer.c`
- Create: `firmware-c51/display.h`
- Create: `firmware-c51/display.c`
- Create: `firmware-c51/main.c`
- Create: `crates/snn-core/tests/c_parity.rs` (invokes `gcc` on a tiny host wrapper calling `snn_infer.c` vs `snn_core::predict_int`)

**Interfaces:**
- Consumes: `firmware-c51/snn_weights.h` (`SNN_W1`, `SNN_B1`, `SNN_VTH1`, `SNN_W2`, `SNN_B2`, `SNN_VTH2`)
- Produces:
  - `uint8_t snn_predict(const uint8_t *img)` (returns `1..=9`, bit-exact with `snn_core::predict_int`)
  - `display_init()`, `display_set_digit(uint8_t d)`, `display_set_mode(uint8_t m)`, `display_get_mode()`, `display_toggle_mode()`, `display_tick_1ms()`
  - `firmware-c51/main.c` with UART ISR ring buffer (`4800 bps` @ `12 MHz` default, `9600 bps` with `-DFOSC_110592`), Timer 0 1ms LED display refresh, `[0xAA, 8B, 0x55]` & `[0xAC, cmd, 0x55]` state machine.

- [ ] **Step 1: Create initial valid `firmware-c51/snn_weights.h` (matching `snn-train` placeholder weights) and `snn_infer.h`**

Include `#ifndef __SDCC` portability macros (`#define __code`, `#define __xdata`) in `snn_infer.h` / `snn_weights.h` usage so `snn_infer.c` compiles identically under both SDCC (`mcs51`) and host `gcc` (for bit-exact parity tests).

- [ ] **Step 2: Write failing parity test in `crates/snn-core/tests/c_parity.rs` and verify it fails (RED)**

```rust
// Compiles firmware-c51/snn_infer.c + a small host stdin/stdout test runner with gcc,
// generates 200 random weights/biases/thresholds (including negative biases and zero images)
// + 200 inputs, and asserts C `snn_predict` == Rust `predict_int` on 100% of cases.
```

Run: `cargo test -p snn-core --test c_parity`
Expected: FAIL because `firmware-c51/snn_infer.c` does not exist yet.

- [ ] **Step 3: Implement `firmware-c51/snn_infer.c`, `display.h`, `display.c`, and `main.c`**

- `snn_infer.c`: exact port of `snn_core::predict_int` using `__xdata` arrays (`155 B` total) and `const int8_t __code *w_row`.
- `display.h` / `display.c`:
  - `MODE_MATRIX = 0`: `8×8 LED点阵` (`P0` columns `0x7F..0xFE`, `74HC595` `SER=P3^4, RCLK=P3^5, SRCLK=P3^6`, rows `DPa=0x01` top .. `DPh=0x80` bottom; crisp 6×7 centered pixel glyphs for `'1'..'9'` and standby `'-'`). Skip driving `P0` low if column bitmap is `0x00` (set `P0 = 0x00` + `HC595 = 0x00` to minimize 7-segment ghosting on shared `P0`).
  - `MODE_SEG = 1`: `8位动态数码管` (`74HC595` held at `0x00`, `P0` segment data via `74HC245`, `LSA=P2^2, LSB=P2^3, LSC=P2^4` via `74HC138`) rendering `"Sn-    X"` (with `X` = `'1'..'9'` or `'-'` on standby).
  - Debounced `K3` (`P3^2`) check in `display_tick_1ms()` toggles mode (`MODE_MATRIX` <-> `MODE_SEG`).
- `main.c`:
  - `uart_init()` (`12 MHz` default `4800 bps` `PCON|=0x80; TH1=TL1=0xF3`, or `#ifdef FOSC_110592` `9600 bps` `TH1=TL1=0xFD`), `timer0_init()` (~1 ms reload), `uart_isr() __interrupt(4)` 16-byte RX ring buffer, `timer0_isr() __interrupt(1)` calling `display_tick_1ms()`.
  - Explicit frame parser state machine: `STATE_WAIT_HEAD`, `STATE_IMG_PAYLOAD` (counts 8 bytes blindly so `0xAA`/`0xAC`/`0x55` inside image payload work cleanly), `STATE_IMG_TAIL`, `STATE_CMD_OP`, `STATE_CMD_TAIL` (ignores unknown commands safely).

- [ ] **Step 4: Run C/Rust parity test & compile real STC89C52RC firmware with SDCC (GREEN)**

Run: `cargo test --workspace` AND `sdcc -mmcs51 --model-small --opt-code-speed -c firmware-c51/snn_infer.c -o firmware-c51/build/snn_infer.rel && sdcc -mmcs51 --model-small --opt-code-speed -c firmware-c51/display.c -o firmware-c51/build/display.rel && sdcc -mmcs51 --model-small --opt-code-speed --iram-size 256 --xram-size 256 --code-size 8192 firmware-c51/main.c firmware-c51/build/snn_infer.rel firmware-c51/build/display.rel -o firmware-c51/build/main.ihx`
Expected: C/Rust parity test 100% PASS; SDCC exits 0 with zero warnings and `main.mem` confirms ROM `<= 8192`, XRAM `<= 256`, IRAM `<= 256`.

- [ ] **Step 5: Commit Task 3**

```bash
git add firmware-c51 crates/snn-core/tests/c_parity.rs
git commit -m "feat(firmware): add STC89C52RC SNN inference, A2 LED display driver, and C/Rust parity test"
```

---

### Task 4: Automation CLI (`crates/xtask`)

**Files:**
- Modify: `Cargo.toml` (add `"crates/xtask"`)
- Create: `crates/xtask/Cargo.toml`
- Create: `crates/xtask/src/lib.rs`
- Create: `crates/xtask/src/main.rs`
- Test: `crates/xtask/tests/xtask_tests.rs`

**Interfaces:**
- Consumes: `snn_core::{pack_cmd_frame, pack_uart_frame, CMD_MODE_MATRIX, CMD_MODE_SEG}`
- Produces:
  - `pub struct MemSummary { pub rom_bytes: usize, pub xram_bytes: usize, pub iram_bytes: usize, pub stack_bytes: usize }`
  - `pub fn parse_mem_report(report: &str) -> Result<MemSummary, String>`
  - `pub fn enforce_stc89c52_limits(mem: &MemSummary) -> Result<(), String>`
  - `pub fn gunzip_bytes(gz: &[u8]) -> Result<Vec<u8>, String>`
  - CLI subcommands: `fetch-data`, `train [--keil]`, `build-fw [--11m0592] [--keil]`, `sim-fw`, `flash <port> [--6t]`, `test-uart <port> [baud]`, `gui`

- [ ] **Step 1: Add `crates/xtask` to `Cargo.toml` and create `crates/xtask/Cargo.toml` + empty `src/lib.rs` / `src/main.rs`**

Dependencies: `snn-core = { path = "../snn-core" }`, `serialport = "4"`, `flate2 = "1"`.

- [ ] **Step 2: Write failing unit tests in `crates/xtask/tests/xtask_tests.rs`**

Test `parse_mem_report` on realistic SDCC `.mem` output, `enforce_stc89c52_limits` accepting valid STC89C52RC sizes (`ROM=4120, XRAM=155`) and rejecting overflows (`ROM=8200` or `XRAM=260`), and `gunzip_bytes` roundtripping compressed bytes cleanly.

- [ ] **Step 3: Run test to verify it fails (RED)**

Run: `cargo test -p xtask`
Expected: FAIL with missing functions in `xtask`.

- [ ] **Step 4: Implement `crates/xtask/src/lib.rs` and `crates/xtask/src/main.rs`**

- `fetch-data`: downloads the 4 `.gz` MNIST files (`storage.googleapis.com` primary, `ossci-datasets.s3.amazonaws.com` fallback via `curl.exe`) and decompresses via `gunzip_bytes` into `data/`.
- `train`: invokes `cargo run --release -p snn-train`.
- `build-fw`: invokes `sdcc` on `snn_infer.c`, `display.c`, `main.c`, converts `.ihx` -> `.hex` with `packihx`, parses `main.mem` and enforces `<= 8192 B` ROM and `<= 256 B` XRAM.
- `sim-fw`: tests `firmware-c51/build/main.ihx` via `s51` (`ucsim_51`) script/UART simulation if available.
- `flash`, `test-uart` (default `4800` baud for A2 `12 MHz`), `gui`.

- [ ] **Step 5: Run tests (GREEN)**

Run: `cargo test --workspace`
Expected: PASS across `snn-core`, `snn-train`, `xtask`.

- [ ] **Step 6: Commit Task 4**

```bash
git add Cargo.toml crates/xtask
git commit -m "feat(xtask): add fetch-data, train, build-fw, sim-fw, flash, test-uart, and gui commands"
```

---

### Task 5: Interactive Rust Mouse-Drawing Frontend (`crates/snn-gui`)

**Files:**
- Modify: `Cargo.toml` (add `"crates/snn-gui"`)
- Create: `crates/snn-gui/Cargo.toml`
- Create: `crates/snn-gui/src/lib.rs`
- Create: `crates/snn-gui/src/main.rs`
- Test: `crates/snn-gui/tests/gui_tests.rs`

**Interfaces:**
- Consumes: `snn_core::{default_model, pack_cmd_frame, pack_uart_frame, predict_int, preprocess_28x28_to_8x8, CMD_MODE_MATRIX, CMD_MODE_SEG, OUT_SIZE}`
- Produces:
  - `pub struct DrawingCanvas { pub pixels: [u8; 784] }` with `new()`, `clear()`, `paint_stroke(from: (f32, f32), to: (f32, f32), radius: f32, erase: bool)`, `load_preset_digit(digit: u8)`, `to_8x8_bitmap(&self) -> [u8; 8]`
  - `pub trait SerialTransport: Send { fn write_all(&mut self, data: &[u8]) -> Result<(), String>; fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), String>; }`
  - `pub enum SerialCommand { Connect { port: String, baud: u32 }, Disconnect, SendImage([u8; 8]), SetDisplayMode(u8) }`
  - `pub enum SerialEvent { Connected { port: String, baud: u32 }, Disconnected, Prediction { digit: u8, latency_ms: u64 }, ModeAck(u8), Error(String) }`
  - `pub struct SerialWorker` running background serial I/O over `mpsc` channels so UI never blocks, plus `SnnDrawApp` in `src/main.rs` using `eframe` / `egui`.

- [ ] **Step 1: Add `crates/snn-gui` to `Cargo.toml` and create `crates/snn-gui/Cargo.toml` + empty `src/lib.rs` / `src/main.rs`**

Dependencies: `snn-core = { path = "../snn-core" }`, `eframe = "0.31"` (verify latest compatible with gnu toolchain), `serialport = "4"`.

- [ ] **Step 2: Write failing tests in `crates/snn-gui/tests/gui_tests.rs`**

Test:
1. `DrawingCanvas::paint_stroke` draws smooth stroke across `28×28` buffer, `erase = true` clears pixels, `clear()` zeroes all 784 bytes, and `to_8x8_bitmap()` matches `preprocess_28x28_to_8x8`.
2. `SerialWorker` with mock `SerialTransport` handles `SendImage` -> returns `Prediction { digit: 5 }` cleanly, handles `SetDisplayMode(CMD_MODE_MATRIX)` -> `ModeAck`, and handles disconnected / failing `SerialTransport` cleanly by emitting `SerialEvent::Error` without panicking or hanging!

- [ ] **Step 3: Run test to verify it fails (RED)**

Run: `cargo test -p snn-gui`
Expected: FAIL with missing structs/methods in `snn_gui`.

- [ ] **Step 4: Implement `crates/snn-gui/src/lib.rs` and `crates/snn-gui/src/main.rs`**

Implement `DrawingCanvas`, `SerialTransport`, `SerialWorker` (background thread), and `SnnDrawApp` (`eframe::App`) with:
- Interactive 280×280 mouse canvas (left-drag draw, right-drag erase, Clear button, Auto-send toggle, Send button)
- Live 8×8 binary input preview grid + local `snn_core::predict_int` result & 9-class spike bar chart
- Serial port picker + Refresh + Baud rate (`4800` default, `9600`, `19200`) + Connect/Disconnect + MCU Hardware Result badge & latency + LED Screen Mode buttons (`8×8 点阵` / `数码管`) + Quick `1..9` sample buttons + TX/RX log.

- [ ] **Step 5: Run full workspace test suite & release build check (GREEN)**

Run: `cargo test --workspace && cargo build --release -p snn-gui`
Expected: PASS (all tests across all crates pass, `snn-gui.exe` builds cleanly with zero errors).

- [ ] **Step 6: Commit Task 5**

```bash
git add Cargo.toml crates/snn-gui
git commit -m "feat(snn-gui): add eframe mouse-drawing frontend with live 8x8 preview and UART MCU control"
```
