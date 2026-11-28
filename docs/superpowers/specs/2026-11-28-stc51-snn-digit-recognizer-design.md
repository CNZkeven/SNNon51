# STC89C52RC Pure-Rust SNN 0–9 Digit Recognizer & Interactive GUI Design Spec

**Date:** 2026-11-28  
**Target MCU:** STC89C52RC (8051 core, 8 KB Flash ROM, 256 B internal RAM, 256 B internal XRAM)  
**Target Board:** 普中 A2 开发板 (`A2开发板原理图.pdf`, 12 MHz crystal `Y2`, CH340G USB-TTL, 8×8 LED dot matrix + 74HC595, 8-digit 7-segment display + 74HC245 + 74HC138, independent keys `K1..K4`)  
**Sources:** `E:\51test\大纲.md` (adapted from 1–9 to 0–9 per user request), `E:\51test\参考资料\4--开发板原理图\A2开发板原理图.pdf`, `E:\51test\参考资料\5--实验程序\`

---

## 1. Intent & Why

Build an end-to-end, 100% pure-Rust edge deep learning workflow (zero Python/PyTorch dependencies) to design, train, quantize, verify, and deploy a **0–9** handwritten digit recognizer onto an STC89C52RC microcontroller, paired with a native Rust desktop GUI (`snn-gui`) where the user draws digits with a mouse, inspects local bit-exact SNN predictions, transmits frames to the STC89C52RC over UART, and observes the recognized digit rendered live on the development board's own LED screen.

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Bit-exact `#![no_std]` Rust Core (`snn-core`)**: Shared `8×8` bounding-box-normalized area downsampling preprocessor, INT8/INT16 LIF spiking neural network inference engine (`predict_int` returning `0..=9`), UART frame codecs, and embedded compiled weights.
2. **Pure-Rust SNN Trainer (`snn-train`)**: Trains a 64→32→10 two-layer LIF SNN (`T = 8`, `β = 0.75`) on full MNIST digits `0..=9` using BPTT + Fast-Sigmoid surrogate gradients + Adam, quantizes per layer to INT8 weights + INT16 biases/thresholds, verifies bit-exact integer simulation accuracy (target ~86%–91%+), and exports both `firmware-c51/snn_weights.h` and `crates/snn-core/src/trained_weights.rs`.
3. **STC89C52RC Firmware (`firmware-c51`)**: SDCC-compiled C firmware strictly within `8192 B` ROM and `256 B` XRAM (`158 B` SNN buffers), using interrupt-driven UART RX ring buffering and Timer 0 non-blocking display scanning to show recognized digits `0..=9` on the board's LED screen (**8×8 LED 点阵屏** default, **8位动态数码管** alternate mode toggled by `K3` or UART command) and return `'0'..'9'` over UART.
4. **Rust Interactive Drawing GUI (`snn-gui`)**: Desktop `eframe`/`egui` application with mouse drawing canvas (`28×28` grayscale buffer), live `8×8` binary input preview, local `snn-core` prediction + 10-class (`0..=9`) spike count bars, COM port / baud selector (`4800` default for A2 12 MHz, `9600` / `19200` supported), live MCU result readout + round-trip latency, LED display mode switch, and `0..9` quick test buttons.
5. **Automation & Simulation (`xtask`)**: `cargo xtask` commands for `fetch-data`, `train`, `build-fw`, `sim-fw` (using SDCC's `s51` 8051 simulator), `flash`, `test-uart`, and `gui`.

### Non-Goals
- Recognizing non-digit characters (strictly 10 classes: `0..=9`).
- On-device training or floating-point arithmetic on STC89C52RC.
- Supporting external memory chips beyond STC89C52RC's internal 8 KB Flash, 256 B IRAM, and 256 B XRAM.

### Anti-Goals
- Bit-level mismatch between PC `snn-core::predict_int` and MCU `snn_predict` (both must produce identical predictions for all inputs).
- Using `K1 (P3.1)` or `K2 (P3.0)` as buttons (these are `TXD`/`RXD` on the A2 board).
- Dropping UART bytes during LED display scanning or inference.
- Requiring MSVC `link.exe` (project builds cleanly using `stable-x86_64-pc-windows-gnu` with `F:\mingw64\bin\gcc.exe` and `F:\SDCC\bin\sdcc.exe`).

---

## 3. Global Technical Constraints

- **Network Topology & Constants**: `IN_SIZE = 64`, `HID_SIZE = 32`, `OUT_SIZE = 10`, `TIME_STEPS = 8`, `BETA = 0.75` (`v - (v >> 2)`), `V_TH = 1.0`.
- **Quantization Limits**: Weights `i8` clamped to `[-127, 127]`; biases `i16` clamped to `[-30000, 30000]`; `scale = min(127.0 / max_w, 8000.0 / max(V_TH, max_abs_b))` per layer, ensuring zero `i16` overflow during accumulation (`max |i1| <= 64*127 + 8000 = 16128`, `v >= 0` clamped each step).
- **Preprocessing Parity**: `preprocess_28x28_to_8x8` thresholds input pixels `> 60`, crops tight bounding box, pads to square centered, performs 4×4 subsampled area averaging, sets bit `0x80 >> ox` in row `oy` if 16-sample sum `> 896`.
- **UART Frame Protocol**:
  - Image Inference Frame (10 bytes): `[0xAA, b0..b7, 0x55]` -> MCU runs `snn_predict`, updates LED screen to `0..=9`, replies 1 ASCII byte `'0'..'9'`.
  - Display Mode Command Frame (3 bytes): `[0xAC, cmd, 0x55]` where `cmd = 0x01` (8×8 Matrix), `0x02` (7-Segment), `0x03` (Toggle) -> MCU replies `'M'` or `'S'`.
- **STC89C52RC Memory & Hardware Constraints**:
  - ROM `<= 8192` bytes, XRAM `<= 256` bytes (`__xdata` SNN buffers = `158` bytes), IRAM `<= 256` bytes (`--model-small`).
  - Default A2 Clock & UART (`Y2 = 12 MHz`): `SCON = 0x50`, `TMOD = (TMOD & 0x0F) | 0x20` (plus Timer 0 mode 1), `PCON |= 0x80`, `TH1 = TL1 = 0xF3` (`4800 bps`). Optional `-DFOSC_110592` compile flag sets `PCON &= ~0x80`, `TH1 = TL1 = 0xFD` (`9600 bps` 12T / `19200 bps` 6T).
  - **8×8 LED Matrix Wiring** (`A2开发板原理图.pdf`, `实验9`, `实验10`):
    - Columns (`P0.7` leftmost `0x7F` .. `P0.0` rightmost `0xFE`, active LOW).
    - Rows (`74HC595` `SER=P3^4`, `RCLK=P3^5`, `SRCLK=P3^6`, `J24` shorted to `GND`; `QA=DPa` top row bit `0x01` .. `QH=DPh` bottom row bit `0x80`, active HIGH).
    - Glyphs: indices `0..=9` for digits `'0'..'9'`, plus index `10` (`'-'`) for idle standby before first inference.
  - **7-Segment Display Wiring** (`A2开发板原理图.pdf`, `实验5`):
    - Segments via `74HC245` on `P0` (active HIGH), digit select via `74HC138` (`LSA=P2^2`, `LSB=P2^3`, `LSC=P2^4`).
    - When in 7-Segment mode, `74HC595` outputs `0x00` so the 8×8 LED matrix stays off.
  - **Button `K3` (`P3^2`)**: Active-LOW push button toggles between 8×8 Matrix and 7-Segment modes (debounced in Timer 0).

---

## 4. Architecture & Crate Structure

```text
stc51-snn-rust/
├── .cargo/config.toml              # alias: cargo xtask
├── Cargo.toml                      # workspace: snn-core, snn-train, snn-gui, xtask
├── data/                           # MNIST ubyte files (gitignored)
├── docs/superpowers/
│   ├── specs/                      # this design spec
│   └── plans/                      # implementation plan
├── crates/
│   ├── snn-core/                   # #![no_std], zero-dep inference, preprocess, protocol, trained_weights
│   ├── snn-train/                  # pure-Rust BPTT + surrogate grad + Adam + quantization + C/Rust export
│   ├── snn-gui/                    # eframe/egui interactive mouse canvas + 8x8 preview + UART client
│   └── xtask/                      # fetch-data, train, build-fw, sim-fw, flash, test-uart, gui
└── firmware-c51/
    ├── snn_weights.h               # generated by snn-train
    ├── snn_infer.h / snn_infer.c   # bit-exact C51 SNN inference
    ├── display.h / display.c       # Timer0 non-blocking 8x8 LED matrix & 7-seg driver + K3 debounce
    └── main.c                      # UART ISR ring buffer, frame parser, inference & display loop
```

### Approaches Considered
1. **MLP / Quantized CNN in C51**: Rejected — requires 16-bit MAC loops on 8-bit 8051 and far exceeds 8 KB Flash / 256 B XRAM for decent accuracy.
2. **Python PyTorch training + C inference**: Rejected — violates the pure-Rust requirement and loses shared `no_std` preprocessing/simulation parity.
3. **Pure-Rust 64→32→10 Binary-Input SNN + Shared `snn-core` + Native `eframe` GUI (Chosen)**: Fits comfortably in ~4.2 KB Flash / 158 B XRAM, turns inference into event-driven additions and bit-shifts, shares identical preprocessing & integer math across Rust and C51, and delivers a single-toolchain (`cargo` + `sdcc`) loop.

---

## 5. What Is Left to the Implementation Plan

- Exact MNIST download mirror fallback & decompression (`flate2` in `xtask fetch-data`).
- Exact font bitmaps for digits `0..=9` and standby glyph (`-`) on the 8×8 LED matrix and 7-segment display (`Sn-    X`).
- Exact `eframe` mouse brush rasterization parameters (`28×28` anti-aliased stroke rendering) and non-blocking serial worker thread.
- Unit, parity, and `s51` 8051 simulator integration tests for every component.
