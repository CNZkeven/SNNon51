use std::env;
use std::fs;
use std::path::Path;

use snn_core::{predict_int, QuantizedSnn, HID_SIZE, IN_SIZE, OUT_SIZE};
use snn_train::{
    adam_update, format_c_header, format_rust_weights, parse_mnist_buffers, quantize_layer,
    FloatSnn, Rng, Sample, BATCH_SIZE, EPOCHS,
};

fn load_mnist_0_to_9(img_path: &Path, lbl_path: &Path) -> Vec<Sample> {
    let img_bytes = fs::read(img_path).unwrap_or_else(|e| {
        panic!(
            "failed to read {:?}: {} (ensure MNIST IDX files are placed under data/)",
            img_path, e
        )
    });
    let lbl_bytes = fs::read(lbl_path)
        .unwrap_or_else(|e| panic!("failed to read {:?}: {}", lbl_path, e));
    parse_mnist_buffers(&img_bytes, &lbl_bytes)
        .unwrap_or_else(|e| panic!("invalid MNIST data ({:?}, {:?}): {}", img_path, lbl_path, e))
}

fn write_output_file(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .unwrap_or_else(|e| panic!("failed to create directory {:?}: {}", parent, e));
        }
    }
    fs::write(path, contents)
        .unwrap_or_else(|e| panic!("failed to write {:?}: {}", path, e));
}

fn main() {
    let use_keil = env::args().any(|a| a == "--keil");
    println!("[1/4] Loading and preprocessing MNIST (digits 0-9 -> 8x8 binary)...");
    let train_data = load_mnist_0_to_9(
        Path::new("data/train-images-idx3-ubyte"),
        Path::new("data/train-labels-idx1-ubyte"),
    );
    let test_data = load_mnist_0_to_9(
        Path::new("data/t10k-images-idx3-ubyte"),
        Path::new("data/t10k-labels-idx1-ubyte"),
    );
    println!(
        "      Train: {} samples | Test: {} samples",
        train_data.len(),
        test_data.len()
    );

    let mut rng = Rng(0x2026_051C_8952_BEEF);
    let mut model = FloatSnn::new(&mut rng);

    let (mut mw1, mut vw1) = ([[0.0f32; HID_SIZE]; IN_SIZE], [[0.0f32; HID_SIZE]; IN_SIZE]);
    let (mut mb1, mut vb1) = ([0.0f32; HID_SIZE], [0.0f32; HID_SIZE]);
    let (mut mw2, mut vw2) = ([[0.0f32; OUT_SIZE]; HID_SIZE], [[0.0f32; OUT_SIZE]; HID_SIZE]);
    let (mut mb2, mut vb2) = ([0.0f32; OUT_SIZE], [0.0f32; OUT_SIZE]);

    let mut indices: Vec<usize> = (0..train_data.len()).collect();
    let mut step = 0usize;

    println!("[2/4] Training pure-Rust BPTT SNN with Fast-Sigmoid surrogate gradient...");
    for epoch in 1..=EPOCHS {
        rng.shuffle(&mut indices);
        for chunk in indices.chunks(BATCH_SIZE) {
            step += 1;
            let mut gw1 = [[0.0f32; HID_SIZE]; IN_SIZE];
            let mut gb1 = [0.0f32; HID_SIZE];
            let mut gw2 = [[0.0f32; OUT_SIZE]; HID_SIZE];
            let mut gb2 = [0.0f32; OUT_SIZE];

            for &idx in chunk {
                let s = &train_data[idx];
                model.forward_and_backward(&s.x, s.label, &mut gw1, &mut gb1, &mut gw2, &mut gb2);
            }

            let inv_bs = 1.0 / chunk.len() as f32;
            for i in 0..IN_SIZE {
                for j in 0..HID_SIZE {
                    adam_update(
                        &mut model.w1[i][j],
                        gw1[i][j] * inv_bs,
                        &mut mw1[i][j],
                        &mut vw1[i][j],
                        step,
                        true,
                    );
                }
            }
            for j in 0..HID_SIZE {
                adam_update(
                    &mut model.b1[j],
                    gb1[j] * inv_bs,
                    &mut mb1[j],
                    &mut vb1[j],
                    step,
                    false,
                );
                for k in 0..OUT_SIZE {
                    adam_update(
                        &mut model.w2[j][k],
                        gw2[j][k] * inv_bs,
                        &mut mw2[j][k],
                        &mut vw2[j][k],
                        step,
                        true,
                    );
                }
            }
            for k in 0..OUT_SIZE {
                adam_update(
                    &mut model.b2[k],
                    gb2[k] * inv_bs,
                    &mut mb2[k],
                    &mut vb2[k],
                    step,
                    false,
                );
            }
        }

        if epoch % 4 == 0 || epoch == EPOCHS {
            let acc = model.eval_float(&test_data);
            println!(
                "      Epoch {:2}/{} | Float test accuracy: {:.2}%",
                epoch,
                EPOCHS,
                acc * 100.0
            );
        }
    }

    println!("[3/4] Quantizing weights (INT8/INT16) and verifying bit-exact snn-core inference...");
    let (w1_q, b1_q, vth1_q) = quantize_layer(&model.w1, &model.b1);
    let (w2_q, b2_q, vth2_q) = quantize_layer(&model.w2, &model.b2);

    let q_model = QuantizedSnn {
        w1: &w1_q,
        b1: &b1_q,
        vth1: vth1_q,
        w2: &w2_q,
        b2: &b2_q,
        vth2: vth2_q,
    };

    let mut int_correct = 0usize;
    for s in &test_data {
        let (pred, _) = predict_int(&q_model, &s.packed);
        if pred as usize == s.label {
            int_correct += 1;
        }
    }
    let int_acc = if test_data.is_empty() {
        0.0
    } else {
        int_correct as f32 / test_data.len() as f32
    };
    println!(
        "      STC89C52RC integer accuracy: {:.2}% (VTH1={}, VTH2={})",
        int_acc * 100.0,
        vth1_q,
        vth2_q
    );

    let header_path = Path::new("firmware-c51/snn_weights.h");
    let header_src = format_c_header(use_keil, &w1_q, &b1_q, vth1_q, &w2_q, &b2_q, vth2_q);
    write_output_file(header_path, &header_src);

    let rust_path = Path::new("crates/snn-core/src/trained_weights.rs");
    let rust_src = format_rust_weights(&w1_q, &b1_q, vth1_q, &w2_q, &b2_q, vth2_q);
    write_output_file(rust_path, &rust_src);

    println!(
        "[4/4] Exported {:?} (mode: {}) and {:?}",
        header_path,
        if use_keil { "Keil" } else { "SDCC" },
        rust_path
    );
}
