use snn_core::{HID_SIZE, IN_SIZE, OUT_SIZE};
use snn_train::{
    adam_update, format_c_header, format_rust_weights, parse_mnist_buffers, quantize_layer,
    FloatSnn, Rng,
};

#[test]
fn test_parse_mnist_buffers_keeps_0_to_9_and_skips_out_of_range() {
    let mut imgs = vec![0u8; 16 + 4 * 784];
    imgs[0..4].copy_from_slice(&2051u32.to_be_bytes());
    imgs[4..8].copy_from_slice(&4u32.to_be_bytes());
    imgs[8..12].copy_from_slice(&28u32.to_be_bytes());
    imgs[12..16].copy_from_slice(&28u32.to_be_bytes());
    imgs[16 + 100] = 255;
    imgs[16 + 784 + 100] = 255;
    imgs[16 + 2 * 784 + 200] = 255;

    let mut lbls = vec![0u8; 8 + 4];
    lbls[0..4].copy_from_slice(&2049u32.to_be_bytes());
    lbls[4..8].copy_from_slice(&4u32.to_be_bytes());
    lbls[8..12].copy_from_slice(&[0, 5, 9, 10]); // 0, 5, 9 valid; 10 skipped

    let samples = parse_mnist_buffers(&imgs, &lbls).unwrap();
    assert_eq!(samples.len(), 3);
    assert_eq!(samples[0].label, 0);
    assert_eq!(samples[1].label, 5);
    assert_eq!(samples[2].label, 9);
}

#[test]
fn test_quantize_layer_prevents_i16_overflow() {
    let mut w = [[0.0f32; HID_SIZE]; IN_SIZE];
    w[0][0] = 0.001;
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
        x1[i * 8 + 4] = 1.0; // class 0
        x2[1 * 8 + i] = 1.0; // class 9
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
        let ok2 = model.forward_and_backward(&x2, 9, &mut gw1, &mut gb1, &mut gw2, &mut gb2);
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
    assert!(sdcc_h.contains("SNN_W2[32][10]"));
    assert!(sdcc_h.contains("#define SNN_VTH1      100"));
    let keil_h = format_c_header(true, &w1, &b1, 100, &w2, &b2, 200);
    assert!(keil_h.contains("code SNN_W1[64][32]"));
    let rs = format_rust_weights(&w1, &b1, 100, &w2, &b2, 200);
    assert!(rs.contains("pub static DEFAULT_MODEL: QuantizedSnn<'static>"));
    assert!(rs.contains("pub const VTH2: i16 = 200;"));
}

#[test]
fn test_format_c_header_includes_host_gcc_guard_and_rust_weights_no_std() {
    let w1 = [[0i8; HID_SIZE]; IN_SIZE];
    let b1 = [0i16; HID_SIZE];
    let w2 = [[0i8; OUT_SIZE]; HID_SIZE];
    let b2 = [0i16; OUT_SIZE];

    let sdcc_h = format_c_header(false, &w1, &b1, 100, &w2, &b2, 200);
    assert!(sdcc_h.contains("#ifndef __SDCC\n#ifndef __code\n#define __code\n#endif\n#endif"));

    let keil_h = format_c_header(true, &w1, &b1, 100, &w2, &b2, 200);
    assert!(!keil_h.contains("#ifndef __SDCC"));

    let rs = format_rust_weights(&w1, &b1, 100, &w2, &b2, 200);
    assert!(rs.contains("use crate::{QuantizedSnn, HID_SIZE, IN_SIZE, OUT_SIZE};"));
    assert!(rs.contains("pub static W1: [[i8; HID_SIZE]; IN_SIZE]"));
    assert!(rs.contains("pub static B1: [i16; HID_SIZE]"));
    assert!(rs.contains("pub const VTH1: i16 = 100;"));
    assert!(rs.contains("pub static W2: [[i8; OUT_SIZE]; HID_SIZE]"));
    assert!(rs.contains("pub static B2: [i16; OUT_SIZE]"));
}

#[test]
fn test_parse_mnist_buffers_rejects_invalid_headers() {
    let mut imgs = vec![0u8; 16 + 784];
    imgs[0..4].copy_from_slice(&9999u32.to_be_bytes());
    imgs[4..8].copy_from_slice(&1u32.to_be_bytes());
    imgs[8..12].copy_from_slice(&28u32.to_be_bytes());
    imgs[12..16].copy_from_slice(&28u32.to_be_bytes());

    let mut lbls = vec![0u8; 8 + 1];
    lbls[0..4].copy_from_slice(&2049u32.to_be_bytes());
    lbls[4..8].copy_from_slice(&1u32.to_be_bytes());

    assert!(parse_mnist_buffers(&imgs, &lbls).is_err());

    imgs[0..4].copy_from_slice(&2051u32.to_be_bytes());
    lbls[4..8].copy_from_slice(&2u32.to_be_bytes()); // count mismatch
    assert!(parse_mnist_buffers(&imgs, &lbls).is_err());
}
