use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Stdio};

use snn_core::{predict_int, QuantizedSnn, HID_SIZE, IN_SIZE, OUT_SIZE};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_range_i32(&mut self, lo: i32, hi: i32) -> i32 {
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as i32
    }
}

fn format_weights_header(
    w1: &[[i8; HID_SIZE]; IN_SIZE],
    b1: &[i16; HID_SIZE],
    vth1: i16,
    w2: &[[i8; OUT_SIZE]; HID_SIZE],
    b2: &[i16; OUT_SIZE],
    vth2: i16,
) -> String {
    let mut s = String::with_capacity(16 * 1024);
    s.push_str("#ifndef __SNN_WEIGHTS_H__\n#define __SNN_WEIGHTS_H__\n\n");
    s.push_str("#include <stdint.h>\n\n");
    s.push_str("#ifndef __SDCC\n#ifndef __code\n#define __code\n#endif\n#endif\n\n");
    let _ = writeln!(s, "#define SNN_IN_SIZE    {IN_SIZE}");
    let _ = writeln!(s, "#define SNN_HID_SIZE   {HID_SIZE}");
    let _ = writeln!(s, "#define SNN_OUT_SIZE   {OUT_SIZE}");
    s.push_str("#define SNN_STEPS      8\n");
    let _ = writeln!(s, "#define SNN_VTH1       {vth1}");
    let _ = writeln!(s, "#define SNN_VTH2       {vth2}\n");

    s.push_str("static const int8_t __code SNN_W1[64][32] = {\n");
    for row in w1 {
        s.push_str("    {");
        for (j, val) in row.iter().enumerate() {
            if j > 0 {
                s.push(',');
            }
            let _ = write!(s, "{val}");
        }
        s.push_str("},\n");
    }
    s.push_str("};\n\nstatic const int16_t __code SNN_B1[32] = {");
    for (j, val) in b1.iter().enumerate() {
        if j > 0 {
            s.push(',');
        }
        let _ = write!(s, "{val}");
    }
    s.push_str("};\n\nstatic const int8_t __code SNN_W2[32][10] = {\n");
    for row in w2 {
        s.push_str("    {");
        for (k, val) in row.iter().enumerate() {
            if k > 0 {
                s.push(',');
            }
            let _ = write!(s, "{val}");
        }
        s.push_str("},\n");
    }
    s.push_str("};\n\nstatic const int16_t __code SNN_B2[10] = {");
    for (k, val) in b2.iter().enumerate() {
        if k > 0 {
            s.push(',');
        }
        let _ = write!(s, "{val}");
    }
    s.push_str("};\n\n#endif /* SNN_WEIGHTS_H */\n");
    s
}

fn compile_and_run_cases(
    firmware_dir: &Path,
    tmp_dir: &Path,
    case_id: usize,
    model: &QuantizedSnn<'_>,
    images: &[[u8; 8]],
) {
    let header_src = format_weights_header(
        model.w1,
        model.b1,
        model.vth1,
        model.w2,
        model.b2,
        model.vth2,
    );
    let weights_h_path = tmp_dir.join("snn_weights.h");
    fs::write(&weights_h_path, header_src).expect("write temp snn_weights.h");

    let runner_c_path = tmp_dir.join("host_runner.c");
    let runner_src = r#"
#include <stdio.h>
#include <stdint.h>
#include "snn_infer.h"

int main(void) {
    unsigned int b[8];
    uint8_t img[8];
    int i;
    while (scanf("%x %x %x %x %x %x %x %x",
                 &b[0], &b[1], &b[2], &b[3],
                 &b[4], &b[5], &b[6], &b[7]) == 8) {
        for (i = 0; i < 8; i++) {
            img[i] = (uint8_t)b[i];
        }
        printf("%u\n", (unsigned int)snn_predict(img));
    }
    return 0;
}
"#;
    fs::write(&runner_c_path, runner_src).expect("write host_runner.c");

    let exe_name = if cfg!(windows) {
        format!("c_parity_runner_{case_id}.exe")
    } else {
        format!("c_parity_runner_{case_id}")
    };
    let exe_path = tmp_dir.join(exe_name);
    let snn_infer_c = firmware_dir.join("snn_infer.c");

    let gcc_out = Command::new("gcc")
        .arg("-std=c89")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror")
        .arg("-O2")
        .arg("-I")
        .arg(tmp_dir)
        .arg("-I")
        .arg(firmware_dir)
        .arg("-include")
        .arg(&weights_h_path)
        .arg(&snn_infer_c)
        .arg(&runner_c_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("failed to invoke gcc");

    assert!(
        gcc_out.status.success(),
        "gcc failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&gcc_out.stdout),
        String::from_utf8_lossy(&gcc_out.stderr)
    );

    let mut stdin_buf = String::new();
    for img in images {
        let _ = writeln!(
            stdin_buf,
            "{:02x} {:02x} {:02x} {:02x} {:02x} {:02x} {:02x} {:02x}",
            img[0], img[1], img[2], img[3], img[4], img[5], img[6], img[7]
        );
    }

    let mut child = Command::new(&exe_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn c_parity_runner");
    child
        .stdin
        .as_mut()
        .expect("open stdin")
        .write_all(stdin_buf.as_bytes())
        .expect("write stdin");
    let run_out = child.wait_with_output().expect("wait c_parity_runner");
    assert!(run_out.status.success(), "c_parity_runner exited non-zero");

    let stdout_str = String::from_utf8(run_out.stdout).expect("utf8 stdout");
    let preds: Vec<u8> = stdout_str
        .lines()
        .map(|l| l.trim().parse::<u8>().expect("parse u8 prediction"))
        .collect();
    assert_eq!(preds.len(), images.len(), "prediction count mismatch");

    for (idx, (img, &c_pred)) in images.iter().zip(preds.iter()).enumerate() {
        let (rust_pred, cnt) = predict_int(model, img);
        assert_eq!(
            c_pred, rust_pred,
            "mismatch at model={case_id}, image={idx} ({img:02x?}): C={c_pred} != Rust={rust_pred} (cnt={cnt:?})"
        );
    }
}

#[test]
fn test_c_rust_snn_predict_parity_200_plus_cases() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let firmware_dir = manifest_dir.join("../../firmware-c51");
    let tmp_dir = manifest_dir.join("../../target/c_parity_tmp");
    fs::create_dir_all(&tmp_dir).expect("create target/c_parity_tmp");

    let mut rng = SplitMix64(0xCAFE_BABE_1234_5678);

    // Build 10 randomized models x 25 images = 250 test cases, covering:
    // - negative biases & negative weights (exercising v < 0 clamping)
    // - blank [0; 8] and all-1 [0xFF; 8] images
    // - tie-breaking on final membrane potentials v2[k]
    // - marker bytes 0xAA, 0xAC, 0x55 inside image payload
    let mut total_cases = 0usize;
    for model_idx in 0..10 {
        let mut w1 = [[0i8; HID_SIZE]; IN_SIZE];
        let mut b1 = [0i16; HID_SIZE];
        let mut w2 = [[0i8; OUT_SIZE]; HID_SIZE];
        let mut b2 = [0i16; OUT_SIZE];

        for row in &mut w1 {
            for cell in row.iter_mut() {
                *cell = rng.next_range_i32(-127, 127) as i8;
            }
        }
        for cell in &mut b1 {
            // Bias heavily negative on some models to stress v < 0 clamping
            let lo = if model_idx % 2 == 0 { -2000 } else { -800 };
            *cell = rng.next_range_i32(lo, 600) as i16;
        }
        for row in &mut w2 {
            for cell in row.iter_mut() {
                *cell = rng.next_range_i32(-127, 127) as i8;
            }
        }
        for cell in &mut b2 {
            *cell = rng.next_range_i32(-1200, 400) as i16;
        }

        let (vth1, vth2) = if model_idx == 9 {
            // High thresholds to force 0-spike tie-breaking by final v2[k]
            (25000i16, 25000i16)
        } else {
            (
                rng.next_range_i32(150, 1400) as i16,
                rng.next_range_i32(150, 1400) as i16,
            )
        };

        let model = QuantizedSnn {
            w1: &w1,
            b1: &b1,
            vth1,
            w2: &w2,
            b2: &b2,
            vth2,
        };

        let mut images = Vec::with_capacity(25);
        images.push([0x00; 8]); // blank image
        images.push([0xFF; 8]); // all-1 image
        images.push([0xAA, 0xAC, 0x55, 0x00, 0xFF, 0xAA, 0x55, 0xAC]);
        for _ in 0..22 {
            let mut img = [0u8; 8];
            for byte in &mut img {
                *byte = (rng.next_u64() & 0xFF) as u8;
            }
            images.push(img);
        }

        compile_and_run_cases(&firmware_dir, &tmp_dir, model_idx, &model, &images);
        total_cases += images.len();
    }

    assert!(total_cases >= 200);
}
