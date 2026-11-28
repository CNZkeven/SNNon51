use std::env;
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use snn_core::{default_model, pack_cmd_frame, pack_uart_frame, predict_int, CMD_MODE_MATRIX, CMD_MODE_SEG};
use xtask::{
    check_uart_parity, enforce_stc89c52_limits, gunzip_bytes, parse_build_fw_args,
    parse_flash_args, parse_mem_report, parse_no_args, parse_test_uart_args, parse_train_args,
    sample_digit_bitmaps,
};

const MNIST_FILES: [&str; 4] = [
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte",
];

const MNIST_MIRRORS: [&str; 2] = [
    "https://storage.googleapis.com/cvdf-datasets/mnist",
    "https://ossci-datasets.s3.amazonaws.com/mnist",
];

fn main() {
    if let Err(err) = run() {
        eprintln!("xtask error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return Ok(());
    };

    let rest = &args[1..];
    match cmd {
        "fetch-data" => cmd_fetch_data(rest),
        "train" => cmd_train(rest),
        "build-fw" => cmd_build_fw(rest),
        "sim-fw" => cmd_sim_fw(rest),
        "flash" => cmd_flash(rest),
        "test-uart" => cmd_test_uart(rest),
        "gui" => cmd_gui(rest),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => {
            print_usage();
            Err(format!("unknown subcommand `{other}`"))
        }
    }
}

fn print_usage() {
    println!(
        "Usage: cargo xtask <command> [args]\n\
         Commands:\n\
         \x20 fetch-data               Download & decompress MNIST IDX files into data/\n\
         \x20 train [--keil]           Run pure-Rust SNN training & weight export\n\
         \x20 build-fw [--11m0592] [--keil]  Compile STC89C52RC firmware and check limits\n\
         \x20 sim-fw                   Simulate firmware-c51/build/main.ihx with s51 if installed\n\
         \x20 flash <port> [--6t]      Flash firmware-c51/build/main.hex via stcgal\n\
         \x20 test-uart <port> [baud]  Send 0..=9 frames over UART (default baud: 4800)\n\
         \x20 gui                      Launch snn-gui in release mode"
    );
}

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(Path::to_path_buf)
        .unwrap_or(manifest_dir)
}

fn run_checked(cmd: &mut Command, label: &str) -> Result<(), String> {
    let status = cmd
        .status()
        .map_err(|e| format!("failed to launch `{label}`: {e}"))?;
    if !status.success() {
        return Err(format!("`{label}` exited with status {status}"));
    }
    Ok(())
}

fn cmd_fetch_data(args: &[String]) -> Result<(), String> {
    parse_no_args("fetch-data", args)?;
    let root = workspace_root();
    let data_dir = root.join("data");
    fs::create_dir_all(&data_dir).map_err(|e| format!("failed to create data/: {e}"))?;

    for name in MNIST_FILES {
        let out_path = data_dir.join(name);
        if out_path.exists() && fs::metadata(&out_path).map(|m| m.len() > 0).unwrap_or(false) {
            println!("already present: {}", out_path.display());
            continue;
        }

        let gz_path = data_dir.join(format!("{name}.gz"));
        let mut downloaded = false;
        let mut last_err = String::new();

        for mirror in MNIST_MIRRORS {
            let url = format!("{mirror}/{name}.gz");
            println!("downloading {url} ...");
            let status = Command::new("curl.exe")
                .args(["-fsSL", "--retry", "2", "-o"])
                .arg(&gz_path)
                .arg(&url)
                .status();

            match status {
                Ok(s) if s.success() => {
                    downloaded = true;
                    break;
                }
                Ok(s) => last_err = format!("curl.exe exited with {s} for {url}"),
                Err(e) => last_err = format!("failed to execute curl.exe: {e}"),
            }
        }

        if !downloaded {
            return Err(format!("failed to download {name}.gz: {last_err}"));
        }

        let gz_bytes =
            fs::read(&gz_path).map_err(|e| format!("failed to read {}: {e}", gz_path.display()))?;
        let raw_bytes = gunzip_bytes(&gz_bytes)?;
        fs::write(&out_path, &raw_bytes)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        let _ = fs::remove_file(&gz_path);
        println!("wrote {} ({} bytes)", out_path.display(), raw_bytes.len());
    }

    Ok(())
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let use_keil = parse_train_args(args)?;
    let root = workspace_root();
    let mut cmd = Command::new("cargo");
    cmd.current_dir(&root)
        .args(["run", "--release", "-p", "snn-train"]);
    if use_keil {
        cmd.args(["--", "--keil"]);
    }
    run_checked(&mut cmd, "cargo run --release -p snn-train")
}

fn cmd_build_fw(args: &[String]) -> Result<(), String> {
    let (use_11m0592, use_keil) = parse_build_fw_args(args)?;

    if use_keil {
        return Err(
            "Keil C51 CLI build is not automated here; use Keil uVision on firmware-c51/ \
             or run `cargo xtask build-fw` for SDCC."
                .to_string(),
        );
    }

    let root = workspace_root();
    let fw_dir = root.join("firmware-c51");
    let build_dir = fw_dir.join("build");
    fs::create_dir_all(&build_dir)
        .map_err(|e| format!("failed to create {}: {e}", build_dir.display()))?;

    let snn_infer_c = fw_dir.join("snn_infer.c");
    let display_c = fw_dir.join("display.c");
    let main_c = fw_dir.join("main.c");
    for src in [&snn_infer_c, &display_c, &main_c] {
        if !src.exists() {
            return Err(format!("missing firmware source file: {}", src.display()));
        }
    }

    let mut base_flags = vec!["-mmcs51", "--model-small", "--opt-code-speed"];
    if use_11m0592 {
        base_flags.push("-DFOSC_110592");
    }

    let snn_infer_rel = build_dir.join("snn_infer.rel");
    let display_rel = build_dir.join("display.rel");
    let main_ihx = build_dir.join("main.ihx");
    let main_hex = build_dir.join("main.hex");
    let main_mem = build_dir.join("main.mem");

    let mut c1 = Command::new("sdcc");
    c1.current_dir(&root)
        .args(&base_flags)
        .arg("-c")
        .arg(&snn_infer_c)
        .arg("-o")
        .arg(&snn_infer_rel);
    run_checked(&mut c1, "sdcc snn_infer.c")?;

    let mut c2 = Command::new("sdcc");
    c2.current_dir(&root)
        .args(&base_flags)
        .arg("-c")
        .arg(&display_c)
        .arg("-o")
        .arg(&display_rel);
    run_checked(&mut c2, "sdcc display.c")?;

    let mut link = Command::new("sdcc");
    link.current_dir(&root)
        .args(&base_flags)
        .args([
            "--iram-size",
            "256",
            "--xram-size",
            "256",
            "--code-size",
            "8192",
        ])
        .arg(&main_c)
        .arg(&snn_infer_rel)
        .arg(&display_rel)
        .arg("-o")
        .arg(&main_ihx);
    run_checked(&mut link, "sdcc link main.ihx")?;

    let pack_out = Command::new("packihx")
        .current_dir(&root)
        .arg(&main_ihx)
        .output()
        .map_err(|e| format!("failed to run `packihx`: {e}"))?;
    if !pack_out.status.success() {
        return Err(format!(
            "`packihx` failed ({}): {}",
            pack_out.status,
            String::from_utf8_lossy(&pack_out.stderr)
        ));
    }
    fs::write(&main_hex, &pack_out.stdout)
        .map_err(|e| format!("failed to write {}: {e}", main_hex.display()))?;

    let mem_report = fs::read_to_string(&main_mem)
        .map_err(|e| format!("failed to read {}: {e}", main_mem.display()))?;
    let summary = parse_mem_report(&mem_report)?;
    println!(
        "STC89C52RC Memory Summary -> ROM: {} / 8192 B, XRAM: {} / 256 B, IRAM: {} / 256 B, Stack avail: {} B",
        summary.rom_bytes, summary.xram_bytes, summary.iram_bytes, summary.stack_bytes
    );
    enforce_stc89c52_limits(&summary)?;
    println!("Built {}", main_hex.display());
    Ok(())
}

fn cmd_sim_fw(args: &[String]) -> Result<(), String> {
    parse_no_args("sim-fw", args)?;
    let root = workspace_root();
    let ihx_path = root.join("firmware-c51").join("build").join("main.ihx");
    if !ihx_path.exists() {
        return Err(format!(
            "missing {}; run `cargo xtask build-fw` first",
            ihx_path.display()
        ));
    }

    let sim_dir = env::temp_dir().join("stc51_snn_sim");
    fs::create_dir_all(&sim_dir)
        .map_err(|e| format!("failed to create {}: {e}", sim_dir.display()))?;
    let local_ihx = sim_dir.join("fw.ihx");
    fs::copy(&ihx_path, &local_ihx)
        .map_err(|e| format!("failed to copy {} into sim dir: {e}", ihx_path.display()))?;
    let in_path = sim_dir.join("uart_in.bin");
    let out_path = sim_dir.join("uart_out.bin");

    let digits = sample_digit_bitmaps();
    let model = default_model();
    // Exercises protocol marker bytes (0xAA, 0xAC, 0x55) inside payload; uses 0xFE instead of
    // 0xFF because uCsim/s51 0.9.9 drops 0xFF bytes when reading `-S uart=0,in=...` files.
    let marker_img: [u8; 8] = [0xAA, 0xAC, 0x55, 0x00, 0xFE, 0xAA, 0x55, 0xAC];
    let (exp_0, _) = predict_int(&model, &digits[0]);
    let (exp_5, _) = predict_int(&model, &digits[5]);
    let (exp_marker, _) = predict_int(&model, &marker_img);

    let mut payload = Vec::new();
    payload.extend_from_slice(&pack_cmd_frame(CMD_MODE_MATRIX));
    payload.extend_from_slice(&pack_uart_frame(&digits[0]));
    payload.extend_from_slice(&pack_uart_frame(&digits[5]));
    payload.extend_from_slice(&pack_uart_frame(&marker_img));
    payload.extend_from_slice(&pack_cmd_frame(CMD_MODE_SEG));
    fs::write(&in_path, &payload)
        .map_err(|e| format!("failed to write {}: {e}", in_path.display()))?;
    let _ = fs::remove_file(&out_path);

    let script_cmds = "step 2200 ms\nquit\n";
    let mut output = None;
    for sim_bin in ["s51", "ucsim_51"] {
        let mut child = match Command::new(sim_bin)
            .current_dir(&sim_dir)
            .args([
                "-t",
                "C52",
                "-X",
                "12M",
                "-q",
                "-S",
                "uart=0,in=uart_in.bin,out=uart_out.bin,raw",
                "fw.ihx",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("failed to invoke {sim_bin}: {e}")),
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(script_cmds.as_bytes());
        }
        output = Some(
            child
                .wait_with_output()
                .map_err(|e| format!("failed waiting for {sim_bin}: {e}"))?,
        );
        break;
    }

    let Some(output) = output else {
        println!("s51 / ucsim_51 simulator not found in PATH; skipping simulation.");
        return Ok(());
    };

    if !output.status.success() {
        return Err(format!(
            "s51 exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let rx = fs::read(&out_path).unwrap_or_default();
    let expected = [b'M', b'0' + exp_0, b'0' + exp_5, b'0' + exp_marker, b'S'];
    println!(
        "s51 simulation UART TX ({} bytes): {:?} | expected: {:?}",
        rx.len(),
        String::from_utf8_lossy(&rx),
        String::from_utf8_lossy(&expected)
    );
    if rx != expected {
        return Err(format!(
            "s51 UART output mismatch: got {:?}, expected {:?}",
            rx, expected
        ));
    }
    Ok(())
}

fn cmd_flash(args: &[String]) -> Result<(), String> {
    let (port, mode_6t) = parse_flash_args(args)?;
    let hex_path = workspace_root()
        .join("firmware-c51")
        .join("build")
        .join("main.hex");
    if !hex_path.exists() {
        return Err(format!(
            "missing {}; run `cargo xtask build-fw` first",
            hex_path.display()
        ));
    }

    let mut cmd = Command::new("stcgal");
    cmd.args(["-P", "stc89", "-p", port]);
    if mode_6t {
        cmd.args(["-o", "cpu_6t_enabled=true"]);
    }
    cmd.arg(&hex_path);

    match cmd.status() {
        Ok(status) if status.success() => Ok(()),
        Ok(status) => Err(format!("stcgal exited with {status}")),
        Err(e) if e.kind() == ErrorKind::NotFound => Err(
            "stcgal not found in PATH; install stcgal or flash firmware-c51/build/main.hex using STC-ISP"
                .to_string(),
        ),
        Err(e) => Err(format!("failed to invoke stcgal: {e}")),
    }
}

fn cmd_test_uart(args: &[String]) -> Result<(), String> {
    let (port_name, baud) = parse_test_uart_args(args)?;

    println!("Opening {port_name} at {baud} bps ...");
    let mut port = serialport::new(port_name, baud)
        .timeout(Duration::from_millis(2000))
        .open()
        .map_err(|e| format!("failed to open serial port {port_name}: {e}"))?;

    // Switch to 8x8 Matrix mode and verify ack if MCU is ready.
    let mode_cmd = pack_cmd_frame(CMD_MODE_MATRIX);
    port.write_all(&mode_cmd)
        .and_then(|_| port.flush())
        .map_err(|e| format!("failed to send mode command: {e}"))?;
    let mut ack = [0u8; 1];
    if port.read_exact(&mut ack).is_ok() {
        println!("Mode ack: {:?}", ack[0] as char);
    }

    let model = default_model();
    let patterns = sample_digit_bitmaps();
    let mut label_matches = 0usize;
    let mut parity_matches = 0usize;
    let mut parity_mismatches = Vec::new();
    for (digit, bitmap) in patterns.iter().enumerate() {
        let (expected_digit, _) = predict_int(&model, bitmap);
        let frame = pack_uart_frame(bitmap);
        let t0 = Instant::now();
        port.write_all(&frame)
            .and_then(|_| port.flush())
            .map_err(|e| format!("UART write failed for digit {digit}: {e}"))?;

        let mut resp = [0u8; 1];
        port.read_exact(&mut resp)
            .map_err(|e| format!("UART read failed for digit {digit}: {e}"))?;
        let elapsed = t0.elapsed().as_millis();
        let ch = resp[0] as char;
        let check = check_uart_parity(digit as u8, expected_digit, resp[0]);
        if check.label_matched {
            label_matches += 1;
        }
        if check.parity_matched {
            parity_matches += 1;
        } else {
            parity_mismatches.push(format!(
                "sample {digit}: MCU replied '{ch}' (0x{:02X}), snn-core predicted {expected_digit}",
                resp[0]
            ));
        }
        println!(
            "Digit {digit} -> MCU replied '{ch}', snn-core={expected_digit} ({elapsed} ms)"
        );
    }

    // Exercise 7-segment mode command helper and verify ack, then restore matrix mode.
    let seg_cmd = pack_cmd_frame(CMD_MODE_SEG);
    if port.write_all(&seg_cmd).and_then(|_| port.flush()).is_ok()
        && port.read_exact(&mut ack).is_ok()
    {
        println!("7-Seg ack: {:?}", ack[0] as char);
    }
    let _ = port.write_all(&mode_cmd).and_then(|_| port.flush());
    let _ = port.read_exact(&mut ack);

    println!(
        "UART test finished: label matches: {label_matches}/10, MCU/snn-core parity: {parity_matches}/10"
    );
    if !parity_mismatches.is_empty() {
        return Err(format!(
            "MCU/snn-core parity mismatch ({parity_matches}/10): {}",
            parity_mismatches.join("; ")
        ));
    }
    Ok(())
}

fn cmd_gui(args: &[String]) -> Result<(), String> {
    parse_no_args("gui", args)?;
    let root = workspace_root();
    let mut cmd = Command::new("cargo");
    cmd.current_dir(&root)
        .args(["run", "--release", "-p", "snn-gui"]);
    run_checked(&mut cmd, "cargo run --release -p snn-gui")
}
