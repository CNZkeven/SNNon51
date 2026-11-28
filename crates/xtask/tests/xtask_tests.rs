use std::io::Write;

use flate2::write::GzEncoder;
use flate2::Compression;
use xtask::{
    check_uart_parity, enforce_stc89c52_limits, gunzip_bytes, parse_build_fw_args,
    parse_flash_args, parse_mem_report, parse_no_args, parse_test_uart_args, parse_train_args,
    MemSummary, UartParityCheck,
};

const SAMPLE_SDCC_MEM: &str = r#"Internal RAM layout:
      0 1 2 3 4 5 6 7 8 9 A B C D E F
0x00:|0|0|0|0|0|0|0|0|a|a|a|a|a|a|a|a|
0x10:|a|a|a|a|a|a|a|a|b|b|I|I|I|I|S|S|
0x20:|S|S|S|S|S|S|S|S|S|S|S|S|S|S|S|S|
0-3:Reg Banks, T:Bit regs, a-z:Data, B:Bits, Q:Overlay, I:iData, S:Stack, A:Absolute

Stack starts at: 0x1e (sp set to 0x1d) with 226 bytes available.
No spare internal RAM space left.

Other memory:
   Name             Start    End      Size     Max     
   ---------------- -------- -------- -------- --------
   PAGED EXT. RAM                         0      256   
   EXTERNAL RAM     0x0001   0x009e     158      256   
   ROM/EPROM/FLASH  0x0000   0x1067    4200     8192   
"#;

#[test]
fn test_parse_mem_report_parses_realistic_sdcc_output() {
    let mem = parse_mem_report(SAMPLE_SDCC_MEM).expect("should parse valid SDCC .mem report");
    assert_eq!(mem.rom_bytes, 4200);
    assert_eq!(mem.xram_bytes, 158);
    assert_eq!(mem.iram_bytes, 30);
    assert_eq!(mem.stack_bytes, 226);
}

#[test]
fn test_parse_mem_report_parses_zero_xram_and_explicit_internal_ram() {
    let report = r#"
Stack starts at: 0x08 (sp set to 0x07) with 248 bytes available.

Other memory:
   Name             Start    End      Size     Max     
   ---------------- -------- -------- -------- --------
   PAGED EXT. RAM                         0      256   
   INTERNAL RAM     0x0000   0x001f      32      256   
   EXTERNAL RAM                           0      256   
   ROM/EPROM/FLASH  0x0000   0x07ff    2048     8192   
"#;
    let mem = parse_mem_report(report).expect("should parse zero XRAM and explicit INTERNAL RAM");
    assert_eq!(mem.rom_bytes, 2048);
    assert_eq!(mem.xram_bytes, 0);
    assert_eq!(mem.iram_bytes, 32);
    assert_eq!(mem.stack_bytes, 248);
}

#[test]
fn test_parse_mem_report_rejects_missing_rom_or_xram() {
    let incomplete = "Stack starts at: 0x10 (sp set to 0x0f) with 240 bytes available.\n";
    assert!(parse_mem_report(incomplete).is_err());
}

#[test]
fn test_enforce_stc89c52_limits_accepts_valid_sizes() {
    let valid = MemSummary {
        rom_bytes: 4200,
        xram_bytes: 158,
        iram_bytes: 48,
        stack_bytes: 208,
    };
    assert!(enforce_stc89c52_limits(&valid).is_ok());

    let exact_boundary = MemSummary {
        rom_bytes: 8192,
        xram_bytes: 256,
        iram_bytes: 256,
        stack_bytes: 0,
    };
    assert!(enforce_stc89c52_limits(&exact_boundary).is_ok());
}

#[test]
fn test_enforce_stc89c52_limits_rejects_overflows() {
    let rom_overflow = MemSummary {
        rom_bytes: 8200,
        xram_bytes: 158,
        iram_bytes: 48,
        stack_bytes: 208,
    };
    assert!(enforce_stc89c52_limits(&rom_overflow).is_err());

    let xram_overflow = MemSummary {
        rom_bytes: 4200,
        xram_bytes: 260,
        iram_bytes: 48,
        stack_bytes: 208,
    };
    assert!(enforce_stc89c52_limits(&xram_overflow).is_err());

    let iram_overflow = MemSummary {
        rom_bytes: 4200,
        xram_bytes: 158,
        iram_bytes: 257,
        stack_bytes: 0,
    };
    assert!(enforce_stc89c52_limits(&iram_overflow).is_err());
}

#[test]
fn test_gunzip_bytes_roundtrip_and_invalid_input() {
    let original = b"STC89C52RC SNN digit recognizer MNIST payload 0123456789";
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(original).unwrap();
    let compressed = encoder.finish().unwrap();

    let decoded = gunzip_bytes(&compressed).expect("gunzip should decode valid gzip bytes");
    assert_eq!(decoded, original);

    assert!(gunzip_bytes(b"not valid gzip data").is_err());
}

fn args(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn test_cli_arg_validation_accepts_valid_and_rejects_unexpected() {
    assert!(parse_no_args("sim-fw", &[]).is_ok());
    assert!(parse_no_args("sim-fw", &args(&["--extra"])).is_err());
    assert!(parse_no_args("gui", &[]).is_ok());
    assert!(parse_no_args("gui", &args(&["extra"])).is_err());

    assert_eq!(parse_train_args(&[]), Ok(false));
    assert_eq!(parse_train_args(&args(&["--keil"])), Ok(true));
    assert!(parse_train_args(&args(&["--unknown"])).is_err());
    assert!(parse_train_args(&args(&["extra"])).is_err());

    assert_eq!(parse_build_fw_args(&[]), Ok((false, false)));
    assert_eq!(parse_build_fw_args(&args(&["--11m0592"])), Ok((true, false)));
    assert_eq!(parse_build_fw_args(&args(&["--keil"])), Ok((false, true)));
    assert_eq!(
        parse_build_fw_args(&args(&["--11m0592", "--keil"])),
        Ok((true, true))
    );
    assert!(parse_build_fw_args(&args(&["--6t"])).is_err());
    assert!(parse_build_fw_args(&args(&["extra"])).is_err());

    assert_eq!(parse_flash_args(&args(&["COM3"])), Ok(("COM3", false)));
    assert_eq!(parse_flash_args(&args(&["COM3", "--6t"])), Ok(("COM3", true)));
    assert!(parse_flash_args(&[]).is_err());
    assert!(parse_flash_args(&args(&["COM3", "--bad"])).is_err());

    assert_eq!(parse_test_uart_args(&args(&["COM3"])), Ok(("COM3", 4800)));
    assert_eq!(
        parse_test_uart_args(&args(&["/dev/ttyUSB0", "9600"])),
        Ok(("/dev/ttyUSB0", 9600))
    );
    assert!(parse_test_uart_args(&[]).is_err());
    assert!(parse_test_uart_args(&args(&["--help"])).is_err());
    assert!(parse_test_uart_args(&args(&["COM3", "--baud"])).is_err());
    assert!(parse_test_uart_args(&args(&["COM3", "0"])).is_err());
    assert!(parse_test_uart_args(&args(&["COM3", "abc"])).is_err());
    assert!(parse_test_uart_args(&args(&["COM3", "4800", "extra"])).is_err());
}

#[test]
fn test_check_uart_parity_distinguishes_label_and_model_parity() {
    assert_eq!(
        check_uart_parity(5, 5, b'5'),
        UartParityCheck {
            mcu_digit: Some(5),
            label_matched: true,
            parity_matched: true,
        }
    );
    // Label mismatch but bit-exact hardware parity with snn-core:
    assert_eq!(
        check_uart_parity(5, 3, b'3'),
        UartParityCheck {
            mcu_digit: Some(3),
            label_matched: false,
            parity_matched: true,
        }
    );
    // Hardware parity mismatch:
    assert_eq!(
        check_uart_parity(5, 5, b'3'),
        UartParityCheck {
            mcu_digit: Some(3),
            label_matched: false,
            parity_matched: false,
        }
    );
    // Non-digit reply:
    assert_eq!(
        check_uart_parity(5, 5, b'?'),
        UartParityCheck {
            mcu_digit: None,
            label_matched: false,
            parity_matched: false,
        }
    );
}
