use std::io::Read;

use flate2::read::GzDecoder;

/// STC89C52RC internal Flash ROM limit in bytes (8 KB).
pub const STC89C52_ROM_LIMIT: usize = 8192;
/// STC89C52RC internal XRAM limit in bytes (256 B).
pub const STC89C52_XRAM_LIMIT: usize = 256;
/// STC89C52RC internal RAM limit in bytes (256 B).
pub const STC89C52_IRAM_LIMIT: usize = 256;

/// Summary of SDCC memory usage parsed from `main.mem`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemSummary {
    pub rom_bytes: usize,
    pub xram_bytes: usize,
    pub iram_bytes: usize,
    pub stack_bytes: usize,
}

/// Parses an SDCC `.mem` memory layout report into a [`MemSummary`].
pub fn parse_mem_report(report: &str) -> Result<MemSummary, String> {
    let mut rom_bytes: Option<usize> = None;
    let mut xram_bytes: Option<usize> = None;
    let mut explicit_iram_bytes: Option<usize> = None;
    let mut stack_start_addr: Option<usize> = None;
    let mut stack_bytes: Option<usize> = None;

    for raw_line in report.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        if line.starts_with("ROM/EPROM/FLASH") {
            rom_bytes = extract_sdcc_table_size(line);
        } else if line.starts_with("EXTERNAL RAM") {
            xram_bytes = extract_sdcc_table_size(line);
        } else if line.starts_with("INTERNAL RAM") {
            explicit_iram_bytes = extract_sdcc_table_size(line);
        } else if line.starts_with("Stack starts at:") {
            if let Some((start, avail)) = parse_stack_line(line) {
                stack_start_addr = Some(start);
                stack_bytes = Some(avail);
            }
        }
    }

    let rom_bytes =
        rom_bytes.ok_or_else(|| "missing `ROM/EPROM/FLASH` entry in SDCC .mem report".to_string())?;
    let xram_bytes =
        xram_bytes.ok_or_else(|| "missing `EXTERNAL RAM` entry in SDCC .mem report".to_string())?;

    let stack_bytes = stack_bytes.unwrap_or(0);
    let iram_bytes = explicit_iram_bytes
        .or(stack_start_addr)
        .ok_or_else(|| "missing `INTERNAL RAM` or `Stack starts at:` entry in SDCC .mem report".to_string())?;

    Ok(MemSummary {
        rom_bytes,
        xram_bytes,
        iram_bytes,
        stack_bytes,
    })
}

/// Extracts the `Size` column from an SDCC `Other memory:` table line.
///
/// Format: `<Name>  [<Start>  <End>]  <Size>  <Max>`
fn extract_sdcc_table_size(line: &str) -> Option<usize> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() >= 2 {
        if let (Ok(size), Ok(_max)) = (
            tokens[tokens.len() - 2].parse::<usize>(),
            tokens[tokens.len() - 1].parse::<usize>(),
        ) {
            return Some(size);
        }
    }
    tokens.last().and_then(|tok| tok.parse::<usize>().ok())
}

/// Parses `Stack starts at: 0x1e (sp set to 0x1d) with 226 bytes available.`
fn parse_stack_line(line: &str) -> Option<(usize, usize)> {
    let after_prefix = line.strip_prefix("Stack starts at:")?.trim();
    let hex_tok = after_prefix.split_whitespace().next()?;
    let hex_digits = hex_tok
        .strip_prefix("0x")
        .or_else(|| hex_tok.strip_prefix("0X"))?;
    let start = usize::from_str_radix(hex_digits, 16).ok()?;

    let with_idx = line.find("with ")?;
    let after_with = &line[with_idx + 5..];
    let avail_tok = after_with.split_whitespace().next()?;
    let avail = avail_tok.parse::<usize>().ok()?;

    Some((start, avail))
}

/// Verifies that [`MemSummary`] fits within STC89C52RC hardware memory limits.
pub fn enforce_stc89c52_limits(mem: &MemSummary) -> Result<(), String> {
    let mut violations = Vec::new();
    if mem.rom_bytes > STC89C52_ROM_LIMIT {
        violations.push(format!(
            "ROM {} B exceeds {} B limit",
            mem.rom_bytes, STC89C52_ROM_LIMIT
        ));
    }
    if mem.xram_bytes > STC89C52_XRAM_LIMIT {
        violations.push(format!(
            "XRAM {} B exceeds {} B limit",
            mem.xram_bytes, STC89C52_XRAM_LIMIT
        ));
    }
    if mem.iram_bytes > STC89C52_IRAM_LIMIT {
        violations.push(format!(
            "IRAM {} B exceeds {} B limit",
            mem.iram_bytes, STC89C52_IRAM_LIMIT
        ));
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "STC89C52RC memory limit exceeded: {}",
            violations.join("; ")
        ))
    }
}

/// Decompresses a gzip-compressed byte slice into raw bytes.
pub fn gunzip_bytes(gz: &[u8]) -> Result<Vec<u8>, String> {
    let mut decoder = GzDecoder::new(gz);
    let mut out = Vec::new();
    decoder
        .read_to_end(&mut out)
        .map_err(|e| format!("gzip decompression failed: {e}"))?;
    Ok(out)
}

/// Crisp 8x8 test bitmaps for digits `0..=9` (`MSB` = leftmost column).
pub fn sample_digit_bitmaps() -> [[u8; 8]; 10] {
    [
        [0x3C, 0x66, 0x6E, 0x76, 0x66, 0x66, 0x3C, 0x00], // 0
        [0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00], // 1
        [0x3C, 0x66, 0x06, 0x1C, 0x30, 0x60, 0x7E, 0x00], // 2
        [0x3C, 0x66, 0x06, 0x1C, 0x06, 0x66, 0x3C, 0x00], // 3
        [0x0C, 0x1C, 0x3C, 0x6C, 0x7E, 0x0C, 0x0C, 0x00], // 4
        [0x7E, 0x60, 0x7C, 0x06, 0x06, 0x66, 0x3C, 0x00], // 5
        [0x1C, 0x30, 0x60, 0x7C, 0x66, 0x66, 0x3C, 0x00], // 6
        [0x7E, 0x66, 0x06, 0x0C, 0x18, 0x18, 0x18, 0x00], // 7
        [0x3C, 0x66, 0x66, 0x3C, 0x66, 0x66, 0x3C, 0x00], // 8
        [0x3C, 0x66, 0x66, 0x3E, 0x06, 0x0C, 0x38, 0x00], // 9
    ]
}

/// Validates that a subcommand taking no arguments receives none.
pub fn parse_no_args(cmd: &str, args: &[String]) -> Result<(), String> {
    if let Some(unexpected) = args.first() {
        return Err(format!(
            "unexpected {cmd} argument `{unexpected}`; usage: cargo xtask {cmd}"
        ));
    }
    Ok(())
}

/// Parses arguments for `cargo xtask train [--keil]`, returning `use_keil`.
pub fn parse_train_args(args: &[String]) -> Result<bool, String> {
    let mut use_keil = false;
    for arg in args {
        if arg == "--keil" {
            use_keil = true;
        } else {
            return Err(format!(
                "unexpected train argument `{arg}`; usage: cargo xtask train [--keil]"
            ));
        }
    }
    Ok(use_keil)
}

/// Parses arguments for `cargo xtask build-fw [--11m0592] [--keil]`, returning `(use_11m0592, use_keil)`.
pub fn parse_build_fw_args(args: &[String]) -> Result<(bool, bool), String> {
    let mut use_11m0592 = false;
    let mut use_keil = false;
    for arg in args {
        match arg.as_str() {
            "--11m0592" => use_11m0592 = true,
            "--keil" => use_keil = true,
            _ => {
                return Err(format!(
                    "unexpected build-fw argument `{arg}`; usage: cargo xtask build-fw [--11m0592] [--keil]"
                ));
            }
        }
    }
    Ok((use_11m0592, use_keil))
}

/// Parses arguments for `cargo xtask flash <port> [--6t]`, returning `(port, mode_6t)`.
pub fn parse_flash_args(args: &[String]) -> Result<(&str, bool), String> {
    let mut port: Option<&str> = None;
    let mut mode_6t = false;
    for arg in args {
        if arg == "--6t" {
            mode_6t = true;
        } else if !arg.starts_with('-') && port.is_none() {
            port = Some(arg.as_str());
        } else {
            return Err(format!("unexpected flash argument `{arg}`"));
        }
    }
    let port = port.ok_or_else(|| "usage: cargo xtask flash <port> [--6t]".to_string())?;
    Ok((port, mode_6t))
}

/// Parses arguments for `cargo xtask test-uart <port> [baud]`, returning `(port, baud)`.
pub fn parse_test_uart_args(args: &[String]) -> Result<(&str, u32), String> {
    let mut port: Option<&str> = None;
    let mut baud: Option<u32> = None;

    for arg in args {
        if arg.starts_with('-') {
            return Err(format!(
                "unexpected test-uart argument `{arg}`; usage: cargo xtask test-uart <port> [baud]"
            ));
        }
        if port.is_none() {
            port = Some(arg.as_str());
        } else if baud.is_none() {
            let parsed = arg
                .parse::<u32>()
                .map_err(|_| format!("invalid baud rate `{arg}`"))?;
            if parsed == 0 {
                return Err("baud rate must be greater than 0".to_string());
            }
            baud = Some(parsed);
        } else {
            return Err(format!(
                "unexpected test-uart argument `{arg}`; usage: cargo xtask test-uart <port> [baud]"
            ));
        }
    }

    let port = port.ok_or_else(|| "usage: cargo xtask test-uart <port> [baud]".to_string())?;
    Ok((port, baud.unwrap_or(4800)))
}

/// Result of comparing one MCU UART prediction byte against both the bitmap label and `snn_core::predict_int`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UartParityCheck {
    pub mcu_digit: Option<u8>,
    pub label_matched: bool,
    pub parity_matched: bool,
}

/// Evaluates an MCU UART reply byte (`b'0'..=b'9'`) against the expected label and `predict_int` output.
pub fn check_uart_parity(expected_label: u8, model_pred: u8, reply_byte: u8) -> UartParityCheck {
    let mcu_digit = (reply_byte as char).to_digit(10).map(|d| d as u8);
    UartParityCheck {
        mcu_digit,
        label_matched: mcu_digit == Some(expected_label),
        parity_matched: mcu_digit == Some(model_pred),
    }
}
