use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use snn_core::{
    pack_cmd_frame, pack_uart_frame, preprocess_28x28_to_8x8, CMD_MODE_MATRIX, CMD_MODE_SEG,
};

/// Normalized `28x28` grayscale drawing buffer (`0..=255`).
#[derive(Debug, Clone)]
pub struct DrawingCanvas {
    pub pixels: [u8; 784],
}

impl Default for DrawingCanvas {
    fn default() -> Self {
        Self::new()
    }
}

impl DrawingCanvas {
    /// Creates a blank `28x28` drawing canvas.
    pub fn new() -> Self {
        Self { pixels: [0u8; 784] }
    }

    /// Clears all pixels to zero.
    pub fn clear(&mut self) {
        self.pixels.fill(0);
    }

    /// Paints or erases a smooth stroke segment using normalized `0.0..=1.0` coordinates.
    pub fn paint_stroke(
        &mut self,
        from: (f32, f32),
        to: (f32, f32),
        radius: f32,
        erase: bool,
    ) {
        let ax = from.0.clamp(0.0, 1.0) * 28.0;
        let ay = from.1.clamp(0.0, 1.0) * 28.0;
        let bx = to.0.clamp(0.0, 1.0) * 28.0;
        let by = to.1.clamp(0.0, 1.0) * 28.0;
        let radius_px = (radius.max(0.01) * 28.0).max(0.75);

        let abx = bx - ax;
        let aby = by - ay;
        let ab_len_sq = abx * abx + aby * aby;

        let min_c = ((ax.min(bx) - radius_px).floor() as isize).clamp(0, 27) as usize;
        let max_c = ((ax.max(bx) + radius_px).ceil() as isize).clamp(0, 27) as usize;
        let min_r = ((ay.min(by) - radius_px).floor() as isize).clamp(0, 27) as usize;
        let max_r = ((ay.max(by) + radius_px).ceil() as isize).clamp(0, 27) as usize;

        for r in min_r..=max_r {
            let py = r as f32 + 0.5;
            for c in min_c..=max_c {
                let px = c as f32 + 0.5;
                let t = if ab_len_sq > 1e-6 {
                    (((px - ax) * abx + (py - ay) * aby) / ab_len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let cx = ax + t * abx;
                let cy = ay + t * aby;
                let dist = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();

                if dist <= radius_px {
                    let norm_d = (dist / radius_px).clamp(0.0, 1.0);
                    // Flat core with smooth circular falloff near the brush edge.
                    let strength = if norm_d <= 0.45 {
                        1.0
                    } else {
                        1.0 - (norm_d - 0.45) / 0.55
                    };
                    let delta = (strength * 255.0).round().clamp(0.0, 255.0) as u8;
                    let idx = r * 28 + c;
                    if erase {
                        self.pixels[idx] = self.pixels[idx].saturating_sub(delta);
                    } else {
                        self.pixels[idx] = self.pixels[idx].max(delta);
                    }
                }
            }
        }
    }

    /// Loads a clean preset handwritten pattern for digits `0..=9`.
    pub fn load_preset_digit(&mut self, digit: u8) {
        self.clear();
        let strokes: &[&[(f32, f32)]] = match digit {
            0 => &[&[
                (0.50, 0.16),
                (0.32, 0.24),
                (0.26, 0.50),
                (0.32, 0.76),
                (0.50, 0.84),
                (0.68, 0.76),
                (0.74, 0.50),
                (0.68, 0.24),
                (0.50, 0.16),
            ]],
            1 => &[
                &[(0.38, 0.28), (0.52, 0.16), (0.52, 0.84)],
                &[(0.36, 0.84), (0.68, 0.84)],
            ],
            2 => &[&[
                (0.28, 0.30),
                (0.38, 0.17),
                (0.58, 0.17),
                (0.70, 0.28),
                (0.66, 0.44),
                (0.28, 0.82),
                (0.74, 0.82),
            ]],
            3 => &[&[
                (0.28, 0.24),
                (0.46, 0.16),
                (0.66, 0.22),
                (0.68, 0.38),
                (0.46, 0.48),
                (0.68, 0.58),
                (0.68, 0.76),
                (0.46, 0.84),
                (0.26, 0.76),
            ]],
            4 => &[
                &[(0.60, 0.16), (0.26, 0.60), (0.76, 0.60)],
                &[(0.60, 0.16), (0.60, 0.84)],
            ],
            5 => &[&[
                (0.70, 0.18),
                (0.32, 0.18),
                (0.30, 0.46),
                (0.56, 0.44),
                (0.72, 0.58),
                (0.68, 0.78),
                (0.44, 0.84),
                (0.28, 0.76),
            ]],
            6 => &[&[
                (0.64, 0.18),
                (0.42, 0.22),
                (0.28, 0.44),
                (0.28, 0.72),
                (0.46, 0.84),
                (0.68, 0.76),
                (0.70, 0.56),
                (0.50, 0.48),
                (0.30, 0.56),
            ]],
            7 => &[&[(0.26, 0.18), (0.74, 0.18), (0.42, 0.84)]],
            8 => &[&[
                (0.50, 0.48),
                (0.32, 0.38),
                (0.34, 0.20),
                (0.50, 0.16),
                (0.66, 0.20),
                (0.68, 0.38),
                (0.50, 0.48),
                (0.30, 0.60),
                (0.30, 0.78),
                (0.50, 0.84),
                (0.70, 0.78),
                (0.70, 0.60),
                (0.50, 0.48),
            ]],
            9 => &[&[
                (0.68, 0.46),
                (0.48, 0.52),
                (0.30, 0.44),
                (0.30, 0.24),
                (0.50, 0.16),
                (0.68, 0.24),
                (0.70, 0.48),
                (0.60, 0.74),
                (0.42, 0.84),
            ]],
            _ => &[],
        };

        for poly in strokes {
            for win in poly.windows(2) {
                self.paint_stroke(win[0], win[1], 0.075, false);
            }
        }
    }

    /// Downsamples and centers the canvas into the MCU's `8x8` binary bitmap format.
    pub fn to_8x8_bitmap(&self) -> [u8; 8] {
        preprocess_28x28_to_8x8(&self.pixels)
    }
}

/// Abstract byte-stream transport for testable serial communication.
pub trait SerialTransport: Send {
    fn write_all(&mut self, data: &[u8]) -> Result<(), String>;
    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), String>;
}

/// Closure used by [`SerialWorker`] to open a serial transport for `(port, baud)`.
pub type TransportOpener = Box<dyn Fn(&str, u32) -> Result<Box<dyn SerialTransport>, String> + Send>;

/// Commands sent from the UI thread to the background [`SerialWorker`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SerialCommand {
    Connect { port: String, baud: u32 },
    Disconnect,
    SendImage([u8; 8]),
    SetDisplayMode(u8),
}

/// Events emitted from the background [`SerialWorker`] to the UI thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SerialEvent {
    Connected { port: String, baud: u32 },
    Disconnected,
    Prediction { digit: u8, latency_ms: u64 },
    ModeAck(u8),
    Error(String),
}

struct RealSerialTransport {
    port: Box<dyn serialport::SerialPort>,
}

impl SerialTransport for RealSerialTransport {
    fn write_all(&mut self, data: &[u8]) -> Result<(), String> {
        self.port
            .write_all(data)
            .and_then(|_| self.port.flush())
            .map_err(|e| e.to_string())
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), String> {
        self.port.read_exact(buf).map_err(|e| e.to_string())
    }
}

/// Lists available system COM/serial port names sorted lexicographically.
pub fn list_available_ports() -> Vec<String> {
    let mut ports: Vec<String> = serialport::available_ports()
        .unwrap_or_default()
        .into_iter()
        .map(|p| p.port_name)
        .collect();
    ports.sort();
    ports
}

/// Non-blocking background serial worker communicating over `std::sync::mpsc`.
pub struct SerialWorker {
    cmd_tx: Option<Sender<SerialCommand>>,
    evt_rx: Receiver<SerialEvent>,
    handle: Option<JoinHandle<()>>,
}

impl SerialWorker {
    /// Spawns a background worker using a custom transport opener closure.
    pub fn spawn(opener: TransportOpener) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<SerialCommand>();
        let (evt_tx, evt_rx) = mpsc::channel::<SerialEvent>();

        let handle = thread::spawn(move || {
            let mut transport: Option<Box<dyn SerialTransport>> = None;

            while let Ok(cmd) = cmd_rx.recv() {
                let evt = match cmd {
                    SerialCommand::Connect { port, baud } => {
                        transport = None;
                        match opener(&port, baud) {
                            Ok(t) => {
                                transport = Some(t);
                                SerialEvent::Connected { port, baud }
                            }
                            Err(e) => SerialEvent::Error(e),
                        }
                    }
                    SerialCommand::Disconnect => {
                        transport = None;
                        SerialEvent::Disconnected
                    }
                    SerialCommand::SendImage(img) => {
                        send_image_cmd(transport.as_mut(), &img)
                    }
                    SerialCommand::SetDisplayMode(mode_cmd) => {
                        send_mode_cmd(transport.as_mut(), mode_cmd)
                    }
                };

                if evt_tx.send(evt).is_err() {
                    break;
                }
            }
        });

        Self {
            cmd_tx: Some(cmd_tx),
            evt_rx,
            handle: Some(handle),
        }
    }

    /// Spawns a background worker backed by real `serialport` hardware I/O.
    pub fn spawn_real() -> Self {
        Self::spawn(Box::new(|port, baud| {
            let opened = serialport::new(port, baud)
                .timeout(Duration::from_millis(2000))
                .open()
                .map_err(|e| format!("Failed to open {port} @ {baud}: {e}"))?;
            Ok(Box::new(RealSerialTransport { port: opened }))
        }))
    }

    /// Sends a command to the background serial thread without blocking.
    pub fn send(&self, cmd: SerialCommand) -> Result<(), String> {
        self.cmd_tx
            .as_ref()
            .ok_or_else(|| "Serial worker stopped".to_string())?
            .send(cmd)
            .map_err(|e| format!("Failed to send command: {e}"))
    }

    /// Polls for the next pending [`SerialEvent`] without blocking.
    pub fn try_recv(&self) -> Option<SerialEvent> {
        self.evt_rx.try_recv().ok()
    }

    /// Waits up to `timeout` for the next [`SerialEvent`].
    pub fn recv_timeout(&self, timeout: Duration) -> Option<SerialEvent> {
        self.evt_rx.recv_timeout(timeout).ok()
    }
}

impl Drop for SerialWorker {
    fn drop(&mut self) {
        self.cmd_tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn exchange_byte(
    transport: Option<&mut Box<dyn SerialTransport>>,
    frame: &[u8],
) -> Result<(u8, u64), SerialEvent> {
    let Some(t) = transport else {
        return Err(SerialEvent::Error("Not connected".to_string()));
    };
    let start = Instant::now();
    if let Err(e) = t.write_all(frame) {
        return Err(SerialEvent::Error(e));
    }
    let mut ack = [0u8; 1];
    if let Err(e) = t.read_exact(&mut ack) {
        return Err(SerialEvent::Error(e));
    }
    Ok((ack[0], start.elapsed().as_millis() as u64))
}

fn send_image_cmd(transport: Option<&mut Box<dyn SerialTransport>>, img: &[u8; 8]) -> SerialEvent {
    let frame = pack_uart_frame(img);
    match exchange_byte(transport, &frame) {
        Ok((b, latency_ms)) if (b'0'..=b'9').contains(&b) => SerialEvent::Prediction {
            digit: b - b'0',
            latency_ms,
        },
        Ok((b, _)) => SerialEvent::Error(format!("Unexpected prediction byte: 0x{b:02X}")),
        Err(evt) => evt,
    }
}

fn send_mode_cmd(transport: Option<&mut Box<dyn SerialTransport>>, mode_cmd: u8) -> SerialEvent {
    let frame = pack_cmd_frame(mode_cmd);
    match exchange_byte(transport, &frame) {
        Ok((b'M', _)) => SerialEvent::ModeAck(CMD_MODE_MATRIX),
        Ok((b'S', _)) => SerialEvent::ModeAck(CMD_MODE_SEG),
        Ok((b, _)) => SerialEvent::Error(format!("Unexpected mode ack byte: 0x{b:02X}")),
        Err(evt) => evt,
    }
}
