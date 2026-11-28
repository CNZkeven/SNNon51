use std::collections::VecDeque;
use std::path::Path;
use std::time::Duration;

use eframe::egui;
use snn_core::{
    default_model, pack_uart_frame, predict_int, CMD_MODE_MATRIX, CMD_MODE_SEG, OUT_SIZE,
};
use snn_gui::{list_available_ports, DrawingCanvas, SerialCommand, SerialEvent, SerialWorker};

const MAX_LOG_ENTRIES: usize = 32;
const BAUD_OPTIONS: [u32; 3] = [4800, 9600, 19200];

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([980.0, 560.0])
            .with_min_inner_size([860.0, 480.0])
            .with_title("STC89C52RC SNN Digit Recognizer (0-9)"),
        ..Default::default()
    };

    eframe::run_native(
        "STC89C52RC SNN Digit Recognizer",
        options,
        Box::new(|cc| Ok(Box::new(SnnDrawApp::new(cc)))),
    )
}

struct SnnDrawApp {
    canvas: DrawingCanvas,
    bitmap_8x8: [u8; 8],
    local_digit: u8,
    local_spikes: [u8; OUT_SIZE],
    last_pointer_norm: Option<(f32, f32)>,
    stroke_active: bool,
    brush_radius: f32,
    auto_send: bool,

    worker: SerialWorker,
    ports: Vec<String>,
    selected_port: String,
    baud_rate: u32,
    connecting: bool,
    connected_info: Option<(String, u32)>,
    mcu_result: Option<(u8, u64)>,
    display_mode: u8,
    tx_rx_log: VecDeque<String>,
}

impl SnnDrawApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        install_cjk_fallback_font(&cc.egui_ctx);

        let ports = list_available_ports();
        let selected_port = ports.first().cloned().unwrap_or_default();

        let mut app = Self {
            canvas: DrawingCanvas::new(),
            bitmap_8x8: [0u8; 8],
            local_digit: 0,
            local_spikes: [0u8; OUT_SIZE],
            last_pointer_norm: None,
            stroke_active: false,
            brush_radius: 0.075,
            auto_send: true,
            worker: SerialWorker::spawn_real(),
            ports,
            selected_port,
            baud_rate: 4800,
            connecting: false,
            connected_info: None,
            mcu_result: None,
            display_mode: CMD_MODE_MATRIX,
            tx_rx_log: VecDeque::with_capacity(MAX_LOG_ENTRIES),
        };
        app.recompute_local();
        app.push_log("Ready. Default baud 4800 matches STC89C52RC @ 12MHz.");
        app
    }

    fn recompute_local(&mut self) {
        self.bitmap_8x8 = self.canvas.to_8x8_bitmap();
        let model = default_model();
        let (digit, spikes) = predict_int(&model, &self.bitmap_8x8);
        self.local_digit = digit;
        self.local_spikes = spikes;
    }

    fn push_log(&mut self, entry: impl Into<String>) {
        if self.tx_rx_log.len() >= MAX_LOG_ENTRIES {
            self.tx_rx_log.pop_front();
        }
        self.tx_rx_log.push_back(entry.into());
    }

    fn send_current_to_mcu(&mut self) {
        let frame = pack_uart_frame(&self.bitmap_8x8);
        let hex: String = frame.iter().map(|b| format!("{b:02X}")).collect::<Vec<_>>().join(" ");
        self.push_log(format!("TX IMG: {hex}"));
        if let Err(e) = self.worker.send(SerialCommand::SendImage(self.bitmap_8x8)) {
            self.push_log(format!("ERR: {e}"));
        }
    }

    fn set_mcu_mode(&mut self, mode: u8) {
        let label = if mode == CMD_MODE_MATRIX {
            "MATRIX (0x01)"
        } else {
            "7-SEG (0x02)"
        };
        self.push_log(format!("TX CMD: {label}"));
        if let Err(e) = self.worker.send(SerialCommand::SetDisplayMode(mode)) {
            self.push_log(format!("ERR: {e}"));
        }
    }

    fn poll_serial_events(&mut self) {
        while let Some(evt) = self.worker.try_recv() {
            match evt {
                SerialEvent::Connected { port, baud } => {
                    self.connecting = false;
                    self.connected_info = Some((port.clone(), baud));
                    self.push_log(format!("CONNECTED {port} @ {baud} bps"));
                }
                SerialEvent::Disconnected => {
                    self.connecting = false;
                    self.connected_info = None;
                    self.mcu_result = None;
                    self.push_log("DISCONNECTED");
                }
                SerialEvent::Prediction { digit, latency_ms } => {
                    self.mcu_result = Some((digit, latency_ms));
                    self.push_log(format!("RX MCU: digit '{digit}' ({latency_ms} ms)"));
                }
                SerialEvent::ModeAck(mode) => {
                    self.display_mode = mode;
                    let ack = if mode == CMD_MODE_MATRIX { "'M'" } else { "'S'" };
                    self.push_log(format!("RX ACK: {ack}"));
                }
                SerialEvent::Error(msg) => {
                    self.connecting = false;
                    self.push_log(format!("ERR: {msg}"));
                }
            }
        }
    }

    fn draw_canvas_column(&mut self, ui: &mut egui::Ui) {
        ui.heading("1. Draw Digit (0-9)");
        ui.label("Left-drag: draw  |  Right-drag: erase");

        let pad_size = egui::vec2(280.0, 280.0);
        let (rect, response) = ui.allocate_exact_size(pad_size, egui::Sense::click_and_drag());
        let painter = ui.painter_at(rect);

        painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(18, 22, 28));

        let cell_w = rect.width() / 28.0;
        let cell_h = rect.height() / 28.0;
        for r in 0..28 {
            for c in 0..28 {
                let val = self.canvas.pixels[r * 28 + c];
                if val > 0 {
                    let cell_rect = egui::Rect::from_min_size(
                        egui::pos2(rect.left() + c as f32 * cell_w, rect.top() + r as f32 * cell_h),
                        egui::vec2(cell_w + 0.4, cell_h + 0.4),
                    );
                    let color = egui::Color32::from_rgb(
                        (val as f32 * 0.85) as u8,
                        val,
                        val,
                    );
                    painter.rect_filled(cell_rect, 0.0, color);
                }
            }
        }

        // Subtle border around canvas.
        painter.rect_stroke(
            rect,
            4.0,
            egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(70, 82, 98)),
            egui::StrokeKind::Inside,
        );

        let primary_down = ui.input(|i| i.pointer.primary_down());
        let secondary_down = ui.input(|i| i.pointer.secondary_down());
        let mut changed = false;

        if (response.dragged() || response.clicked() || response.is_pointer_button_down_on())
            && (primary_down || secondary_down)
        {
            if let Some(pos) = response.interact_pointer_pos() {
                let nx = ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
                let ny = ((pos.y - rect.top()) / rect.height()).clamp(0.0, 1.0);
                let prev = self.last_pointer_norm.unwrap_or((nx, ny));
                self.canvas
                    .paint_stroke(prev, (nx, ny), self.brush_radius, secondary_down);
                self.last_pointer_norm = Some((nx, ny));
                self.stroke_active = true;
                changed = true;
            }
        } else {
            self.last_pointer_norm = None;
            if self.stroke_active {
                self.stroke_active = false;
                if self.auto_send && self.connected_info.is_some() {
                    self.send_current_to_mcu();
                }
            }
        }

        if changed {
            self.recompute_local();
        }

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label("Brush:");
            ui.add(egui::Slider::new(&mut self.brush_radius, 0.04..=0.14).show_value(false));
        });

        ui.horizontal(|ui| {
            if ui.button("Clear").clicked() {
                self.canvas.clear();
                self.recompute_local();
                self.mcu_result = None;
            }
            let send_btn = ui.add_enabled(
                self.connected_info.is_some(),
                egui::Button::new("Recognize & Send to MCU"),
            );
            if send_btn.clicked() {
                self.send_current_to_mcu();
            }
        });

        ui.checkbox(&mut self.auto_send, "Auto-send on stroke release");

        ui.add_space(4.0);
        ui.label("Quick Presets (0-9):");
        for row_start in [0u8, 5u8] {
            ui.horizontal(|ui| {
                for d in row_start..(row_start + 5) {
                    if ui.button(format!("  {d}  ")).clicked() {
                        self.canvas.load_preset_digit(d);
                        self.recompute_local();
                        if self.auto_send && self.connected_info.is_some() {
                            self.send_current_to_mcu();
                        }
                    }
                }
            });
        }
    }

    fn draw_middle_column(&mut self, ui: &mut egui::Ui) {
        ui.heading("2. 8x8 Preview & Local SNN");
        ui.label("Exact 64-bit frame sent to STC89C52RC:");

        let preview_size = egui::vec2(168.0, 168.0);
        let (rect, _) = ui.allocate_exact_size(preview_size, egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(20, 20, 24));

        let cell = rect.width() / 8.0;
        for row in 0..8 {
            let byte = self.bitmap_8x8[row];
            for col in 0..8 {
                let lit = (byte & (0x80 >> col)) != 0;
                let center = egui::pos2(
                    rect.left() + (col as f32 + 0.5) * cell,
                    rect.top() + (row as f32 + 0.5) * cell,
                );
                let color = if lit {
                    egui::Color32::from_rgb(255, 72, 56)
                } else {
                    egui::Color32::from_rgb(44, 48, 56)
                };
                painter.circle_filled(center, cell * 0.37, color);
            }
        }

        ui.add_space(4.0);
        let bytes_hex: String = self
            .bitmap_8x8
            .iter()
            .map(|b| format!("{b:02X}"))
            .collect::<Vec<_>>()
            .join(" ");
        ui.monospace(format!("AA {bytes_hex} 55"));

        ui.separator();
        ui.horizontal(|ui| {
            ui.label("Local snn-core prediction:");
            ui.strong(
                egui::RichText::new(format!(" {} ", self.local_digit))
                    .size(22.0)
                    .color(egui::Color32::from_rgb(100, 220, 255)),
            );
        });

        ui.label("Output Layer Spike Counts (T = 8):");
        let chart_size = egui::vec2(ui.available_width().max(220.0), 170.0);
        let (chart_rect, _) = ui.allocate_exact_size(chart_size, egui::Sense::hover());
        let cp = ui.painter_at(chart_rect);
        cp.rect_filled(chart_rect, 4.0, egui::Color32::from_rgb(22, 26, 32));

        let row_h = (chart_rect.height() - 12.0) / OUT_SIZE as f32;
        let bar_left = chart_rect.left() + 26.0;
        let max_bar_w = (chart_rect.width() - 62.0).max(20.0);
        for k in 0..OUT_SIZE {
            let y = chart_rect.top() + 6.0 + k as f32 * row_h;
            let cnt = self.local_spikes[k];
            let frac = (cnt as f32 / 8.0).clamp(0.0, 1.0);
            let is_best = k as u8 == self.local_digit;

            cp.text(
                egui::pos2(chart_rect.left() + 8.0, y + row_h * 0.5),
                egui::Align2::LEFT_CENTER,
                format!("{k}"),
                egui::FontId::monospace(12.0),
                if is_best {
                    egui::Color32::WHITE
                } else {
                    egui::Color32::GRAY
                },
            );

            let bar_rect = egui::Rect::from_min_size(
                egui::pos2(bar_left, y + 2.0),
                egui::vec2((max_bar_w * frac).max(2.0), (row_h - 4.0).max(4.0)),
            );
            let fill = if is_best {
                egui::Color32::from_rgb(80, 200, 140)
            } else {
                egui::Color32::from_rgb(70, 115, 175)
            };
            cp.rect_filled(bar_rect, 2.0, fill);

            cp.text(
                egui::pos2(bar_left + max_bar_w + 8.0, y + row_h * 0.5),
                egui::Align2::LEFT_CENTER,
                format!("{cnt}"),
                egui::FontId::monospace(11.0),
                egui::Color32::LIGHT_GRAY,
            );
        }
    }

    fn draw_right_column(&mut self, ui: &mut egui::Ui) {
        ui.heading("3. MCU Serial & Display");

        ui.horizontal(|ui| {
            ui.label("Port:");
            egui::ComboBox::from_id_salt("com_port_combo")
                .selected_text(if self.selected_port.is_empty() {
                    "<none>"
                } else {
                    &self.selected_port
                })
                .width(120.0)
                .show_ui(ui, |ui| {
                    for p in &self.ports {
                        ui.selectable_value(&mut self.selected_port, p.clone(), p);
                    }
                });

            if ui.button("Refresh").clicked() {
                self.ports = list_available_ports();
                if !self.ports.contains(&self.selected_port) {
                    self.selected_port = self.ports.first().cloned().unwrap_or_default();
                }
                self.push_log(format!("Found {} serial port(s).", self.ports.len()));
            }
        });

        ui.horizontal(|ui| {
            ui.label("Baud:");
            egui::ComboBox::from_id_salt("baud_rate_combo")
                .selected_text(format!("{}", self.baud_rate))
                .width(120.0)
                .show_ui(ui, |ui| {
                    for &b in &BAUD_OPTIONS {
                        let label = if b == 4800 {
                            "4800 (12MHz default)".to_string()
                        } else {
                            b.to_string()
                        };
                        ui.selectable_value(&mut self.baud_rate, b, label);
                    }
                });
        });

        ui.horizontal(|ui| {
            if self.connected_info.is_some() {
                if ui.button("Disconnect").clicked() {
                    let _ = self.worker.send(SerialCommand::Disconnect);
                }
            } else {
                let can_connect = !self.selected_port.is_empty() && !self.connecting;
                let btn_label = if self.connecting {
                    "Connecting..."
                } else {
                    "Connect"
                };
                if ui
                    .add_enabled(can_connect, egui::Button::new(btn_label))
                    .clicked()
                {
                    match self.worker.send(SerialCommand::Connect {
                        port: self.selected_port.clone(),
                        baud: self.baud_rate,
                    }) {
                        Ok(()) => {
                            self.connecting = true;
                            self.push_log(format!(
                                "Connecting to {} @ {}...",
                                self.selected_port, self.baud_rate
                            ));
                        }
                        Err(e) => self.push_log(format!("ERR: {e}")),
                    }
                }
            }

            match &self.connected_info {
                Some((port, baud)) => {
                    ui.colored_label(
                        egui::Color32::from_rgb(90, 220, 120),
                        format!("Online: {port} @ {baud}"),
                    );
                }
                None if self.connecting => {
                    ui.colored_label(egui::Color32::from_rgb(240, 180, 60), "Connecting...");
                }
                None => {
                    ui.colored_label(egui::Color32::GRAY, "Offline");
                }
            }
        });

        ui.separator();
        ui.label("MCU Hardware Result:");
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.horizontal(|ui| {
                match self.mcu_result {
                    Some((digit, latency_ms)) => {
                        ui.strong(
                            egui::RichText::new(format!(" {digit} "))
                                .size(28.0)
                                .color(egui::Color32::from_rgb(110, 235, 130)),
                        );
                        ui.vertical(|ui| {
                            ui.label(format!("Round-trip: {latency_ms} ms"));
                            if digit == self.local_digit {
                                ui.colored_label(
                                    egui::Color32::from_rgb(90, 220, 120),
                                    "Parity: MATCH (local == MCU)",
                                );
                            } else {
                                ui.colored_label(
                                    egui::Color32::from_rgb(240, 180, 60),
                                    format!("Parity: DIFF (local={})", self.local_digit),
                                );
                            }
                        });
                    }
                    None => {
                        ui.strong(egui::RichText::new(" -- ").size(28.0).color(egui::Color32::GRAY));
                        ui.label("No MCU inference yet");
                    }
                }
            });
        });

        ui.add_space(4.0);
        ui.label("LED Screen Mode:");
        ui.horizontal(|ui| {
            let matrix_selected = self.display_mode == CMD_MODE_MATRIX;
            let seg_selected = self.display_mode == CMD_MODE_SEG;
            let connected = self.connected_info.is_some();

            if ui
                .add_enabled(
                    connected,
                    egui::Button::new("8×8 点阵").selected(matrix_selected),
                )
                .clicked()
            {
                self.set_mcu_mode(CMD_MODE_MATRIX);
            }
            if ui
                .add_enabled(
                    connected,
                    egui::Button::new("数码管").selected(seg_selected),
                )
                .clicked()
            {
                self.set_mcu_mode(CMD_MODE_SEG);
            }
        });

        ui.separator();
        ui.label("TX / RX Log:");
        egui::ScrollArea::vertical()
            .max_height(175.0)
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for line in &self.tx_rx_log {
                    ui.monospace(line);
                }
            });
    }
}

impl eframe::App for SnnDrawApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_serial_events();
        if self.connected_info.is_some() || self.connecting {
            ctx.request_repaint_after(Duration::from_millis(50));
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.columns(3, |columns| {
                self.draw_canvas_column(&mut columns[0]);
                self.draw_middle_column(&mut columns[1]);
                self.draw_right_column(&mut columns[2]);
            });
        });
    }
}

fn install_cjk_fallback_font(ctx: &egui::Context) {
    let font_candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
    ];

    for path in font_candidates {
        if Path::new(path).exists() {
            if let Ok(bytes) = std::fs::read(path) {
                let mut fonts = egui::FontDefinitions::default();
                fonts.font_data.insert(
                    "cjk_fallback".to_owned(),
                    egui::FontData::from_owned(bytes).into(),
                );
                if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
                    family.push("cjk_fallback".to_owned());
                }
                if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
                    family.push("cjk_fallback".to_owned());
                }
                ctx.set_fonts(fonts);
                return;
            }
        }
    }
}
