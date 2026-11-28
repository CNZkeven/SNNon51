use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use snn_core::{pack_cmd_frame, pack_uart_frame, preprocess_28x28_to_8x8, CMD_MODE_MATRIX, CMD_MODE_SEG};
use snn_gui::{
    DrawingCanvas, SerialCommand, SerialEvent, SerialTransport, SerialWorker,
};

#[test]
fn test_drawing_canvas_stroke_erase_clear_and_bitmap() {
    let mut canvas = DrawingCanvas::new();
    assert_eq!(canvas.pixels, [0u8; 784]);
    assert_eq!(canvas.to_8x8_bitmap(), [0u8; 8]);

    // Draw a horizontal stroke across the middle
    canvas.paint_stroke((0.2, 0.5), (0.8, 0.5), 0.08, false);
    let lit_count = canvas.pixels.iter().filter(|&&p| p > 0).count();
    assert!(lit_count > 10, "expected smooth stroke to draw >10 pixels, got {lit_count}");

    // Bitmap must match snn_core::preprocess_28x28_to_8x8 exactly
    assert_eq!(canvas.to_8x8_bitmap(), preprocess_28x28_to_8x8(&canvas.pixels));
    assert_ne!(canvas.to_8x8_bitmap(), [0u8; 8]);

    // Erase the stroke
    canvas.paint_stroke((0.15, 0.5), (0.85, 0.5), 0.15, true);
    let remaining: usize = canvas.pixels.iter().filter(|&&p| p > 0).count();
    assert!(
        remaining < lit_count,
        "expected erase stroke to reduce lit pixels (before={lit_count}, after={remaining})"
    );

    // Clear resets everything to 0
    canvas.clear();
    assert_eq!(canvas.pixels, [0u8; 784]);
    assert_eq!(canvas.to_8x8_bitmap(), [0u8; 8]);
}

#[test]
fn test_drawing_canvas_preset_digits_0_through_9() {
    let mut canvas = DrawingCanvas::new();
    let mut bitmaps = Vec::new();

    for digit in 0..=9u8 {
        canvas.load_preset_digit(digit);
        let non_zero = canvas.pixels.iter().filter(|&&p| p > 60).count();
        assert!(
            non_zero >= 20,
            "preset digit {digit} should have >=20 bright pixels, got {non_zero}"
        );
        let bmp = canvas.to_8x8_bitmap();
        assert_ne!(bmp, [0u8; 8], "preset digit {digit} bitmap must be non-empty");
        assert_eq!(bmp, preprocess_28x28_to_8x8(&canvas.pixels));
        bitmaps.push(bmp);
    }

    // All 10 preset digits should produce distinct 8x8 bitmaps
    for i in 0..10 {
        for j in (i + 1)..10 {
            assert_ne!(
                bitmaps[i], bitmaps[j],
                "preset digits {i} and {j} should produce distinct 8x8 bitmaps"
            );
        }
    }
}

#[derive(Clone, Default)]
struct MockState {
    written: Vec<Vec<u8>>,
    responses: VecDeque<Result<Vec<u8>, String>>,
    write_error: Option<String>,
}

struct MockTransport {
    state: Arc<Mutex<MockState>>,
}

impl SerialTransport for MockTransport {
    fn write_all(&mut self, data: &[u8]) -> Result<(), String> {
        let mut guard = self.state.lock().unwrap();
        if let Some(err) = &guard.write_error {
            return Err(err.clone());
        }
        guard.written.push(data.to_vec());
        Ok(())
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), String> {
        let mut guard = self.state.lock().unwrap();
        let next = guard
            .responses
            .pop_front()
            .unwrap_or_else(|| Err("unexpected EOF".to_string()))?;
        if next.len() != buf.len() {
            return Err(format!("length mismatch: expected {}, got {}", buf.len(), next.len()));
        }
        buf.copy_from_slice(&next);
        Ok(())
    }
}

fn recv_event(worker: &SerialWorker) -> SerialEvent {
    worker
        .recv_timeout(Duration::from_secs(2))
        .expect("timed out waiting for SerialEvent")
}

#[test]
fn test_serial_worker_send_image_and_mode_commands() {
    let state = Arc::new(Mutex::new(MockState::default()));
    {
        let mut guard = state.lock().unwrap();
        guard.responses.push_back(Ok(vec![b'0']));
        guard.responses.push_back(Ok(vec![b'5']));
        guard.responses.push_back(Ok(vec![b'M']));
        guard.responses.push_back(Ok(vec![b'S']));
    }

    let state_opener = Arc::clone(&state);
    let worker = SerialWorker::spawn(Box::new(move |_port, _baud| {
        Ok(Box::new(MockTransport {
            state: Arc::clone(&state_opener),
        }))
    }));

    // Sending while disconnected yields an Error event without panicking
    worker.send(SerialCommand::SendImage([0xFF; 8])).unwrap();
    match recv_event(&worker) {
        SerialEvent::Error(msg) => assert!(msg.to_lowercase().contains("not connected")),
        other => panic!("expected Error when disconnected, got {other:?}"),
    }

    // Connect
    worker
        .send(SerialCommand::Connect {
            port: "COM3".to_string(),
            baud: 4800,
        })
        .unwrap();
    assert_eq!(
        recv_event(&worker),
        SerialEvent::Connected {
            port: "COM3".to_string(),
            baud: 4800,
        }
    );

    // Send image -> '0'
    let img0 = [0x3C, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x3C];
    worker.send(SerialCommand::SendImage(img0)).unwrap();
    match recv_event(&worker) {
        SerialEvent::Prediction { digit, .. } => assert_eq!(digit, 0),
        other => panic!("expected Prediction(0), got {other:?}"),
    }

    // Send image -> '5'
    let img5 = [0x7E, 0x40, 0x40, 0x7C, 0x02, 0x02, 0x42, 0x3C];
    worker.send(SerialCommand::SendImage(img5)).unwrap();
    match recv_event(&worker) {
        SerialEvent::Prediction { digit, .. } => assert_eq!(digit, 5),
        other => panic!("expected Prediction(5), got {other:?}"),
    }

    // SetDisplayMode Matrix & Seg
    worker.send(SerialCommand::SetDisplayMode(CMD_MODE_MATRIX)).unwrap();
    assert_eq!(recv_event(&worker), SerialEvent::ModeAck(CMD_MODE_MATRIX));

    worker.send(SerialCommand::SetDisplayMode(CMD_MODE_SEG)).unwrap();
    assert_eq!(recv_event(&worker), SerialEvent::ModeAck(CMD_MODE_SEG));

    // Disconnect
    worker.send(SerialCommand::Disconnect).unwrap();
    assert_eq!(recv_event(&worker), SerialEvent::Disconnected);

    // Verify exact framed wire bytes
    let guard = state.lock().unwrap();
    assert_eq!(guard.written.len(), 4);
    assert_eq!(guard.written[0], pack_uart_frame(&img0));
    assert_eq!(guard.written[1], pack_uart_frame(&img5));
    assert_eq!(guard.written[2], pack_cmd_frame(CMD_MODE_MATRIX));
    assert_eq!(guard.written[3], pack_cmd_frame(CMD_MODE_SEG));
}

#[test]
fn test_serial_worker_handles_invalid_response_and_io_errors() {
    let state = Arc::new(Mutex::new(MockState::default()));
    {
        let mut guard = state.lock().unwrap();
        // Invalid prediction byte ('X' is not '0'..='9')
        guard.responses.push_back(Ok(vec![b'X']));
        // Read error
        guard.responses.push_back(Err("timeout".to_string()));
    }

    let state_opener = Arc::clone(&state);
    let worker = SerialWorker::spawn(Box::new(move |port, _baud| {
        if port == "BAD_PORT" {
            return Err("port not found".to_string());
        }
        Ok(Box::new(MockTransport {
            state: Arc::clone(&state_opener),
        }))
    }));

    // Failed connect emits Error without hanging
    worker
        .send(SerialCommand::Connect {
            port: "BAD_PORT".to_string(),
            baud: 4800,
        })
        .unwrap();
    match recv_event(&worker) {
        SerialEvent::Error(msg) => assert!(msg.contains("port not found")),
        other => panic!("expected Error on failed connect, got {other:?}"),
    }

    // Successful connect
    worker
        .send(SerialCommand::Connect {
            port: "COM4".to_string(),
            baud: 9600,
        })
        .unwrap();
    assert_eq!(
        recv_event(&worker),
        SerialEvent::Connected {
            port: "COM4".to_string(),
            baud: 9600,
        }
    );

    // Invalid prediction byte -> Error
    worker.send(SerialCommand::SendImage([0x00; 8])).unwrap();
    match recv_event(&worker) {
        SerialEvent::Error(_) => {}
        other => panic!("expected Error on invalid byte, got {other:?}"),
    }

    // Timeout / read error -> Error
    worker.send(SerialCommand::SendImage([0x00; 8])).unwrap();
    match recv_event(&worker) {
        SerialEvent::Error(msg) => assert!(msg.contains("timeout")),
        other => panic!("expected Error on timeout, got {other:?}"),
    }

    // Write error -> Error
    state.lock().unwrap().write_error = Some("broken pipe".to_string());
    worker.send(SerialCommand::SendImage([0x00; 8])).unwrap();
    match recv_event(&worker) {
        SerialEvent::Error(msg) => assert!(msg.contains("broken pipe")),
        other => panic!("expected Error on write failure, got {other:?}"),
    }
}
