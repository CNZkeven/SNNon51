use snn_core::{
    default_model, pack_cmd_frame, pack_uart_frame, predict_int, preprocess_28x28_to_8x8,
    QuantizedSnn, CMD_HEAD, CMD_MODE_MATRIX, CMD_MODE_SEG, FRAME_HEAD, FRAME_TAIL, HID_SIZE,
    IN_SIZE, OUT_SIZE,
};

#[test]
fn test_blank_image_preprocess_and_predict_bounds() {
    let blank = [0u8; 784];
    let packed = preprocess_28x28_to_8x8(&blank);
    assert_eq!(packed, [0u8; 8]);

    let model = default_model();
    let (digit, _cnt) = predict_int(&model, &packed);
    assert!((0..=9).contains(&digit));
}

#[test]
fn test_preprocess_vertical_bar_centers_and_packs_msb() {
    let mut img = [0u8; 784];
    for r in 4..24 {
        for c in 2..5 {
            img[r * 28 + c] = 255;
        }
    }
    let packed = preprocess_28x28_to_8x8(&img);
    assert_ne!(packed, [0u8; 8]);
    // Centered horizontally -> middle columns (bits 3..4, 0x18 / 0x3C) lit, outer edges empty
    assert_eq!(packed[0] & 0x81, 0);
    assert_ne!(packed[3] & 0x3C, 0);
}

#[test]
fn test_pack_frames_preserve_marker_bytes_in_payload() {
    let payload = [0xAA, 0xAC, 0x55, 0x00, 0xFF, 0xAA, 0x55, 0xAC];
    let frame = pack_uart_frame(&payload);
    assert_eq!(frame[0], FRAME_HEAD);
    assert_eq!(&frame[1..9], &payload);
    assert_eq!(frame[9], FRAME_TAIL);

    assert_eq!(pack_cmd_frame(CMD_MODE_MATRIX), [CMD_HEAD, CMD_MODE_MATRIX, FRAME_TAIL]);
    assert_eq!(pack_cmd_frame(CMD_MODE_SEG), [CMD_HEAD, CMD_MODE_SEG, FRAME_TAIL]);
}

#[test]
fn test_predict_int_lif_clamp_negative_and_tie_break() {
    let mut w1 = [[0i8; HID_SIZE]; IN_SIZE];
    let mut b1 = [-500i16; HID_SIZE];
    let mut w2 = [[0i8; OUT_SIZE]; HID_SIZE];
    let mut b2 = [-10i16; OUT_SIZE];

    // Activate hidden neuron 0 strongly on pixel 0; negative bias tests <0 clamping on other neurons
    w1[0][0] = 120;
    b1[0] = 0;
    // Hidden neuron 0 fires into class 4 (digit 4) and weakly into class 2 (digit 2)
    w2[0][4] = 100;
    w2[0][2] = 40;
    b2[4] = 0;

    let model = QuantizedSnn {
        w1: &w1,
        b1: &b1,
        vth1: 100,
        w2: &w2,
        b2: &b2,
        vth2: 150,
    };
    let img = [0x80, 0, 0, 0, 0, 0, 0, 0];
    let (digit, cnt) = predict_int(&model, &img);
    assert_eq!(digit, 4);
    assert!(cnt[4] > 0);
    assert!(cnt[4] >= cnt[2]);

    // Tie-break test when counts are equal (0 spikes) but v2[7] > v2[0]
    let w1_zero = [[0i8; HID_SIZE]; IN_SIZE];
    let b1_zero = [0i16; HID_SIZE];
    let w2_zero = [[0i8; OUT_SIZE]; HID_SIZE];
    let mut b2_tie = [0i16; OUT_SIZE];
    b2_tie[7] = 10;
    let tie_model = QuantizedSnn {
        w1: &w1_zero,
        b1: &b1_zero,
        vth1: 1000,
        w2: &w2_zero,
        b2: &b2_tie,
        vth2: 1000,
    };
    let (tie_digit, tie_cnt) = predict_int(&tie_model, &[0u8; 8]);
    assert_eq!(tie_cnt, [0u8; OUT_SIZE]);
    assert_eq!(tie_digit, 7);

    // Ensure class 9 (10th output) is reachable
    b2_tie[9] = 20;
    let tie_model_9 = QuantizedSnn {
        w1: &w1_zero,
        b1: &b1_zero,
        vth1: 1000,
        w2: &w2_zero,
        b2: &b2_tie,
        vth2: 1000,
    };
    let (tie_digit_9, _) = predict_int(&tie_model_9, &[0u8; 8]);
    assert_eq!(tie_digit_9, 9);
}
