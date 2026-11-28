#![no_std]

pub mod trained_weights;

pub const IN_SIZE: usize = 64;
pub const HID_SIZE: usize = 32;
pub const OUT_SIZE: usize = 10;
pub const TIME_STEPS: usize = 8;

pub const FRAME_HEAD: u8 = 0xAA;
pub const FRAME_TAIL: u8 = 0x55;
pub const CMD_HEAD: u8 = 0xAC;
pub const CMD_MODE_MATRIX: u8 = 0x01;
pub const CMD_MODE_SEG: u8 = 0x02;
pub const CMD_MODE_TOGGLE: u8 = 0x03;

/// Quantized two-layer LIF SNN parameter view (`64 -> 32 -> 10`).
#[derive(Debug, Clone, Copy)]
pub struct QuantizedSnn<'a> {
    pub w1: &'a [[i8; HID_SIZE]; IN_SIZE],
    pub b1: &'a [i16; HID_SIZE],
    pub vth1: i16,
    pub w2: &'a [[i8; OUT_SIZE]; HID_SIZE],
    pub b2: &'a [i16; OUT_SIZE],
    pub vth2: i16,
}

/// Returns the default compiled-in quantized SNN model.
pub fn default_model() -> QuantizedSnn<'static> {
    trained_weights::DEFAULT_MODEL
}

/// Packs an 8x8 binary bitmap into a 10-byte UART frame: `[0xAA, 8B payload, 0x55]`.
pub fn pack_uart_frame(img: &[u8; 8]) -> [u8; 10] {
    let mut frame = [0u8; 10];
    frame[0] = FRAME_HEAD;
    frame[1..9].copy_from_slice(img);
    frame[9] = FRAME_TAIL;
    frame
}

/// Packs a 1-byte display mode command into a 3-byte UART frame: `[0xAC, cmd, 0x55]`.
pub fn pack_cmd_frame(cmd: u8) -> [u8; 3] {
    [CMD_HEAD, cmd, FRAME_TAIL]
}

/// Converts a 28x28 grayscale image into a bounding-box-centered 8x8 binary bitmap (`MSB` = leftmost column).
pub fn preprocess_28x28_to_8x8(img: &[u8; 784]) -> [u8; 8] {
    let (mut rmin, mut rmax, mut cmin, mut cmax) = (28usize, 0usize, 28usize, 0usize);
    let mut found = false;

    for r in 0..28 {
        for c in 0..28 {
            if img[r * 28 + c] > 60 {
                if r < rmin {
                    rmin = r;
                }
                if r > rmax {
                    rmax = r;
                }
                if c < cmin {
                    cmin = c;
                }
                if c > cmax {
                    cmax = c;
                }
                found = true;
            }
        }
    }
    if !found {
        return [0u8; 8];
    }

    let h = rmax - rmin + 1;
    let w = cmax - cmin + 1;
    let side = if h > w { h } else { w };
    let y_off = (side - h) / 2;
    let x_off = (side - w) / 2;

    let mut packed = [0u8; 8];
    // 4x4 subsampling per output pixel (equivalent to area downsampling).
    for (oy, packed_row) in packed.iter_mut().enumerate() {
        let mut row_bits = 0u8;
        for ox in 0..8 {
            let mut sum = 0u32;
            for sy in 0..4 {
                let fy = ((oy * 4 + sy) as f32 + 0.5) * (side as f32) / 32.0;
                let iy = fy as usize;
                for sx in 0..4 {
                    let fx = ((ox * 4 + sx) as f32 + 0.5) * (side as f32) / 32.0;
                    let ix = fx as usize;
                    if iy >= y_off && iy < y_off + h && ix >= x_off && ix < x_off + w {
                        let sr = rmin + (iy - y_off);
                        let sc = cmin + (ix - x_off);
                        sum += img[sr * 28 + sc] as u32;
                    }
                }
            }
            // Threshold mean > 0.22 * 255 (~56): 16 subsamples * 56 = 896.
            if sum > 896 {
                row_bits |= 0x80 >> ox;
            }
        }
        *packed_row = row_bits;
    }
    packed
}

/// Bit-exact integer LIF SNN inference matching the STC89C52RC firmware, returning `(digit 0..=9, spike_counts)`.
pub fn predict_int(model: &QuantizedSnn<'_>, img: &[u8; 8]) -> (u8, [u8; OUT_SIZE]) {
    let mut i1 = *model.b1;
    let mut v1 = [0i16; HID_SIZE];
    let mut v2 = [0i16; OUT_SIZE];
    let mut cnt = [0u8; OUT_SIZE];

    // 1. Precompute constant input current (accumulate W1 rows only for lit pixels).
    let mut idx = 0usize;
    for &row_val in img.iter() {
        let mut bits = row_val;
        if bits == 0 {
            idx += 8;
            continue;
        }
        for _ in 0..8 {
            if (bits & 0x80) != 0 {
                let w_row = &model.w1[idx];
                for j in 0..HID_SIZE {
                    i1[j] += w_row[j] as i16;
                }
            }
            bits <<= 1;
            idx += 1;
        }
    }

    // 2. Time-step simulation (T = 8).
    for _ in 0..TIME_STEPS {
        let mut hid_spikes = [0u8; HID_SIZE.div_ceil(8)];

        // Hidden layer LIF update.
        for j in 0..HID_SIZE {
            let mut v = v1[j];
            v = v - (v >> 2) + i1[j];
            if v < 0 {
                v = 0;
            }
            if v >= model.vth1 {
                hid_spikes[j >> 3] |= 1u8 << (j & 7);
                v = 0;
            }
            v1[j] = v;
        }

        // Output layer leak and bias.
        for k in 0..OUT_SIZE {
            let v = v2[k];
            v2[k] = v - (v >> 2) + model.b2[k];
        }

        // Event-driven W2 accumulation.
        for j in 0..HID_SIZE {
            if (hid_spikes[j >> 3] & (1u8 << (j & 7))) != 0 {
                let w_row = &model.w2[j];
                for k in 0..OUT_SIZE {
                    v2[k] += w_row[k] as i16;
                }
            }
        }

        // Output layer spike threshold and negative clamping.
        for k in 0..OUT_SIZE {
            let mut v = v2[k];
            if v < 0 {
                v = 0;
            }
            if v >= model.vth2 {
                cnt[k] += 1;
                v = 0;
            }
            v2[k] = v;
        }
    }

    // 3. Spike-count decoding with final membrane potential tie-breaking.
    let mut best = 0usize;
    for k in 1..OUT_SIZE {
        if cnt[k] > cnt[best] || (cnt[k] == cnt[best] && v2[k] > v2[best]) {
            best = k;
        }
    }

    (best as u8, cnt)
}
