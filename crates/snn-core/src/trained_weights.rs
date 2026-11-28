use crate::{QuantizedSnn, HID_SIZE, IN_SIZE, OUT_SIZE};

pub static W1: [[i8; HID_SIZE]; IN_SIZE] = [[0; HID_SIZE]; IN_SIZE];
pub static B1: [i16; HID_SIZE] = [0; HID_SIZE];
pub const VTH1: i16 = 1000;

pub static W2: [[i8; OUT_SIZE]; HID_SIZE] = [[0; OUT_SIZE]; HID_SIZE];
pub static B2: [i16; OUT_SIZE] = [0; OUT_SIZE];
pub const VTH2: i16 = 1000;

pub static DEFAULT_MODEL: QuantizedSnn<'static> = QuantizedSnn {
    w1: &W1,
    b1: &B1,
    vth1: VTH1,
    w2: &W2,
    b2: &B2,
    vth2: VTH2,
};
