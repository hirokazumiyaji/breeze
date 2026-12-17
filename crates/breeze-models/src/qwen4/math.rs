//! Portable FP32 math used by the model reference path.

use breeze_core::quant::{bf16_to_f32, f32_to_bf16};

const LN2: f64 = core::f64::consts::LN_2;
const INV_LN2: f64 = core::f64::consts::LOG2_E;

fn sqrt_f64(value: f64) -> f64 {
    if value.is_nan() || value.is_infinite() {
        return value;
    }
    if value <= 0.0 {
        return 0.0;
    }
    let mut guess = f64::from_bits((value.to_bits() >> 1) + 0x1ff7_0000_0000_0000);
    for _ in 0..6 {
        guess = 0.5 * (guess + value / guess);
    }
    guess
}

fn exp_f64(value: f64) -> f64 {
    if value.is_nan() {
        return value;
    }
    if value > 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if value < -745.133_219_101_941_1 {
        return 0.0;
    }
    let scaled = value * INV_LN2;
    let exponent = if scaled >= 0.0 {
        (scaled + 0.5) as i64
    } else {
        (scaled - 0.5) as i64
    };
    let reduced = value - exponent as f64 * LN2;
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    for divisor in 1..=14 {
        term *= reduced / divisor as f64;
        sum += term;
    }
    if exponent > 1023 {
        return f64::INFINITY;
    }
    if exponent < -1074 {
        return 0.0;
    }
    let scale = if exponent >= -1022 {
        f64::from_bits(((exponent + 1023) as u64) << 52)
    } else {
        f64::from_bits(1_u64 << ((exponent + 1074) as u32))
    };
    sum * scale
}

pub fn sqrt_f32(value: f32) -> f32 {
    if value <= 0.0 {
        return 0.0;
    }
    sqrt_f64(f64::from(value)) as f32
}

pub fn exp_f32(value: f32) -> f32 {
    exp_f64(f64::from(value)) as f32
}

pub fn sigmoid_f32(value: f32) -> f32 {
    if value >= 0.0 {
        let z = exp_f32(-value);
        1.0 / (1.0 + z)
    } else {
        let z = exp_f32(value);
        z / (1.0 + z)
    }
}

pub fn silu_f32(value: f32) -> f32 {
    value * sigmoid_f32(value)
}

pub fn bf16_round(value: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(value))
}
