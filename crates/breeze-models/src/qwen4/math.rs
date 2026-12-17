//! Portable FP32 math used by the model reference path.

use breeze_core::quant::{bf16_to_f32, f32_to_bf16};

const LN2: f64 = core::f64::consts::LN_2;
const INV_LN2: f64 = core::f64::consts::LOG2_E;

pub fn sqrt_f64(value: f64) -> f64 {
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

fn ln_f64(value: f64) -> f64 {
    if value.is_nan() || value.is_infinite() {
        return value;
    }
    if value <= 0.0 {
        return if value == 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::NAN
        };
    }
    let mut bits = value.to_bits();
    let mut exponent = (((bits >> 52) & 0x7ff) as i32) - 1023;
    if ((bits >> 52) & 0x7ff) == 0 {
        let scaled = value * 18_014_398_509_481_984.0;
        bits = scaled.to_bits();
        exponent = ((((bits >> 52) & 0x7ff) as i32) - 1023) - 54;
    }
    let mantissa = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let y = (mantissa - 1.0) / (mantissa + 1.0);
    let y2 = y * y;
    let mut term = y;
    let mut sum = 0.0;
    for index in 0..20 {
        sum += term / (2 * index + 1) as f64;
        term *= y2;
    }
    2.0 * sum + exponent as f64 * LN2
}

fn ln1p_f64(value: f64) -> f64 {
    if value.is_nan() || value.is_infinite() || value < 0.0 {
        return ln_f64(1.0 + value);
    }
    if value > 0.5 {
        return ln_f64(1.0 + value);
    }
    let y = value / (2.0 + value);
    let y2 = y * y;
    let mut term = y;
    let mut sum = 0.0;
    for index in 0..20 {
        sum += term / (2 * index + 1) as f64;
        term *= y2;
    }
    2.0 * sum
}

pub fn softplus_f32(value: f32) -> f32 {
    if value > 0.0 {
        let z = exp_f32(-value);
        let log = ln1p_f64(z as f64) as f32;
        value + log
    } else {
        let z = exp_f32(value);
        ln1p_f64(z as f64) as f32
    }
}

pub fn linear_bf16(weight: &[f32], output: &mut [f32], input: &[f32]) {
    let in_features = input.len();
    for (out_index, output_value) in output.iter_mut().enumerate() {
        let mut total = 0.0_f32;
        let base = out_index * in_features;
        for (in_index, input_value) in input.iter().enumerate() {
            total += weight[base + in_index] * input_value;
        }
        *output_value = bf16_round(total);
    }
}

pub fn pow_f64(base: f64, exponent: f64) -> f64 {
    exp_f64(exponent * ln_f64(base))
}

fn sin_cos_reduced(value: f64) -> (f64, f64) {
    let square = value * value;
    let mut sine = value;
    let mut sine_term = value;
    let mut cosine = 1.0;
    let mut cosine_term = 1.0;
    for index in 1..=10 {
        sine_term *= -square / ((2 * index) as f64 * (2 * index + 1) as f64);
        sine += sine_term;
        cosine_term *= -square / ((2 * index - 1) as f64 * (2 * index) as f64);
        cosine += cosine_term;
    }
    (sine, cosine)
}

fn sin_cos_f64(value: f64) -> (f64, f64) {
    if !value.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let half_pi = core::f64::consts::FRAC_PI_2;
    let two_pi = core::f64::consts::PI * 2.0;
    let mut reduced = value % two_pi;
    if reduced > core::f64::consts::PI {
        reduced -= two_pi;
    } else if reduced < -core::f64::consts::PI {
        reduced += two_pi;
    }
    let quadrant = if reduced >= 0.0 {
        (reduced / half_pi + 0.5) as i64
    } else {
        (reduced / half_pi - 0.5) as i64
    };
    let remainder = reduced - quadrant as f64 * half_pi;
    let (sine, cosine) = sin_cos_reduced(remainder);
    match quadrant.rem_euclid(4) {
        0 => (sine, cosine),
        1 => (cosine, -sine),
        2 => (-sine, -cosine),
        _ => (-cosine, sine),
    }
}

pub fn sin_f32(value: f32) -> f32 {
    sin_cos_f64(f64::from(value)).0 as f32
}

pub fn cos_f32(value: f32) -> f32 {
    sin_cos_f64(f64::from(value)).1 as f32
}
