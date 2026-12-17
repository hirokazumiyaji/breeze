//! Little-endian affine quantization and raw BF16 packing primitives.

use core::error::Error;
use core::fmt;

/// Supported affine group sizes.
pub const SUPPORTED_GROUPS: [usize; 2] = [32, 64];
/// Supported affine bit widths.
pub const SUPPORTED_BITS: [u8; 4] = [2, 3, 4, 6];

/// Errors from affine packing, unpacking and artifact encoding names.
#[derive(Debug, PartialEq, Eq)]
pub enum QuantError {
    InvalidGroup,
    InvalidBits,
    InvalidEncoding,
    InvalidLength,
    NonFiniteInput,
    NonFiniteMetadata,
    NonConstantUnderflow,
    NonZeroPadding,
    InvalidCode,
    DimensionOverflow,
}

impl fmt::Display for QuantError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidGroup => "affine group size must be 32 or 64",
            Self::InvalidBits => "affine bit width must be 2, 3, 4 or 6",
            Self::InvalidEncoding => "encoding cannot be represented as an f32 row",
            Self::InvalidLength => "buffer length does not match the row format",
            Self::NonFiniteInput => "row contains a non-finite input value",
            Self::NonFiniteMetadata => "affine scale or minimum is not finite",
            Self::NonConstantUnderflow => "non-constant group scale rounded to zero",
            Self::NonZeroPadding => "unused affine codes or constant-group codes are not zero",
            Self::InvalidCode => "affine code exceeds the bit width",
            Self::DimensionOverflow => "row byte count overflowed",
        })
    }
}

impl Error for QuantError {}

/// Artifact tensor encodings.
#[derive(Debug, PartialEq, Eq)]
pub enum Encoding {
    Bf16,
    I64,
    Affine { bits: u8, group: u16 },
}

impl Encoding {
    /// Q4 baseline: 4-bit affine groups of 64.
    pub const fn affine4() -> Self {
        Self::Affine { bits: 4, group: 64 }
    }

    /// Mixed trial: 2-bit affine groups of 64 for isolated PLE ablations.
    pub const fn affine2() -> Self {
        Self::Affine { bits: 2, group: 64 }
    }

    /// Mixed trial: 3-bit affine groups of 64 for experts and PLE.
    pub const fn affine3() -> Self {
        Self::Affine { bits: 3, group: 64 }
    }

    /// Mixed trial: 6-bit affine groups of 64 for sensitive matrices.
    pub const fn affine6() -> Self {
        Self::Affine { bits: 6, group: 64 }
    }

    /// Construct a validated affine encoding.
    pub fn affine(bits: u8, group: u16) -> Result<Self, QuantError> {
        validate_format(usize::from(group), bits)?;
        Ok(Self::Affine { bits, group })
    }

    /// Manifest encoding name, such as `bf16`, `i64` or `affine4`.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::I64 => "i64",
            Self::Affine { bits: 2, .. } => "affine2",
            Self::Affine { bits: 3, .. } => "affine3",
            Self::Affine { bits: 4, .. } => "affine4",
            Self::Affine { bits: 6, .. } => "affine6",
            Self::Affine { .. } => "affine",
        }
    }

    /// Parse a manifest encoding name and its separate group field.
    pub fn from_manifest(name: &str, group: Option<usize>) -> Result<Self, QuantError> {
        if name == "bf16" {
            if group.is_some() {
                return Err(QuantError::InvalidGroup);
            }
            return Ok(Self::Bf16);
        }
        if name == "i64" {
            if group.is_some() {
                return Err(QuantError::InvalidGroup);
            }
            return Ok(Self::I64);
        }
        let bits = match name {
            "affine2" => 2,
            "affine3" => 3,
            "affine4" => 4,
            "affine6" => 6,
            _ => return Err(QuantError::InvalidEncoding),
        };
        let Some(group) = group else {
            return Err(QuantError::InvalidGroup);
        };
        validate_format(group, bits)?;
        Ok(Self::Affine {
            bits,
            group: u16::try_from(group).map_err(|_| QuantError::InvalidGroup)?,
        })
    }

    /// Bits per affine code, or `None` for non-affine encodings.
    pub const fn bits(&self) -> Option<u8> {
        match self {
            Self::Affine { bits, .. } => Some(*bits),
            _ => None,
        }
    }

    /// Affine group size, or `None` for non-affine encodings.
    pub const fn group(&self) -> Option<usize> {
        match self {
            Self::Affine { group, .. } => Some(*group as usize),
            _ => None,
        }
    }

    /// Row stride for one logical row with `columns` values.
    pub fn row_bytes(&self, columns: usize) -> Result<usize, QuantError> {
        match self {
            Self::Bf16 => columns.checked_mul(2).ok_or(QuantError::DimensionOverflow),
            Self::I64 => columns.checked_mul(8).ok_or(QuantError::DimensionOverflow),
            Self::Affine { bits, group } => row_bytes(columns, usize::from(*group), *bits),
        }
    }
}

fn validate_format(group: usize, bits: u8) -> Result<(), QuantError> {
    if !SUPPORTED_GROUPS.contains(&group) {
        return Err(QuantError::InvalidGroup);
    }
    if !SUPPORTED_BITS.contains(&bits) {
        return Err(QuantError::InvalidBits);
    }
    Ok(())
}

/// Byte length of one row of `columns` values in affine groups.
pub fn row_bytes(columns: usize, group: usize, bits: u8) -> Result<usize, QuantError> {
    validate_format(group, bits)?;
    let code_bytes = group
        .checked_mul(usize::from(bits))
        .ok_or(QuantError::DimensionOverflow)?
        / 8;
    let group_bytes = 4_usize
        .checked_add(code_bytes)
        .ok_or(QuantError::DimensionOverflow)?;
    let groups = if columns == 0 {
        0
    } else {
        columns
            .checked_add(group - 1)
            .ok_or(QuantError::DimensionOverflow)?
            / group
    };
    groups
        .checked_mul(group_bytes)
        .ok_or(QuantError::DimensionOverflow)
}

/// Convert an f32 to an IEEE binary16 bit pattern using round-to-nearest-even.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x007F_FFFF;
    if exponent == 0xFF {
        return sign | if mantissa != 0 { 0x7E00 } else { 0x7C00 };
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1F {
        return sign | 0x7C00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let mut mant = mantissa | 0x0080_0000;
        let shift = (14 - half_exponent) as u32;
        let round_bit = 1_u32 << (shift - 1);
        let sticky_mask = round_bit - 1;
        let round = (mant & round_bit) != 0;
        let sticky = (mant & sticky_mask) != 0;
        mant >>= shift;
        if round && (sticky || (mant & 1) != 0) {
            mant += 1;
        }
        return sign | mant as u16;
    }
    let mut mant = mantissa >> 13;
    let remainder = mantissa & 0x1FFF;
    let halfway = remainder == 0x1000;
    let round_up = remainder > 0x1000 || (halfway && (mant & 1) != 0);
    if round_up {
        mant += 1;
        if mant == 0x400 {
            let exponent = half_exponent + 1;
            if exponent >= 0x1F {
                return sign | 0x7C00;
            }
            return sign | ((exponent as u16) << 10);
        }
    }
    sign | ((half_exponent as u16) << 10) | mant as u16
}

/// Convert an IEEE binary16 bit pattern to f32.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exponent = ((bits >> 10) & 0x1F) as u32;
    let mantissa = (bits & 0x03FF) as u32;
    let f32_bits = if exponent == 0 {
        if mantissa == 0 {
            sign
        } else {
            let mut mant = mantissa;
            let mut exponent = -14_i32;
            while mant & 0x0400 == 0 {
                mant <<= 1;
                exponent -= 1;
            }
            mant &= 0x03FF;
            sign | (((exponent + 127) as u32) << 23) | (mant << 13)
        }
    } else if exponent == 0x1F {
        sign | 0x7F80_0000 | (mantissa << 13)
    } else {
        sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13)
    };
    f32::from_bits(f32_bits)
}

/// Convert an f32 to bfloat16 with round-to-nearest-even.
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) & 0x8000) as u16 | 0x7fc0;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Decode bfloat16 bits to f32 (widening is exact).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn round_ties_even(value: f32, maximum: u32) -> u32 {
    let max = maximum as f32;
    if value <= 0.0 {
        return 0;
    }
    if value >= max {
        return maximum;
    }
    let truncated = value as u32;
    let fraction = value - truncated as f32;
    if fraction > 0.5 || (fraction == 0.5 && truncated & 1 != 0) {
        truncated + 1
    } else {
        truncated
    }
}

fn write_code(code: u32, bit_offset: usize, bits: u8, output: &mut [u8]) {
    for bit in 0..bits {
        if (code >> bit) & 1 != 0 {
            let position = bit_offset + usize::from(bit);
            output[position / 8] |= 1 << (position % 8);
        }
    }
}

fn read_code(input: &[u8], bit_offset: usize, bits: u8) -> u32 {
    let mut code = 0_u32;
    for bit in 0..bits {
        let position = bit_offset + usize::from(bit);
        if (input[position / 8] >> (position % 8)) & 1 != 0 {
            code |= 1_u32 << bit;
        }
    }
    code
}

/// Pack unsigned affine codes LSB-first into an output byte buffer.
///
/// The output length must equal `ceil(codes.len() * bits / 8)` and any unused
/// high bits in the final byte are left zero.
pub fn pack_codes_into(bits: u8, codes: &[u8], output: &mut [u8]) -> Result<(), QuantError> {
    if !SUPPORTED_BITS.contains(&bits) {
        return Err(QuantError::InvalidBits);
    }
    let total_bits = codes
        .len()
        .checked_mul(usize::from(bits))
        .ok_or(QuantError::DimensionOverflow)?;
    let needed = total_bits
        .checked_add(7)
        .ok_or(QuantError::DimensionOverflow)?
        / 8;
    if output.len() != needed {
        return Err(QuantError::InvalidLength);
    }
    let maximum = (1_u16 << bits) - 1;
    for code in codes {
        if u16::from(*code) > maximum {
            return Err(QuantError::InvalidCode);
        }
    }
    output.fill(0);
    for (index, code) in codes.iter().enumerate() {
        write_code(u32::from(*code), index * usize::from(bits), bits, output);
    }
    Ok(())
}

/// Pack affine codes into a caller-sized const array (acceptance helper).
///
/// Panics when `bits` is unsupported, `N` is not the packed byte length or a
/// code exceeds the bit width. Use [`pack_codes_into`] for fallible packing.
pub fn pack_codes<const N: usize>(bits: u8, codes: &[u8]) -> [u8; N] {
    let mut output = [0_u8; N];
    assert_eq!(pack_codes_into(bits, codes, &mut output), Ok(()));
    output
}

/// Unpack unsigned affine codes packed LSB-first, rejecting non-zero padding.
pub fn unpack_codes(bits: u8, input: &[u8], codes: &mut [u8]) -> Result<(), QuantError> {
    if !SUPPORTED_BITS.contains(&bits) {
        return Err(QuantError::InvalidBits);
    }
    let total_bits = codes
        .len()
        .checked_mul(usize::from(bits))
        .ok_or(QuantError::DimensionOverflow)?;
    let needed = total_bits
        .checked_add(7)
        .ok_or(QuantError::DimensionOverflow)?
        / 8;
    if input.len() != needed {
        return Err(QuantError::InvalidLength);
    }
    if total_bits % 8 != 0 {
        let used = total_bits % 8;
        if input[input.len() - 1] >> used != 0 {
            return Err(QuantError::NonZeroPadding);
        }
    }
    for (index, code) in codes.iter_mut().enumerate() {
        *code = read_code(input, index * usize::from(bits), bits) as u8;
    }
    Ok(())
}

/// Pack one f32 row into the requested artifact encoding.
pub fn pack_row(values: &[f32], encoding: Encoding, output: &mut [u8]) -> Result<(), QuantError> {
    let expected = encoding.row_bytes(values.len())?;
    if output.len() != expected {
        return Err(QuantError::InvalidLength);
    }
    match encoding {
        Encoding::Bf16 => {
            for (index, value) in values.iter().enumerate() {
                if !value.is_finite() {
                    return Err(QuantError::NonFiniteInput);
                }
                let bits = f32_to_bf16(*value);
                if !bf16_to_f32(bits).is_finite() {
                    return Err(QuantError::NonFiniteInput);
                }
                let offset = index * 2;
                output[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
            }
            Ok(())
        }
        Encoding::I64 => Err(QuantError::InvalidEncoding),
        Encoding::Affine { bits, group } => {
            let group = usize::from(group);
            validate_format(group, bits)?;
            let code_bytes = group * usize::from(bits) / 8;
            let group_bytes = 4 + code_bytes;
            let max_code = (1_u32 << bits) - 1;
            for (group_index, group_values) in values.chunks(group).enumerate() {
                let offset = group_index * group_bytes;
                let mut minimum = group_values[0];
                let mut maximum = group_values[0];
                for value in group_values {
                    if !value.is_finite() {
                        return Err(QuantError::NonFiniteInput);
                    }
                    if *value < minimum {
                        minimum = *value;
                    }
                    if *value > maximum {
                        maximum = *value;
                    }
                }
                let minimum_bits = f32_to_f16(minimum);
                let minimum_value = f16_to_f32(minimum_bits);
                if !minimum_value.is_finite() {
                    return Err(QuantError::NonFiniteMetadata);
                }
                let scale_bits = if maximum == minimum {
                    0_u16
                } else {
                    let scale_value = (maximum - minimum) / max_code as f32;
                    if !scale_value.is_finite() {
                        return Err(QuantError::NonFiniteMetadata);
                    }
                    let bits = f32_to_f16(scale_value);
                    let scale = f16_to_f32(bits);
                    if !scale.is_finite() {
                        return Err(QuantError::NonFiniteMetadata);
                    }
                    if bits & 0x7FFF == 0 {
                        return Err(QuantError::NonConstantUnderflow);
                    }
                    bits
                };
                let scale_value = f16_to_f32(scale_bits);
                if !scale_value.is_finite() {
                    return Err(QuantError::NonFiniteMetadata);
                }
                output[offset..offset + 2].copy_from_slice(&scale_bits.to_le_bytes());
                output[offset + 2..offset + 4].copy_from_slice(&minimum_bits.to_le_bytes());
                let codes = &mut output[offset + 4..offset + 4 + code_bytes];
                codes.fill(0);
                if scale_bits != 0 {
                    for (index, value) in group_values.iter().enumerate() {
                        let scaled = (*value - minimum_value) / scale_value;
                        let code = round_ties_even(scaled, max_code);
                        write_code(code, index * usize::from(bits), bits, codes);
                    }
                }
            }
            Ok(())
        }
    }
}

/// Unpack one row back to f32 using the stored f16 fields.
pub fn unpack_row(
    input: &[u8],
    columns: usize,
    encoding: Encoding,
    values: &mut [f32],
) -> Result<(), QuantError> {
    let expected = encoding.row_bytes(columns)?;
    if input.len() != expected || values.len() != columns {
        return Err(QuantError::InvalidLength);
    }
    match encoding {
        Encoding::Bf16 => {
            for (index, value) in values.iter_mut().enumerate() {
                let offset = index * 2;
                let bits = u16::from_le_bytes([input[offset], input[offset + 1]]);
                let decoded = bf16_to_f32(bits);
                if !decoded.is_finite() {
                    return Err(QuantError::NonFiniteInput);
                }
                *value = decoded;
            }
            Ok(())
        }
        Encoding::I64 => Err(QuantError::InvalidEncoding),
        Encoding::Affine { bits, group } => {
            let group = usize::from(group);
            validate_format(group, bits)?;
            let code_bytes = group * usize::from(bits) / 8;
            let group_bytes = 4 + code_bytes;
            for (group_index, group_values) in values.chunks_mut(group).enumerate() {
                let offset = group_index * group_bytes;
                let scale_bits = u16::from_le_bytes([input[offset], input[offset + 1]]);
                let minimum_bits = u16::from_le_bytes([input[offset + 2], input[offset + 3]]);
                if scale_bits & 0x8000 != 0 {
                    return Err(QuantError::NonFiniteMetadata);
                }
                let scale = f16_to_f32(scale_bits);
                let minimum = f16_to_f32(minimum_bits);
                if !scale.is_finite() || !minimum.is_finite() {
                    return Err(QuantError::NonFiniteMetadata);
                }
                let codes = &input[offset + 4..offset + 4 + code_bytes];
                for (index, value) in group_values.iter_mut().enumerate() {
                    let code = read_code(codes, index * usize::from(bits), bits);
                    if scale_bits == 0 && code != 0 {
                        return Err(QuantError::NonZeroPadding);
                    }
                    *value = minimum + scale * code as f32;
                }
                for index in group_values.len()..group {
                    let code = read_code(codes, index * usize::from(bits), bits);
                    if code != 0 {
                        return Err(QuantError::NonZeroPadding);
                    }
                }
            }
            Ok(())
        }
    }
}
