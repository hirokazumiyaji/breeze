use breeze_core::quant::{
    Encoding, QuantError, SUPPORTED_BITS, pack_codes, pack_codes_into, pack_row, row_bytes,
    unpack_codes, unpack_row,
};

#[test]
fn acceptance_three_bit_codes_pack_lsb_first() {
    assert_eq!(pack_codes(3, &[0, 1, 2, 3, 4, 5, 6, 7]), [0x88, 0xc6, 0xfa]);
}

#[test]
fn all_legal_codes_round_trip_across_groups_and_word_crossings() {
    for &bits in &SUPPORTED_BITS {
        let maximum = (1_u16 << bits) - 1;
        for &columns in &[31_usize, 32, 63, 64, 65, 96] {
            let mut codes = Vec::with_capacity(columns);
            let mut value = 0_u16;
            while codes.len() < columns {
                codes.push(value as u8);
                value += 1;
                if value > maximum {
                    value = 0;
                }
            }
            let bytes = row_bytes(columns, 64, bits).expect("row bytes");
            let groups = columns.div_ceil(64);
            let code_bytes = 64 * usize::from(bits) / 8;
            let mut row = vec![0_u8; bytes];
            for group in 0..groups {
                let base = group * (4 + code_bytes);
                row[base..base + 2].copy_from_slice(&0x3c00_u16.to_le_bytes());
                row[base + 2..base + 4].copy_from_slice(&0_u16.to_le_bytes());
                let valid = (columns - group * 64).min(64);
                let mut padded = Vec::with_capacity(64);
                for slot in 0..64 {
                    padded.push(if slot < valid {
                        codes[group * 64 + slot]
                    } else {
                        0
                    });
                }
                let mut packed = [0_u8; 48];
                pack_codes_into(bits, &padded, &mut packed[..code_bytes]).expect("pack");
                row[base + 4..base + 4 + code_bytes].copy_from_slice(&packed[..code_bytes]);
            }
            let mut decoded = vec![0.0_f32; columns];
            let encoding = Encoding::Affine { bits, group: 64 };
            unpack_row(&row, columns, encoding, &mut decoded).expect("unpack row");
            for (index, code) in codes.iter().enumerate() {
                assert_eq!(decoded[index], f32::from(*code));
            }
            let mut unpacked = vec![0_u8; columns];
            let first_codes = &row[4..4 + (columns.min(64) * usize::from(bits)).div_ceil(8)];
            unpack_codes(bits, first_codes, &mut unpacked[..columns.min(64)])
                .expect("unpack codes");
            assert_eq!(unpacked[..columns.min(64)], codes[..columns.min(64)]);
        }
    }
}

#[test]
fn pack_codes_rejects_bad_width_length_and_codes() {
    let mut output = [0_u8; 4];
    assert_eq!(
        pack_codes_into(5, &[0], &mut output),
        Err(QuantError::InvalidBits)
    );
    assert_eq!(
        pack_codes_into(2, &[0, 1, 2, 4], &mut output[..1]),
        Err(QuantError::InvalidCode)
    );
    assert_eq!(
        pack_codes_into(2, &[0, 1, 2, 3], &mut output),
        Err(QuantError::InvalidLength)
    );
    assert_eq!(
        unpack_codes(3, &[0xff, 0xff], &mut [0_u8; 4]),
        Err(QuantError::NonZeroPadding)
    );
}

#[test]
fn pack_row_round_trips_groups_32_64_and_partial_rows() {
    for &bits in &[2_u8, 3, 4, 6] {
        for &group in &[32_u16, 64] {
            for &columns in &[1_usize, 17, 31, 32, 33, 63, 64, 65, 127] {
                let maximum = (1_u32 << bits) - 1;
                let mut row_values = Vec::with_capacity(columns);
                let mut code = 0_u32;
                for _ in 0..columns {
                    let value = (code as f32) / (maximum as f32);
                    row_values.push(value);
                    code += 1;
                    if code > maximum {
                        code = 0;
                    }
                }
                let encoding = Encoding::Affine { bits, group };
                let len = encoding.row_bytes(columns).expect("row bytes");
                let mut packed = vec![0_u8; len];
                pack_row(&row_values, encoding, &mut packed).expect("pack row");
                let encoding = Encoding::Affine { bits, group };
                let mut unpacked = vec![0.0_f32; columns];
                unpack_row(&packed, columns, encoding, &mut unpacked).expect("unpack row");
                let encoding = Encoding::Affine { bits, group };
                let mut repacked = vec![0_u8; len];
                pack_row(&unpacked, encoding, &mut repacked).expect("repack row");
                assert_eq!(packed, repacked);
            }
        }
    }
}

#[test]
fn packed_parity_passes_while_bf16_matrix_product_diverges() {
    let encoding = Encoding::affine2();
    let values = [0.0_f32, 0.3, 0.6, 0.9];
    let input = [1.0_f32, 2.0, 3.0, 4.0];
    let mut packed = vec![0_u8; encoding.row_bytes(values.len()).expect("bytes")];
    pack_row(&values, encoding, &mut packed).expect("pack");
    let encoding = Encoding::affine2();
    let mut decoded = vec![0.0_f32; values.len()];
    unpack_row(&packed, values.len(), encoding, &mut decoded).expect("unpack");
    let encoding = Encoding::affine2();
    let mut repacked = vec![0_u8; packed.len()];
    pack_row(&decoded, encoding, &mut repacked).expect("repack");
    assert_eq!(packed, repacked, "packed codes have the same parity");
    let mut bf16_values = Vec::with_capacity(values.len());
    for value in &values {
        bf16_values.push(breeze_core::quant::bf16_to_f32(
            breeze_core::quant::f32_to_bf16(*value),
        ));
    }
    let mut decoded_product = 0.0_f32;
    let mut bf16_product = 0.0_f32;
    for index in 0..values.len() {
        decoded_product += decoded[index] * input[index];
        bf16_product += bf16_values[index] * input[index];
    }
    assert!((decoded_product - 6.000_976_6).abs() < 1e-6);
    assert!((bf16_product - 6.0).abs() < 1e-6);
    assert!(
        ((decoded_product - bf16_product) - 0.000_976_562_5).abs() < 1e-6,
        "pinned divergence changed: decoded={decoded_product} bf16={bf16_product}"
    );
    assert_eq!(decoded[1], 0.300_048_83);
    assert_eq!(bf16_values[1], 0.300_781_25);
}
