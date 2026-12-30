//! Decoding of picture files.

use std::io::Cursor;

use zune_jpeg::JpegDecoder;
use zune_png::PngDecoder;
use zune_png::zune_core::colorspace::ColorSpace;
use zune_png::zune_core::options::DecoderOptions;

/// Like in the Claude API. More would take gigabytes of memory.
const LONGEST_SIDE: usize = 8000;

/// Returns the width, the height and the RGB values, or why there are none.
pub(super) fn decode(file: &[u8]) -> Result<([usize; 2], Vec<u8>), &'static str> {
    let options = DecoderOptions::new_safe()
        .set_strict_mode(true)
        .set_max_width(LONGEST_SIDE)
        .set_max_height(LONGEST_SIDE);
    let decoded = if file.starts_with(b"\x89PNG") {
        png(file, options)
    } else if file.starts_with(b"\xff\xd8\xff") {
        jpeg(file, options)
    } else {
        return Err("it is neither PNG nor JPEG");
    };
    decoded.ok_or("it is broken or has more than 8000 pixels on a side")
}

fn png(file: &[u8], options: DecoderOptions) -> Option<([usize; 2], Vec<u8>)> {
    // The decoder fills up a file that ends early with black.
    if !file.windows(8).rev().any(|end| end == b"IEND\xaeB`\x82") {
        return None;
    }
    let options = options
        .png_set_strip_to_8bit(true)
        .png_set_add_alpha_channel(true);
    let mut decoder = PngDecoder::new_with_options(Cursor::new(file), options);
    let pixels = decoder.decode_raw().ok()?;
    let (width, height) = decoder.dimensions()?;
    let channels = decoder.colorspace()?.num_components();
    // Black letters on a transparent ground would get lost without a white one.
    let rgb = pixels.chunks_exact(channels).flat_map(|pixel| {
        let (alpha, color) = pixel.split_last().expect("there is an alpha channel");
        [0, 1, 2].map(|i| {
            let shade = u32::from(255 - color[i % color.len()]) * u32::from(*alpha);
            255 - ((shade + 127) / 255) as u8
        })
    });
    Some(([width, height], rgb.collect()))
}

fn jpeg(file: &[u8], options: DecoderOptions) -> Option<([usize; 2], Vec<u8>)> {
    let options = options.jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(Cursor::new(file), options);
    let rgb = decoder.decode().ok()?;
    let info = decoder.info()?;
    Some(([info.width.into(), info.height.into()], rgb))
}
