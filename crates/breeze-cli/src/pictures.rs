//! Pictures that Muse reads between the words of a prompt.

use std::f64::consts::PI;

use crate::convert::Sha256;

#[cfg(feature = "serve")]
mod files;

/// Only `serve` takes pictures, so other builds do without the decoders.
#[cfg(not(feature = "serve"))]
mod files {
    pub(super) fn decode(_: &[u8]) -> Result<([usize; 2], Vec<u8>), &'static str> {
        Err("this build has no decoders")
    }
}

/// How many pixels a token covers across and down.
const PIXELS: usize = 28;

/// A compromise: every 500 tokens take about three seconds, but the fewer there are, the more
/// small letters on a screen are misread.
const MOST_TOKENS: usize = 2048;

/// No word has a number from here on.
pub(crate) const FIRST_NUMBER: u32 = 1 << 31;

/// Where the pictures of a text begin. Between two of them there are always words.
pub(crate) fn places(text: &[u32]) -> impl Iterator<Item = usize> {
    let pairs = text.windows(2).enumerate();
    let starts = pairs.filter(|(_, ids)| ids[0] < FIRST_NUMBER && ids[1] >= FIRST_NUMBER);
    starts.map(|(index, _)| index + 1)
}

/// A picture in a file that can be decoded.
pub struct Picture {
    file: Vec<u8>,
    grid: [usize; 2],
    numbers: Vec<u32>,
}

impl Picture {
    /// Returns why a file cannot be used.
    pub fn read(file: Vec<u8>) -> Result<Self, &'static str> {
        let (sides, _) = files::decode(&file)?;
        let grid = grid(sides);
        let mut hasher = Sha256::new();
        hasher.update(&file);
        let digest = hasher.finalize();
        let words = digest.as_chunks::<4>().0.iter();
        let numbers = words.map(|word| FIRST_NUMBER | u32::from_le_bytes(*word));
        let numbers = numbers.cycle().take(grid[0] * grid[1]).collect();
        Ok(Self {
            file,
            grid,
            numbers,
        })
    }

    /// How many tokens it takes across and down.
    pub fn grid(&self) -> [usize; 2] {
        self.grid
    }

    /// What stands for its tokens in a text. The KV cache tells pictures apart by them.
    pub fn numbers(&self) -> &[u32] {
        &self.numbers
    }

    /// The RGB values of the pixels that its tokens cover.
    pub fn pixels(&self) -> Vec<u8> {
        let (sides, rgb) = files::decode(&self.file).expect("the file was decoded before");
        resize(&rgb, sides, self.grid.map(|tokens| tokens * PIXELS))
    }
}

/// The grid whose sides have the ratio closest to that of the picture, like in the reference.
fn grid(sides: [usize; 2]) -> [usize; 2] {
    let [width, height] = sides.map(|side| side as f64);
    let [mut columns, mut rows] = [width, height].map(|side| side / PIXELS as f64);
    if columns * rows > MOST_TOKENS as f64 {
        let ratio = columns / rows;
        rows = (MOST_TOKENS as f64 / ratio).sqrt();
        columns = rows * ratio;
    }
    let near = |side: f64| [side.floor() as usize, side.ceil() as usize];
    let grids = near(rows).map(|rows| near(columns).map(|columns| [columns, rows]));
    let distance =
        |[columns, rows]: [usize; 2]| (rows as f64 / columns as f64 - height / width).abs();
    let tokens = |[columns, rows]: [usize; 2]| columns * rows;
    let possible = grids.into_iter().flatten();
    let possible = possible.filter(|grid| (1..=MOST_TOKENS).contains(&tokens(*grid)));
    let closest = possible.min_by(|a, b| {
        let order = distance(*a).total_cmp(&distance(*b));
        order.then(tokens(*b).cmp(&tokens(*a)))
    });
    closest.expect("a side alone never needs all tokens")
}

/// Scales like the Lanczos filter of Pillow, which the reference uses. The result is the same
/// down to the last bit.
fn resize(rgb: &[u8], [width, height]: [usize; 2], [columns, rows]: [usize; 2]) -> Vec<u8> {
    let half = 1 << (FRACTION - 1);
    let byte = |sum: i32| (sum >> FRACTION).clamp(0, 255) as u8;
    let across = filter(width, columns);
    let mut lines = Vec::with_capacity(columns * height * 3);
    for line in rgb.chunks_exact(width * 3) {
        for (first, weights) in &across {
            let mut sums = [half; 3];
            let pixels = line[first * 3..].as_chunks::<3>().0;
            for (pixel, weight) in pixels.iter().zip(weights) {
                for (sum, value) in sums.iter_mut().zip(pixel) {
                    *sum += i32::from(*value) * weight;
                }
            }
            lines.extend(sums.map(byte));
        }
    }
    let line_size = columns * 3;
    let mut pixels = Vec::with_capacity(line_size * rows);
    for (first, weights) in filter(height, rows) {
        let mut sums = vec![half; line_size];
        let lines = lines[first * line_size..].chunks_exact(line_size);
        for (line, weight) in lines.zip(weights) {
            for (sum, value) in sums.iter_mut().zip(line) {
                *sum += i32::from(*value) * weight;
            }
        }
        pixels.extend(sums.into_iter().map(byte));
    }
    pixels
}

/// How many bits of a weight are behind the point.
const FRACTION: u32 = 22;

/// For each of the `to` new pixels in a line of `from`, the first old one that it depends on
/// and the weights from there on.
fn filter(from: usize, to: usize) -> Vec<(usize, Vec<i32>)> {
    let sinc = |x: f64| {
        if x == 0.0 {
            1.0
        } else {
            (x * PI).sin() / (x * PI)
        }
    };
    let scale = from as f64 / to as f64;
    let stretch = scale.max(1.0);
    let reach = 3.0 * stretch;
    let pixel = |x: usize| {
        let center = (x as f64 + 0.5) * scale;
        let first = (center - reach + 0.5).max(0.0) as usize;
        let end = ((center + reach + 0.5) as usize).min(from);
        let weight = |i: usize| {
            let x = (i as f64 - center + 0.5) / stretch;
            sinc(x) * sinc(x / 3.0)
        };
        let weights = Vec::from_iter((first..end).map(weight));
        let unit = f64::from(1 << FRACTION);
        let total: f64 = weights.iter().sum();
        let weights = weights
            .iter()
            .map(|weight| (weight / total * unit).round() as i32);
        (first, weights.collect())
    };
    (0..to).map(pixel).collect()
}

#[cfg(all(test, feature = "serve"))]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        let root = env!("CARGO_MANIFEST_DIR");
        std::fs::read(format!("{root}/../../fixtures/pictures/{name}")).unwrap()
    }

    #[test]
    fn pictures_look_like_in_pillow() {
        for (name, grid) in [
            ("tall.png", [1, 2]),
            ("wide.jpg", [2, 1]),
            ("clear.png", [1, 1]),
        ] {
            let picture = Picture::read(fixture(name)).unwrap();
            assert_eq!(picture.grid(), grid);
            assert!(
                picture.pixels() == fixture(&format!("{name}.rgb")),
                "{name}"
            );
        }
    }

    #[test]
    fn numbers_tell_pictures_apart() {
        let numbers = |name| Vec::from(Picture::read(fixture(name)).unwrap().numbers());
        let [tall, clear] = ["tall.png", "clear.png"].map(numbers);
        assert_eq!(numbers("tall.png"), tall);
        assert_ne!(clear[0], tall[0]);
        let text = [&[1, 2], &tall[..], &[3], &clear, &[4]].concat();
        assert_eq!(Vec::from_iter(places(&text)), [2, 5]);
    }

    /// The expected values come from the preprocessor of llama.cpp with the same limit.
    #[test]
    fn the_grid_keeps_the_ratio_of_the_sides() {
        for (size, expected) in [
            ([1, 1], [1, 1]),
            ([40, 30], [2, 2]),
            ([640, 488], [22, 17]),
            ([1280, 720], [46, 26]),
            ([2000, 1250], [57, 35]),
            ([1250, 2000], [35, 57]),
            ([8000, 8000], [45, 45]),
            ([8000, 1], [286, 1]),
        ] {
            assert_eq!(grid(size), expected, "{size:?}");
        }
    }

    #[test]
    fn files_that_cannot_be_used_are_refused() {
        let refusal = |file: &[u8]| Picture::read(Vec::from(file)).err();
        for file in [&b""[..], b"GIF89a", b"<svg></svg>"] {
            assert_eq!(refusal(file), Some("it is neither PNG nor JPEG"));
        }
        let broken = Some("it is broken or has more than 8000 pixels on a side");
        for name in ["tall.png", "wide.jpg", "clear.png"] {
            let file = fixture(name);
            for end in [8, 60, file.len() / 2, file.len() - 1] {
                assert_eq!(refusal(&file[..end]), broken, "{end} bytes of {name}");
            }
        }
        assert_eq!(refusal(&fixture("long.png")), broken);
    }
}
