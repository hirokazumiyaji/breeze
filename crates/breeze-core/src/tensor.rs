//! Bounded tensor shapes, checked byte ranges and source encodings.

/// Maximum tensor rank accepted by the portable metadata model.
pub const MAX_RANK: usize = 8;

/// A typed rejection of invalid tensor metadata.
#[derive(Debug, PartialEq, Eq)]
pub enum TensorError {
    /// The shape has no dimensions.
    EmptyShape,
    /// The shape has more than [`MAX_RANK`] dimensions.
    InvalidRank,
    /// A dimension is zero.
    ZeroDimension,
    /// The element count or byte length overflowed.
    DimensionOverflow,
    /// The byte range offset plus length overflowed.
    RangeOverflow,
    /// The encoding is not supported for source weights.
    InvalidEncoding,
    /// The destination buffer does not match the requested range length.
    BufferLengthMismatch,
}

impl core::fmt::Display for TensorError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyShape => formatter.write_str("tensor shape is empty"),
            Self::InvalidRank => formatter.write_str("tensor rank exceeds the supported limit"),
            Self::ZeroDimension => formatter.write_str("tensor dimension is zero"),
            Self::DimensionOverflow => formatter.write_str("tensor element count overflowed"),
            Self::RangeOverflow => formatter.write_str("byte range overflowed"),
            Self::InvalidEncoding => formatter.write_str("tensor encoding is unsupported"),
            Self::BufferLengthMismatch => {
                formatter.write_str("destination buffer length does not match the byte range")
            }
        }
    }
}

/// A validated tensor shape with a bounded rank.
#[derive(Debug, PartialEq, Eq)]
pub struct Shape {
    dims: [u64; MAX_RANK],
    rank: u8,
}

impl Shape {
    /// Build a shape from a non-empty list of positive dimensions.
    pub fn new(dims: &[u64]) -> Result<Self, TensorError> {
        if dims.is_empty() {
            return Err(TensorError::EmptyShape);
        }
        if dims.len() > MAX_RANK {
            return Err(TensorError::InvalidRank);
        }
        let mut stored = [0_u64; MAX_RANK];
        for (index, dimension) in dims.iter().enumerate() {
            if *dimension == 0 {
                return Err(TensorError::ZeroDimension);
            }
            stored[index] = *dimension;
        }
        Ok(Self {
            dims: stored,
            rank: dims.len() as u8,
        })
    }

    /// Number of dimensions.
    pub const fn rank(&self) -> usize {
        self.rank as usize
    }

    /// Borrow the dimensions in row-major order.
    pub fn dims(&self) -> &[u64] {
        &self.dims[..self.rank as usize]
    }

    /// Number of elements, checked for overflow.
    pub fn num_elements(&self) -> Result<u64, TensorError> {
        let mut total = 1_u64;
        for dimension in self.dims() {
            total = total
                .checked_mul(*dimension)
                .ok_or(TensorError::DimensionOverflow)?;
        }
        Ok(total)
    }

    /// Number of bytes when stored in the given encoding.
    pub fn byte_len(&self, encoding: &Encoding) -> Result<u64, TensorError> {
        self.num_elements()?
            .checked_mul(encoding.element_size())
            .ok_or(TensorError::DimensionOverflow)
    }
}

/// A checked byte range relative to a shard's data section.
#[derive(Debug, PartialEq, Eq)]
pub struct ByteRange {
    offset: u64,
    len: u64,
}

impl ByteRange {
    /// Build a range whose offset plus length cannot overflow.
    pub fn new(offset: u64, len: u64) -> Result<Self, TensorError> {
        offset.checked_add(len).ok_or(TensorError::RangeOverflow)?;
        Ok(Self { offset, len })
    }

    /// Start offset within the data section.
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// Length in bytes.
    pub const fn len(&self) -> u64 {
        self.len
    }

    /// End offset within the data section.
    pub const fn end(&self) -> u64 {
        self.offset + self.len
    }

    /// Whether the range contains no bytes.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether two byte ranges share any byte.
    pub const fn overlaps(&self, other: &Self) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && self.offset < other.end()
            && other.offset < self.end()
    }

    /// Whether the other range lies completely inside this range.
    pub const fn contains(&self, other: &Self) -> bool {
        other.offset >= self.offset && other.end() <= self.end()
    }
}

/// Source tensor encoding.
#[derive(Debug, PartialEq, Eq)]
pub enum Encoding {
    /// IEEE bfloat16 storage.
    Bf16,
    /// Signed 64-bit little-endian metadata integer.
    I64,
}

impl Encoding {
    /// Size of one element in bytes.
    pub const fn element_size(&self) -> u64 {
        match self {
            Self::Bf16 => 2,
            Self::I64 => 8,
        }
    }

    /// Canonical safetensors dtype spelling.
    pub const fn dtype_name(&self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::I64 => "I64",
        }
    }
}

/// A tensor descriptor with shape, encoding and source range.
#[derive(Debug, PartialEq, Eq)]
pub struct TensorSpec {
    shape: Shape,
    encoding: Encoding,
    range: ByteRange,
}

impl TensorSpec {
    /// Build a tensor descriptor after validating its byte length.
    pub fn new(shape: Shape, encoding: Encoding, range: ByteRange) -> Result<Self, TensorError> {
        if shape.byte_len(&encoding)? != range.len() {
            return Err(TensorError::BufferLengthMismatch);
        }
        Ok(Self {
            shape,
            encoding,
            range,
        })
    }

    /// Borrow the shape.
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Borrow the encoding.
    pub const fn encoding(&self) -> &Encoding {
        &self.encoding
    }

    /// Borrow the source range.
    pub const fn range(&self) -> &ByteRange {
        &self.range
    }
}
