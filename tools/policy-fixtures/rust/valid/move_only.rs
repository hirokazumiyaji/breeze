pub struct MoveOnly {
    value: u32,
}

impl MoveOnly {
    pub fn new(value: u32) -> Self {
        Self { value }
    }

    pub fn into_value(self) -> u32 {
        self.value
    }
}

pub fn consume(value: MoveOnly) -> u32 {
    value.into_value()
}
