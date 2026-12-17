use core::clone::Clone;

pub fn duplicate<T: Clone>(value: &T) -> T {
    Clone::clone(value)
}
