use std::sync::Arc;

pub fn share(value: &Arc<String>) -> Arc<String> {
    Arc::clone(value)
}
