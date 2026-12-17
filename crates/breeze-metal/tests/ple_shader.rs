#![forbid(unsafe_code)]

#[cfg(target_os = "macos")]
#[test]
fn embedded_ple_shader_validates_on_metal() {
    let _device = breeze_metal::Device::open().expect("device with PLE pipeline");
}

#[cfg(not(target_os = "macos"))]
#[test]
fn ple_shader_requires_macos_for_validation() {
    assert_eq!(
        breeze_metal::Device::open().err(),
        Some(breeze_metal::MetalError::UnsupportedPlatform)
    );
}
