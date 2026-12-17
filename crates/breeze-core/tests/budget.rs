use breeze_core::budget::{
    Bytes, Chip, ComponentKind, FailureKind, Hardware, Options, Profile, Requirements,
    SharedViewError, plan,
};

fn hardware(ram: Bytes, chip: Chip, gpu_cores: Option<u16>) -> Hardware {
    Hardware {
        physical_ram: ram,
        chip,
        gpu_cores,
        unified_memory: true,
        metal_device: true,
        working_set_limit: None,
        max_buffer_bytes: None,
        max_binding_bytes: None,
    }
}

fn m2() -> Hardware {
    hardware(Bytes::gib(32), Chip::M2Pro, Some(19))
}

fn m3() -> Hardware {
    hardware(Bytes::gib(48), Chip::M3Max, Some(40))
}

fn weight_only(weight: Bytes) -> Requirements {
    let mut requirements = Requirements::new();
    requirements.weight_windows = weight;
    requirements
}

fn fits_cap(cap: Bytes) -> Bytes {
    cap.checked_sub(Bytes::mib(512))
        .expect("cap above headroom")
}

fn assert_cap_boundary(hardware: &Hardware, options: &Options, cap_gib: u64) {
    let exact_cap = Bytes::gib(cap_gib);
    let exact_weight = exact_cap
        .checked_sub(Bytes::mib(512))
        .expect("cap above headroom");
    let exact = weight_only(Bytes::new(exact_weight.as_u64()));
    let result = plan(hardware, &exact, options).expect("exact cap");
    assert_eq!(result.cap, Bytes::gib(cap_gib));
    assert_eq!(result.planned_peak, Bytes::gib(cap_gib));
    let over_weight = Bytes::gib(cap_gib)
        .checked_sub(Bytes::mib(512))
        .expect("cap above headroom")
        .checked_add(Bytes::new(1))
        .expect("within u64");
    let over = weight_only(over_weight);
    let error = plan(hardware, &over, options).expect_err("one byte over cap");
    assert_eq!(error.kind, FailureKind::CapExceeded);
    assert_eq!(
        error.requested,
        Some(Bytes::new(Bytes::gib(cap_gib).as_u64() + 1))
    );
    assert_eq!(error.limit, Some(Bytes::gib(cap_gib)));
}

fn property_cases() -> usize {
    let scheduled = std::env::var("GITHUB_EVENT_NAME").is_ok_and(|event| event == "schedule");
    let minimum = if scheduled { 4096 } else { 256 };
    std::env::var("BREEZE_PROPERTY_CASES")
        .ok()
        .map(|value| value.parse::<usize>().expect("property case count"))
        .unwrap_or(minimum)
        .max(minimum)
}

#[test]
fn accepts_default_profile_caps_and_exact_boundaries() {
    let needs = weight_only(fits_cap(Bytes::gib(18)));
    assert_eq!(
        plan(&m2(), &needs, &Options::default())
            .expect("m2 default plan")
            .cap,
        Bytes::gib(18)
    );
    assert_eq!(
        plan(&m3(), &needs, &Options::default())
            .expect("m3 default plan")
            .cap,
        Bytes::gib(28)
    );

    let m2_max_requests = Options {
        profile: None,
        cap: Some(Bytes::gib(20)),
        measured_empty_process_peak: None,
    };
    let result = plan(&m2(), &needs, &m2_max_requests).expect("m2 max cap");
    assert_eq!(result.cap, Bytes::gib(20));
    assert_eq!(result.profile, Profile::EcoStream);
    assert!(result.qualified);

    let m3_max_requests = Options {
        profile: None,
        cap: Some(Bytes::gib(32)),
        measured_empty_process_peak: None,
    };
    let result = plan(&m3(), &needs, &m3_max_requests).expect("m3 max cap");
    assert_eq!(result.cap, Bytes::gib(32));
    assert_eq!(result.profile, Profile::BalancedFast);

    let over_m2 = Options {
        profile: None,
        cap: Some(Bytes::new(Bytes::gib(20).as_u64() + 1)),
        measured_empty_process_peak: None,
    };
    let error = plan(&m2(), &needs, &over_m2).expect_err("m2 above max");
    assert_eq!(error.kind, FailureKind::CapAboveProfileMaximum);
    assert_eq!(error.limit, Some(Bytes::gib(20)));

    let over_m3 = Options {
        profile: None,
        cap: Some(Bytes::new(Bytes::gib(32).as_u64() + 1)),
        measured_empty_process_peak: None,
    };
    let error = plan(&m3(), &needs, &over_m3).expect_err("m3 above max");
    assert_eq!(error.kind, FailureKind::CapAboveProfileMaximum);
    assert_eq!(error.limit, Some(Bytes::gib(32)));

    let exact = weight_only(fits_cap(Bytes::gib(18)));
    assert_eq!(
        plan(&m2(), &exact, &Options::default())
            .expect("exact cap")
            .planned_peak,
        Bytes::gib(18)
    );
    let one_over = weight_only(
        fits_cap(Bytes::gib(18))
            .checked_add(Bytes::new(1))
            .expect("within u64"),
    );
    let error = plan(&m2(), &one_over, &Options::default()).expect_err("one byte over cap");
    assert_eq!(error.kind, FailureKind::CapExceeded);
    assert_eq!(
        error.requested,
        Some(Bytes::gib(18).checked_add(Bytes::new(1)).expect("u64"))
    );
    assert_eq!(error.limit, Some(Bytes::gib(18)));
    assert_eq!(error.component, Some(ComponentKind::PlannedPeak));
    assert_eq!(
        error.components.weight_windows,
        fits_cap(Bytes::gib(18))
            .checked_add(Bytes::new(1))
            .expect("u64")
    );
    assert_eq!(error.components.process_headroom, Bytes::mib(512));

    assert_cap_boundary(&m2(), &Options::default(), 18);
    let m2_max = Options {
        profile: None,
        cap: Some(Bytes::gib(20)),
        measured_empty_process_peak: None,
    };
    assert_cap_boundary(&m2(), &m2_max, 20);
    assert_cap_boundary(&m3(), &Options::default(), 28);
    let m3_max = Options {
        profile: None,
        cap: Some(Bytes::gib(32)),
        measured_empty_process_peak: None,
    };
    assert_cap_boundary(&m3(), &m3_max, 32);
}

#[test]
fn requires_explicit_profile_and_cap_for_unqualified_hardware() {
    let needs = weight_only(Bytes::gib(1));
    let m3_unknown_cores = hardware(Bytes::gib(48), Chip::M3Max, None);
    let error = plan(&m3_unknown_cores, &needs, &Options::default())
        .expect_err("unknown cores needs explicit profile");
    assert_eq!(error.kind, FailureKind::MissingExplicitProfile);

    let explicit = Options {
        profile: Some(Profile::BalancedFast),
        cap: Some(Bytes::gib(28)),
        measured_empty_process_peak: None,
    };
    let result = plan(&m3_unknown_cores, &needs, &explicit).expect("unqualified explicit plan");
    assert!(!result.qualified);
    assert_eq!(result.gpu_cores, None);
    assert_eq!(result.cap, Bytes::gib(28));

    let other = hardware(Bytes::gib(30), Chip::Other, Some(10));
    let missing_cap = Options {
        profile: Some(Profile::EcoStream),
        cap: None,
        measured_empty_process_peak: None,
    };
    let error = plan(&other, &needs, &missing_cap).expect_err("needs cap");
    assert_eq!(error.kind, FailureKind::MissingExplicitCap);
    let over_reserve = Options {
        profile: Some(Profile::EcoStream),
        cap: Some(Bytes::gib(19)),
        measured_empty_process_peak: None,
    };
    let error = plan(&other, &needs, &over_reserve).expect_err("over reserve");
    assert_eq!(error.kind, FailureKind::CapAbovePhysicalReserve);
    assert_eq!(error.limit, Some(Bytes::gib(18)));

    let mismatch = Options {
        profile: Some(Profile::BalancedFast),
        cap: Some(Bytes::gib(18)),
        measured_empty_process_peak: None,
    };
    let error = plan(&m2(), &needs, &mismatch).expect_err("profile mismatch");
    assert_eq!(error.kind, FailureKind::ProfileMismatch);

    let tiny_ram = hardware(Bytes::gib(8), Chip::Other, Some(10));
    let tiny_options = Options {
        profile: Some(Profile::EcoStream),
        cap: Some(Bytes::gib(1)),
        measured_empty_process_peak: None,
    };
    let error = plan(&tiny_ram, &needs, &tiny_options).expect_err("reserve exceeds RAM");
    assert_eq!(error.kind, FailureKind::ReserveExceedsPhysicalRam);
    assert_eq!(error.requested, Some(Bytes::gib(12)));
    assert_eq!(error.limit, Some(Bytes::gib(8)));

    let mut no_unified = m2();
    no_unified.unified_memory = false;
    let error = plan(&no_unified, &needs, &Options::default()).expect_err("missing unified memory");
    assert_eq!(error.kind, FailureKind::MissingUnifiedMemory);
    assert_eq!(error.components.process_headroom, Bytes::mib(512));
    let mut no_metal = m2();
    no_metal.metal_device = false;
    let error = plan(&no_metal, &needs, &Options::default()).expect_err("missing Metal device");
    assert_eq!(error.kind, FailureKind::MissingMetalDevice);

    let m2_unknown_cores = hardware(Bytes::gib(32), Chip::M2Pro, None);
    let result = plan(&m2_unknown_cores, &needs, &Options::default())
        .expect("M2 Pro profile does not depend on core count");
    assert!(result.qualified);
    assert_eq!(result.gpu_cores, None);
}

#[test]
fn counts_shared_views_once_and_reports_raw_components() {
    let mut needs = Requirements::new();
    needs.weight_windows = Bytes::gib(4);
    needs.active_state = Bytes::gib(2);
    needs
        .share_allocation(ComponentKind::WeightWindows, ComponentKind::ActiveState)
        .expect("shared view");
    let result = plan(&m2(), &needs, &Options::default()).expect("shared plan");
    assert_eq!(result.components.weight_windows, Bytes::gib(4));
    assert_eq!(result.components.active_state, Bytes::gib(2));
    assert_eq!(result.shared_savings, Bytes::gib(2));
    assert_eq!(
        result.planned_peak,
        Bytes::gib(4).checked_add(Bytes::mib(512)).expect("peak")
    );
    assert_eq!(result.gpu_subtotal, Bytes::gib(4));

    let mut invalid = Requirements::new();
    assert_eq!(
        invalid.share_allocation(ComponentKind::WeightWindows, ComponentKind::PlannedPeak),
        Err(SharedViewError::Invalid)
    );
    invalid
        .share_allocation(ComponentKind::WeightWindows, ComponentKind::ActiveState)
        .expect("valid pair");
    assert_eq!(
        invalid.share_allocation(ComponentKind::ActiveState, ComponentKind::PleWindows),
        Err(SharedViewError::Duplicate)
    );
    invalid
        .share_allocation(ComponentKind::PleWindows, ComponentKind::ScratchArena)
        .expect("second pair");
    invalid
        .share_allocation(ComponentKind::TransferSlots, ComponentKind::DraftSlots)
        .expect("third pair");
    invalid
        .share_allocation(ComponentKind::CachePool, ComponentKind::HostBuffers)
        .expect("fourth pair");
    assert_eq!(
        invalid.share_allocation(ComponentKind::SpeculativeCopies, ComponentKind::CachePool),
        Err(SharedViewError::Duplicate)
    );
}

#[test]
fn counts_cross_host_gpu_staging_view_once_for_peak() {
    let mut needs = Requirements::new();
    needs.transfer_slots = Bytes::gib(2);
    needs.host_buffers = Bytes::gib(2);
    needs
        .share_allocation(ComponentKind::TransferSlots, ComponentKind::HostBuffers)
        .expect("shared staging view");
    let result = plan(&m2(), &needs, &Options::default()).expect("shared staging plan");
    assert_eq!(result.shared_savings, Bytes::gib(2));
    assert_eq!(
        result.planned_peak,
        Bytes::gib(2).checked_add(Bytes::mib(512)).expect("peak")
    );
    assert_eq!(result.gpu_subtotal, Bytes::gib(2));
}

#[test]
fn includes_staging_snapshots_draft_headroom_and_device_limits() {
    let mut needs = Requirements::new();
    needs.weight_windows = Bytes::gib(4);
    needs.ple_windows = Bytes::gib(1);
    needs.scratch_arena = Bytes::mib(256);
    needs.transfer_slots = Bytes::gib(1);
    needs.active_state = Bytes::mib(512);
    needs.draft_slots = Bytes::gib(1);
    needs.speculative_copies = Bytes::mib(512);
    needs.cache_pool = Bytes::gib(2);
    needs.host_buffers = Bytes::gib(1);
    let measured = Options {
        profile: None,
        cap: None,
        measured_empty_process_peak: Some(Bytes::gib(1)),
    };
    let result = plan(&m2(), &needs, &measured).expect("full component plan");
    assert_eq!(result.components.transfer_slots, Bytes::gib(1));
    assert_eq!(result.components.draft_slots, Bytes::gib(1));
    assert_eq!(result.components.cache_pool, Bytes::gib(2));
    assert_eq!(result.components.process_headroom, Bytes::mib(1280));
    let expected_peak = Bytes::gib(4)
        .checked_add(Bytes::gib(1))
        .expect("sum")
        .checked_add(Bytes::mib(256))
        .expect("sum")
        .checked_add(Bytes::gib(1))
        .expect("sum")
        .checked_add(Bytes::mib(512))
        .expect("sum")
        .checked_add(Bytes::gib(1))
        .expect("sum")
        .checked_add(Bytes::mib(512))
        .expect("sum")
        .checked_add(Bytes::gib(2))
        .expect("sum")
        .checked_add(Bytes::gib(1))
        .expect("sum")
        .checked_add(Bytes::mib(1280))
        .expect("sum");
    assert_eq!(result.planned_peak, expected_peak);
    let expected_gpu = Bytes::gib(4)
        .checked_add(Bytes::gib(1))
        .expect("sum")
        .checked_add(Bytes::mib(256))
        .expect("sum")
        .checked_add(Bytes::gib(1))
        .expect("sum")
        .checked_add(Bytes::mib(512))
        .expect("sum")
        .checked_add(Bytes::gib(1))
        .expect("sum")
        .checked_add(Bytes::mib(512))
        .expect("sum")
        .checked_add(Bytes::gib(2))
        .expect("sum");
    assert_eq!(result.gpu_subtotal, expected_gpu);

    needs.largest_buffer = Bytes::gib(2);
    needs.largest_binding = Bytes::gib(1);
    let mut limited = m2();
    limited.max_buffer_bytes = Some(Bytes::gib(1));
    let error = plan(&limited, &needs, &Options::default()).expect_err("buffer limit");
    assert_eq!(error.kind, FailureKind::BufferLimitExceeded);
    assert_eq!(error.requested, Some(Bytes::gib(2)));
    assert_eq!(error.limit, Some(Bytes::gib(1)));
    let mut limited = m2();
    limited.max_binding_bytes = Some(Bytes::mib(512));
    let error = plan(&limited, &needs, &Options::default()).expect_err("binding limit");
    assert_eq!(error.kind, FailureKind::BindingLimitExceeded);
    assert_eq!(error.requested, Some(Bytes::gib(1)));
    assert_eq!(error.limit, Some(Bytes::mib(512)));

    let mut working_set = m2();
    working_set.working_set_limit = Some(Bytes::gib(10));
    let gpu_needs = weight_only(Bytes::gib(11));
    let error = plan(&working_set, &gpu_needs, &Options::default()).expect_err("GPU device limit");
    assert_eq!(error.kind, FailureKind::GpuDeviceLimitExceeded);
    assert_eq!(error.requested, Some(Bytes::gib(11)));
    assert_eq!(error.limit, Some(Bytes::gib(10)));
    working_set.working_set_limit = Some(Bytes::gib(12));
    let result =
        plan(&working_set, &gpu_needs, &Options::default()).expect("working set within limit");
    assert_eq!(result.working_set_limit, Some(Bytes::gib(12)));
    assert_eq!(result.gpu_budget, Bytes::gib(12));
    assert_eq!(result.gpu_subtotal, Bytes::gib(11));

    let mut no_limit = m2();
    no_limit.working_set_limit = Some(Bytes::gib(12));
    let capped = Options {
        profile: None,
        cap: Some(Bytes::gib(10)),
        measured_empty_process_peak: None,
    };
    let error = plan(&no_limit, &weight_only(Bytes::gib(10)), &capped)
        .expect_err("planned peak still capped");
    assert_eq!(error.kind, FailureKind::CapExceeded);
}

#[test]
fn reports_overflow_without_panicking() {
    let mut huge = Requirements::new();
    huge.weight_windows = Bytes::new(u64::MAX);
    huge.ple_windows = Bytes::new(1);
    let error = plan(&m2(), &huge, &Options::default()).expect_err("component overflow");
    assert_eq!(error.kind, FailureKind::Overflow);
    assert_eq!(error.component, Some(ComponentKind::PlannedPeak));
    assert_eq!(error.components.weight_windows, Bytes::new(u64::MAX));
    assert_eq!(error.components.ple_windows, Bytes::new(1));
    assert_eq!(error.components.process_headroom, Bytes::mib(512));

    let measured = Options {
        profile: None,
        cap: None,
        measured_empty_process_peak: Some(Bytes::new(u64::MAX)),
    };
    let error = plan(&m2(), &Requirements::new(), &measured).expect_err("headroom overflow");
    assert_eq!(error.kind, FailureKind::Overflow);
    assert_eq!(error.component, Some(ComponentKind::ProcessHeadroom));
    assert_eq!(error.components.weight_windows, Bytes::ZERO);

    let value = Bytes::gib(4);
    assert_eq!(value.checked_add(Bytes::new(u64::MAX)), None);
    assert_eq!(Bytes::gib(4).checked_sub(Bytes::gib(5)), None);
}

#[test]
fn shared_views_deduplicate_before_overflow_checks() {
    let weight = Bytes::new(u64::MAX - Bytes::gib(1).as_u64());
    let mut needs = Requirements::new();
    needs.weight_windows = Bytes::new(weight.as_u64());
    needs.active_state = Bytes::gib(2);
    needs
        .share_allocation(ComponentKind::WeightWindows, ComponentKind::ActiveState)
        .expect("shared view");
    let error = plan(&m2(), &needs, &Options::default()).expect_err("over cap after deduplication");
    assert_eq!(error.kind, FailureKind::CapExceeded);
    assert_eq!(
        error.requested,
        Some(Bytes::new(weight.as_u64() + Bytes::mib(512).as_u64()))
    );
    assert_eq!(error.limit, Some(Bytes::gib(18)));
    assert_eq!(error.components.weight_windows, weight);
    assert_eq!(error.components.active_state, Bytes::gib(2));
}

#[test]
fn component_vectors_match_u128_oracle_and_preserve_reserve() {
    let cases = property_cases();
    assert!(cases >= 256);
    let mut seed = 0xD1B5_4A32_D192_ED03_u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for case in 0..cases {
        let mut needs = Requirements::new();
        needs.weight_windows = Bytes::mib(4096 + next() % 2048);
        needs.ple_windows = Bytes::mib(256 + next() % 512);
        needs.scratch_arena = Bytes::mib(64 + next() % 256);
        needs.transfer_slots = Bytes::mib(128 + next() % 256);
        needs.active_state = Bytes::mib(128 + next() % 512);
        needs.draft_slots = Bytes::mib(64 + next() % 256);
        needs.speculative_copies = Bytes::mib(32 + next() % 128);
        needs.cache_pool = Bytes::mib(128 + next() % 512);
        needs.host_buffers = Bytes::mib(64 + next() % 256);
        needs.largest_buffer = Bytes::mib(512);
        needs.largest_binding = Bytes::mib(128);
        let shared = next() % 3 == 0;
        if shared {
            needs
                .share_allocation(ComponentKind::WeightWindows, ComponentKind::ActiveState)
                .expect("shared view");
        }
        let measured_peak = if next() % 2 == 0 {
            Some(Bytes::new(next() % (2 * 1024 * 1024 * 1024)))
        } else {
            None
        };
        let options = Options {
            profile: None,
            cap: if next() % 2 == 0 {
                Some(Bytes::gib(20))
            } else {
                None
            },
            measured_empty_process_peak: measured_peak,
        };
        let m2_hardware = m2();
        let result = plan(&m2_hardware, &needs, &options)
            .unwrap_or_else(|error| panic!("case {case}: {error}"));

        let headroom = match &options.measured_empty_process_peak {
            Some(peak) => {
                let measured = peak.as_u64() + 256 * 1024 * 1024;
                measured.max(512 * 1024 * 1024)
            }
            None => 512 * 1024 * 1024,
        };
        let raw = [
            needs.weight_windows.as_u64() as u128,
            needs.ple_windows.as_u64() as u128,
            needs.scratch_arena.as_u64() as u128,
            needs.transfer_slots.as_u64() as u128,
            needs.active_state.as_u64() as u128,
            needs.draft_slots.as_u64() as u128,
            needs.speculative_copies.as_u64() as u128,
            needs.cache_pool.as_u64() as u128,
            needs.host_buffers.as_u64() as u128,
        ];
        let raw_sum: u128 = raw.iter().sum();
        let savings = if shared {
            u128::from(
                needs
                    .active_state
                    .as_u64()
                    .min(needs.weight_windows.as_u64()),
            )
        } else {
            0
        };
        let gpu_sum: u128 = raw[..8].iter().sum();
        let expected_peak = raw_sum - savings + u128::from(headroom);
        let expected_gpu = gpu_sum - savings;
        assert_eq!(
            u128::from(result.planned_peak.as_u64()),
            expected_peak,
            "case {case} peak"
        );
        assert_eq!(
            u128::from(result.gpu_subtotal.as_u64()),
            expected_gpu,
            "case {case} GPU"
        );
        assert_eq!(result.components.weight_windows, needs.weight_windows);
        assert_eq!(result.components.ple_windows, needs.ple_windows);
        assert_eq!(result.components.scratch_arena, needs.scratch_arena);
        assert_eq!(result.components.transfer_slots, needs.transfer_slots);
        assert_eq!(result.components.active_state, needs.active_state);
        assert_eq!(result.components.draft_slots, needs.draft_slots);
        assert_eq!(
            result.components.speculative_copies,
            needs.speculative_copies
        );
        assert_eq!(result.components.cache_pool, needs.cache_pool);
        assert_eq!(result.components.host_buffers, needs.host_buffers);
        assert_eq!(result.components.process_headroom, Bytes::new(headroom));
        assert_eq!(result.shared_savings, Bytes::new(savings as u64));
        assert!(
            result.cap.as_u64()
                <= m2_hardware.physical_ram.as_u64() - Profile::EcoStream.min_reserve().as_u64()
        );
        assert_eq!(result.profile, Profile::EcoStream);
        assert!(result.qualified);
    }
}

#[test]
fn component_vectors_cover_caps_device_limits_and_cross_shared_views() {
    let cases = property_cases();
    let mut seed = 0xA076_1D64_78BD_642F_u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for case in 0..cases {
        let weight = Bytes::gib(1 + next() % 12);
        let ple = Bytes::gib(next() % 3);
        let scratch = Bytes::mib(64 + next() % 512);
        let transfer = Bytes::gib(1 + next() % 8);
        let active = Bytes::gib(1 + next() % 8);
        let draft = Bytes::mib(64 + next() % 1024);
        let speculative = Bytes::mib(32 + next() % 512);
        let cache = Bytes::gib(next() % 6);
        let host = Bytes::gib(1 + next() % 8);
        let mut needs = Requirements::new();
        needs.weight_windows = Bytes::new(weight.as_u64());
        needs.ple_windows = Bytes::new(ple.as_u64());
        needs.scratch_arena = Bytes::new(scratch.as_u64());
        needs.transfer_slots = Bytes::new(transfer.as_u64());
        needs.active_state = Bytes::new(active.as_u64());
        needs.draft_slots = Bytes::new(draft.as_u64());
        needs.speculative_copies = Bytes::new(speculative.as_u64());
        needs.cache_pool = Bytes::new(cache.as_u64());
        needs.host_buffers = Bytes::new(host.as_u64());
        let share_kind = next() % 4;
        let (savings, gpu_savings) = match share_kind {
            1 => {
                needs
                    .share_allocation(ComponentKind::WeightWindows, ComponentKind::ActiveState)
                    .expect("GPU shared view");
                (
                    weight.as_u64().min(active.as_u64()) as u128,
                    weight.as_u64().min(active.as_u64()) as u128,
                )
            }
            2 => {
                needs
                    .share_allocation(ComponentKind::TransferSlots, ComponentKind::HostBuffers)
                    .expect("cross shared view");
                (transfer.as_u64().min(host.as_u64()) as u128, 0)
            }
            3 => {
                needs
                    .share_allocation(ComponentKind::CachePool, ComponentKind::DraftSlots)
                    .expect("GPU shared view");
                (
                    cache.as_u64().min(draft.as_u64()) as u128,
                    cache.as_u64().min(draft.as_u64()) as u128,
                )
            }
            _ => (0, 0),
        };
        let measured = if next() % 2 == 0 {
            Some(Bytes::new(next() % Bytes::gib(2).as_u64()))
        } else {
            None
        };
        let headroom = match &measured {
            Some(peak) => (peak.as_u64() + Bytes::mib(256).as_u64()).max(Bytes::mib(512).as_u64()),
            None => Bytes::mib(512).as_u64(),
        };
        let profile_choice = if next() % 2 == 0 {
            Profile::EcoStream
        } else {
            Profile::BalancedFast
        };
        let mut hardware = if profile_choice == Profile::EcoStream {
            m2()
        } else {
            m3()
        };
        if next() % 3 == 0 {
            hardware.working_set_limit =
                Some(Bytes::gib(if profile_choice == Profile::EcoStream {
                    12
                } else {
                    24
                }));
        }
        let explicit_cap = if next() % 2 == 0 {
            Some(if profile_choice == Profile::EcoStream {
                Bytes::gib(20)
            } else {
                Bytes::gib(32)
            })
        } else {
            None
        };
        let options = Options {
            profile: None,
            cap: if explicit_cap.is_some() {
                Some(Bytes::gib(if profile_choice == Profile::EcoStream {
                    20
                } else {
                    32
                }))
            } else {
                None
            },
            measured_empty_process_peak: measured,
        };
        let cap = match &explicit_cap {
            Some(cap) => cap.as_u64(),
            None => profile_choice.default_cap().as_u64(),
        };
        let gpu_budget = match &hardware.working_set_limit {
            Some(limit) => cap.min(limit.as_u64()),
            None => cap,
        };
        let raw = [
            weight.as_u64() as u128,
            ple.as_u64() as u128,
            scratch.as_u64() as u128,
            transfer.as_u64() as u128,
            active.as_u64() as u128,
            draft.as_u64() as u128,
            speculative.as_u64() as u128,
            cache.as_u64() as u128,
            host.as_u64() as u128,
        ];
        let raw_sum: u128 = raw.iter().sum();
        let gpu_sum: u128 = raw[..8].iter().sum();
        let expected_peak = raw_sum - savings + u128::from(headroom);
        let expected_gpu = gpu_sum - gpu_savings;
        let result = plan(&hardware, &needs, &options);
        if expected_peak > u128::from(cap) {
            let error = match result {
                Err(error) => error,
                Ok(_) => panic!("case {case}: expected cap deficit"),
            };
            assert_eq!(error.kind, FailureKind::CapExceeded, "case {case}");
            assert_eq!(
                error.requested,
                Some(Bytes::new(u64::try_from(expected_peak).expect("fits u64"))),
                "case {case}"
            );
            assert_eq!(error.limit, Some(Bytes::new(cap)), "case {case}");
            assert_eq!(error.components.weight_windows, weight, "case {case}");
            assert_eq!(
                error.components.process_headroom,
                Bytes::new(headroom),
                "case {case}"
            );
        } else if expected_gpu > u128::from(gpu_budget) {
            let error = match result {
                Err(error) => error,
                Ok(_) => panic!("case {case}: expected GPU deficit"),
            };
            assert_eq!(
                error.kind,
                FailureKind::GpuDeviceLimitExceeded,
                "case {case}"
            );
            assert_eq!(
                error.requested,
                Some(Bytes::new(u64::try_from(expected_gpu).expect("fits u64"))),
                "case {case}"
            );
            assert_eq!(error.limit, Some(Bytes::new(gpu_budget)), "case {case}");
            assert_eq!(error.components.transfer_slots, transfer, "case {case}");
        } else {
            let result = result.unwrap_or_else(|error| panic!("case {case}: {error}"));
            assert_eq!(
                u128::from(result.planned_peak.as_u64()),
                expected_peak,
                "case {case} peak"
            );
            assert_eq!(
                u128::from(result.gpu_subtotal.as_u64()),
                expected_gpu,
                "case {case} gpu"
            );
            assert_eq!(
                result.shared_savings,
                Bytes::new(savings as u64),
                "case {case}"
            );
            assert_eq!(result.cap, Bytes::new(cap), "case {case}");
            assert_eq!(result.gpu_budget, Bytes::new(gpu_budget), "case {case}");
            assert_eq!(result.components.weight_windows, weight, "case {case}");
            assert_eq!(result.components.ple_windows, ple, "case {case}");
            assert_eq!(result.components.scratch_arena, scratch, "case {case}");
            assert_eq!(result.components.transfer_slots, transfer, "case {case}");
            assert_eq!(result.components.active_state, active, "case {case}");
            assert_eq!(result.components.draft_slots, draft, "case {case}");
            assert_eq!(
                result.components.speculative_copies, speculative,
                "case {case}"
            );
            assert_eq!(result.components.cache_pool, cache, "case {case}");
            assert_eq!(result.components.host_buffers, host, "case {case}");
            assert_eq!(
                result.components.process_headroom,
                Bytes::new(headroom),
                "case {case}"
            );
            assert!(
                result.cap.as_u64()
                    <= hardware.physical_ram.as_u64() - profile_choice.min_reserve().as_u64(),
                "case {case} reserve"
            );
        }
    }
}
