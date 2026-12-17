use breeze_core::pressure::{
    IdleTimer, Observation, PressureError, Residency, TelemetryField, reclaim,
};

fn residency() -> Residency {
    Residency {
        generation: 7,
        cap_bytes: 1_000,
        timer: Some(IdleTimer::new(7, 10_000)),
        last_activity_ms: 0,
        snapshots: 2,
        snapshot_bytes: 200,
        pinned_snapshots: 1,
        pinned_snapshot_bytes: 100,
        cache_entries: 4,
        cache_bytes: 400,
        pinned_cache_entries: 1,
        pinned_cache_bytes: 100,
        file_windows: 2,
        file_window_bytes: 300,
        device_buffers: 2,
        device_buffer_bytes: 500,
        prefetch_active: false,
    }
}

fn observation(now_ms: u64) -> Observation {
    Observation {
        now_ms,
        process_rss_bytes: Some(100),
        physical_used_bytes: Some(200),
        physical_total_bytes: Some(10_000),
        outstanding_tickets: 0,
        in_flight_gathers: 0,
        gather_cancelled: false,
        prefetch_active: false,
        reservation_bytes: 0,
        timer_generation: None,
    }
}

fn effects_at(now_ms: u64) -> breeze_core::pressure::Effects {
    let mut obs = observation(now_ms);
    if now_ms >= 10_000 {
        obs.timer_generation = Some(7);
    }
    reclaim(&residency(), obs).expect("effects")
}

#[test]
fn acceptance_events_are_empty_before_the_idle_deadline() {
    assert!(effects_at(9999).is_empty());
    let due = effects_at(10_000);
    assert!(!due.is_empty());
    assert_eq!(due.released_snapshot_bytes, 100);
    assert_eq!(due.released_cache_bytes, 300);
    assert_eq!(due.released_window_bytes, 300);
    assert_eq!(due.released_device_bytes, 500);
    assert_eq!(due.released_snapshots, 1);
    assert_eq!(due.released_cache_entries, 3);
    assert_eq!(due.released_file_windows, 2);
    assert_eq!(due.released_device_buffers, 2);
    assert!(due.release_idle_snapshots);
    assert!(due.evict_unpinned_cache);
    assert!(due.release_file_windows);
    assert!(due.release_device_buffers);
}

#[test]
fn stale_timeout_after_restart_is_rejected_and_rearmed() {
    let mut stale = residency();
    stale.last_activity_ms = 500;
    stale.timer = Some(IdleTimer::new(6, 10_000));
    let mut obs = observation(500);
    obs.timer_generation = None;
    let effects = reclaim(&stale, obs).expect("stale effects");
    assert!(effects.timer_rejected);
    assert_eq!(effects.released_bytes(), 0);
    let rearmed = effects.arm_timer.as_ref().expect("rearmed timer");
    assert_eq!(rearmed.generation(), 7);
    assert_eq!(rearmed.deadline_ms(), 10_500);

    let old_event = Observation {
        timer_generation: Some(6),
        ..observation(10_000)
    };
    let effects = reclaim(&residency(), old_event).expect("old event");
    assert!(effects.timer_rejected);
    assert_eq!(effects.released_bytes(), 0);
}

#[test]
fn high_pressure_suspends_prefetch_and_evicts_only_unpinned_cache() {
    let mut obs = observation(1_000);
    obs.process_rss_bytes = Some(900);
    obs.prefetch_active = true;
    obs.reservation_bytes = 50;
    let effects = reclaim(&residency(), obs).expect("90 percent pressure");
    assert!(effects.suspend_prefetch);
    assert!(effects.evict_unpinned_cache);
    assert_eq!(effects.released_cache_bytes, 300);
    assert_eq!(effects.released_snapshot_bytes, 0);
    assert_eq!(effects.released_window_bytes, 0);
    assert_eq!(effects.released_device_bytes, 0);
    assert_eq!(effects.released_cache_entries, 3);
    assert!(!effects.stop_admission);

    let mut physical = observation(1_000);
    physical.physical_used_bytes = Some(9_000);
    let effects = reclaim(&residency(), physical).expect("physical pressure");
    assert!(effects.suspend_prefetch);
    assert!(effects.evict_unpinned_cache);
}

#[test]
fn cap_breach_and_unsatisfiable_reservation_are_typed_refusals() {
    let mut breach = observation(1_000);
    breach.process_rss_bytes = Some(1_001);
    let effects = reclaim(&residency(), breach).expect("cap breach effects");
    assert!(effects.stop_admission);
    assert!(effects.drain_outstanding);
    assert!(effects.suspend_prefetch);
    assert!(effects.evict_unpinned_cache);
    assert_eq!(effects.released_cache_bytes, 300);
    let mut reservation = observation(1_000);
    reservation.process_rss_bytes = Some(900);
    reservation.reservation_bytes = 200;
    let refused = reclaim(&residency(), reservation).expect("reservation refusal");
    assert!(refused.reservation_refused);
    assert!(refused.stop_admission);
    assert!(refused.drain_outstanding);
    let mut breach_with_reservation = observation(1_000);
    breach_with_reservation.process_rss_bytes = Some(1_001);
    breach_with_reservation.reservation_bytes = 1;
    let relief = reclaim(&residency(), breach_with_reservation).expect("breach relief");
    assert!(relief.reservation_refused);
    assert!(relief.stop_admission);
    assert!(relief.drain_outstanding);
    assert!(relief.suspend_prefetch);
    assert!(relief.evict_unpinned_cache);
    let mut physical = observation(1_000);
    physical.physical_used_bytes = Some(10_001);
    assert_eq!(
        reclaim(&residency(), physical),
        Err(PressureError::InvalidTelemetry(
            TelemetryField::PhysicalUsed
        ))
    );
}

#[test]
fn missing_telemetry_fields_are_reported_separately() {
    let mut process = observation(1_000);
    process.process_rss_bytes = None;
    assert_eq!(
        reclaim(&residency(), process),
        Err(PressureError::MissingTelemetry(TelemetryField::ProcessRss))
    );
    let mut used = observation(1_000);
    used.physical_used_bytes = None;
    assert_eq!(
        reclaim(&residency(), used),
        Err(PressureError::MissingTelemetry(
            TelemetryField::PhysicalUsed
        ))
    );
    let mut total = observation(1_000);
    total.physical_total_bytes = None;
    assert_eq!(
        reclaim(&residency(), total),
        Err(PressureError::MissingTelemetry(
            TelemetryField::PhysicalTotal
        ))
    );
}

#[test]
fn cancelled_gather_and_outstanding_tickets_block_release_until_fenced() {
    let mut obs = observation(10_000);
    obs.outstanding_tickets = 1;
    obs.in_flight_gathers = 1;
    obs.gather_cancelled = true;
    let effects = reclaim(&residency(), obs).expect("cancelled gather");
    assert!(effects.cancel_gather);
    assert_eq!(effects.released_bytes(), 0);
    assert!(!effects.release_idle_snapshots);
    assert!(!effects.release_file_windows);
    assert!(!effects.release_device_buffers);

    let mut still_running = observation(10_000);
    still_running.outstanding_tickets = 1;
    still_running.gather_cancelled = true;
    let effects = reclaim(&residency(), still_running).expect("ticket fenced later");
    assert_eq!(effects.released_bytes(), 0);
    assert!(effects.cancel_gather);

    let mut fenced = observation(10_000);
    fenced.timer_generation = Some(7);
    let effects = reclaim(&residency(), fenced).expect("fenced release");
    assert_eq!(effects.released_bytes(), 1_200);
}

#[test]
fn applying_effects_retires_only_unpinned_state_and_allows_rearm() {
    let mut state = residency();
    let due = effects_at(10_000);
    state.apply(&due);
    assert_eq!(state.snapshots, 1);
    assert_eq!(state.snapshot_bytes, 100);
    assert_eq!(state.pinned_snapshots, 1);
    assert_eq!(state.cache_entries, 1);
    assert_eq!(state.cache_bytes, 100);
    assert_eq!(state.file_windows, 0);
    assert_eq!(state.file_window_bytes, 0);
    assert_eq!(state.device_buffers, 0);
    assert_eq!(state.device_buffer_bytes, 0);
    assert!(state.timer.is_none());

    let mut idle = observation(10_001);
    idle.timer_generation = None;
    let nothing = reclaim(&state, idle).expect("no releasable state");
    assert!(nothing.is_empty());
    assert!(nothing.arm_timer.is_none());

    state.file_windows = 1;
    state.file_window_bytes = 64;
    state.last_activity_ms = 10_001;
    let effects = reclaim(&state, observation(10_001)).expect("rearm");
    assert!(!effects.is_empty());
    let timer = effects.arm_timer.as_ref().expect("new timer");
    assert_eq!(timer.deadline_ms(), 20_001);
    state.apply(&effects);
    assert_eq!(state.timer.as_ref().expect("timer").deadline_ms(), 20_001);
    let no_poll = reclaim(&state, observation(10_002)).expect("no polling");
    assert!(no_poll.is_empty());
    let stale_next = reclaim(&state, observation(10_003)).expect("still empty");
    assert!(stale_next.is_empty());
}

#[test]
fn first_idle_arms_exactly_one_timer_and_no_polling_before_deadline() {
    let mut state = residency();
    state.timer = None;
    state.last_activity_ms = 100;
    let first = reclaim(&state, observation(100)).expect("arm");
    let timer = first.arm_timer.as_ref().expect("timer");
    assert_eq!(timer.generation(), 7);
    assert_eq!(timer.deadline_ms(), 10_100);
    state.apply(&first);
    let before = reclaim(&state, observation(10_099)).expect("before deadline");
    assert!(before.is_empty());
    let mut due_obs = observation(10_100);
    due_obs.timer_generation = Some(7);
    let due = reclaim(&state, due_obs).expect("due");
    assert!(!due.is_empty());
    assert_eq!(due.released_bytes(), 1_200);
}

#[test]
fn uneven_pinned_bytes_are_kept_and_only_unpinned_bytes_released() {
    let mut state = residency();
    state.snapshot_bytes = 400;
    state.pinned_snapshot_bytes = 390;
    state.cache_bytes = 400;
    state.pinned_cache_bytes = 390;
    let mut obs = observation(10_000);
    obs.timer_generation = Some(7);
    let due = reclaim(&state, obs).expect("uneven release");
    assert_eq!(due.released_snapshot_bytes, 10);
    assert_eq!(due.released_cache_bytes, 10);
    state.apply(&due);
    assert_eq!(state.snapshot_bytes, 390);
    assert_eq!(state.cache_bytes, 390);
    assert_eq!(state.snapshots, 1);
    assert_eq!(state.cache_entries, 1);
}

#[test]
fn expired_timer_without_event_is_untouched_and_empty() {
    let state = residency();
    let obs = observation(11_000);
    let effects = reclaim(&state, obs).expect("expired no-event sample");
    assert!(effects.is_empty());
    assert!(!effects.timer_disarmed);
    assert!(effects.arm_timer.is_none());
    assert_eq!(state.timer.as_ref().expect("timer").deadline_ms(), 10_000);
}
