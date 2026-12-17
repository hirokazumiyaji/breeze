//! Event-driven idle reclamation and memory pressure decisions.

use core::error::Error;
use core::fmt;

/// Idle delay after the last worker and prefetch completion.
pub const IDLE_TIMEOUT_MS: u64 = 10_000;
/// Process or physical pressure fraction that triggers prefetch suspension and
/// unpinned cache eviction.
pub const HIGH_PRESSURE_PERCENT: u128 = 90;

/// Missing OS sample field; fields are recorded separately.
#[derive(Debug, PartialEq, Eq)]
pub enum TelemetryField {
    ProcessRss,
    PhysicalUsed,
    PhysicalTotal,
}

/// Typed refusal from pressure evaluation.
#[derive(Debug, PartialEq, Eq)]
pub enum PressureError {
    MissingTelemetry(TelemetryField),
    InvalidTelemetry(TelemetryField),
    BudgetExceeded,
}

impl fmt::Display for PressureError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingTelemetry(field) => write!(formatter, "missing telemetry: {field:?}"),
            Self::InvalidTelemetry(field) => write!(formatter, "invalid telemetry: {field:?}"),
            Self::BudgetExceeded => formatter.write_str("memory budget exceeded"),
        }
    }
}

impl Error for PressureError {}

/// One armed idle timer; generation is rechecked before release.
#[derive(Debug, PartialEq, Eq)]
pub struct IdleTimer {
    generation: u64,
    deadline_ms: u64,
}

impl IdleTimer {
    pub const fn new(generation: u64, deadline_ms: u64) -> Self {
        Self {
            generation,
            deadline_ms,
        }
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }

    pub const fn deadline_ms(&self) -> u64 {
        self.deadline_ms
    }
}

/// Resident state and idle timer; owned by the worker, never the OS sampler.
#[derive(Debug, PartialEq, Eq)]
pub struct Residency {
    pub generation: u64,
    pub cap_bytes: u64,
    pub timer: Option<IdleTimer>,
    pub last_activity_ms: u64,
    pub snapshots: u32,
    pub snapshot_bytes: u64,
    pub pinned_snapshots: u32,
    pub pinned_snapshot_bytes: u64,
    pub cache_entries: u32,
    pub cache_bytes: u64,
    pub pinned_cache_entries: u32,
    pub pinned_cache_bytes: u64,
    pub file_windows: u32,
    pub file_window_bytes: u64,
    pub device_buffers: u32,
    pub device_buffer_bytes: u64,
    pub prefetch_active: bool,
}

/// One OS/event observation. Physical and process metrics stay separate.
#[derive(Debug, PartialEq, Eq)]
pub struct Observation {
    pub now_ms: u64,
    pub process_rss_bytes: Option<u64>,
    pub physical_used_bytes: Option<u64>,
    pub physical_total_bytes: Option<u64>,
    pub outstanding_tickets: u32,
    pub in_flight_gathers: u32,
    pub gather_cancelled: bool,
    pub prefetch_active: bool,
    pub reservation_bytes: u64,
    pub timer_generation: Option<u64>,
}

/// Idempotent actions for the worker to apply; metrics are recorded separately.
#[derive(Debug, PartialEq, Eq)]
pub struct Effects {
    pub stop_admission: bool,
    pub drain_outstanding: bool,
    pub suspend_prefetch: bool,
    pub evict_unpinned_cache: bool,
    pub release_idle_snapshots: bool,
    pub release_file_windows: bool,
    pub release_device_buffers: bool,
    pub cancel_gather: bool,
    pub reservation_refused: bool,
    pub timer_rejected: bool,
    pub timer_disarmed: bool,
    pub arm_timer: Option<IdleTimer>,
    pub released_snapshots: u32,
    pub released_snapshot_bytes: u64,
    pub released_cache_entries: u32,
    pub released_cache_bytes: u64,
    pub released_file_windows: u32,
    pub released_window_bytes: u64,
    pub released_device_buffers: u32,
    pub released_device_bytes: u64,
    pub process_rss_bytes: u64,
    pub physical_used_bytes: u64,
    pub physical_total_bytes: u64,
}

impl Effects {
    pub fn empty(observation: &Observation) -> Self {
        Self {
            stop_admission: false,
            drain_outstanding: false,
            suspend_prefetch: false,
            evict_unpinned_cache: false,
            release_idle_snapshots: false,
            release_file_windows: false,
            release_device_buffers: false,
            cancel_gather: false,
            reservation_refused: false,
            timer_rejected: false,
            timer_disarmed: false,
            arm_timer: None,
            released_snapshots: 0,
            released_snapshot_bytes: 0,
            released_cache_entries: 0,
            released_cache_bytes: 0,
            released_file_windows: 0,
            released_window_bytes: 0,
            released_device_buffers: 0,
            released_device_bytes: 0,
            process_rss_bytes: observation.process_rss_bytes.unwrap_or(0),
            physical_used_bytes: observation.physical_used_bytes.unwrap_or(0),
            physical_total_bytes: observation.physical_total_bytes.unwrap_or(0),
        }
    }

    /// True when no action, release, timer change or refusal flag is present.
    pub fn is_empty(&self) -> bool {
        !self.stop_admission
            && !self.drain_outstanding
            && !self.suspend_prefetch
            && !self.evict_unpinned_cache
            && !self.release_idle_snapshots
            && !self.release_file_windows
            && !self.release_device_buffers
            && !self.cancel_gather
            && !self.reservation_refused
            && !self.timer_rejected
            && !self.timer_disarmed
            && self.arm_timer.is_none()
            && self.released_snapshots == 0
            && self.released_snapshot_bytes == 0
            && self.released_cache_entries == 0
            && self.released_cache_bytes == 0
            && self.released_file_windows == 0
            && self.released_window_bytes == 0
            && self.released_device_buffers == 0
            && self.released_device_bytes == 0
    }

    pub fn released_bytes(&self) -> u64 {
        self.released_snapshot_bytes
            .saturating_add(self.released_cache_bytes)
            .saturating_add(self.released_window_bytes)
            .saturating_add(self.released_device_bytes)
    }
}

impl Residency {
    /// Apply released state and timer actions; pinned state is retained.
    pub fn apply(&mut self, effects: &Effects) {
        self.snapshots = self.snapshots.saturating_sub(effects.released_snapshots);
        self.snapshot_bytes = self
            .snapshot_bytes
            .saturating_sub(effects.released_snapshot_bytes);
        self.cache_entries = self
            .cache_entries
            .saturating_sub(effects.released_cache_entries);
        self.cache_bytes = self
            .cache_bytes
            .saturating_sub(effects.released_cache_bytes);
        self.file_windows = self
            .file_windows
            .saturating_sub(effects.released_file_windows);
        self.file_window_bytes = self
            .file_window_bytes
            .saturating_sub(effects.released_window_bytes);
        self.device_buffers = self
            .device_buffers
            .saturating_sub(effects.released_device_buffers);
        self.device_buffer_bytes = self
            .device_buffer_bytes
            .saturating_sub(effects.released_device_bytes);
        if effects.release_idle_snapshots
            || effects.release_file_windows
            || effects.release_device_buffers
            || effects.timer_disarmed
        {
            self.timer = None;
        }
        if let Some(timer) = &effects.arm_timer {
            self.timer = Some(IdleTimer::new(timer.generation(), timer.deadline_ms()));
        }
    }
}

fn has_releasable(residency: &Residency) -> bool {
    residency.snapshots > residency.pinned_snapshots
        || residency.cache_entries > residency.pinned_cache_entries
        || residency.file_windows > 0
        || residency.device_buffers > 0
}

/// Evaluate one observation and return only due idle/pressure actions.
///
/// This function performs no polling: callers invoke it on OS events, timer
/// expiry, cancellation and sampled pressure changes. Missing telemetry is a
/// typed refusal, never treated as zero.
pub fn reclaim(residency: &Residency, observation: Observation) -> Result<Effects, PressureError> {
    let process = observation
        .process_rss_bytes
        .ok_or(PressureError::MissingTelemetry(TelemetryField::ProcessRss))?;
    let physical_used = observation
        .physical_used_bytes
        .ok_or(PressureError::MissingTelemetry(
            TelemetryField::PhysicalUsed,
        ))?;
    let physical_total =
        observation
            .physical_total_bytes
            .ok_or(PressureError::MissingTelemetry(
                TelemetryField::PhysicalTotal,
            ))?;
    if residency.cap_bytes == 0 {
        return Err(PressureError::BudgetExceeded);
    }
    if physical_total == 0 {
        return Err(PressureError::InvalidTelemetry(
            TelemetryField::PhysicalTotal,
        ));
    }
    if physical_used > physical_total {
        return Err(PressureError::InvalidTelemetry(
            TelemetryField::PhysicalUsed,
        ));
    }

    let mut effects = Effects::empty(&observation);
    effects.cancel_gather = observation.gather_cancelled;
    let timer_event = observation.timer_generation.is_some();

    let cap_breach = process > residency.cap_bytes;
    let high_pressure = u128::from(process) * 100
        >= u128::from(residency.cap_bytes) * HIGH_PRESSURE_PERCENT
        || u128::from(physical_used) * 100 >= u128::from(physical_total) * HIGH_PRESSURE_PERCENT;
    let reservation_failed = observation.reservation_bytes > 0
        && process
            .checked_add(observation.reservation_bytes)
            .is_none_or(|total| total > residency.cap_bytes);
    if cap_breach || high_pressure || reservation_failed {
        if cap_breach || reservation_failed {
            effects.stop_admission = true;
            effects.drain_outstanding = true;
        }
        effects.reservation_refused = reservation_failed;
        if cap_breach || high_pressure {
            effects.suspend_prefetch = true;
            let unpinned = residency
                .cache_entries
                .saturating_sub(residency.pinned_cache_entries);
            if unpinned > 0 {
                effects.evict_unpinned_cache = true;
                effects.released_cache_entries = unpinned;
                effects.released_cache_bytes = residency
                    .cache_bytes
                    .saturating_sub(residency.pinned_cache_bytes);
            }
        }
        if timer_event {
            effects.timer_disarmed = true;
        }
        return Ok(effects);
    }

    let idle = observation.outstanding_tickets == 0
        && observation.in_flight_gathers == 0
        && !residency.prefetch_active
        && !observation.prefetch_active;
    if !idle {
        if timer_event {
            effects.timer_disarmed = true;
        }
        return Ok(effects);
    }

    let releasable = has_releasable(residency);
    let deadline = residency.last_activity_ms.saturating_add(IDLE_TIMEOUT_MS);
    match &residency.timer {
        Some(timer) if timer.generation() == residency.generation => {
            if let Some(fired_generation) = observation.timer_generation {
                if fired_generation == timer.generation()
                    && observation.now_ms >= timer.deadline_ms()
                {
                    effects.timer_disarmed = true;
                    let unpinned_snapshots = residency
                        .snapshots
                        .saturating_sub(residency.pinned_snapshots);
                    if unpinned_snapshots > 0 {
                        effects.release_idle_snapshots = true;
                        effects.released_snapshots = unpinned_snapshots;
                        effects.released_snapshot_bytes = residency
                            .snapshot_bytes
                            .saturating_sub(residency.pinned_snapshot_bytes);
                    }
                    let unpinned_cache = residency
                        .cache_entries
                        .saturating_sub(residency.pinned_cache_entries);
                    if unpinned_cache > 0 {
                        effects.evict_unpinned_cache = true;
                        effects.released_cache_entries = unpinned_cache;
                        effects.released_cache_bytes = residency
                            .cache_bytes
                            .saturating_sub(residency.pinned_cache_bytes);
                    }
                    if residency.file_windows > 0 {
                        effects.release_file_windows = true;
                        effects.released_file_windows = residency.file_windows;
                        effects.released_window_bytes = residency.file_window_bytes;
                    }
                    if residency.device_buffers > 0 {
                        effects.release_device_buffers = true;
                        effects.released_device_buffers = residency.device_buffers;
                        effects.released_device_bytes = residency.device_buffer_bytes;
                    }
                    return Ok(effects);
                }
                effects.timer_rejected = true;
                effects.timer_disarmed = true;
                if releasable {
                    effects.arm_timer = Some(IdleTimer::new(residency.generation, deadline));
                }
                return Ok(effects);
            }
            Ok(effects)
        }
        Some(_) => {
            effects.timer_rejected = true;
            effects.timer_disarmed = true;
            if releasable && observation.now_ms < deadline {
                effects.arm_timer = Some(IdleTimer::new(residency.generation, deadline));
            }
            Ok(effects)
        }
        None => {
            if releasable {
                effects.arm_timer = Some(IdleTimer::new(residency.generation, deadline));
            }
            Ok(effects)
        }
    }
}
