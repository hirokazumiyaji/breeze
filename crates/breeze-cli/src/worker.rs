//! Event-driven host worker integration for idle reclamation.
//!
//! The worker never polls: callers invoke [`ReclaimWorker::observe`] on OS events,
//! timer expiry, cancellation and sampled pressure changes.

use breeze_core::pressure::{Effects, Observation, PressureError, Residency, reclaim};
use breeze_models::radix::{CacheKey, Lease, PrefixCheckpoint, RadixCache, RadixError};

/// Host worker owning resident state and applying reclamation effects.
pub struct ReclaimWorker {
    residency: Residency,
    observations: u64,
    busy: bool,
    prefix: RadixCache,
}

impl ReclaimWorker {
    /// Create an idle worker with a fresh generation and empty residency.
    pub fn new(generation: u64, cap_bytes: u64) -> Self {
        Self {
            residency: Residency {
                generation,
                cap_bytes,
                timer: None,
                last_activity_ms: 0,
                snapshots: 0,
                snapshot_bytes: 0,
                pinned_snapshots: 0,
                pinned_snapshot_bytes: 0,
                cache_entries: 0,
                cache_bytes: 0,
                pinned_cache_entries: 0,
                pinned_cache_bytes: 0,
                file_windows: 0,
                file_window_bytes: 0,
                device_buffers: 0,
                device_buffer_bytes: 0,
                prefetch_active: false,
            },
            observations: 0,
            busy: false,
            prefix: RadixCache::new(),
        }
    }

    /// Adopt existing resident state (for restart or tests).
    pub fn with_residency(residency: Residency) -> Self {
        Self {
            residency,
            observations: 0,
            busy: false,
            prefix: RadixCache::new(),
        }
    }

    pub fn residency(&self) -> &Residency {
        &self.residency
    }

    pub fn observations(&self) -> u64 {
        self.observations
    }

    /// Record activity; the next idle event arms a timer from its own time.
    pub fn note_activity(&mut self, now_ms: u64) {
        self.residency.last_activity_ms = now_ms;
        self.residency.timer = None;
    }

    pub fn set_prefetch_active(&mut self, active: bool, now_ms: u64) {
        self.residency.prefetch_active = active;
        self.residency.last_activity_ms = now_ms;
        self.busy = active;
        if active {
            self.residency.timer = None;
        }
    }

    /// Observe one event, apply reclamation effects and record metrics.
    pub fn observe(&mut self, observation: Observation) -> Result<Effects, PressureError> {
        self.observations = self.observations.saturating_add(1);
        let now_ms = observation.now_ms;
        let busy = observation.outstanding_tickets > 0
            || observation.in_flight_gathers > 0
            || observation.prefetch_active
            || self.residency.prefetch_active;
        if busy || self.busy {
            self.residency.last_activity_ms = now_ms;
            self.residency.timer = None;
        }
        self.busy = busy;
        match reclaim(&self.residency, observation) {
            Ok(effects) => {
                self.residency.apply(&effects);
                Ok(effects)
            }
            Err(error) => {
                if self
                    .residency
                    .timer
                    .as_ref()
                    .is_some_and(|timer| now_ms >= timer.deadline_ms())
                {
                    self.residency.timer = None;
                }
                Err(error)
            }
        }
    }

    /// Next event-loop deadline, if an idle timer is armed.
    pub fn next_deadline_ms(&self) -> Option<u64> {
        self.residency
            .timer
            .as_ref()
            .map(|timer| timer.deadline_ms())
    }

    /// Re-admit new work: clear any pending idle timer and reset activity.
    pub fn readmit(&mut self, now_ms: u64) {
        self.note_activity(now_ms);
    }

    pub fn prefix_cache(&self) -> &RadixCache {
        &self.prefix
    }

    /// Publish one full hybrid prefix checkpoint into the worker's radix cache.
    pub fn publish_prefix(
        &mut self,
        key: CacheKey,
        checkpoint: PrefixCheckpoint,
    ) -> Result<(), RadixError> {
        self.prefix.publish(key, checkpoint)
    }

    /// Borrow a pinned prefix lease if a complete matching checkpoint exists.
    pub fn lookup_prefix(&mut self, key: &CacheKey, tokens: &[u32]) -> Option<Lease> {
        self.prefix.lookup(key, tokens)
    }

    pub fn release_prefix(&mut self, lease: Lease) {
        self.prefix.release(lease);
    }

    pub fn evict_prefix_one(&mut self) -> bool {
        self.prefix.evict_one()
    }
}

#[cfg(test)]
mod tests {
    use super::ReclaimWorker;
    use breeze_core::pressure::{Observation, Residency};

    fn observation(now_ms: u64, timer_generation: Option<u64>) -> Observation {
        Observation {
            now_ms,
            process_rss_bytes: Some(10),
            physical_used_bytes: Some(20),
            physical_total_bytes: Some(1000),
            outstanding_tickets: 0,
            in_flight_gathers: 0,
            gather_cancelled: false,
            prefetch_active: false,
            reservation_bytes: 0,
            timer_generation,
        }
    }

    #[test]
    fn worker_with_no_releasable_state_does_not_poll_timers() {
        let mut worker = ReclaimWorker::new(5, 100);
        let empty = worker.observe(observation(1_000, None)).expect("empty");
        assert!(empty.is_empty());
        assert_eq!(worker.next_deadline_ms(), None);
        let event = worker.observe(observation(10_000, Some(5))).expect("event");
        assert!(event.is_empty());
    }

    #[test]
    fn ticket_to_idle_deadline_counts_from_completion() {
        let resid = Residency {
            generation: 9,
            cap_bytes: 100,
            timer: None,
            last_activity_ms: 1_000,
            snapshots: 1,
            snapshot_bytes: 10,
            pinned_snapshots: 0,
            pinned_snapshot_bytes: 0,
            cache_entries: 0,
            cache_bytes: 0,
            pinned_cache_entries: 0,
            pinned_cache_bytes: 0,
            file_windows: 0,
            file_window_bytes: 0,
            device_buffers: 0,
            device_buffer_bytes: 0,
            prefetch_active: false,
        };
        let mut worker = ReclaimWorker::with_residency(resid);
        let mut busy = observation(2_000, None);
        busy.outstanding_tickets = 1;
        assert!(worker.observe(busy).expect("busy").is_empty());
        let idle = worker.observe(observation(4_000, None)).expect("idle");
        let timer = idle.arm_timer.as_ref().expect("idle timer");
        assert_eq!(timer.deadline_ms(), 14_000);
        assert_eq!(worker.next_deadline_ms(), Some(14_000));
    }

    #[test]
    fn worker_hosts_radix_prefix_cache() {
        let mut worker = ReclaimWorker::new(1, 100);
        let key = breeze_models::radix::CacheKey {
            model_hash: 1,
            tokenizer_hash: 2,
            weights_hash: 3,
            kv_encoding: 0,
            numerical_policy: 4,
            positional_settings: 5,
            draft_mode: 0,
        };
        let mut prompt = Vec::with_capacity(512);
        for token in 0..512_u32 {
            prompt.push(token);
        }
        let mut checkpoint_tokens = Vec::with_capacity(512);
        checkpoint_tokens.extend_from_slice(&prompt);
        let checkpoint = breeze_models::radix::PrefixCheckpoint::new(
            checkpoint_tokens,
            breeze_models::Checkpoint::new(vec![1, 2, 3]),
        );
        worker
            .publish_prefix(key, checkpoint)
            .expect("publish prefix");
        assert_eq!(worker.prefix_cache().snapshot_count(), 1);
        let lease = worker
            .lookup_prefix(
                &breeze_models::radix::CacheKey {
                    model_hash: 1,
                    tokenizer_hash: 2,
                    weights_hash: 3,
                    kv_encoding: 0,
                    numerical_policy: 4,
                    positional_settings: 5,
                    draft_mode: 0,
                },
                &prompt,
            )
            .expect("lookup prefix");
        assert_eq!(lease.tokens, 512);
        assert!(lease.exact);
        worker.release_prefix(lease);
        assert!(worker.evict_prefix_one());
    }

    #[test]
    fn busy_sample_clears_old_timer_and_idle_event_uses_new_deadline() {
        let resid = Residency {
            generation: 5,
            cap_bytes: 100,
            timer: Some(breeze_core::pressure::IdleTimer::new(5, 11_000)),
            last_activity_ms: 1_000,
            snapshots: 1,
            snapshot_bytes: 10,
            pinned_snapshots: 0,
            pinned_snapshot_bytes: 0,
            cache_entries: 0,
            cache_bytes: 0,
            pinned_cache_entries: 0,
            pinned_cache_bytes: 0,
            file_windows: 0,
            file_window_bytes: 0,
            device_buffers: 0,
            device_buffer_bytes: 0,
            prefetch_active: false,
        };
        let mut worker = ReclaimWorker::with_residency(resid);
        let mut busy = observation(5_000, None);
        busy.outstanding_tickets = 1;
        assert!(worker.observe(busy).expect("busy").is_empty());
        assert_eq!(worker.next_deadline_ms(), None);
        let idle = worker.observe(observation(9_000, None)).expect("idle");
        assert_eq!(
            idle.arm_timer.as_ref().expect("timer").deadline_ms(),
            19_000
        );
        let old_event = worker
            .observe(observation(11_000, Some(5)))
            .expect("old deadline event");
        assert_eq!(old_event.released_snapshot_bytes, 0);
        assert_eq!(worker.residency().snapshots, 1);
        let due = worker
            .observe(observation(19_000, Some(5)))
            .expect("new deadline release");
        assert_eq!(due.released_snapshot_bytes, 10);
        assert_eq!(worker.residency().snapshots, 0);
    }

    #[test]
    fn blocked_and_refused_timer_events_do_not_wedge_reclamation() {
        let residency = Residency {
            generation: 5,
            cap_bytes: 100,
            timer: None,
            last_activity_ms: 1_000,
            snapshots: 1,
            snapshot_bytes: 10,
            pinned_snapshots: 0,
            pinned_snapshot_bytes: 0,
            cache_entries: 0,
            cache_bytes: 0,
            pinned_cache_entries: 0,
            pinned_cache_bytes: 0,
            file_windows: 0,
            file_window_bytes: 0,
            device_buffers: 0,
            device_buffer_bytes: 0,
            prefetch_active: false,
        };
        let mut worker = ReclaimWorker::with_residency(residency);
        let armed = worker.observe(observation(1_000, None)).expect("arm");
        assert!(armed.arm_timer.is_some());

        let mut ticket_obs = observation(11_000, Some(5));
        ticket_obs.outstanding_tickets = 1;
        let ticket = worker.observe(ticket_obs).expect("ticket blocks release");
        assert!(ticket.timer_disarmed);
        assert_eq!(ticket.released_snapshot_bytes, 0);
        assert_eq!(worker.next_deadline_ms(), None);

        let mut missing = observation(11_001, Some(5));
        missing.process_rss_bytes = None;
        assert!(worker.observe(missing).is_err());
        let idle = worker.observe(observation(11_002, None)).expect("rearm");
        assert!(idle.arm_timer.is_some());
        let mut reservation = observation(11_003, Some(5));
        reservation.reservation_bytes = 500;
        let refused = worker
            .observe(reservation)
            .expect("reservation refusal effects");
        assert!(refused.reservation_refused);
        assert!(refused.stop_admission);
        assert_eq!(worker.next_deadline_ms(), None);
        let rearmed = worker
            .observe(observation(11_004, None))
            .expect("rearm again");
        assert!(rearmed.arm_timer.is_some());
        let mut due = observation(21_001, Some(5));
        due.timer_generation = Some(5);
        let released = worker.observe(due).expect("release");
        assert_eq!(released.released_snapshot_bytes, 10);
        assert_eq!(worker.residency().snapshots, 0);
        assert_eq!(worker.residency().snapshot_bytes, 0);
    }

    #[test]
    fn worker_releases_after_activity_and_rearms_without_polling() {
        let mut resid = ReclaimWorker::new(5, 100).residency;
        resid.snapshots = 1;
        resid.snapshot_bytes = 10;
        resid.last_activity_ms = 1_000;
        let mut worker = ReclaimWorker::with_residency(resid);
        let armed = worker.observe(observation(1_000, None)).expect("arm");
        assert!(!armed.is_empty());
        assert_eq!(worker.next_deadline_ms(), Some(11_000));
        let early = worker.observe(observation(10_999, None)).expect("early");
        assert!(early.is_empty());
        let due = worker
            .observe(observation(11_000, Some(5)))
            .expect("due release");
        assert!(due.timer_disarmed);
        assert_eq!(worker.next_deadline_ms(), None);
        assert_eq!(worker.observations(), 3);
        worker.set_prefetch_active(true, 20_001);
        let blocked = worker
            .observe(observation(20_001, None))
            .expect("prefetch blocks idle");
        assert!(blocked.is_empty());
        worker.set_prefetch_active(false, 30_002);
        let rearmed = worker.observe(observation(30_002, None)).expect("rearm");
        assert!(rearmed.is_empty());
        assert_eq!(worker.next_deadline_ms(), None);
        worker.readmit(35_000);
        assert_eq!(worker.next_deadline_ms(), None);
    }
}
