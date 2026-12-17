use breeze_core::budget::Bytes;
use breeze_core::lifetime::{ArenaError, Interval, MAX_INTERVALS, disjoint_while_live, layout};

fn interval(id: u64, first: u64, last: u64, size: u64, alignment: u64) -> Interval {
    Interval::new(id, first, last, Bytes::new(size), Bytes::new(alignment)).expect("valid interval")
}

#[test]
fn acceptance_example_adjacent_lifetimes_reuse_memory() {
    let intervals = [interval(1, 0, 0, 100, 4), interval(2, 1, 1, 100, 4)];
    let plan = layout(&intervals, Bytes::new(100)).expect("layout");
    assert!(disjoint_while_live(&intervals, &plan));
    assert_eq!(plan.total_bytes(), Bytes::new(100));
    assert_eq!(plan.offset(1), Some(Bytes::new(0)));
    assert_eq!(plan.offset(2), Some(Bytes::new(0)));
}

#[test]
fn overlapping_lifetimes_do_not_alias_and_respect_cap() {
    let intervals = [interval(1, 0, 2, 64, 8), interval(2, 1, 3, 64, 8)];
    assert!(layout(&intervals, Bytes::new(64)).is_err());
    let plan = layout(&intervals, Bytes::new(128)).expect("layout");
    assert!(disjoint_while_live(&intervals, &plan));
    assert_eq!(plan.offset(1), Some(Bytes::new(0)));
    assert_eq!(plan.offset(2), Some(Bytes::new(64)));
    assert_eq!(plan.total_bytes(), Bytes::new(128));
}

#[test]
fn delayed_completion_prevents_aliasing() {
    let adjacent = [interval(1, 0, 1, 32, 4), interval(2, 2, 3, 32, 4)];
    let plan = layout(&adjacent, Bytes::new(32)).expect("adjacent plan");
    assert_eq!(plan.offset(1), Some(Bytes::new(0)));
    assert_eq!(plan.offset(2), Some(Bytes::new(0)));
    assert!(disjoint_while_live(&adjacent, &plan));

    let delayed = [interval(1, 0, 2, 32, 4), interval(2, 2, 3, 32, 4)];
    assert!(layout(&delayed, Bytes::new(32)).is_err());
    let plan = layout(&delayed, Bytes::new(64)).expect("delayed plan");
    assert_eq!(plan.offset(1), Some(Bytes::new(0)));
    assert_eq!(plan.offset(2), Some(Bytes::new(32)));
    assert!(disjoint_while_live(&delayed, &plan));
}

#[test]
fn stable_first_fit_uses_lowest_aligned_gap() {
    let intervals = [
        interval(1, 0, 3, 10, 1),
        interval(2, 0, 1, 10, 1),
        interval(3, 2, 3, 10, 1),
        interval(4, 4, 4, 10, 1),
    ];
    let plan = layout(&intervals, Bytes::new(30)).expect("layout");
    assert_eq!(plan.offset(1), Some(Bytes::new(0)));
    assert_eq!(plan.offset(2), Some(Bytes::new(10)));
    assert_eq!(plan.offset(3), Some(Bytes::new(10)));
    assert_eq!(plan.offset(4), Some(Bytes::new(0)));
    assert!(disjoint_while_live(&intervals, &plan));
    let ids = [plan.id(0), plan.id(1), plan.id(2), plan.id(3)];
    assert_eq!(ids, [Some(1), Some(2), Some(3), Some(4)]);
}

#[test]
fn unusual_alignments_are_applied_to_offsets_and_checked() {
    let intervals = [
        interval(1, 0, 0, 3, 1),
        interval(2, 0, 0, 5, 3),
        interval(3, 0, 0, 7, 16),
        interval(4, 1, 1, 2, 64),
    ];
    let plan = layout(&intervals, Bytes::new(512)).expect("layout");
    assert!(disjoint_while_live(&intervals, &plan));
    for id in 1..=4 {
        let offset = plan.offset(id).expect("offset").as_u64();
        let alignment = plan.alignment(id).expect("alignment").as_u64();
        assert_eq!(offset % alignment, 0, "id {id}");
    }
    assert_eq!(plan.offset(1), Some(Bytes::new(0)));
    assert_eq!(plan.offset(2), Some(Bytes::new(3)));
    assert_eq!(plan.offset(3), Some(Bytes::new(16)));
    assert_eq!(plan.offset(4), Some(Bytes::new(0)));
    assert!(layout(&intervals, Bytes::new(22)).is_err());
    assert!(matches!(
        Interval::new(1, 0, 0, Bytes::new(4), Bytes::new(0)),
        Err(ArenaError::InvalidAlignment)
    ));
}

#[test]
fn rejects_invalid_intervals_duplicates_overflow_and_limits() {
    assert!(Interval::new(1, 2, 1, Bytes::new(4), Bytes::new(4)).is_err());
    assert!(Interval::new(1, 0, 1, Bytes::ZERO, Bytes::new(4)).is_err());
    assert!(Interval::new(1, 0, 1, Bytes::new(4), Bytes::ZERO).is_err());
    assert!(matches!(
        Interval::new(1, 2, 1, Bytes::new(4), Bytes::new(4)),
        Err(ArenaError::InvalidInterval)
    ));

    let duplicates = [interval(7, 0, 0, 4, 4), interval(7, 1, 1, 4, 4)];
    assert!(matches!(
        layout(&duplicates, Bytes::new(64)),
        Err(ArenaError::DuplicateId)
    ));

    let overflow = [interval(1, 0, 0, u64::MAX, 1), interval(2, 0, 0, 1, 1)];
    assert!(matches!(
        layout(&overflow, Bytes::new(u64::MAX)),
        Err(ArenaError::Overflow)
    ));
    let huge_alignment = [interval(1, 0, 0, 4, 1), interval(2, 0, 0, 2, u64::MAX - 1)];
    assert!(matches!(
        layout(&huge_alignment, Bytes::new(u64::MAX)),
        Err(ArenaError::Overflow)
    ));

    let mut many = Vec::new();
    for id in 0..=MAX_INTERVALS {
        many.push(interval(id as u64, 0, 0, 4, 4));
    }
    assert!(matches!(
        layout(&many, Bytes::new(u64::MAX)),
        Err(ArenaError::TooManyIntervals)
    ));
}

#[test]
fn disjoint_while_live_checks_missing_and_mismatched_plans() {
    let intervals = [interval(1, 0, 1, 16, 4), interval(2, 2, 3, 16, 4)];
    let plan = layout(&intervals, Bytes::new(16)).expect("layout");
    assert!(disjoint_while_live(&intervals, &plan));
    let other = [interval(1, 0, 1, 16, 4)];
    assert!(!disjoint_while_live(&other, &plan));
    let missing = [interval(1, 0, 1, 16, 4), interval(9, 2, 3, 16, 4)];
    assert!(!disjoint_while_live(&missing, &plan));
}
