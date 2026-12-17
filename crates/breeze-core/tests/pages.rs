use breeze_core::pages::{KvEncoding, MAX_PAGES, PageError, PageId, PagePool, kv_payload_bytes};

fn pool(slots: usize) -> PagePool {
    PagePool::new(slots, KvEncoding::Bf16, 32).expect("page pool")
}

#[test]
fn acceptance_stale_generation_cannot_pin_after_slot_reuse() {
    let mut pool = pool(2);
    let stale_id = pool.reserve().expect("reserve stale page");
    let slot = stale_id.slot();
    let generation = stale_id.generation();
    pool.retire(&stale_id).expect("retire stale page");
    let fresh = pool.reserve().expect("reuse slot");
    assert_eq!(fresh.slot(), slot);
    assert_ne!(fresh.generation(), generation);
    let stale_id = PageId::new(slot, generation);
    assert!(pool.pin(stale_id).is_err());
    let stale_again = PageId::new(slot, generation);
    assert!(matches!(pool.pin(&stale_again), Err(PageError::Stale)));
    assert!(pool.is_live(&fresh));
}

#[test]
fn delayed_fences_keep_pages_unreusable_until_pins_drain() {
    let mut pool = pool(2);
    let page = pool.reserve().expect("reserve");
    pool.pin(&page).expect("pin in-flight work");
    pool.retire(&page).expect("owner releases");
    assert_eq!(pool.live_pages(), 1);
    assert!(pool.is_live(&page));
    let other = pool.reserve().expect("second slot");
    assert_ne!(other.slot(), page.slot());
    assert!(matches!(pool.reserve(), Err(PageError::OutOfPages)));
    assert!(matches!(pool.pin(&page), Err(PageError::Retired)));
    pool.unpin(&page).expect("fence completion");
    assert!(!pool.is_live(&page));
    assert_eq!(pool.live_pages(), 1);
    let reused = pool.reserve().expect("freed slot");
    assert_eq!(reused.slot(), page.slot());
    assert_ne!(reused.generation(), page.generation());
}

#[test]
fn double_release_and_shared_owner_references_are_checked() {
    let mut pool = pool(1);
    let page = pool.reserve().expect("reserve");
    pool.retain(&page).expect("second owner");
    pool.retire(&page).expect("first owner release");
    assert!(pool.is_live(&page));
    pool.retire(&page).expect("second owner release");
    assert!(!pool.is_live(&page));
    assert!(matches!(pool.retire(&page), Err(PageError::Stale)));
    assert!(matches!(pool.unpin(&page), Err(PageError::Stale)));
}

#[test]
fn partial_writes_and_position_wraparound_are_rejected() {
    let mut pool = pool(1);
    let page = pool.reserve().expect("reserve");
    pool.write(&page, 0, 5).expect("partial prefix");
    assert_eq!(pool.written_positions(&page).expect("mask"), 0b1_1111);
    assert!(matches!(
        pool.write(&page, 4, 2),
        Err(PageError::AlreadyWritten)
    ));
    pool.write(&page, 5, 11).expect("partial suffix");
    assert_eq!(pool.written_positions(&page).expect("mask"), 0xffff);
    assert!(matches!(
        pool.write(&page, 0, 1),
        Err(PageError::AlreadyWritten)
    ));
    assert!(matches!(
        pool.write(&page, 15, 2),
        Err(PageError::InvalidWrite)
    ));
    assert!(matches!(
        pool.write(&page, 16, 1),
        Err(PageError::InvalidWrite)
    ));
    assert!(matches!(
        pool.write(&page, 0, 0),
        Err(PageError::InvalidWrite)
    ));
    assert!(matches!(
        pool.pin(PageId::new(3, 1)),
        Err(PageError::InvalidPageId)
    ));
}

struct ReferencePage {
    slot: u32,
    generation: u64,
    references: u32,
    pins: u32,
    retired: bool,
}

#[test]
fn allocation_histories_match_an_independent_live_set() {
    let slots = 8_usize;
    let mut pool = pool(slots);
    let mut live: Vec<ReferencePage> = Vec::new();
    let mut stale: Vec<PageId> = Vec::new();
    for step in 0..400_u64 {
        let action = step % 6;
        if action == 0 || live.is_empty() {
            match pool.reserve() {
                Ok(id) => {
                    assert!(live.iter().all(|page| {
                        page.slot != id.slot() || page.generation != id.generation()
                    }));
                    live.push(ReferencePage {
                        slot: id.slot(),
                        generation: id.generation(),
                        references: 1,
                        pins: 0,
                        retired: false,
                    });
                    assert!(pool.is_live(&id));
                }
                Err(PageError::OutOfPages) => assert_eq!(live.len(), slots),
                Err(error) => panic!("reserve failed: {error:?}"),
            }
        } else {
            let index = (step as usize * 7) % live.len();
            let slot = live[index].slot;
            let generation = live[index].generation;
            let id = PageId::new(slot, generation);
            match action {
                1 => {
                    if live[index].retired {
                        assert!(matches!(pool.pin(&id), Err(PageError::Retired)));
                    } else {
                        pool.pin(&id).expect("pin");
                        live[index].pins += 1;
                    }
                }
                2 => {
                    pool.retain(&id).expect("retain");
                    live[index].references += 1;
                }
                3 => {
                    if live[index].pins == 0 {
                        assert!(matches!(pool.unpin(&id), Err(PageError::OutOfPins)));
                    } else {
                        pool.unpin(&id).expect("unpin");
                        live[index].pins -= 1;
                        if live[index].retired
                            && live[index].references == 0
                            && live[index].pins == 0
                        {
                            stale.push(PageId::new(live[index].slot, live[index].generation));
                            live.swap_remove(index);
                        }
                    }
                }
                4 => {
                    if live[index].pins > 0 && !live[index].retired {
                        pool.pin(&id).expect("extra pin");
                        live[index].pins += 1;
                    }
                }
                _ => {
                    pool.retire(&id).expect("retire");
                    live[index].references -= 1;
                    if live[index].references == 0 {
                        live[index].retired = true;
                        if live[index].pins == 0 {
                            stale.push(PageId::new(live[index].slot, live[index].generation));
                            live.swap_remove(index);
                        }
                    }
                }
            }
        }
        assert_eq!(u64::from(pool.live_pages()), live.len() as u64);
        for page in &live {
            assert!(pool.is_live(PageId::new(page.slot, page.generation)));
        }
        if step % 13 == 0 {
            for stale_id in &stale {
                assert!(!pool.is_live(stale_id));
                assert!(pool.pin(stale_id).is_err());
            }
        }
    }
    assert!(!stale.is_empty() || pool.live_pages() > 0);
}

#[test]
fn pool_configuration_writes_and_payload_sizes_are_checked() {
    assert!(PagePool::new(0, KvEncoding::Bf16, 32).is_err());
    assert!(PagePool::new(MAX_PAGES + 1, KvEncoding::Bf16, 32).is_err());
    assert!(PagePool::new(1, KvEncoding::Bf16, 0).is_err());
    assert!(PagePool::new(1, KvEncoding::Q8, u64::MAX).is_err());
    let mut pool = pool(1);
    let page = pool.reserve().expect("reserve");
    assert!(!pool.encoding().is_q8());
    assert_eq!(pool.page_bytes(), 512);
    assert_eq!(pool.metadata_bytes(), 20_509);
    assert_eq!(PagePool::page_table_entry_bytes(), 24);
    pool.reset();
    assert_eq!(pool.live_pages(), 0);
    assert!(matches!(pool.pin(&page), Err(PageError::Stale)));

    let bf16 = kv_payload_bytes(10, 2, 256, 4096, &KvEncoding::Bf16).expect("bf16 payload");
    let q8 = kv_payload_bytes(10, 2, 256, 4096, &KvEncoding::Q8).expect("q8 payload");
    assert_eq!(bf16, 80 * 1024 * 1024);
    assert_eq!(q8, 42 * 1024 * 1024 + 512 * 1024);
    assert_eq!(bf16 / 4096, 20_480);
    assert_eq!(q8 / 4096, 10_880);
    assert!(kv_payload_bytes(1, 1, 8, 16, &KvEncoding::Q8).is_ok());
    assert!(kv_payload_bytes(usize::MAX, 2, 256, 1, &KvEncoding::Bf16).is_err());
}
