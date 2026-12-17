use breeze_core::budget::Bytes;
use breeze_core::lifetime::{disjoint_while_live, layout};
use breeze_models::qwen4::forward::{ScratchStorage, model_scratch_intervals};

#[test]
fn forward_scratch_plan_aliases_disjoint_uses_and_reuses_one_storage() {
    let intervals = model_scratch_intervals(2, 8, 32, 4, Bytes::new(4)).expect("intervals");
    assert_eq!(intervals.len(), 6);
    let plan = layout(&intervals, Bytes::new(256)).expect("plan");
    assert!(disjoint_while_live(&intervals, &plan));
    assert_eq!(plan.total_bytes(), Bytes::new(256));

    let mut storage = ScratchStorage::new(plan).expect("scratch");
    let length = storage.len();
    assert_eq!(length, 256);
    assert_eq!(storage.slice(0).expect("attention").len(), 128);
    assert_eq!(storage.slice(5).expect("logits").len(), 128);
    assert_eq!(
        storage.plan().offset(0).expect("layer0 attention"),
        storage.plan().offset(2).expect("layer1 attention")
    );
    assert_eq!(
        storage.plan().offset(1).expect("layer0 mlp"),
        storage.plan().offset(3).expect("layer1 mlp")
    );
    // Final mixer output is read by the logits step, so they must not alias.
    assert_ne!(
        storage.plan().offset(4).expect("final output"),
        storage.plan().offset(5).expect("logits")
    );

    let attention = [0x11_u8; 128];
    let mlp = [0x22_u8; 128];
    for _round in 0..32 {
        storage.write(0, &attention).expect("write attention");
        assert_eq!(
            storage.read(0).expect("read attention"),
            attention.as_slice()
        );
        storage.write(1, &mlp).expect("write mlp");
        assert_eq!(storage.read(1).expect("read mlp"), mlp.as_slice());
        storage.write(4, &[0x33_u8; 128]).expect("write final");
        storage.write(5, &[0x44_u8; 128]).expect("write logits");
        assert_eq!(storage.read(4).expect("read final"), &[0x33_u8; 128]);
        assert_eq!(storage.read(5).expect("read logits"), &[0x44_u8; 128]);
        assert_eq!(storage.len(), length);
    }
    assert!(storage.write(0, &[0u8; 129]).is_err());
}

#[test]
fn forward_scratch_plan_rejects_zero_tokens_and_capacity_overflow() {
    assert!(model_scratch_intervals(2, 8, 32, 0, Bytes::new(4)).is_err());
    let intervals = model_scratch_intervals(2, 8, 32, 4, Bytes::new(4)).expect("intervals");
    assert!(layout(&intervals, Bytes::new(32)).is_err());
}
