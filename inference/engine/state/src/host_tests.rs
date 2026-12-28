//! Host copies of checkpoints (RTX 5080 serving patch, host prefix tier): a checkpoint copied to host memory
//! ([`StateCheckpoint::to_host`]) and restored into a fresh store ([`StateStore::restore_from_host`]) holds the same
//! rows, byte for byte and in the same logical order, at the same position; a copy reusing an earlier copy of a
//! shorter path ([`StateCheckpoint::to_host_extending`]) equals a full copy.

use super::*;

const TOKEN: HistoryDomainId = HistoryDomainId(0);
const WINDOW: HistoryDomainId = HistoryDomainId(1);

/// A Token domain (layer 0) and a Window(8) domain (layer 1) of 4-wide dense F32 rows.
fn store(device: OwnDevice) -> StoreBindings {
    let component = |layer| {
        ComponentDescriptor::new(LayerRef::Target(layer), CodecSpec::dense(DType::F32, 4, 4), 1).unwrap()
    };
    device
        .store(
            4096,
            16,
            vec![
                HistoryDomainPlan {
                    layout: HistoryDomainLayout::Token {
                        components: vec![component(0)],
                    },
                    logical_rows: 4096,
                },
                HistoryDomainPlan {
                    layout: HistoryDomainLayout::Window {
                        rows: 8,
                        components: vec![component(1)],
                    },
                    logical_rows: 512,
                },
            ],
            vec![],
            BankCapacity {
                active: 4,
                in_flight: 4,
                retained: 4,
            },
        )
        .unwrap()
        .1
}

fn advance(store: &mut StoreBindings, mut state: SequenceState, rows: usize) -> SequenceState {
    // In steps of at most the store's planned advance (16), as the engine advances.
    let mut left = rows;
    while left > 0 {
        let step = left.min(16);
        store
            .provision(&state.demands(step), 0)
            .unwrap_or_else(|error| panic!("advance from {} by {step}: {error:?}; free token {} window {}", state.position(), store.free_rows(TOKEN), store.free_rows(WINDOW)));
        let advance = OwnedStateAdvance::begin(state, step).ok().unwrap();
        let OwnedAdvanceResolution::Committed(next) = advance.commit_all().ok().unwrap() else {
            panic!("an attention advance commits");
        };
        state = next;
        left -= step;
    }
    state
}

/// The bytes a plane's rows hold, in the history's logical order.
fn rows(store: &StateStore, ranges: &[(usize, usize)], domain: HistoryDomainId) -> Vec<Vec<u8>> {
    let planes = store.history_planes().unwrap();
    planes
        .iter()
        .filter(|plane| plane.domain == domain)
        .map(|plane| {
            let mut bytes = Vec::new();
            for &(start, count) in ranges {
                for (from, to) in slab_pieces(start, count, plane.slab_rows as usize) {
                    bytes.extend(plane.buffer.physical_slab_slice(from, to).unwrap().read_to_host().unwrap());
                }
            }
            bytes
        })
        .collect()
}

/// Write each row of the history a value of its logical position and plane, so a misplaced row shows.
fn stamp(store: &StateStore, state: &SequenceState) {
    for plane in store.history_planes().unwrap() {
        let domain = plane.domain;
        let mut logical = state.history_start(domain);
        for (start, count) in state.history_ranges(domain) {
            for (from, to) in slab_pieces(start, count, plane.slab_rows as usize) {
                let rows = (to - from) as usize;
                let bytes = (0..rows * plane.row_bytes)
                    .map(|byte| ((logical + byte / plane.row_bytes) * 7 + plane.plane_index * 131 + byte % plane.row_bytes) as u8)
                    .collect::<Vec<_>>();
                plane.buffer.physical_slab_slice(from, to).unwrap().write_from_host(&bytes).unwrap();
                logical += rows;
            }
        }
    }
}

#[test]
fn a_host_copy_restores_the_same_rows_in_a_fresh_store() {
    let mut source = store(OwnDevice::cpu());
    let fresh = source.create().unwrap();
    let state = advance(&mut source, fresh, 200);
    stamp(&source, &state);
    let checkpoint = state.checkpoint();
    let host = checkpoint.to_host().unwrap().expect("an attention-only store is carried");
    assert_eq!(host.position(), 200);

    let mut target = store(OwnDevice::cpu());
    target.provision(&target.restore_demands(&host), 0).unwrap();
    let restored = target.restore_from_host(&host).unwrap();
    assert_eq!(restored.position(), checkpoint.position());
    for domain in [TOKEN, WINDOW] {
        assert_eq!(restored.history_start(domain), checkpoint.history_start(domain));
        assert_eq!(
            rows(&target, &restored.history_ranges(domain), domain),
            rows(&source, &checkpoint.history_ranges(domain), domain),
            "domain {domain:?} restored byte for byte in logical order"
        );
    }
    // The window keeps only its last rows; the Token domain every row.
    assert_eq!(restored.history_ranges(WINDOW).iter().map(|&(_, count)| count).sum::<usize>(), 8);
    assert_eq!(restored.history_ranges(TOKEN).iter().map(|&(_, count)| count).sum::<usize>(), 200);
}

#[test]
fn an_incremental_copy_equals_a_full_copy() {
    let mut source = store(OwnDevice::cpu());
    let fresh = source.create().unwrap();
    let shorter = advance(&mut source, fresh, 150);
    stamp(&source, &shorter);
    let base = shorter.checkpoint().to_host().unwrap().unwrap();
    let longer = advance(&mut source, shorter, 120);
    stamp(&source, &longer);
    let checkpoint = longer.checkpoint();
    assert_eq!(
        checkpoint.to_host_extending(Some(&base)).unwrap().unwrap(),
        checkpoint.to_host().unwrap().unwrap(),
        "reusing the shorter path's pages changes no byte"
    );
}

#[test]
fn a_host_copy_restores_only_into_the_same_layout() {
    let mut source = store(OwnDevice::cpu());
    let fresh = source.create().unwrap();
    let state = advance(&mut source, fresh, 40);
    let host = state.checkpoint().to_host().unwrap().unwrap();
    let other = OwnDevice::cpu()
        .store(
            512,
            16,
            vec![HistoryDomainPlan {
                layout: HistoryDomainLayout::Token {
                    components: vec![
                        ComponentDescriptor::new(LayerRef::Target(0), CodecSpec::dense(DType::F32, 4, 4), 1).unwrap(),
                    ],
                },
                logical_rows: 512,
            }],
            vec![],
            BankCapacity {
                active: 4,
                in_flight: 4,
                retained: 4,
            },
        )
        .unwrap()
        .1;
    assert!(other.restore_from_host(&host).is_err(), "a store of another layout refuses the copy");
}

#[test]
fn an_incremental_copy_shares_the_earlier_copys_buffers() {
    let mut source = store(OwnDevice::cpu());
    let fresh = source.create().unwrap();
    let shorter = advance(&mut source, fresh, 2000);
    let base = shorter.checkpoint().to_host().unwrap().unwrap();
    let longer = advance(&mut source, shorter, 100);
    let extended = longer.checkpoint().to_host_extending(Some(&base)).unwrap().unwrap();
    let unique = base
        .buffers()
        .chain(extended.buffers())
        .collect::<std::collections::HashMap<_, _>>()
        .values()
        .sum::<usize>() as u64;
    assert!(
        unique < base.bytes() + extended.bytes() * 3 / 4,
        "the extending copy holds the base's pages by reference: {unique} unique vs {} + {} logical",
        base.bytes(),
        extended.bytes()
    );
}
