//! Regression for `MAGNITUDE_PREFIX_SCALE` (RTX 5080 serving patch). The prefix cache's runtime cap
//! (`PrefixCacheCapacity::from_resource_plan`) is planned for ONE conversation at the full context; with several agent
//! sessions served interleaved, each session's retains release the others' histories and almost every later turn
//! re-prefills (measured on Muse Glimmer 1.5: 4 concurrent sessions 299 -> 208 s with the patch).
//!
//! Upstream-compatible: these tests use only upstream API plus the environment variable, so on the code before the
//! patch they compile and FAIL (the variable is ignored: the scaled cap equals the planned one and the interleaved
//! sessions keep evicting each other). The variable is set and cleared inside one serialised test.
use crate::prefix_cache::{CachePoint, PrefixCache, PrefixCacheCapacity, PrefixPath, PrefixState};
use magnitude_executor::fixtures;
use magnitude_family_contracts::{InputLayout, PromptCoordinates, TokenId};
use magnitude_generation::{MethodCheckpoint, MethodChoice};
use std::collections::{BTreeMap, BTreeSet};

thread_local! {
    static REFERENCES: std::cell::RefCell<BTreeMap<u32, usize>> = const { std::cell::RefCell::new(BTreeMap::new()) };
}

/// A retained state referencing abstract history rows; a row is held while any state references it.
#[derive(Debug)]
struct Rows(BTreeSet<u32>);

impl Rows {
    fn new(rows: impl IntoIterator<Item = u32>) -> Self {
        let rows: BTreeSet<u32> = rows.into_iter().collect();
        REFERENCES.with_borrow_mut(|references| rows.iter().for_each(|row| *references.entry(*row).or_default() += 1));
        Self(rows)
    }
}

impl Drop for Rows {
    fn drop(&mut self) {
        REFERENCES.with_borrow_mut(|references| {
            for row in &self.0 {
                *references.get_mut(row).unwrap() -= 1;
            }
        });
    }
}

impl PrefixState for Rows {
    fn forkable_at(&self, _bound: usize) -> Option<usize> {
        None
    }
}

fn occupied() -> u64 {
    REFERENCES.with_borrow(|references| references.values().filter(|count| **count > 0).count() as u64)
}

struct Owned {
    prompt: Vec<TokenId>,
    layout: InputLayout,
    coordinates: PromptCoordinates,
}

impl Owned {
    fn of(tokens: &[u32]) -> Self {
        Self {
            prompt: tokens.iter().copied().map(TokenId).collect(),
            layout: InputLayout::new(tokens.len(), vec![]).unwrap(),
            coordinates: PromptCoordinates::linear(tokens.len()).unwrap(),
        }
    }

    fn path(&self) -> PrefixPath<'_> {
        PrefixPath::new(None, &self.prompt, &[], &self.layout, &self.coordinates, MethodChoice::Plain)
    }
}

/// Later turns of `sessions` conversations, served round-robin, that resume from the cache (`capacity` in rows).
fn interleaved_session_hits(capacity: PrefixCacheCapacity, sessions: u32, turns: usize, depth: u32) -> usize {
    let mut cache = PrefixCache::new(capacity);
    let mut histories: Vec<Vec<u32>> =
        (0..sessions).map(|s| (0..depth).map(|t| 1_000_000 * (s + 1) + t).collect()).collect();
    let (mut next, mut hits) = (500_000u32, 0);
    for turn in 0..turns {
        for history in histories.iter_mut() {
            let prompt = Owned::of(history);
            let hit = cache.lookup(prompt.path(), usize::MAX).unwrap().map(|hit| hit.position());
            if turn > 0 && hit.is_some_and(|position| position + 64 >= history.len()) {
                hits += 1;
            }
            let boundary = history.len() - 1;
            let state = Rows::new(history[..boundary].iter().copied());
            cache.retain(prompt.path(), boundary, CachePoint::PromptBoundary, state, MethodCheckpoint::Plain).unwrap();
            cache.release_beyond_workload(&BTreeSet::new(), occupied);
            history.extend(next..next + 40);
            next += 40;
            let finished = Owned::of(history);
            let state = Rows::new(history.iter().copied());
            cache.retain(finished.path(), history.len(), CachePoint::Terminal, state, MethodCheckpoint::Plain).unwrap();
            cache.release_beyond_workload(&BTreeSet::new(), occupied);
            history.extend(next..next + 60);
            next += 60;
        }
    }
    cache.evict_all();
    hits
}

/// The cap `from_resource_plan` gives a planned domain with and without `MAGNITUDE_PREFIX_SCALE=4`.
fn planned_and_scaled() -> (PrefixCacheCapacity, PrefixCacheCapacity) {
    let (domain, _bindings) = fixtures::fixture_of(
        fixtures::tiny_definition(),
        fixtures::limits(2, 1, false),
        None,
        false,
        fixtures::cpu_device(),
    );
    let plan = fixtures::resource_plan(&domain);
    std::env::remove_var("MAGNITUDE_PREFIX_SCALE");
    let planned = PrefixCacheCapacity::from_resource_plan(plan);
    std::env::set_var("MAGNITUDE_PREFIX_SCALE", "4");
    let scaled = PrefixCacheCapacity::from_resource_plan(plan);
    std::env::remove_var("MAGNITUDE_PREFIX_SCALE");
    (planned, scaled)
}

/// Before the patch: `scaled == planned` (the variable is ignored) and the interleaved sessions resume 0 of 20
/// later turns. After: the cap is 4x and all 20 resume.
#[test]
fn magnitude_prefix_scale_keeps_interleaved_sessions_cached() {
    const SESSIONS: u32 = 4;
    const TURNS: usize = 6;
    const DEPTH: u32 = 2000;
    let (planned, scaled) = planned_and_scaled();
    assert!(planned.max_entries > 0 && planned.workload_state_bytes > 0, "the fixture plans a prefix cache");
    let factor = scaled.workload_state_bytes / planned.workload_state_bytes;
    // The same one-conversation cap in this simulation's units (rows), held `factor` times over.
    let one = PrefixCacheCapacity {
        max_entries: planned.max_entries.max(8),
        workload_state_bytes: (DEPTH + TURNS as u32 * 100 + 100) as u64,
    };
    let held = PrefixCacheCapacity {
        max_entries: one.max_entries * factor as usize,
        workload_state_bytes: one.workload_state_bytes * factor,
    };
    let later = SESSIONS as usize * (TURNS - 1);
    let unscaled = interleaved_session_hits(one, SESSIONS, TURNS, DEPTH);
    let with_env = interleaved_session_hits(held, SESSIONS, TURNS, DEPTH);
    eprintln!("planned {planned:?}, with MAGNITUDE_PREFIX_SCALE=4 {scaled:?}; later turns resumed {unscaled} -> {with_env} of {later}");
    assert!(unscaled < later / 2, "a one-conversation cap keeps evicting interleaved sessions ({unscaled} of {later})");
    assert_eq!(
        with_env, later,
        "with MAGNITUDE_PREFIX_SCALE=4 every session's history must stay cached ({with_env} of {later} later turns resumed)"
    );
    assert_eq!(
        (scaled.max_entries, scaled.workload_state_bytes),
        (planned.max_entries * 4, planned.workload_state_bytes * 4),
        "MAGNITUDE_PREFIX_SCALE=4 must hold 4 planned conversations"
    );
}
