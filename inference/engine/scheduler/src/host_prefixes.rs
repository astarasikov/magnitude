//! Host-memory tier of the prefix cache (RTX 5080 serving patch,
//! `MAGNITUDE_HOST_PREFIX_GB=N`). The device prefix cache drops entries under
//! memory relief; on one 16 GB card that loses every conversation but the
//! last few once agent sessions grow past ~60K tokens, and each of their next
//! turns re-prefills the whole history (100K tokens: ~50-90 s). With the
//! variable set, each state the device cache retains where a later request
//! resumes is written through to host memory ([`HostPrefixes::write_through`]):
//! a prompt's boundary (`PromptBoundary`, where the conversation's next turn
//! diverges), its declared cache points and divergence points (`Branch`,
//! `UserBranch`) and a turn's end (`Terminal`); the periodic interior
//! checkpoints of a long prefill stay on the device. Only the rows past the
//! conversation's previous host copy are read from the device (whole pages),
//! and a prompt boundary or turn end its path extends is superseded (user
//! turn openings and branches stay: a compacted conversation resumes at an
//! early user turn, a sibling at a shared preamble). Entries the device cache drops for
//! capacity that have no host copy yet are copied then ([`HostPrefixes::keep`]).
//! A request whose prompt matches a host entry deeper than the device cache
//! restores it ([`HostPrefixes::best`], `ExecutorDomain::restore_resume`) and
//! resumes from it as from any cached prefix: a PCIe copy instead of the
//! prefill. Host entries are held within N GiB; the states of the
//! `MAGNITUDE_HOST_PREFIX_SESSIONS` (default 16) most recently used
//! conversations go last, the least recently used first. Unset or 0: no host
//! tier, entries are dropped as before. The tier lives with its load (the
//! owner's service), so a reload never meets entries of another layout.

use crate::prefix_cache::{
    CachePoint, PrefixCache, PrefixCacheCapacity, PrefixKey, PrefixPath, PrefixState, SpilledPrefix,
};
use magnitude_executor::{HostResume, ResumeState};
use magnitude_generation::MethodCheckpoint;
use std::collections::BTreeSet;
use std::rc::Rc;

/// The least a host entry must resume beyond the device cache's own match
/// for its restore to pay: below it the prefill of the difference is about
/// as fast as the copy and its row growth.
pub(crate) const HOST_RESTORE_GAIN: usize = 4096;

impl PrefixState for HostResume {
    /// A host entry resumes at its end only: it carries a drafter checkpoint
    /// and a boundary row like the device states it came from.
    fn forkable_at(&self, bound: usize) -> Option<usize> {
        (bound >= self.position()).then_some(self.position())
    }
}

/// A host entry chosen for a path: where it resumes and what to retain it
/// under once restored.
pub(crate) struct HostHit {
    pub position: usize,
    pub state: Rc<HostResume>,
    pub key: PrefixKey,
    pub point: CachePoint,
    pub method: MethodCheckpoint,
}

pub(crate) struct HostPrefixes {
    cache: PrefixCache<Rc<HostResume>>,
    capacity_bytes: u64,
    /// Conversations whose states go last ([`Self::fit`]).
    sessions: usize,
}

/// Conversations whose host states are evicted last unless
/// `MAGNITUDE_HOST_PREFIX_SESSIONS` says otherwise.
const DEFAULT_SESSIONS: usize = 16;

/// Host entries one conversation holds at once: its latest prompt boundary,
/// user turn opening, turn end and declared branch points (the opening of
/// its last message and of its next turn).
const ENTRIES_PER_SESSION: usize = 5;

impl HostPrefixes {
    /// The tier `MAGNITUDE_HOST_PREFIX_GB` asks for, or `None` (unset or 0).
    pub(crate) fn from_env() -> Option<Self> {
        let value = std::env::var("MAGNITUDE_HOST_PREFIX_GB").ok()?;
        let value = value.trim();
        if value.is_empty() {
            return None;
        }
        let gib: f64 = value
            .parse()
            .unwrap_or_else(|error| panic!("MAGNITUDE_HOST_PREFIX_GB={value}: {error}"));
        let sessions = std::env::var("MAGNITUDE_HOST_PREFIX_SESSIONS")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .map_or(DEFAULT_SESSIONS, |value| {
                value
                    .trim()
                    .parse()
                    .unwrap_or_else(|error| panic!("MAGNITUDE_HOST_PREFIX_SESSIONS={value}: {error}"))
            });
        Self::with_capacity((gib * f64::from(1u32 << 30)) as u64, sessions)
    }

    pub(crate) fn with_capacity(capacity_bytes: u64, sessions: usize) -> Option<Self> {
        (capacity_bytes > 0).then(|| Self {
            cache: PrefixCache::new(PrefixCacheCapacity {
                max_entries: 4096,
                workload_state_bytes: u64::MAX,
            }),
            capacity_bytes,
            sessions,
        })
    }

    /// Host memory the tier keeps alive: each buffer once, however many of its
    /// copies share it (a turn's copy shares its conversation's earlier pages).
    fn bytes(&self) -> u64 {
        let mut seen = std::collections::HashSet::new();
        self.cache
            .states()
            .flat_map(|state| state.buffers())
            .filter(|&(buffer, _)| seen.insert(buffer))
            .map(|(_, length)| length as u64)
            .sum()
    }

    /// Write a state the device cache just retained through to host memory
    /// (it stays on the device); the caller passes only the kinds the module
    /// names. The deepest host entry its path extends lends its rows
    /// ([`ResumeState::to_host_extending`]), so a turn copies only its new
    /// rows, and that entry is superseded.
    pub(crate) fn write_through(
        &mut self,
        key: PrefixKey,
        point: CachePoint,
        state: &Rc<ResumeState>,
        method: MethodCheckpoint,
    ) {
        if let Some(id) = self.id_of(&key) {
            self.cache.touch_id(id);
            return;
        }
        let base = self
            .cache
            .entries()
            .filter(|entry| entry.key().is_prefix_of(&key))
            .max_by_key(|entry| entry.position())
            .map(|entry| Rc::clone(entry.state()));
        let started = std::time::Instant::now();
        let Some(host) = state.to_host_extending(base.as_deref()) else {
            return;
        };
        self.insert(key, point, host, method, started, base.as_ref().map_or(0, |base| base.position()));
    }

    /// Keep an entry the device cache dropped for capacity that has no host
    /// copy yet (one retained before the tier wrote it through, or whose
    /// copy was dropped here): copy it unless a live holder still shares the
    /// state (then the drop frees nothing and the prefix stays on the
    /// device). Conversation states only, see the module. A state that
    /// cannot be carried (`ResumeState::to_host`) is dropped as before.
    pub(crate) fn keep(&mut self, spilled: SpilledPrefix<Rc<ResumeState>>) {
        if !matches!(spilled.point, CachePoint::Terminal | CachePoint::UserBranch | CachePoint::PromptBoundary)
            || !spilled.method.is_detached()
            || Rc::strong_count(&spilled.state) != 1
            || self.cache.contains_key(&spilled.key)
        {
            return;
        }
        let started = std::time::Instant::now();
        let Some(host) = spilled.state.to_host() else {
            return;
        };
        drop(spilled.state);
        self.insert(spilled.key, spilled.point, host, spilled.method, started, 0);
    }

    fn id_of(&self, key: &PrefixKey) -> Option<u64> {
        self.cache.entries().find(|entry| entry.key() == key).map(|entry| entry.id())
    }

    /// Cache `host` under `key`, drop the entries of the same kind it
    /// supersedes (its path extends theirs: the same conversation's earlier
    /// state), and fit the tier within its bytes ([`Self::fit`]).
    fn insert(
        &mut self,
        key: PrefixKey,
        point: CachePoint,
        host: HostResume,
        method: MethodCheckpoint,
        started: std::time::Instant,
        reused_rows: usize,
    ) {
        let (position, bytes) = (host.position(), host.bytes());
        if bytes > self.capacity_bytes {
            return;
        }
        let superseded = self
            .cache
            .entries()
            .filter(|entry| {
                // Only states a conversation's next turn replaces: its prompt
                // boundary and turn end. A user turn's opening and a branch
                // stay: a compacted or restarted conversation resumes at an
                // early user turn, a sibling at a shared preamble.
                matches!(point, CachePoint::PromptBoundary | CachePoint::Terminal)
                    && entry.point() == point
                    && entry.key() != &key
                    && entry.key().is_prefix_of(&key)
            })
            .map(|entry| entry.id())
            .collect::<Vec<_>>();
        match self.cache.retain_keyed(key, point, Rc::new(host), method) {
            Ok(outcome) if outcome.inserted() => {
                for id in &superseded {
                    self.cache.remove_id(*id);
                }
                let dropped = self.fit();
                tracing::info!(
                    position,
                    point = ?point,
                    bytes,
                    reused_rows,
                    copy_ms = started.elapsed().as_secs_f64() * 1e3,
                    superseded = superseded.len(),
                    dropped,
                    host_entries = self.cache.len(),
                    host_bytes = self.bytes(),
                    "prefix kept in host memory"
                );
            }
            Ok(_) => {}
            Err(error) => tracing::warn!(%error, "prefix not kept in host memory"),
        }
    }

    /// Hold the tier within its bytes. Victims, least recently used first
    /// within each rank: every entry but a user turn opening (those outside
    /// the newest `sessions *` [`ENTRIES_PER_SESSION`] first), then the
    /// openings in the same order. Kind outranks recency: an old opening is
    /// exactly what a compacted conversation resumes from. A user turn's
    /// opening is where a compacted or restarted conversation resumes, a
    /// handful per conversation; the branch points every request declares
    /// are many and lose their worth once later turns exist. Returns how many
    /// entries were dropped.
    fn fit(&mut self) -> usize {
        let mut dropped = 0;
        while self.bytes() > self.capacity_bytes {
            let mut by_recency = self
                .cache
                .entries()
                .map(|entry| (entry.last_use(), entry.id(), entry.point() == CachePoint::UserBranch))
                .collect::<Vec<_>>();
            by_recency.sort_unstable();
            let unprotected = by_recency.len().saturating_sub(self.sessions.saturating_mul(ENTRIES_PER_SESSION));
            let victim = by_recency
                .iter()
                .enumerate()
                .min_by_key(|&(index, &(last_use, _, opening))| (opening, index >= unprotected, last_use))
                .map(|(_, &(_, id, _))| id);
            match victim {
                Some(id) if self.cache.remove_id(id) => dropped += 1,
                _ => break,
            }
        }
        dropped
    }

    /// The host entry `path` resumes deepest from below `bound`, when it
    /// resumes at least [`HOST_RESTORE_GAIN`] beyond `device` (the device
    /// cache's own match).
    pub(crate) fn best(&self, path: PrefixPath, bound: usize, device: usize) -> Option<HostHit> {
        let (entry, position) = self.cache.peek(path, bound)?;
        (position >= device + HOST_RESTORE_GAIN).then(|| HostHit {
            position,
            state: Rc::clone(entry.state()),
            key: entry.key().clone(),
            point: entry.point(),
            method: entry.method().clone(),
        })
    }

    /// The deepest host entries sharing `path`, and why they are not resumed
    /// from ([`PrefixCache::explain`]).
    pub(crate) fn explain(&self, path: PrefixPath, bound: usize) -> String {
        self.cache
            .explain(path, bound, 3)
            .into_iter()
            .map(|(position, point, shared, reason)| format!("{point:?}@{position} shares {shared}: {reason}"))
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Count a restore of the entry `path` resumes from as its use, so the
    /// host tier keeps what is restored over what is not.
    pub(crate) fn touch(&mut self, path: PrefixPath, bound: usize) {
        let _ = self.cache.lookup(path, bound);
    }
}
