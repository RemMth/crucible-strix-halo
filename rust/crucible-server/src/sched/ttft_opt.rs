//! TTFT-oriented scheduler, prefix-index, and request-prep helpers.
//!
//! All three policies are lossless: they change admission order, eviction victims, and CPU overlap
//! only. Token IDs and engine numerics stay the same. Each policy has a CLI rollback.

use super::job::SchedJob;
use super::lines::int_of;
use crate::pyval::as_f64;
use crucible_chat::Value;
use std::collections::HashMap;
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;

/// Default uncached-token ceiling for ShortRequestFirst (`--short-first-tokens`).
pub const DEFAULT_SHORT_FIRST_TOKENS: i64 = 2048;
/// Default anti-starvation wait for a long prefill (`--short-first-max-wait-ms`).
pub const DEFAULT_SHORT_FIRST_MAX_WAIT_MS: i64 = 5000;

/// Runtime knobs copied onto the batch worker and the HTTP service.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TtftOptConfig {
    /// Uncached prompt tokens at or below this value count as short. `0` disables ShortRequestFirst.
    pub short_first_tokens: i64,
    /// Promote a long waiting prefill after this many milliseconds.
    pub short_first_max_wait_ms: i64,
    /// `true` selects adaptive prefix eviction; `false` selects plain LRU.
    pub prefix_evict_app: bool,
    /// Overlap CPU prep and use the incremental prefix index.
    pub async_prep: bool,
}

impl Default for TtftOptConfig {
    fn default() -> Self {
        Self {
            short_first_tokens: DEFAULT_SHORT_FIRST_TOKENS,
            short_first_max_wait_ms: DEFAULT_SHORT_FIRST_MAX_WAIT_MS,
            prefix_evict_app: true,
            async_prep: true,
        }
    }
}

impl TtftOptConfig {
    pub fn short_first_enabled(&self) -> bool {
        self.short_first_tokens > 0
    }

    pub fn max_wait_s(&self) -> f64 {
        (self.short_first_max_wait_ms.max(0) as f64) / 1000.0
    }
}

/// Uncached prompt tokens: prompt length minus a known reusable prefix.
pub fn uncached_tokens(job: &SchedJob) -> i64 {
    let prompt = job.ids_len().max(0);
    let cached = int_of(job.payload.fields.get("cache_prefix_tokens")).unwrap_or(0).max(0);
    (prompt - cached.min(prompt)).max(0)
}

pub fn queued_at(job: &SchedJob) -> f64 {
    job.turn_get("t_submit").as_ref().and_then(|v| as_f64(Some(v))).unwrap_or(0.0)
}

/// Admission / pending-prefill order: overdue longs, then shorts, then remaining longs. FIFO inside each band.
pub fn short_first_order(jobs: &[Arc<SchedJob>], now: f64, cfg: &TtftOptConfig) -> Vec<usize> {
    if !cfg.short_first_enabled() || jobs.len() <= 1 {
        return (0..jobs.len()).collect();
    }
    let wait_cap = cfg.max_wait_s();
    let mut overdue = Vec::new();
    let mut shorts = Vec::new();
    let mut longs = Vec::new();
    for (idx, job) in jobs.iter().enumerate() {
        let waited = (now - queued_at(job)).max(0.0);
        let short = uncached_tokens(job) <= cfg.short_first_tokens;
        if !short && wait_cap > 0.0 && waited >= wait_cap {
            overdue.push(idx);
        } else if short {
            shorts.push(idx);
        } else {
            longs.push(idx);
        }
    }
    overdue.into_iter().chain(shorts).chain(longs).collect()
}

/// Pending-prefill pick used when ShortRequestFirst is on.
pub fn short_first_prefill(
    now: f64,
    pending: &[(u64, i64, f64, bool)],
    cfg: &TtftOptConfig,
) -> Option<u64> {
    if pending.is_empty() {
        return None;
    }
    if let Some((id, _, _, _)) = pending.iter().filter(|item| item.3).min_by(|a, b| {
        a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0))
    }) {
        return Some(*id);
    }
    if !cfg.short_first_enabled() {
        return None;
    }
    let wait_cap = cfg.max_wait_s();
    let overdue = pending.iter().filter(|item| {
        item.1 > cfg.short_first_tokens && wait_cap > 0.0 && (now - item.2).max(0.0) >= wait_cap
    });
    if let Some((id, _, _, _)) = overdue.min_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0))) {
        return Some(*id);
    }
    if let Some((id, _, _, _)) = pending
        .iter()
        .filter(|item| item.1 <= cfg.short_first_tokens)
        .min_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.total_cmp(&b.2)).then_with(|| a.0.cmp(&b.0)))
    {
        return Some(*id);
    }
    None
}

/// Fingerprint of a prompt head, used as the incremental prefix-index bucket.
pub fn prefix_fingerprint(ids: &[i64], take: usize) -> u64 {
    let n = take.min(ids.len()).max(1).min(ids.len());
    let mut hash = 0xcbf29ce484222325u64;
    for &id in ids.iter().take(n) {
        hash ^= id as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

pub fn job_ids(job: &SchedJob) -> Vec<i64> {
    if let Some(prompt) = &job.payload.prompt {
        return prompt.ids().to_vec();
    }
    match job.payload.fields.get("ids") {
        Some(Value::List(ids)) => ids.iter().filter_map(|v| int_of(Some(v))).collect(),
        _ => Vec::new(),
    }
}

/// Incremental map from prefix fingerprint to waiting / active job keys.
#[derive(Clone, Debug, Default)]
pub struct PrefixIndex {
    buckets: HashMap<u64, Vec<usize>>,
    keys: HashMap<usize, u64>,
}

impl PrefixIndex {
    pub fn insert(&mut self, key: usize, fingerprint: u64) {
        self.remove(key);
        self.keys.insert(key, fingerprint);
        self.buckets.entry(fingerprint).or_default().push(key);
    }

    pub fn remove(&mut self, key: usize) {
        let Some(fingerprint) = self.keys.remove(&key) else { return };
        if let Some(bucket) = self.buckets.get_mut(&fingerprint) {
            bucket.retain(|item| *item != key);
            if bucket.is_empty() {
                self.buckets.remove(&fingerprint);
            }
        }
    }

    pub fn peers(&self, fingerprint: u64) -> &[usize] {
        self.buckets.get(&fingerprint).map(Vec::as_slice).unwrap_or(&[])
    }

    pub fn clear(&mut self) {
        self.buckets.clear();
        self.keys.clear();
    }
}

type PrepJob = Box<dyn FnOnce() + Send>;

struct PrepPool {
    tx: Mutex<Sender<PrepJob>>,
}

fn prep_pool() -> &'static PrepPool {
    static POOL: OnceLock<PrepPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<PrepJob>();
        let rx = Arc::new(Mutex::new(rx));
        let workers = thread::available_parallelism().map(|n| n.get().clamp(2, 8)).unwrap_or(4);
        for i in 0..workers {
            let rx = Arc::clone(&rx);
            let _ = thread::Builder::new().name(format!("crucible-prep-{i}")).spawn(move || loop {
                let job = {
                    let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                    guard.recv()
                };
                match job {
                    Ok(job) => job(),
                    Err(_) => break,
                }
            });
        }
        PrepPool { tx: Mutex::new(tx) }
    })
}

/// Run CPU-side request prep on the pool when `enabled`, otherwise inline on the caller.
pub fn run_prep<T, F>(enabled: bool, work: F) -> T
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    if !enabled {
        return work();
    }
    let slot = Arc::new(Mutex::new(Some(work)));
    let worker_slot = Arc::clone(&slot);
    let (tx, rx) = mpsc::sync_channel(1);
    let job = Box::new(move || {
        if let Some(work) = worker_slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = tx.send(work());
        }
    });
    if prep_pool().tx.lock().unwrap_or_else(|e| e.into_inner()).send(job).is_err() {
        return slot.lock().unwrap_or_else(|e| e.into_inner()).take().expect("prep work")();
    }
    match rx.recv() {
        Ok(value) => value,
        Err(_) => slot.lock().unwrap_or_else(|e| e.into_inner()).take().expect("prep work")(),
    }
}
