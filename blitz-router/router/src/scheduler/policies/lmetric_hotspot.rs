//! Paper §5.2's two-phase detector, with explicitly versioned local conventions.
//! Base LMetric stays in lmetric.rs. Counts are over all Append arrivals, not
//! only routed/cache-hit requests. A decision preview never advances a streak.
use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

use policy_dsl::policy;
use serde::Serialize;

use super::{dsl_runtime::Observation, Entry};
use crate::policy_parameters::{lmetric_hotspot_config, LmetricHotspotConfig};

policy! {
    name: LmetricHotspotQ,
    gctx: HotspotContext,
    on_arrival: { gctx.observe_entry(entry); },
    body: { lmetric_hotspot_select(entry, &observations, gctx) },
    after_extra: { gctx.commit(entry.request.request_id, chosen); },
}

/// Chained block hash includes every preceding token. The model/tokenizer are
/// scoped to this single-model Router process; block size is part of identity.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, Serialize)]
pub(crate) struct ClassKey {
    pub block_size: usize,
    pub prefix_blocks: usize,
    pub hash: u64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct Candidate {
    pub engine: usize,
    pub generation: u64,
    pub queued_tokens: usize,
    pub bs: usize,
    pub block_size: usize,
    pub hit_blocks: usize,
    // Decimal strings keep large integer scores exact in JSON consumers.
    pub score: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Confirmation {
    armed: bool,
    streak: usize,
    // Includes non-hot routable members and backend generations as well.
    signature: Vec<(usize, bool, u64)>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct Decision {
    pub schema_version: u32,
    pub request_id: u64,
    pub now_ns: u64,
    pub class: Option<ClassKey>,
    pub window_requests: usize,
    pub class_requests: usize,
    pub window_complete: bool,
    pub input_tokens: usize,
    pub min_hit_ratio: f64,
    pub candidates: Vec<Candidate>,
    pub hot: Vec<usize>,
    pub alarm: bool,
    pub streak_before: usize,
    pub streak_observed: usize,
    pub threshold: usize,
    pub diverted: bool,
    pub chosen: Option<usize>,
    pub reason: &'static str,
    #[serde(skip)]
    next: Confirmation,
}

struct Arrival {
    at: Duration,
    request_id: u64,
    class: Option<ClassKey>,
}

pub(crate) struct HotspotContext {
    config: LmetricHotspotConfig,
    origin: Instant,
    arrivals: VecDeque<Arrival>,
    request_ids: HashSet<u64>,
    counts: HashMap<ClassKey, usize>,
    confirmations: HashMap<ClassKey, Confirmation>,
    incomplete_until: Duration,
    pending: Option<Decision>,
}

impl Default for HotspotContext {
    fn default() -> Self {
        Self::new(lmetric_hotspot_config())
    }
}

impl HotspotContext {
    pub(crate) fn new(config: LmetricHotspotConfig) -> Self {
        config.validate().expect("validated hotspot configuration");
        Self {
            config,
            origin: Instant::now(),
            arrivals: VecDeque::new(),
            request_ids: HashSet::new(),
            counts: HashMap::new(),
            confirmations: HashMap::new(),
            incomplete_until: Duration::ZERO,
            pending: None,
        }
    }

    fn class_key(&self, entry: &Entry) -> Option<ClassKey> {
        let block_size = entry.block_hash_state.get_block_size();
        if block_size == 0 || self.config.prefix_tokens % block_size != 0 {
            return None;
        }
        let prefix_blocks = self.config.prefix_tokens / block_size;
        let hash = *entry.block_hash_state.get_hashes().get(prefix_blocks.checked_sub(1)?)?;
        Some(ClassKey { block_size, prefix_blocks, hash })
    }

    pub(crate) fn observe_entry(&mut self, entry: &Entry) {
        self.observe(entry.request.request_id, self.class_key(entry), self.origin.elapsed());
    }

    /// Window is (now-W, now]. A capacity truncation suppresses intervention
    /// until all discarded arrivals would have expired naturally.
    fn observe(&mut self, request_id: u64, class: Option<ClassKey>, now: Duration) {
        self.expire(now);
        if !self.request_ids.insert(request_id) {
            return;
        }
        self.arrivals.push_back(Arrival { at: now, request_id, class });
        if let Some(key) = class {
            *self.counts.entry(key).or_default() += 1;
        }
        if self.arrivals.len() > self.config.max_window_requests {
            let removed = self.pop_oldest().expect("nonempty bounded window");
            self.incomplete_until = self
                .incomplete_until
                .max(removed.at + Duration::from_secs(self.config.window_seconds));
            // No stale confirmation may survive an unobserved/truncated window.
            self.confirmations.clear();
        }
        let event = serde_json::json!({"schema_version": 1, "request_id": request_id,
            "now_ns": nanos(now), "class": class, "window_seconds": self.config.window_seconds,
            "max_window_requests": self.config.max_window_requests,
            "window_requests": self.arrivals.len(), "window_complete": now >= self.incomplete_until});
        tracing::info!(target: "scheduling", state = %event, "LMETRIC_ARRIVAL");
    }

    fn pop_oldest(&mut self) -> Option<Arrival> {
        let old = self.arrivals.pop_front()?;
        self.request_ids.remove(&old.request_id);
        if let Some(key) = old.class {
            let count = self.counts.get_mut(&key).expect("arrival/count consistency");
            *count -= 1;
            if *count == 0 {
                self.counts.remove(&key);
                self.confirmations.remove(&key);
            }
        }
        Some(old)
    }

    fn expire(&mut self, now: Duration) {
        let window = Duration::from_secs(self.config.window_seconds);
        while self.arrivals.front().is_some_and(|a| now.saturating_sub(a.at) >= window) {
            self.pop_oldest();
        }
    }

    pub(crate) fn select(&mut self, entry: &Entry, observations: &[Observation]) -> Option<usize> {
        let candidates = observations
            .iter()
            .filter(|o| o.routing_enabled)
            .map(|o| Candidate {
                engine: o.idx,
                generation: o.engine_generation,
                hit_blocks: o.hit_blocks,
                queued_tokens: o.queued_tokens.max(0) as usize,
                bs: o.bs,
                block_size: o.block_size,
                score: ((o.queued_tokens.max(0) as u128
                    + entry.request.input_tokens.len().saturating_sub(o.hit_blocks * o.block_size)
                        as u128)
                    * (o.bs as u128 + 1))
                    .to_string(),
            })
            .collect();
        let decision = self.preview(
            entry.request.request_id,
            self.class_key(entry),
            entry.request.input_tokens.len(),
            candidates,
            self.origin.elapsed(),
        );
        let chosen = decision.chosen;
        self.pending = Some(decision);
        chosen
    }

    fn preview(
        &mut self,
        request_id: u64,
        class: Option<ClassKey>,
        input_tokens: usize,
        mut candidates: Vec<Candidate>,
        now: Duration,
    ) -> Decision {
        self.expire(now);
        candidates.sort_by_key(|c| c.engine);
        let best = |group: &[&Candidate]| {
            group
                .iter()
                .min_by_key(|c| (c.score.parse::<u128>().expect("integer score"), c.engine))
                .map(|c| c.engine)
        };
        let all: Vec<_> = candidates.iter().collect();
        let mut result = Decision {
            schema_version: 1,
            request_id,
            now_ns: nanos(now),
            class,
            window_requests: self.arrivals.len(),
            class_requests: class.and_then(|k| self.counts.get(&k).copied()).unwrap_or(0),
            window_complete: now >= self.incomplete_until,
            input_tokens,
            min_hit_ratio: self.config.min_hit_ratio,
            candidates: candidates.clone(),
            hot: vec![],
            alarm: false,
            streak_before: 0,
            streak_observed: 0,
            threshold: 0,
            diverted: false,
            chosen: best(&all),
            reason: "unclassified",
            next: Confirmation::default(),
        };
        let Some(key) = class else {
            return result;
        };
        let hot: Vec<_> = candidates.iter().filter(|c| c.hit_blocks >= key.prefix_blocks).collect();
        let cold: Vec<_> = candidates.iter().filter(|c| c.hit_blocks < key.prefix_blocks).collect();
        result.hot = hot.iter().map(|c| c.engine).collect();
        result.threshold = 2 * hot.len();
        result.reason = if !result.window_complete {
            "window_truncated"
        } else if !self.request_ids.contains(&request_id) {
            "arrival_not_in_window"
        } else if hot.is_empty() {
            "no_cached_class_prefix"
        } else if cold.is_empty() {
            "all_routable_replicas_cache_prefix"
        } else if input_tokens == 0
            || candidates.iter().map(|c| c.hit_blocks).max().unwrap_or(0) as f64
                * key.block_size as f64
                / (input_tokens as f64)
                < self.config.min_hit_ratio
        {
            "below_hit_gate"
        } else {
            "within_cache_coverage"
        };
        if result.reason != "within_cache_coverage" {
            return result;
        }
        // x/(1-x) > |M|/(N-|M|), without division or floating point.
        result.alarm = (result.class_requests as u128) * (candidates.len() as u128)
            > (result.window_requests as u128) * (hot.len() as u128);
        if !result.alarm {
            return result;
        }
        let signature: Vec<_> = candidates
            .iter()
            .map(|c| (c.engine, c.hit_blocks >= key.prefix_blocks, c.generation))
            .collect();
        let previous = self.confirmations.get(&key).cloned().unwrap_or_default();
        result.next = Confirmation { armed: true, streak: 0, signature: signature.clone() };
        if !previous.armed || previous.signature != signature {
            // The paper says *subsequent* class requests after the alarm.
            result.reason = "alarm_armed";
            return result;
        }
        result.streak_before = previous.streak;
        let hot_best = hot.iter().map(|c| c.score.parse::<u128>().unwrap()).min().unwrap();
        let cold_best = cold.iter().map(|c| c.score.parse::<u128>().unwrap()).min().unwrap();
        if hot_best <= cold_best {
            result.streak_observed = previous.streak + 1;
            result.diverted = result.streak_observed >= result.threshold;
            result.next.streak = if result.diverted { 0 } else { result.streak_observed };
            result.reason = if result.diverted { "confirmed_diversion" } else { "confirming" };
            if result.diverted {
                result.chosen = best(&cold);
            }
        } else {
            result.reason = "score_already_balances";
        }
        result
    }

    pub(crate) fn commit(&mut self, request_id: u64, chosen: usize) {
        let decision = self.pending.take().expect("hotspot preview precedes commit");
        assert_eq!(decision.request_id, request_id);
        assert_eq!(decision.chosen, Some(chosen));
        if let Some(key) = decision.class {
            if decision.alarm {
                self.confirmations.insert(key, decision.next.clone());
            } else {
                self.confirmations.remove(&key);
            }
        }
        let state = serde_json::to_string(&decision).expect("serializable hotspot audit record");
        tracing::info!(target: "scheduling", state = %state, "LMETRIC_HOTSPOT");
        if decision.alarm {
            metrics::counter!("blitz_lmetric_hotspot_alarm_requests_total", 1);
        }
        if decision.diverted {
            metrics::counter!("blitz_lmetric_hotspot_diversions_total", 1);
        }
    }
}

fn nanos(time: Duration) -> u64 {
    time.as_nanos().min(u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests;
