//! TTFT-gated prefix affinity for the independent lmetric-m2 build.
use std::{cmp::Ordering, sync::Arc};

use serde::Deserialize;
use tokio::sync::Mutex;

use super::{
    dsl_runtime::{
        apply_guarded_after, capture_observations, new_tokens, queued_tokens, Observation,
    },
    policy_trait::Policy,
    Entry,
};
use crate::ScheduleContext;

const TTFT_BUDGET_MS: f64 = 250.0;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Cost {
    intercept_ms: f64,
    waiting_ms: f64,
    active_ms: f64,
    prefill_token_ms: f64,
    margin_ms: f64,
    safety_factor: f64,
}

impl Default for Cost {
    fn default() -> Self {
        let path = std::env::var("LMETRIC_M2_COST")
            .expect("set LMETRIC_M2_COST to a 14B calibration file");
        let cfg: Self = serde_json::from_reader(std::fs::File::open(path).expect("open M2 costs"))
            .expect("parse M2 costs");
        assert!(
            [cfg.intercept_ms, cfg.waiting_ms, cfg.active_ms, cfg.prefill_token_ms, cfg.margin_ms]
                .into_iter()
                .all(|value| value.is_finite() && value >= 0.0)
                && cfg.prefill_token_ms > 0.0
                && cfg.safety_factor.is_finite()
                && cfg.safety_factor >= 1.0,
            "M2 costs must be nonnegative, with positive prefill cost and safety factor >= 1"
        );
        cfg
    }
}

struct Candidate<'a> {
    observation: &'a Observation,
    queue_ms: f64,
    miss_ms: f64,
    ttft_ms: f64,
}

fn by_cost(a: &Candidate<'_>, b: &Candidate<'_>) -> Ordering {
    (a.queue_ms + a.miss_ms)
        .total_cmp(&(b.queue_ms + b.miss_ms))
        .then_with(|| b.observation.hit_blocks.cmp(&a.observation.hit_blocks))
        .then_with(|| a.observation.idx.cmp(&b.observation.idx))
}

fn choose<'a>(candidates: &'a [Candidate<'a>]) -> Option<(&'a Candidate<'a>, &'static str, usize)> {
    let deepest = candidates.iter().map(|c| c.observation.hit_blocks).max()?;
    let eligible = || candidates.iter().filter(|c| c.ttft_ms <= TTFT_BUDGET_MS);
    let pack = eligible()
        .filter(|c| deepest > 0 && c.observation.hit_blocks == deepest)
        .min_by(|a, b| by_cost(a, b));
    let (chosen, decision) = if let Some(pack) = pack {
        (pack, "pack")
    } else if let Some(best) = eligible().min_by(|a, b| by_cost(a, b)) {
        (best, if deepest > 0 { "split" } else { "cold" })
    } else {
        (candidates.iter().min_by(|a, b| by_cost(a, b))?, "fallback")
    };
    Some((chosen, decision, deepest))
}

pub(crate) struct LmetricM2;

impl Policy for LmetricM2 {
    type GlobalContext = Cost;

    async fn schedule<'a>(
        entry: &'a Entry,
        all_sctx: &'a [Arc<Mutex<ScheduleContext>>],
        cost: &'a mut Cost,
    ) -> Option<usize> {
        for _ in 0..3 {
            let observations = capture_observations(entry, all_sctx).await;
            let mut candidates = Vec::with_capacity(observations.len());
            for o in observations.iter().filter(|o| o.routing_enabled) {
                let queue_ms = cost.waiting_ms * o.waiting as f64
                    + cost.active_ms * o.bs.saturating_sub(o.waiting) as f64
                    + cost.prefill_token_ms * queued_tokens(o) as f64;
                let miss_ms = cost.prefill_token_ms * new_tokens(&entry.request, o) as f64;
                let ttft_ms =
                    cost.safety_factor * (cost.intercept_ms + queue_ms + miss_ms) + cost.margin_ms;
                candidates.push(Candidate { observation: o, queue_ms, miss_ms, ttft_ms });
                tracing::debug!(target: "scheduling", request_id = entry.request.request_id,
                    engine = o.idx, hit_blocks = o.hit_blocks, queue_ms, miss_ms, ttft_ms, "M2_CANDIDATE");
            }

            let (chosen, decision, deepest) = choose(&candidates)?;

            let idx = chosen.observation.idx;
            if !apply_guarded_after(entry, all_sctx, chosen.observation).await {
                continue;
            }
            tracing::info!(target: "scheduling", request_id = entry.request.request_id,
                engine = idx, decision, ttft_ms = chosen.ttft_ms, queue_ms = chosen.queue_ms,
                miss_ms = chosen.miss_ms, deepest_hit_blocks = deepest, "M2_DECISION");
            return Some(idx);
        }
        // The queue runner will retry an uncommitted request on the next pull.
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(replicas: [(usize, f64, f64); 4]) -> (usize, &'static str) {
        let observations: Vec<_> = replicas
            .iter()
            .enumerate()
            .map(|(idx, &(hit_blocks, _, _))| Observation {
                idx,
                hit_blocks,
                routing_enabled: true,
                bs: 0,
                waiting: 0,
                queued_tokens: 0,
                all_tokens: 0,
                block_size: 128,
                cache_blocks: 0,
                epoch: 0,
            })
            .collect();
        let candidates: Vec<_> = replicas
            .iter()
            .zip(&observations)
            .map(|(&(_, queue_ms, miss_ms), observation)| Candidate {
                observation,
                queue_ms,
                miss_ms,
                ttft_ms: 1.08 * (queue_ms + miss_ms) + 12.0,
            })
            .collect();
        let (chosen, action, _) = choose(&candidates).unwrap();
        (chosen.observation.idx, action)
    }

    #[test]
    fn packs_within_ttft_guard() {
        assert_eq!(route([(4, 40., 25.), (0, 0., 60.), (0, 60., 60.), (0, 70., 60.)]), (0, "pack"));
    }

    #[test]
    fn splits_when_hot_replica_breaks_guard() {
        assert_eq!(
            route([(4, 215., 25.), (0, 0., 65.), (0, 50., 65.), (0, 70., 65.)]),
            (1, "split")
        );
    }

    #[test]
    fn overload_fallback_accounts_for_cache_miss_cost() {
        assert_eq!(
            route([(4, 225., 25.), (0, 70., 230.), (0, 80., 230.), (0, 60., 230.)]),
            (0, "fallback")
        );
    }

    #[test]
    fn routes_cold_to_fastest_replica() {
        assert_eq!(
            route([(0, 85., 85.), (0, 70., 85.), (0, 65., 85.), (0, 60., 85.)]),
            (3, "cold")
        );
    }
}
