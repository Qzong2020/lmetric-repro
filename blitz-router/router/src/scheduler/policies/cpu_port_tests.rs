//! CPU checks of the actual DSL policies against independently computed scores.
use super::{Entry, policy_trait::Policy};
use crate::gateway::validation::ValidGenerateRequest;
use crate::scheduler::kvcache::{BlockHash, BlockHashState, PrefixBlockHash};
use crate::scheduler::state::LMetric;
use crate::{ScheduleContext, types::GenerationParams};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::{sync::Arc, time::Duration};
#[cfg(feature = "preble-q")]
use std::time::Instant;
use tokio::sync::{mpsc, Mutex};

pub(super) fn entry(length: usize, block_size: usize) -> Entry {
    let tokens: Vec<_> = (0..length as u32).collect();
    let (response_tx, _) = mpsc::unbounded_channel();
    Entry {
        block_hash_state: BlockHashState::new(&tokens, block_size),
        request: ValidGenerateRequest {
            request_id: 1, messages: vec![], inputs: String::new(), input_length: length as u32,
            truncate: 0, decoder_input_details: false,
            params: GenerationParams { temperature: 1.0, repetition_penalty: 1.0, top_k: 0,
                top_p: 1.0, seed: 0, max_new_tokens: 8, stop_sequences: vec![], ignore_eos_token: false },
            top_n_tokens: 0, input_tokens: tokens,
        },
        response_tx, span: tracing::Span::none(), temp_span: None,
        queue_time: tokio::time::Instant::now(), batch_time: None, generated_token_cnt: 0,
        prev_token_time: None, time_of_per_token: None, max_time_between_tokens: Duration::ZERO,
    }
}

#[cfg(feature = "preble-q")]
#[tokio::test]
async fn local_port_randomized_oracle_and_admission_bookkeeping() {
    let mut rng = StdRng::seed_from_u64(20261103);
    let mut cases = 0;
    #[cfg(feature = "dynamo-q")]
    let weight = {
        let w = std::env::var("PORT_CPU_DYNAMO_WEIGHT").map(|v| v.parse::<f64>().unwrap()).unwrap_or(1.0);
        if w != 1.0 {
            crate::policy_parameters::init_dynamo_cost(crate::policy_parameters::DynamoCostConfig {
                profile_id: "cpu-test-not-calibrated".into(), overlap_weight: w, ..Default::default()
            }).unwrap();
        }
        w
    };
    // Includes Ascend block size and other sizes to detect hidden 128 constants.
    for block_size in [16, 128] {
        for case in 0..1000 {
            let length = if case < 6 { [1, block_size - 1, block_size, block_size + 1, 8191, 130000][case] }
                         else { rng.gen_range(1..8192) };
            let req = entry(length, block_size);
            let mut contexts = Vec::new();
            #[cfg(feature = "dynamo-q")]
            let mut reference = Vec::new();
            let mut before = Vec::new();
            #[cfg(feature = "preble-q")]
            let mut preble_branch = Vec::new();
            for idx in 0..4 {
                let hits = rng.gen_range(0..=length / block_size);
                let live = rng.gen_range(0..64);
                let waiting = rng.gen_range(0..=live);
                let queued = rng.gen_range(0..100000);
                let all_tokens = rng.gen_range(0..1000000);
                let disabled = case % 17 == 0 || (case + idx) % 11 == 0;
                let mut metric = LMetric::default();
                metric.bs = live; metric.waiting_reqs = waiting;
                metric.prefill_tokens = queued; metric.all_tokens = all_tokens;
                let mut cache = PrefixBlockHash::new(length / block_size + 16);
                if hits > 0 { cache.insert(&req.block_hash_state.get_hashes()[..hits], (0..hits as u64).collect()); }
                #[cfg(feature = "preble-q")]
                {
                    for _ in 0..rng.gen_range(0..12) {
                        cache.update_with_cost(&[], 128, 1024, 45, Instant::now());
                    }
                    preble_branch.push((hits, cache.load(Instant::now()), (cache.cost(Instant::now()) * 1000.0) as i64));
                }
                #[cfg(feature = "dynamo-q")]
                {
                    // This reference uses only plain integers and floats, no policy helpers.
                    let missing = length - hits * block_size;
                    let new_blocks = (length + block_size - 1) / block_size - hits;
                    let context_proxy = all_tokens / block_size;
                    reference.push(((weight * (missing as f64 / block_size as f64) + (new_blocks + context_proxy) as f64) * 1000.0) as u64);
                }
                let mut ctx = ScheduleContext { lmetric: metric, block_hash: cache, #[cfg(feature = "dynamo-q")] dynamo: None, kv_journal: Default::default() };
                if disabled { ctx.kv_journal.invalidate("CPU excluded candidate".into()); }
                before.push((live, waiting, queued, all_tokens, hits, disabled));
                contexts.push(Arc::new(Mutex::new(ctx)));
            }
            #[cfg(feature = "preble-q")]
            let chosen = super::preble::PrebleQ::schedule(&req, &contexts, &mut ()).await;
            #[cfg(feature = "dynamo-q")]
            let chosen = super::dynamo::DynamoQ::schedule(&req, &contexts, &mut ()).await;
            let valid: Vec<_> = (0..4).filter(|&i| !before[i].5).collect();
            if valid.is_empty() { assert_eq!(chosen, None); }
            else {
                let c = chosen.unwrap(); assert!(valid.contains(&c));
                #[cfg(feature = "dynamo-q")]
                assert_eq!(reference[c], *valid.iter().map(|&i| &reference[i]).min().unwrap());
                #[cfg(feature = "preble-q")]
                {
                    if valid.iter().map(|&i| preble_branch[i].0).max().unwrap() * block_size * 2 > length {
                        let key = |i: usize| (preble_branch[i].0, -(preble_branch[i].1 as i64));
                        assert_eq!(key(c), valid.iter().map(|&i| key(i)).max().unwrap());
                    } else {
                        assert_eq!(preble_branch[c].2, valid.iter().map(|&i| preble_branch[i].2).min().unwrap());
                    }
                }
            }
            for (idx, ctx) in contexts.iter().enumerate() {
                let ctx = ctx.lock().await; let (live, waiting, queued, all_tokens, hits, _) = before[idx];
                let added = usize::from(chosen == Some(idx));
                assert_eq!(ctx.lmetric.bs, live + added);
                assert_eq!(ctx.lmetric.waiting_reqs, waiting + added);
                assert_eq!(ctx.lmetric.prefill_tokens, queued + (added * (length - hits * block_size)) as isize);
                assert_eq!(ctx.lmetric.all_tokens, all_tokens + added * length);
            }
            cases += 1;
        }
    }
    println!("CPU_LOCAL_PORT_ORACLE cases={cases} mismatches=0 seed=20261103");
}

#[test]
fn logical_context_is_not_unique_physical_decode_blocks() {
    use super::dsl_runtime::{capture_observations, decode_blocks};
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let req = entry(129, 128);
        let mut ctx = ScheduleContext { lmetric: LMetric::default(),
            block_hash: PrefixBlockHash::new(16), #[cfg(feature = "dynamo-q")] dynamo: None, kv_journal: Default::default() };
        // Two queued requests sharing a 128-token prefix still add 256 logical tokens.
        ctx.lmetric.bs = 2; ctx.lmetric.waiting_reqs = 2;
        ctx.lmetric.prefill_tokens = 256; ctx.lmetric.all_tokens = 256;
        let obs = capture_observations(&req, &[Arc::new(Mutex::new(ctx))]).await;
        assert_eq!(decode_blocks(&obs[0]), 2); // Despite no request decoding yet.
    });
}

#[cfg(feature = "preble-q")]
#[tokio::test]
async fn unavailable_cached_replica_does_not_change_preble_branch() {
    let req = entry(256, 128);
    let mut contexts = Vec::new();
    for i in 0..3 {
        let mut cache = PrefixBlockHash::new(32);
        if i == 0 {
            // Adversarial stale tree on a disabled replica. Normal invalidate_kv
            // clears it, but branch aggregation must independently respect eligibility.
            cache.insert(req.block_hash_state.get_hashes(), vec![0, 1]);
        } else if i == 1 {
            // Replica 1 has fewer requests but much greater estimated work.
            cache.update_with_cost(&[], 130000, 130000, 45, Instant::now());
        } else {
            for _ in 0..2 { cache.update_with_cost(&[], 0, 256, 45, Instant::now()); }
        }
        let mut ctx = ScheduleContext { lmetric: LMetric::default(), block_hash: cache, #[cfg(feature = "dynamo-q")] dynamo: None, kv_journal: Default::default() };
        if i == 0 { ctx.kv_journal.invalidate("stale disabled replica".into()); }
        contexts.push(Arc::new(Mutex::new(ctx)));
    }
    // Neither eligible replica has a hit, so choose min cost (2), not min count (1).
    assert_eq!(super::preble::PrebleQ::schedule(&req, &contexts, &mut ()).await, Some(2));
}
