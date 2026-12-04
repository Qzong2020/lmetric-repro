use super::super::policy_trait::Policy;
use super::*;
use crate::gateway::validation::ValidGenerateRequest;
use crate::scheduler::kvcache::{BlockHash, BlockHashState, PrefixBlockHash};
use crate::scheduler::state::LMetric;
use crate::types::GenerationParams;
use crate::ScheduleContext;
use std::sync::{Arc, Mutex as StdMutex};
use tokio::sync::{mpsc, Mutex};

fn config() -> LmetricHotspotConfig {
    LmetricHotspotConfig {
        profile_id: "test-only".into(),
        prefix_tokens: 16,
        min_hit_ratio: 0.0,
        ..Default::default()
    }
}
fn key() -> ClassKey {
    ClassKey { block_size: 16, prefix_blocks: 1, hash: 42 }
}
fn candidates(hot: usize) -> Vec<Candidate> {
    (0..4)
        .map(|engine| Candidate {
            engine,
            generation: 1,
            queued_tokens: 0,
            bs: 0,
            block_size: 16,
            hit_blocks: usize::from(engine < hot),
            score: if engine < hot { "1" } else { "10" }.into(),
        })
        .collect()
}
fn step(ctx: &mut HotspotContext, id: u64, values: Vec<Candidate>) -> Decision {
    let now = Duration::from_millis(id);
    ctx.observe(id, Some(key()), now);
    let d = ctx.preview(id, Some(key()), 32, values, now);
    ctx.pending = Some(d.clone());
    if let Some(chosen) = d.chosen {
        ctx.commit(id, chosen);
    }
    d
}

#[test]
fn two_phase_arms_then_counts_subsequent_requests_and_diverts_once() {
    let mut ctx = HotspotContext::new(config());
    let a = step(&mut ctx, 1, candidates(1));
    assert_eq!((a.reason, a.alarm, a.streak_observed), ("alarm_armed", true, 0));
    let b = step(&mut ctx, 2, candidates(1));
    assert_eq!((b.chosen, b.streak_observed, b.diverted), (Some(0), 1, false));
    let c = step(&mut ctx, 3, candidates(1));
    assert_eq!((c.chosen, c.streak_observed, c.diverted), (Some(1), 2, true));
    assert_eq!(step(&mut ctx, 4, candidates(1)).streak_observed, 1);
}

#[test]
fn confirmation_threshold_is_twice_the_number_of_hot_replicas() {
    let mut ctx = HotspotContext::new(config());
    step(&mut ctx, 1, candidates(2));
    for id in 2..=4 {
        assert!(!step(&mut ctx, id, candidates(2)).diverted);
    }
    let d = step(&mut ctx, 5, candidates(2));
    assert_eq!((d.threshold, d.streak_observed, d.chosen), (4, 4, Some(2)));
}

#[test]
fn arrival_denominator_includes_unclassified_and_unrouted_requests() {
    let mut ctx = HotspotContext::new(config());
    for id in 1..=3 {
        ctx.observe(id, None, Duration::from_millis(id));
    }
    let d = step(&mut ctx, 4, candidates(1));
    assert_eq!((d.window_requests, d.class_requests, d.alarm), (4, 1, false));
    assert_eq!(d.reason, "within_cache_coverage"); // strict >, not >=
    assert!(step(&mut ctx, 5, candidates(1)).alarm);
}

#[test]
fn score_reversal_resets_confirmation_and_other_classes_do_not_interrupt_it() {
    let mut ctx = HotspotContext::new(config());
    step(&mut ctx, 1, candidates(1));
    step(&mut ctx, 2, candidates(1));
    ctx.observe(99, Some(ClassKey { hash: 99, ..key() }), Duration::from_millis(2));
    let mut values = candidates(1);
    values[1].score = "0".into();
    let d = step(&mut ctx, 3, values);
    assert_eq!((d.reason, d.streak_observed, d.chosen), ("score_already_balances", 0, Some(1)));
    assert_eq!(step(&mut ctx, 4, candidates(1)).streak_observed, 1);
    assert!(step(&mut ctx, 5, candidates(1)).diverted);
}

#[test]
fn cached_membership_routable_membership_and_backend_generation_reset_streak() {
    for change in 0..3 {
        let mut ctx = HotspotContext::new(config());
        step(&mut ctx, 1, candidates(1));
        step(&mut ctx, 2, candidates(1));
        let mut values = candidates(1);
        match change {
            0 => values[1].hit_blocks = 1,
            1 => {
                values.pop();
            }
            _ => values[0].generation = 2,
        }
        let d = step(&mut ctx, 3, values);
        assert_eq!((d.reason, d.streak_observed, d.diverted), ("alarm_armed", 0, false));
    }
}

#[test]
fn no_cache_all_cache_and_no_candidates_keep_admission_available() {
    for hot in [0, 4] {
        let mut ctx = HotspotContext::new(config());
        let d = step(&mut ctx, 1, candidates(hot));
        assert!(!d.alarm && !d.diverted && d.chosen.is_some());
    }
    let mut ctx = HotspotContext::new(config());
    assert_eq!(step(&mut ctx, 1, vec![]).chosen, None);
}

#[test]
fn high_hit_gate_does_not_bias_arrival_counts() {
    let mut cfg = config();
    cfg.min_hit_ratio = 0.75;
    let mut ctx = HotspotContext::new(cfg);
    let d = step(&mut ctx, 1, candidates(1)); // 16/32 < .75
    assert_eq!((d.reason, d.class_requests, d.window_requests), ("below_hit_gate", 1, 1));
}

#[test]
fn exact_window_expiry_removes_counts_and_stale_confirmation() {
    let mut ctx = HotspotContext::new(config());
    step(&mut ctx, 1, candidates(1));
    step(&mut ctx, 2, candidates(1));
    ctx.expire(Duration::from_millis(60002));
    assert!(ctx.arrivals.is_empty() && ctx.counts.is_empty() && ctx.confirmations.is_empty());
    let d = step(&mut ctx, 60003, candidates(1));
    assert_eq!(d.reason, "alarm_armed");
}

#[test]
fn bounded_window_never_intervenes_using_truncated_counts() {
    let mut cfg = config();
    cfg.max_window_requests = 2;
    let mut ctx = HotspotContext::new(cfg);
    step(&mut ctx, 1, candidates(1));
    step(&mut ctx, 2, candidates(1));
    let d = step(&mut ctx, 3, candidates(1));
    assert_eq!((d.reason, d.window_complete, d.diverted), ("window_truncated", false, false));
    assert_eq!(ctx.arrivals.len(), 2);
    let d = step(&mut ctx, 60004, candidates(1));
    assert!(d.window_complete && d.alarm);
    assert_eq!(d.streak_observed, 0);
}

#[test]
fn retries_and_abandoned_previews_do_not_advance_streaks() {
    let mut ctx = HotspotContext::new(config());
    step(&mut ctx, 1, candidates(1));
    let now = Duration::from_millis(2);
    ctx.observe(2, Some(key()), now);
    ctx.observe(2, Some(key()), now);
    for _ in 0..10 {
        let d = ctx.preview(2, Some(key()), 32, candidates(1), now);
        assert_eq!((d.window_requests, d.streak_observed, d.diverted), (2, 1, false));
    }
    assert_eq!(ctx.confirmations[&key()].streak, 0);
    let d = ctx.preview(2, Some(key()), 32, candidates(1), now);
    ctx.pending = Some(d);
    ctx.commit(2, 0);
    assert!(step(&mut ctx, 3, candidates(1)).diverted);
}

#[test]
fn equal_scores_confirm_and_large_integer_scores_remain_exact() {
    let mut ctx = HotspotContext::new(config());
    let mut values = candidates(1);
    for c in &mut values {
        c.score = (u128::from(u64::MAX) * 2).to_string();
    }
    step(&mut ctx, 1, values.clone());
    step(&mut ctx, 2, values.clone());
    assert_eq!(step(&mut ctx, 3, values).chosen, Some(1));
}

#[test]
fn parameters_reject_ambiguous_and_misaligned_profiles() {
    let mut cfg = LmetricHotspotConfig::default();
    cfg.prefix_tokens = 1000;
    assert!(cfg.validate().is_err());
    cfg.profile_id = "custom".into();
    assert!(cfg.validate_block_size(128).is_err());
    cfg.prefix_tokens = 1024;
    cfg.min_hit_ratio = f64::NAN;
    assert!(cfg.validate().is_err());
    cfg.min_hit_ratio = 0.5;
    cfg.window_seconds = 0;
    assert!(cfg.validate().is_err());
}

fn entry(id: u64, length: usize) -> Entry {
    let tokens: Vec<u32> = (0..length as u32).collect();
    let (response_tx, _) = mpsc::unbounded_channel();
    Entry {
        block_hash_state: BlockHashState::new(&tokens, 16),
        request: ValidGenerateRequest {
            request_id: id,
            messages: vec![],
            inputs: String::new(),
            input_length: length as u32,
            truncate: 0,
            decoder_input_details: false,
            params: GenerationParams {
                temperature: 1.0,
                repetition_penalty: 1.0,
                top_k: 0,
                top_p: 1.0,
                seed: 0,
                max_new_tokens: 8,
                stop_sequences: vec![],
                ignore_eos_token: false,
            },
            top_n_tokens: 0,
            input_tokens: tokens,
        },
        response_tx,
        span: tracing::Span::none(),
        temp_span: None,
        queue_time: tokio::time::Instant::now(),
        batch_time: None,
        generated_token_cnt: 0,
        prev_token_time: None,
        time_of_per_token: None,
        max_time_between_tokens: Duration::ZERO,
    }
}

fn pool() -> Vec<Arc<Mutex<ScheduleContext>>> {
    (0..4)
        .map(|_| {
            Arc::new(Mutex::new(ScheduleContext {
                kv_journal: Default::default(),
                lmetric: LMetric::default(),
                block_hash: PrefixBlockHash::new(256),
            }))
        })
        .collect()
}

fn capture_logs() -> (Arc<StdMutex<Vec<u8>>>, tracing::dispatcher::DefaultGuard) {
    #[derive(Clone)]
    struct Writer(Arc<StdMutex<Vec<u8>>>);
    impl std::io::Write for Writer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let bytes = Arc::new(StdMutex::new(Vec::new()));
    let output = bytes.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .without_time()
        .with_max_level(tracing::Level::INFO)
        .with_writer(move || Writer(output.clone()))
        .finish();
    let guard = tracing::subscriber::set_default(subscriber);
    (bytes, guard)
}

#[test]
fn stable_prefix_identity_uses_full_prefix_and_block_alignment() {
    let ctx = HotspotContext::new(config());
    assert_eq!(ctx.class_key(&entry(1, 32)), ctx.class_key(&entry(2, 48)));
    assert_eq!(ctx.class_key(&entry(1, 15)), None);
    let mut changed = entry(3, 32);
    changed.request.input_tokens[0] = 999;
    changed.block_hash_state = BlockHashState::new(&changed.request.input_tokens, 16);
    assert_ne!(ctx.class_key(&changed), ctx.class_key(&entry(1, 32)));
}

#[tokio::test]
async fn real_policy_diverts_and_accounts_admission_once_with_replayable_logs() {
    let (bytes, _guard) = capture_logs();
    let mut ctx = HotspotContext::new(config());
    let replicas = pool();
    replicas[0]
        .lock()
        .await
        .block_hash
        .insert(&entry(0, 32).block_hash_state.get_hashes()[..1], vec![1]);
    let mut choices = vec![];
    for id in 1..=3 {
        let request = entry(id, 32);
        LmetricHotspotQ::observe_arrival(&request, &mut ctx);
        choices.push(LmetricHotspotQ::schedule(&request, &replicas, &mut ctx).await.unwrap());
        // Model completions between arrivals, leaving the cached prefix intact.
        for p in &replicas {
            p.lock().await.lmetric = LMetric::default();
        }
    }
    assert_eq!(choices, [0, 0, 1]);
    assert_eq!(ctx.arrivals.len(), 3);
    // New cache coverage dissipates this single-owner hotspot.
    replicas[1]
        .lock()
        .await
        .block_hash
        .insert(&entry(0, 32).block_hash_state.get_hashes()[..1], vec![2]);
    let request = entry(4, 32);
    LmetricHotspotQ::observe_arrival(&request, &mut ctx);
    LmetricHotspotQ::schedule(&request, &replicas, &mut ctx).await.unwrap();
    assert_eq!(ctx.confirmations[&ctx.class_key(&request).unwrap()].streak, 0);
    let text = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
    if let Ok(dir) = std::env::var("LMETRIC_HOTSPOT_RESULTS") {
        // Export in a separate serial test process: tracing callsite interest
        // caches can be affected by concurrent tests without subscribers.
        assert_eq!(text.matches("LMETRIC_ARRIVAL").count(), 4);
        assert_eq!(text.matches("LMETRIC_HOTSPOT").count(), 4, "captured log: {text}");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(std::path::Path::new(&dir).join("policy_integration.log"), text).unwrap();
    }
}

#[tokio::test]
async fn partial_prefix_hits_do_not_count_as_class_ownership_and_failed_replicas_are_excluded() {
    let mut cfg = config();
    cfg.prefix_tokens = 32;
    let mut ctx = HotspotContext::new(cfg);
    let replicas = pool();
    replicas[0]
        .lock()
        .await
        .block_hash
        .insert(&entry(0, 48).block_hash_state.get_hashes()[..1], vec![1]);
    for id in 1..=5 {
        let req = entry(id, 48);
        ctx.observe_entry(&req);
        assert_eq!(LmetricHotspotQ::schedule(&req, &replicas, &mut ctx).await, Some(0));
        assert!(ctx.confirmations.is_empty());
        for r in &replicas {
            r.lock().await.lmetric = LMetric::default();
        }
    }
    replicas[0].lock().await.kv_journal.invalidate("test backend failed".into());
    let req = entry(6, 48);
    ctx.observe_entry(&req);
    assert_eq!(LmetricHotspotQ::schedule(&req, &replicas, &mut ctx).await, Some(1));
    let chosen = replicas[1].lock().await;
    assert_eq!(
        (chosen.lmetric.bs, chosen.lmetric.waiting_reqs, chosen.lmetric.prefill_tokens),
        (1, 1, 48)
    );
}

#[tokio::test]
async fn production_runner_invokes_arrival_hook_and_uses_hotspot_policy() {
    use super::super::QueuePro;
    let replicas = pool();
    // The production default is a 1024-token class and a .5 hit gate.
    let req = entry(0, 2048);
    replicas[0]
        .lock()
        .await
        .block_hash
        .insert(&req.block_hash_state.get_hashes()[..64], (1..=64).collect());
    let runner = super::super::TaskAssigner::new(4, replicas.clone());
    let mut choices = vec![];
    for id in 1..=3 {
        runner.append(entry(id, 2048));
        for engine in 0..4 {
            if let Some((actual_id, _)) = runner.next_request(engine).await {
                assert_eq!(actual_id, id);
                choices.push(engine);
            }
        }
        for r in &replicas {
            r.lock().await.lmetric = LMetric::default();
        }
    }
    assert_eq!(choices, [0, 0, 1]);
}

#[tokio::test]
async fn failed_admission_does_not_commit_hotspot_or_request_bookkeeping() {
    use super::super::dsl_runtime::{apply_default_after, capture_observations};
    let mut ctx = HotspotContext::new(config());
    let replicas = pool();
    replicas[0]
        .lock()
        .await
        .block_hash
        .insert(&entry(0, 32).block_hash_state.get_hashes()[..1], vec![1]);
    for id in 1..=2 {
        let req = entry(id, 32);
        ctx.observe_entry(&req);
        LmetricHotspotQ::schedule(&req, &replicas, &mut ctx).await;
        for r in &replicas {
            r.lock().await.lmetric = LMetric::default();
        }
    }
    let req = entry(3, 32);
    ctx.observe_entry(&req);
    let obs = capture_observations(&req, &replicas).await;
    let selected = ctx.select(&req, &obs).unwrap();
    assert_eq!(selected, 1);
    replicas[selected]
        .lock()
        .await
        .kv_journal
        .invalidate("failed between snapshot and admission".into());
    assert!(!apply_default_after(&req, &replicas, selected, &obs[selected]).await);
    let class = ctx.class_key(&req).unwrap();
    assert_eq!(ctx.confirmations[&class].streak, 1);
    assert_eq!(replicas[selected].lock().await.lmetric.bs, 0);
    replicas[selected].lock().await.kv_journal.failed = None;
    assert_eq!(LmetricHotspotQ::schedule(&req, &replicas, &mut ctx).await, Some(1));
    assert_eq!(ctx.arrivals.len(), 3);
    assert_eq!(ctx.confirmations[&class].streak, 0);
    assert_eq!(replicas[selected].lock().await.lmetric.bs, 1);
}

#[test]
fn changing_workload_exports_independently_replayable_state_transitions() {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    let (bytes, _guard) = capture_logs();
    let mut cfg = config();
    cfg.window_seconds = 2;
    cfg.max_window_requests = 64;
    cfg.min_hit_ratio = 0.5;
    let mut ctx = HotspotContext::new(cfg);
    let mut rng = StdRng::seed_from_u64(20261121);
    let mut now = Duration::ZERO;
    let mut diversions = 0;
    for id in 1..=2000 {
        // Dense bursts exercise the capacity guard; long gaps restore a full
        // window. Sparse sections exercise ordinary expiry without truncation.
        now += Duration::from_millis(if id % 200 == 0 {
            3000
        } else if id % 200 < 100 {
            1
        } else {
            100
        });
        let class = if id % 11 == 0 {
            None
        } else {
            Some(ClassKey { hash: if id % 17 == 0 { 43 } else { 42 }, ..key() })
        };
        ctx.observe(id, class, now);
        let mut values = candidates(1);
        if id % 20 >= 10 {
            for c in &mut values {
                c.hit_blocks = rng.gen_range(0..=2);
                c.queued_tokens = rng.gen_range(0..=32);
                c.bs = rng.gen_range(0..=16);
            }
        }
        if id % 23 == 0 {
            values.pop();
        }
        for c in &mut values {
            c.generation = id / 300;
            c.score = ((c.queued_tokens + 32usize.saturating_sub(c.hit_blocks * 16)) as u128
                * (c.bs as u128 + 1))
                .to_string();
        }
        let d = ctx.preview(id, class, 32, values, now);
        diversions += usize::from(d.diverted);
        let selected = d.chosen.unwrap();
        ctx.pending = Some(d);
        ctx.commit(id, selected);
        assert!(ctx.arrivals.len() <= 64);
    }
    assert!(diversions > 0);
    if let Ok(dir) = std::env::var("LMETRIC_HOTSPOT_RESULTS") {
        let text = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
        assert_eq!(text.matches("LMETRIC_ARRIVAL").count(), 2000);
        assert_eq!(text.matches("LMETRIC_HOTSPOT").count(), 2000);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(std::path::Path::new(&dir).join("changing_workload.log"), text).unwrap();
    }
}
