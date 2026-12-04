//! Adapter for NVIDIA Dynamo tag v1.1.0, commit 0dd5374474c497f3dacc4fabdbac5c6f275e5acb.
use std::{collections::{HashMap, HashSet}, sync::{Arc, Mutex as SyncMutex}};
use tokio::{sync::Mutex, time::Instant};
use dynamo_kv_router::{ActiveSequencesMultiWorker, SequencePublisher, SequenceRequest,
    DefaultWorkerSelector, WorkerSelector, WorkerConfigLike, KvRouterConfig,
    SchedulingRequest, OverlapScores};
use dynamo_kv_router::protocols::{ActiveLoad, ActiveSequenceEvent, WorkerWithDpRank,
    compute_block_hash_for_seq, compute_seq_hash_for_block, BlockHashOptions};
use crate::ScheduleContext;
use super::super::{Entry, policy_trait::Policy, dsl_runtime::{capture_observations, apply_default_after}};
use serde_json::json;

// The pinned upstream API intentionally returns () from admission, including
// admission-triggered expiry. Observe its actual warning synchronously rather
// than reimplementing its 300 s age / 30 s check semantics or editing vendor code.
// This dispatch exists only while add_request runs under the outer tracker lock.
// All original events/spans are forwarded to the original subscriber with its
// original filtering; only the specific upstream expiry callsite is additionally
// enabled for this private observation (even if WARN output was disabled).
struct ExpiryObserver {
    forward: tracing::Dispatch,
    max_level: tracing::level_filters::LevelFilter,
    expired: Arc<SyncMutex<Vec<u64>>>,
}
impl ExpiryObserver {
    fn is_expiry(meta: &tracing::Metadata<'_>) -> bool {
        meta.target() == "dynamo_kv_router::sequences::single"
            && *meta.level() == tracing::Level::WARN
    }
}
#[derive(Default)]
struct ExpiryMessage(Option<u64>);
impl tracing::field::Visit for ExpiryMessage {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            if let Some(rid) = format!("{value:?}").strip_prefix("Expiring stale request: ") {
                self.0 = Some(rid.parse().expect("numeric local Dynamo request ID"));
            }
        }
    }
}
impl tracing::Subscriber for ExpiryObserver {
    fn max_level_hint(&self) -> Option<tracing::level_filters::LevelFilter> { Some(self.max_level) }
    fn register_callsite(&self, meta: &'static tracing::Metadata<'static>) -> tracing::subscriber::Interest {
        // Preserve registration side effects in the downstream registry/layers.
        let interest = self.forward.register_callsite(meta);
        if Self::is_expiry(meta) { tracing::subscriber::Interest::always() } else { interest }
    }
    fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
        Self::is_expiry(meta) || self.forward.enabled(meta)
    }
    fn new_span(&self, attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id { self.forward.new_span(attrs) }
    fn record(&self, id: &tracing::span::Id, values: &tracing::span::Record<'_>) { self.forward.record(id, values); }
    fn record_follows_from(&self, id: &tracing::span::Id, follows: &tracing::span::Id) { self.forward.record_follows_from(id, follows); }
    fn event(&self, event: &tracing::Event<'_>) {
        if Self::is_expiry(event.metadata()) {
            let mut message = ExpiryMessage::default();
            event.record(&mut message);
            if let Some(rid) = message.0 { self.expired.lock().unwrap().push(rid); }
        }
        if self.forward.enabled(event.metadata()) { self.forward.event(event); }
    }
    fn enter(&self, id: &tracing::span::Id) { self.forward.enter(id); }
    fn exit(&self, id: &tracing::span::Id) { self.forward.exit(id); }
    fn clone_span(&self, id: &tracing::span::Id) -> tracing::span::Id { self.forward.clone_span(id) }
    fn try_close(&self, id: tracing::span::Id) -> bool { self.forward.try_close(id) }
    fn current_span(&self) -> tracing_core::span::Current { self.forward.current_span() }
}

pub(crate) struct LocalPublisher;
impl SequencePublisher for LocalPublisher {
    async fn publish_event(&self, _: &ActiveSequenceEvent) -> anyhow::Result<()> {
        unreachable!("replica sync is disabled")
    }
    fn publish_load(&self, _: ActiveLoad) {}
    fn observe_load(&self, _: &WorkerWithDpRank, _: &str, _: usize, _: usize) {}
}

// SequencePublisher uses anyhow::Result. Keep its concrete error available via a
// direct dependency rather than altering the upstream trait.
pub(crate) struct Tracker {
    sequences: ActiveSequencesMultiWorker<LocalPublisher>,
    live: HashMap<u64, usize>,
    block_size: usize,
    tracked: HashSet<u64>,
    expiry_dispatch: tracing::Dispatch,
    expired: Arc<SyncMutex<Vec<u64>>>,
    event: u64,
    #[cfg(test)] history: Vec<serde_json::Value>,
    #[cfg(test)] last_score: Option<serde_json::Value>,
}
pub(crate) type TrackerHandle = (usize, Arc<SyncMutex<Tracker>>);
impl Tracker {
    fn new(block_size: usize, workers: usize) -> Self {
        let expired = Arc::new(SyncMutex::new(Vec::new()));
        let forward = tracing::dispatcher::get_default(Clone::clone);
        // Router logging is initialized once and does not use filter reload.
        // Preserve its existing global fast-path bound rather than allowing a
        // forwarding subscriber's default None to enable DEBUG/TRACE checks in
        // the hot SSE path. WARN is needed only for private expiry observation.
        let max_level = tracing::level_filters::LevelFilter::current()
            .max(tracing::level_filters::LevelFilter::WARN);
        let expiry_dispatch = tracing::Dispatch::new(ExpiryObserver { forward, max_level, expired: expired.clone() });
        Self {
            sequences: ActiveSequencesMultiWorker::new(LocalPublisher, block_size,
                (0..workers).map(|i| (i as u64, (0, 1))).collect(), false, 0, "aggregated"),
            block_size, live: HashMap::new(), tracked: HashSet::new(), expiry_dispatch, expired, event: 0,
            #[cfg(test)] last_score: None,
            #[cfg(test)] history: Vec::new(),
        }
    }
    fn admit(&mut self, request: SequenceRequest) {
        let rid: u64 = request.request_id.parse().unwrap();
        let worker = request.worker.worker_id as usize;
        let sequence = request.token_sequence.clone();
        let prefill = request.isl.saturating_sub(request.overlap as usize * self.block_size);
        assert!(!self.live.contains_key(&rid), "duplicate local Dynamo admission");
        tracing::dispatcher::with_default(&self.expiry_dispatch, || {
            self.sequences.add_request(request, Instant::now()).expect("Dynamo admission");
        });
        let expired = std::mem::take(&mut *self.expired.lock().unwrap());
        for expired_rid in expired {
            let engine = *self.live.get(&expired_rid).expect("expiry of live Dynamo request");
            assert!(self.tracked.remove(&expired_rid), "duplicate Dynamo expiry");
            self.record(json!({"kind":"expire","request_id":expired_rid,"engine":engine,
                "trigger_request_id":rid,"source":"upstream_admission_warning"}));
        }
        self.live.insert(rid, worker);
        self.tracked.insert(rid);
        self.record(json!({"kind":"admit","request_id":rid,"engine":worker,
            "sequence":sequence,"prefill_tokens":prefill}));
    }
    fn record(&mut self, mut value: serde_json::Value) {
        #[cfg(test)]
        if value["kind"] == "score" { self.last_score=Some(value.clone()); }
        self.event += 1;
        value["event"] = self.event.into();
        value["schema_version"] = 2.into();
        #[cfg(test)] self.history.push(value.clone());
        tracing::info!(target: "dynamo_v1_1", "DYNAMO_STATE {}", value);
    }
    pub(crate) fn feedback(&mut self, rid: u64, prefill: bool, finished: bool) {
        if !self.live.contains_key(&rid) { return; }
        if prefill {
            let tracked = self.tracked.contains(&rid);
            if tracked {
                self.sequences.mark_prefill_completed(&rid.to_string(), Instant::now())
                    .expect("tracked Dynamo request");
            }
            self.record(json!({"kind":"prefill_complete","request_id":rid,"tracked":tracked}));
        }
        if finished {
            self.sequences.free(&rid.to_string(), Instant::now()).expect("Dynamo release");
            let tracked = self.tracked.remove(&rid);
            self.live.remove(&rid);
            self.record(json!({"kind":"free","request_id":rid,"tracked":tracked}));
        }
    }
    pub(crate) fn invalidate(&mut self, worker: usize) {
        let ids:Vec<_> = self.live.iter().filter_map(|(&rid,&w)| (w==worker).then_some(rid)).collect();
        for rid in ids { self.feedback(rid,false,true); }
    }
}
#[derive(Default)]
pub(crate) struct DynamoContext { tracker: Option<Arc<SyncMutex<Tracker>>> }
pub(crate) struct DynamoQ;
#[derive(Clone)]
struct Worker;
impl WorkerConfigLike for Worker {
    fn data_parallel_start_rank(&self)->u32 {0}
    fn data_parallel_size(&self)->u32 {1}
    fn max_num_batched_tokens(&self)->Option<u64> {None}
    fn total_kv_blocks(&self)->Option<u64> {None}
}
impl Policy for DynamoQ {
    type GlobalContext = DynamoContext;
    async fn schedule(entry: &Entry, contexts: &[Arc<Mutex<ScheduleContext>>], gctx: &mut DynamoContext) -> Option<usize> {
        let block_size=entry.block_hash_state.get_block_size();
        if gctx.tracker.is_none() {
            let tracker=Arc::new(SyncMutex::new(Tracker::new(block_size, contexts.len())));
            for (i,ctx) in contexts.iter().enumerate() { ctx.lock().await.dynamo=Some((i,tracker.clone())); }
            gctx.tracker=Some(tracker);
        }
        let tracker=gctx.tracker.as_ref().unwrap();
        let observations=capture_observations(entry,contexts).await;
        let sequence=compute_seq_hash_for_block(&compute_block_hash_for_seq(
            &entry.request.input_tokens,block_size as u32,BlockHashOptions::default()));
        let chosen={
            let mut state=tracker.lock().unwrap();
            let mut overlaps=OverlapScores::new();
            let mut workers=HashMap::new();
            for o in &observations {
                let w=WorkerWithDpRank::new(o.idx as u64,0);
                overlaps.scores.insert(w,o.hit_blocks as u32);
                overlaps.tree_sizes.insert(w,o.cache_blocks);
                if o.routing_enabled {workers.insert(o.idx as u64,Worker);}
            }
            if workers.is_empty() {return None;}
            let (blocks,prefill)=state.sequences.potential_blocks_and_tokens(
                Some(&sequence),entry.request.input_tokens.len(),overlaps.clone(),Instant::now());
            let config=KvRouterConfig {overlap_score_weight: crate::policy_parameters::dynamo_overlap_weight(),
                router_temperature:0.0,..Default::default()};
            let request=SchedulingRequest {maybe_request_id:Some(entry.request.request_id.to_string()),
                token_seq:Some(sequence.clone()),isl_tokens:entry.request.input_tokens.len(),overlaps,
                decode_blocks:blocks,prefill_tokens:prefill,track_prefill_tokens:true,
                router_config_override:None,update_states:true,lora_name:None,priority_jump:0.,
                expected_output_tokens:None,pinned_worker:None,allowed_worker_ids:None,resp_tx:None};
            let selected=DefaultWorkerSelector::new(Some(config),"aggregated").select_worker(&workers,&request,block_size as u32).ok()?;
            let candidates:Vec<_>=observations.iter().map(|o| {
                let w=WorkerWithDpRank::new(o.idx as u64,0);
                json!({"engine":o.idx,"routing_enabled":o.routing_enabled,"hit_blocks":o.hit_blocks,
                    "tree_size":o.cache_blocks,"potential_prefill_tokens":request.prefill_tokens[&w],
                    "potential_decode_blocks":request.decode_blocks[&w]})
            }).collect();
            state.record(json!({"kind":"score","request_id":entry.request.request_id,
                "block_size":block_size,"input_length":entry.request.input_tokens.len(),
                "sequence":sequence,"weight":crate::policy_parameters::dynamo_overlap_weight(),
                "chosen":selected.worker.worker_id,"candidates":candidates}));
            selected.worker.worker_id as usize
        };
        if !apply_default_after(entry,contexts,chosen,&observations[chosen]).await {return None;}
        let mut state=tracker.lock().unwrap();
        let overlap=entry.block_hash_state.pred_hit_tokens()/block_size;
        state.admit(SequenceRequest { request_id:entry.request.request_id.to_string(),
            token_sequence:Some(sequence.clone()),isl:entry.request.input_tokens.len(),overlap:overlap as u32,
            track_prefill_tokens:true,expected_output_tokens:None,prefill_load_hint:None,
            worker:WorkerWithDpRank::new(chosen as u64,0),lora_name:None });
        Some(chosen)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::{kvcache::{BlockHash, PrefixBlockHash, BlockHashState}, state::LMetric};
    use crate::scheduler::policies::cpu_port_tests::entry;
    use rand::{Rng, SeedableRng, rngs::StdRng};
    use std::collections::{HashSet, BTreeMap};

    fn request(rid: u64, worker: u64, sequence: Vec<u64>) -> SequenceRequest {
        SequenceRequest { request_id: rid.to_string(), isl: sequence.len()*128,
            token_sequence: Some(sequence), overlap: 0, track_prefill_tokens: true,
            expected_output_tokens: None, prefill_load_hint: None,
            worker: WorkerWithDpRank::new(worker, 0), lora_name: None }
    }
    fn assert_drained(tracker: &Tracker) {
        assert!(tracker.live.is_empty()); assert!(tracker.tracked.is_empty());
        assert!(tracker.sequences.active_blocks().values().all(|&n| n==0));
        assert!(tracker.sequences.active_tokens(Instant::now()).values().all(|&n| n==0));
        for (i,e) in tracker.history.iter().enumerate() { assert_eq!(e["event"], i+1); }
    }

    #[tokio::test(start_paused = true)]
    async fn expiry_late_prefill_completion_and_duplicate_cleanup() {
        let mut tracker = Tracker::new(128, 2);
        tracker.admit(request(1,0,vec![11,12]));
        tokio::time::advance(std::time::Duration::from_secs(300)).await;
        // Upstream uses strict age > 300 and a separate per-worker 30 s check.
        tracker.admit(request(2,0,vec![21]));
        assert!(tracker.tracked.contains(&1));
        tokio::time::advance(std::time::Duration::from_secs(1)).await;
        tracker.admit(request(3,0,vec![31]));
        assert!(tracker.tracked.contains(&1));
        tokio::time::advance(std::time::Duration::from_secs(29)).await;
        tracker.admit(request(4,0,vec![41]));
        assert!(tracker.live.contains_key(&1));
        assert!(!tracker.tracked.contains(&1));
        let expire = tracker.history.iter().position(|e|e["kind"]=="expire").unwrap();
        assert_eq!(tracker.history[expire]["request_id"],1);
        assert_eq!(tracker.history[expire]["trigger_request_id"],4);
        assert_eq!(tracker.history[expire+1]["kind"],"admit");
        assert_eq!(tracker.history[expire+1]["request_id"],4);
        // The old adapter panicked here after upstream forgot request 1.
        tracker.feedback(1,true,false);
        assert_eq!(tracker.history.last().unwrap()["tracked"],false);
        tracker.feedback(1,true,true);
        let count=tracker.history.len();
        tracker.feedback(1,true,true); assert_eq!(tracker.history.len(),count);
        tracker.invalidate(0); tracker.invalidate(0); tracker.invalidate(1);
        assert_drained(&tracker);
    }

    #[tokio::test(start_paused = true)]
    async fn expiry_is_worker_local_and_preserves_shared_prefix_membership() {
        let mut tracker=Tracker::new(128,2);
        tracker.admit(request(1,0,vec![11,12]));
        tokio::time::advance(std::time::Duration::from_secs(250)).await;
        tracker.admit(request(2,0,vec![11,12,13]));
        tokio::time::advance(std::time::Duration::from_secs(51)).await;
        // Adding to worker 1 must not proactively expire worker 0.
        tracker.admit(request(3,1,vec![21]));
        assert!(tracker.tracked.contains(&1));
        assert_eq!(tracker.sequences.active_blocks()[&WorkerWithDpRank::new(0,0)],3);
        tracker.admit(request(4,0,vec![14]));
        assert!(!tracker.tracked.contains(&1));
        assert!(tracker.tracked.contains(&2));
        assert_eq!(tracker.sequences.active_blocks()[&WorkerWithDpRank::new(0,0)],4);
        assert_eq!(tracker.sequences.active_tokens(Instant::now())[&WorkerWithDpRank::new(0,0)],512);
        tracker.feedback(1,false,true);
        tracker.feedback(2,true,true); tracker.feedback(3,false,true);tracker.feedback(4,false,true);
        assert_drained(&tracker);
    }

    #[tokio::test(start_paused = true)]
    async fn expiry_schedule_keeps_pre_admission_score_and_expires_before_next_score() {
        let contexts=vec![Arc::new(Mutex::new(ScheduleContext {
            lmetric:LMetric::default(),block_hash:PrefixBlockHash::new(16384),
            kv_journal:Default::default(),dynamo:None,
        }))];
        let mut gctx=DynamoContext::default();
        for rid in 1..=3 {
            let mut req=entry(256,128);req.request.request_id=rid;
            req.request.input_tokens[0]=rid as u32;
            req.block_hash_state=BlockHashState::new(&req.request.input_tokens,128);
            assert_eq!(DynamoQ::schedule(&req,&contexts,&mut gctx).await,Some(0));
            let tracker=gctx.tracker.as_ref().unwrap();
            let mut state=tracker.lock().unwrap();
            let score=state.last_score.as_ref().unwrap();
            assert_eq!(score["candidates"][0]["potential_decode_blocks"],if rid==1 {2} else {4});
            assert_eq!(score["candidates"][0]["potential_prefill_tokens"],if rid==1 {256} else {512});
            if rid==2 {
                assert!(state.live.contains_key(&1));assert!(!state.tracked.contains(&1));
                state.feedback(1,true,true);
            }
            drop(state);
            if rid==1 {tokio::time::advance(std::time::Duration::from_secs(301)).await;}
        }
        let mut state=gctx.tracker.as_ref().unwrap().lock().unwrap();
        let expire=state.history.iter().position(|e|e["kind"]=="expire").unwrap();
        assert_eq!(state.history[expire-1]["kind"],"score");
        assert_eq!(state.history[expire-1]["request_id"],2);
        assert_eq!(state.history[expire+1]["kind"],"admit");
        state.invalidate(0);assert_drained(&state);
    }

    #[derive(Clone)]
    struct LogBuffer(Arc<SyncMutex<Vec<u8>>>);
    impl std::io::Write for LogBuffer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes); Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }
    #[tokio::test(start_paused = true)]
    async fn expiry_observer_forwards_events_spans_and_respects_original_filter() {
        for emit_warnings in [true,false] {
            let output=LogBuffer(Arc::new(SyncMutex::new(Vec::new())));
            let writer=output.clone();
            let subscriber=tracing_subscriber::fmt().with_ansi(false).with_writer(move||writer.clone())
                .with_max_level(if emit_warnings {tracing::Level::INFO} else {tracing::Level::ERROR}).finish();
            let dispatch=tracing::Dispatch::new(subscriber);
            let _default=tracing::dispatcher::set_default(&dispatch);
            let bound=tracing::level_filters::LevelFilter::current()
                .max(tracing::level_filters::LevelFilter::WARN);
            let mut tracker=Tracker::new(128,1);
            assert!(tracing::level_filters::LevelFilter::current()<=bound);
            tracker.admit(request(1,0,vec![1]));
            tokio::time::advance(std::time::Duration::from_secs(301)).await;
            let span=tracing::error_span!("forwarded_span",case=emit_warnings);
            let _entered=span.enter();
            tracing::dispatcher::with_default(&tracker.expiry_dispatch,|| {
                assert_eq!(tracing::Span::current().id(),span.id());
                tracing::error!("FORWARDED_ERROR");
                tracing::info!("FILTERED_INFO");
            });
            tracker.admit(request(2,0,vec![2]));
            assert!(!tracker.tracked.contains(&1));
            let text=String::from_utf8(output.0.lock().unwrap().clone()).unwrap();
            assert_eq!(text.matches("Expiring stale request: 1").count(),usize::from(emit_warnings));
            assert_eq!(text.matches("FORWARDED_ERROR").count(),1);
            assert_eq!(text.matches("FILTERED_INFO").count(),usize::from(emit_warnings));
            assert!(text.contains("forwarded_span"));
            tracker.invalidate(0);assert_drained(&tracker);
        }
    }

    #[tokio::test]
    async fn v1_1_0_randomized_lifecycle_and_choice_oracle() {
        let weight=std::env::var("PORT_CPU_DYNAMO_WEIGHT").map(|x|x.parse::<f64>().unwrap()).unwrap_or(1.0);
        crate::policy_parameters::init_dynamo_cost(crate::policy_parameters::DynamoCostConfig {
            profile_id:"v1.1.0-cpu-test".into(),overlap_weight:weight,..Default::default()
        }).unwrap();
        let mut rng=StdRng::seed_from_u64(20261104);
        for block_size in [16,128] {
            let contexts:Vec<_>=(0..4).map(|_|Arc::new(Mutex::new(ScheduleContext {
                lmetric:LMetric::default(),block_hash:PrefixBlockHash::new(16384),kv_journal:Default::default(),dynamo:None,
            }))).collect();
            let mut gctx=DynamoContext::default();
            // rid -> (replica, prefix family, full prompt blocks, pending prefill).
            let mut live:BTreeMap<u64,(usize,u32,usize,usize)>=BTreeMap::new();
            for case in 0..1000 {
                let length=if case<7 {[1,block_size-1,block_size,block_size+1,255,8193,130000][case]}
                    else {rng.gen_range(1..8193)};
                let family=rng.gen_range(0..8u32);
                let mut req=entry(length,block_size);req.request.request_id=case as u64+1;
                req.request.input_tokens[0]=900000+family;
                req.block_hash_state=BlockHashState::new(&req.request.input_tokens,block_size);
                let mut hits=Vec::new();let mut trees=Vec::new();let mut enabled=Vec::new();
                for (idx,ctx) in contexts.iter().enumerate() {
                    let h=rng.gen_range(0..=length/block_size);
                    let mut ctx=ctx.lock().await;
                    ctx.block_hash=PrefixBlockHash::new(16384);
                    if h>0 {ctx.block_hash.insert(&req.block_hash_state.get_hashes()[..h],(0..h as u64).collect());}
                    ctx.kv_journal=Default::default();
                    let eligible=idx==0 || rng.gen_bool(0.8);
                    if !eligible {ctx.kv_journal.invalidate("oracle excluded worker".into());}
                    hits.push(h);trees.push(ctx.block_hash.len());enabled.push(eligible);
                }
                let mut expected=Vec::new();
                for idx in 0..4 {
                    let mut unique=HashSet::new();let mut pending=0;
                    for &(w,f,n,p) in live.values() {
                        if w==idx {for j in 0..n {unique.insert((f,j));} pending+=p;}
                    }
                    let added=(0..length/block_size).filter(|&j| !unique.contains(&(family,j))).count();
                    let prefill=pending+length-hits[idx]*block_size;
                    let blocks=unique.len()+added;
                    expected.push((weight*(prefill as f64/block_size as f64)+blocks as f64,trees[idx]));
                }
                let chosen=DynamoQ::schedule(&req,&contexts,&mut gctx).await.unwrap();
                let best=(0..4).filter(|&i|enabled[i]).map(|i|expected[i]).min_by(|a,b|a.partial_cmp(b).unwrap()).unwrap();
                assert_eq!(expected[chosen],best,"case={case} block_size={block_size}");
                let tracker=gctx.tracker.as_ref().unwrap();
                let state=tracker.lock().unwrap();let score=state.last_score.as_ref().unwrap();
                for c in score["candidates"].as_array().unwrap() {
                    let i=c["engine"].as_u64().unwrap() as usize;
                    let actual=weight*(c["potential_prefill_tokens"].as_u64().unwrap() as f64/block_size as f64)
                        + c["potential_decode_blocks"].as_u64().unwrap() as f64;
                    assert_eq!(actual,expected[i].0);
                }
                drop(state);
                live.insert(req.request.request_id,(chosen,family,length/block_size,length-hits[chosen]*block_size));
                // Complete prefills independently from completion, and free out of order.
                let ids:Vec<_>=live.keys().copied().collect();
                for rid in ids {
                    if rng.gen_bool(0.17) {
                        tracker.lock().unwrap().feedback(rid,true,false);live.get_mut(&rid).unwrap().3=0;
                    }
                    if rng.gen_bool(0.07) || live.len()>60 {
                        tracker.lock().unwrap().feedback(rid,false,true);live.remove(&rid);
                    }
                }
            }
            let tracker=gctx.tracker.unwrap();
            for rid in live.keys() {tracker.lock().unwrap().feedback(*rid,false,true);}
            let state=tracker.lock().unwrap();
            assert!(state.sequences.active_blocks().values().all(|&x|x==0));
            assert!(state.sequences.active_tokens(Instant::now()).values().all(|&x|x==0));
            assert!(state.live.is_empty());
        }
        println!("DYNAMO_V1_1_0_ORACLE cases=2000 mismatches=0 weight={weight} shared_prefix_dedup=true first_token_prefill_release=true");
    }
}
