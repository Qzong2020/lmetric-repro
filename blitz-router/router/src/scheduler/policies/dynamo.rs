//! Dynamo v1.1.0 aggregated routing, embedded in the Ascend Router.
//! Official selector and active-sequence source is vendored without Rust edits.
//! Transport, cache-event journal and lifecycle adaptation remain local.
#[cfg(feature = "dynamo-q")]
mod upstream_adapter;
#[cfg(feature = "dynamo-q")]
pub(crate) use upstream_adapter::{DynamoQ, TrackerHandle};
#[cfg(feature = "dynamo-po-q")]
use policy_dsl::policy;

// Archived local prefill-only ablation; not the v1.1.0 aggregated baseline.
#[cfg(feature = "dynamo-po-q")]
// dynamo-po-q := Dynamo Prefill-node logit.
// No active decode at a Prefill node, so the decode term degenerates to a
// floor(prefill_block) fallback; per-request prefill term is the full
// prefill_tokens = queued + new.
policy! {
    name: DynamoPoQ,
    gctx: (),
    body: {
        select_min_by(&root_target(&observations), |o| {
            let block_size = o.block_size.max(1);
            let prefill_token = prefill_tokens(req, o);
            let potential_prefill_block = prefill_token as f64 / block_size as f64;
            let decode_block = potential_prefill_block.floor();
            let logit = o.dynamo_overlap_weight * potential_prefill_block + decode_block;
            (logit * 1000.0) as u64
        })
    },
}
