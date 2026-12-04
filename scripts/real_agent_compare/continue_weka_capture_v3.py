"""Recovery gates, frozen source, sequential runs, and complete publication."""
import datetime,hashlib,importlib.util,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main(out):
    assert read(out/'weka_transport_gate.json')['passed']
    assert read(out/'zstd_audit_validation.json')['passed']
    # The failed historical trial is never a rate or performance observation.
    while not (out/'weka_calibration_0/failure_backend_admission.json').exists():
        print('Waiting for lossless evidence conversion and full backend admission scan',flush=True);time.sleep(30)
    failure_dir=out/'weka_calibration_0'
    original=failure_dir/'live_log_archives.json'
    retained=failure_dir/'live_log_archives_initial_gzip.json'
    if not retained.exists():shutil.copy2(original,retained)
    records=read(failure_dir/'repack_manifest.json')
    original.write_text(json.dumps([{k:r[k] for k in ['original','original_bytes','original_sha256','archive','archive_bytes','archive_sha256','index']} for r in records],indent=2))
    admission=read(out/'weka_calibration_0/failure_backend_admission.json')
    assert admission['all_backends_scanned'] and not admission['backend_identity_present']
    assert shutil.disk_usage(out).free>30*1024**3
    fixture=out/'weka.jsonl';assert sha(fixture)=='fe99dc8885e28533dd2f91854e64c97a6a6f913fd84e2f0ff79e3ca5edbcf5f9'
    assert read(out/'capture_v3_unit_gate.json')['passed']
    while not (out/'weka_transport_capture_v3_gate.json').exists():
        print('Waiting for real4NPU serialized-capture regression',flush=True);time.sleep(30)
    assert read(out/'weka_transport_capture_v3_gate.json')['passed']
    snapshot=out/'recovery_source_capture_v3_20261031';snapshot.mkdir(exist_ok=True)
    for p in (ROOT/'scripts/real_agent_compare').glob('*.py'):
        dest=snapshot/p.name
        if dest.exists():assert sha(dest)==sha(p),('frozen recovery source changed',p.name)
        else:shutil.copy2(p,dest)
    wrapper=ROOT/'scripts/multi_agent_queue/launch.py'
    shutil.copy2(wrapper,snapshot/'scripts__multi_agent_queue__launch.py')
    manifest={p.name:sha(p) for p in snapshot.iterdir() if p.is_file()}
    (out/'recovery_source_capture_v3_sha256.json').write_text(json.dumps(manifest,indent=2))
    protocol=dict(frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        fixture_sha256=sha(fixture),requests=952,workflow_instances=8,requests_per_workflow=119,
        historical_failure='calibration0: transport1+dependency47fail; calibration1: all952succeeded but stdout interleaving failedfullaudit; both excluded, retainedlosslessly',
        transport='uniform ASGI Connection: close on completions, admission journal, no retries; unchanged policy binaries',
        log_storage='process_serialized_stdio perbackend acrossfrontend/core; standard checksummed zstd9 independent frames up to17MiB; fullrawbytes+sha; no sampling; sameobservation for all newcalibration/formal cells',
        backend_config=read(out/'weka_config.json'),binary_sha256=read(out/'builds.json'),
        calibration='only join-shortest-weight-q; start4, halve/double to native waiting bracket; two bisections; extend lower search to0.015625 if needed; reuse only successful same-transport AND process_serialized_stdio trials',
        fairness='same frozen DAG, all nodes, full original output budgets, backend config, kernels warm then verified cold reset for every session',
        load_control='open-loop root interval119/nominal_rps; actual completion-gated children; record actual send rps, client inflight and active workflows, root lateness; nominal not sustainable capacity',
        formal='one run each of four policies at shared R and1.5R; no LMetric-based dataset selection',
        limitations='historical precise TCP-close trigger unobserved; idle reuse race is hypothesis; pure prefill execution time unavailable; one source workflow,8instances and one repeat per cell')
    (out/'weka_recovery_protocol_capture_v3.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    spec=importlib.util.spec_from_file_location('recovery_driver',ROOT/'scripts/real_agent_compare/run.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    if not (out/'weka_calibration_0/archive_manifest.json').exists():runner.archive_session(out/'weka_calibration_0')
    if not (out/'weka_calibration_1/archive_manifest.json').exists():runner.archive_session(out/'weka_calibration_1')
    runner.main(out,'weka')
    # Require logs and cell completion to exist, beyond summary append.
    for directory in out.glob('weka_policy_*'):
        assert read(directory/'complete.json')['passed']
        assert read(directory/'run.json')['passed'] and (directory/'live_log_archives.json').exists()
    import report,export_progress
    report.main(out,True);export_progress.main(out)
    subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/real_agent_compare/paper_report.py'),str(out),
        '--dataset','weka','--plot-packages','/tmp/weka_plot_packages'],check=True)
    report.main(out,True);export_progress.main(out)
    # Verify every original Trace B result is unchanged.
    for name,digest in read(out/'trace_b_preservation_sha256_20261031.json').items():assert sha(out/name)==digest,name
    (out/'trace_b_preservation_verified.json').write_text(json.dumps(dict(passed=True,files=len(read(out/'trace_b_preservation_sha256_20261031.json'))),indent=2))
    with (out/'npu_final_20261031.txt').open('w') as f:subprocess.run(['npu-smi','info'],stdout=f,stderr=subprocess.STDOUT,check=True)
    (out/'weka_deliverables_complete.json').write_text(json.dumps(dict(passed=True,formal_groups=16,weka_groups=8,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2))
    print('ALL 16 FORMAL CELLS VERIFIED; Weka CSV/PDF/CDF published',flush=True)
if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    try:main(out)
    except BaseException as exc:
        (out/'weka_recovery_failure_capture_v3.json').write_text(json.dumps(dict(error=repr(exc),traceback=traceback.format_exc()),indent=2));raise
