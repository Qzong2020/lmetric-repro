"""Freeze the first 512 requests before observing any new policy outcomes."""
import hashlib,itertools,json,sys
from pathlib import Path
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parents[2]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main(out):
    tokpath=Path('/models/Qwen2.5-7B-Instruct/tokenizer.json');tok=Tokenizer.from_file(str(tokpath))
    source=ROOT/'data/paper_cpu/qwen_traceB_blksz_16.jsonl'
    inflated=ROOT/'results/paper_cpu/replay-B/tokenized.jsonl'
    checks=json.loads((ROOT/'configs/paper_cpu/inputs.json').read_text())
    expected=next(x['sha256'] for x in checks['files'] if x['path']==str(source.relative_to(ROOT)))
    assert sha(source)==expected
    raw=[json.loads(x) for x in itertools.islice(source.open(),512)]
    records=[json.loads(x) for x in itertools.islice(inflated.open(),512)]
    forward={16:{},128:{}};reverse={16:{},128:{}};repeats={16:0,128:0}
    for i,(r,o) in enumerate(zip(records,raw)):
        ids=r['input_tokens'];assert r['index']==i
        assert r['input_length']==o['input_length']==len(ids)
        assert r['output_length']==o['output_length']>0 and r['hash_ids']==o['hash_ids']
        text=tok.decode(ids,skip_special_tokens=False)
        assert tok.encode(text,add_special_tokens=False).ids==ids
        r.update(text=text,source_index=i,timestamp_seconds=o['timestamp'],chat_id=o.get('chat_id'),parent_chat_id=o.get('parent_chat_id'))
        for size in (16,128):
            tokenhash=hashlib.sha256();anonhash=hashlib.sha256()
            for j in range(len(ids)//size):
                tokenhash.update(b''.join(t.to_bytes(4,'little') for t in ids[j*size:(j+1)*size]))
                anonhash.update(json.dumps(r['hash_ids'][j*(size//16):(j+1)*(size//16)],separators=(',',':')).encode()+b'\n')
                a=anonhash.copy().hexdigest();b=tokenhash.copy().hexdigest()
                if a in forward[size]:repeats[size]+=1
                assert forward[size].setdefault(a,b)==b
                assert reverse[size].setdefault(b,a)==a
    assert len(records)==512
    target=out/'trace_b.jsonl'
    with target.open('x') as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    result=dict(passed=True,selection='first 512 contiguous source requests, chosen before new inference',requests=512,
        source=str(source),source_sha256=sha(source),inflated_source=str(inflated),inflated_sha256=sha(inflated),
        tokenizer_sha256=sha(tokpath),fixture_sha256=sha(target),prefix_checks=repeats,
        max_context=max(len(r['input_tokens'])+r['output_length'] for r in records),
        input_tokens=sum(len(r['input_tokens']) for r in records),output_tokens=sum(r['output_length'] for r in records),
        original_span_seconds=records[-1]['timestamp_seconds']-records[0]['timestamp_seconds'],
        scope='real anonymous Trace B arrival/length/prefix replay; not an explicit multi-agent join DAG')
    (out/'trace_b_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
