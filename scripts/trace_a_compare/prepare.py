"""Freeze local Trace A candidates, exact tokenizer and 16->128 prefix identities."""
from array import array
import hashlib
import json
from pathlib import Path
import sys
from tokenizers import Tokenizer

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def main(out):
    tokpath=Path('/models/Qwen2.5-7B-Instruct/tokenizer.json')
    tok=Tokenizer.from_file(str(tokpath))
    blocks={r['hash_id']:r['tokens'] for r in map(json.loads,(out/'inflated/blocks.jsonl').open())}
    forward={16:{},128:{}}; reverse={16:{},128:{}}; repeats={16:0,128:0}
    rows=[]; maxima=[]
    for raw in map(json.loads,(out/'candidate_source.jsonl').open()):
        ids=[t for h in raw['hash_ids'] for t in blocks[h]]
        assert len(ids)==raw['input_length']
        text=tok.decode(ids,skip_special_tokens=False)
        assert tok.encode(text,add_special_tokens=False).ids==ids
        anon=hashlib.sha256(); token=hashlib.sha256()
        for j in range(len(ids)//16):
            anon.update(int(raw['hash_ids'][j]).to_bytes(8,'little'))
            token.update(b''.join(int(t).to_bytes(4,'little') for t in ids[j*16:(j+1)*16]))
            for size in (16,128):
                if (j+1)*16%size: continue
                a,b=anon.copy().hexdigest(),token.copy().hexdigest()
                if a in forward[size]:
                    repeats[size]+=1; assert forward[size][a]==b
                assert reverse[size].setdefault(b,a)==a,('false prefix alias',size,raw['source_index'])
                forward[size][a]=b
        rows.append(dict(raw,text=text,input_tokens=ids,timestamp_seconds=raw['timestamp']))
    with (out/'candidates.jsonl').open('x') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    result=dict(passed=True,requests=len(rows),max_context=max(r['input_length']+r['output_length'] for r in rows),
        tokenizer_sha256=sha(tokpath),candidate_sha256=sha(out/'candidates.jsonl'),source_sha256=sha('data/paper_cpu/qwen_traceA_blksz_16.jsonl'),
        block_archive_sha256=sha(out/'inflated/blocks.jsonl'),repeated_prefix_checks=repeats,
        complete_prefixes={k:len(v) for k,v in forward.items()},source_block_size=16,engine_block_size=128,
        reconstruction='author TokenSampler blocks frozen once; shared anonymous block tokens; exact decode/encode; injective full-prefix mapping',
        semantics='anonymous content, original lengths/order/seconds timestamps and prefix identities; no original semantic content')
    (out/'candidate_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main(Path(sys.argv[1]).resolve())
