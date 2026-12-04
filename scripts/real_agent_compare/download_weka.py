"""Fetch the pinned public trace, checking LFS bytes and digest before publishing."""
import hashlib,json,time,urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
REV='23f152f6f0f9399a85901b89a6458def0ef16729'
SIZE=1847151435
SHA='29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276'
DEST=ROOT/'data/weka/traces.jsonl'
URL=f'https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/resolve/{REV}/traces.jsonl?download=true'

def main():
    DEST.parent.mkdir(exist_ok=True)
    if not DEST.exists():
        part=DEST.with_suffix('.jsonl.part')
        for attempt in range(8):
            offset=part.stat().st_size if part.exists() else 0
            if offset==SIZE:break
            try:
                req=urllib.request.Request(URL,headers={'Range':f'bytes={offset}-'} if offset else {})
                with urllib.request.urlopen(req,timeout=120) as r:
                    append=offset>0 and r.status==206
                    with part.open('ab' if append else 'wb') as f:
                        last=time.monotonic()
                        while chunk:=r.read(4*1024*1024):
                            f.write(chunk)
                            if time.monotonic()-last>15:
                                print(json.dumps({'bytes':f.tell(),'total':SIZE}),flush=True);last=time.monotonic()
                if part.stat().st_size==SIZE:break
            except Exception as e:print(json.dumps({'attempt':attempt,'error':repr(e)}),flush=True)
        assert part.stat().st_size==SIZE,part.stat().st_size
        digest=hashlib.file_digest(part.open('rb'),'sha256').hexdigest()
        assert digest==SHA,digest
        part.rename(DEST)
    assert DEST.stat().st_size==SIZE
    digest=hashlib.file_digest(DEST.open('rb'),'sha256').hexdigest();assert digest==SHA
    metadata=dict(url=URL,revision=REV,bytes=SIZE,sha256=digest)
    (DEST.parent/'provenance.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata),flush=True)

if __name__=='__main__':main()
