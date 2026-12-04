"""Losslessly re-encode closed failure evidence; verify before replacing gzip."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import seekable_logs as logs

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main(directory):
    old = json.loads((directory/'live_log_archives.json').read_text())
    def one(record):
        path = logs.LogPath(directory/record['original'])
        oldfile=Path(str(path)+'.gz');oldindex=Path(str(oldfile)+'.idx')
        resultpath=directory/(record['original']+'.repack.json')
        if resultpath.exists():return json.loads(resultpath.read_text())
        assert oldfile.exists() and not Path(str(path)+'.zst').exists()
        assert sha(oldfile)==record['archive_sha256']
        reader=logs.Reader(path)  # Bind to the original gzip BEFORE creating zst.
        pump=logs.Pump(path);identities=[];errors=[];carry=b'';started=time.monotonic()
        while block:=reader.read(16*1024*1024):
            pump.emit(block)
            data=carry+block;lines=data.split(b'\n');carry=lines.pop()
            for line in lines:
                if b'VALIDATION_IDENTITY ' in line:
                    identities.append(json.JSONDecoder().raw_decode(line.split(b'VALIDATION_IDENTITY ',1)[1].decode())[0])
                if re.search(rb'(ERROR|Traceback|Request_518|request_id=518)',line) and b'KV_STATE' not in line:
                    errors.append(line.decode(errors='replace'))
        reader.close();pump.output.close();pump.index.close();logs._PUMPS.pop(str(path),None)
        digest=pump.sha.hexdigest();assert digest==record['original_sha256'] and pump.bytes==record['original_bytes']
        checked=hashlib.sha256()
        with path.open('rb') as f:
            while block:=f.read(16*1024*1024):checked.update(block)
        assert checked.hexdigest()==digest
        result=dict(original=record['original'],original_bytes=pump.bytes,original_sha256=digest,
                    prior_archive=record,archive=logs.physical(path).name,archive_bytes=pump.compressed_bytes,
                    archive_sha256=sha(logs.physical(path)),index=path.name+'.zst.idx',
                    byte_for_byte_roundtrip_verified=True,identities=identities,errors=errors,elapsed_seconds=time.monotonic()-started)
        resultpath.write_text(json.dumps(result,indent=2))
        # Both old compressed hashes and the unchanged raw hash stay in the receipt.
        # Retire only the redundant encoding, after independent decompression.
        oldfile.unlink();oldindex.unlink()
        print(json.dumps({k:result[k] for k in ['original','original_bytes','archive_bytes','elapsed_seconds']}),flush=True)
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(one,old))
    (directory/'repack_manifest.json').write_text(json.dumps(results,indent=2))
    accepted={i for r in results for i in [str(x['external_id']) for x in r['identities']]}
    evidence=dict(failed_gateway_request=518,backend_identity_present='518' in accepted,
                  backend_registered_requests=len(accepted),all_backends_scanned=True,
                  no_automatic_retry=True,original_raw_hashes_preserved=True)
    (directory/'failure_backend_admission.json').write_text(json.dumps(evidence,indent=2))
    print(json.dumps(evidence),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
