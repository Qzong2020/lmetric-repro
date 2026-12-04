import asyncio,gzip,hashlib,io,json,os,subprocess,tempfile,unittest
from pathlib import Path
import seekable_logs as s
import stream_audit as a
from backend_transport import CloseCompletionConnections

class RecoveryTests(unittest.TestCase):
    def test_zstd_independent_decoder_live_flush_and_seeks(self):
        with tempfile.TemporaryDirectory() as d:
            path=s.LogPath(Path(d)/'engine.log');pump=s.Pump(path)
            raw=('VALIDATION_STEP '+json.dumps({'seq':1,'text':'中文'})+'\n').encode()+b'tail'
            with pump.lock:pump.buffer.extend(raw)
            self.assertEqual(path.read_text(),raw.decode())
            with path.open('rb') as f:
                f.seek(13);self.assertEqual(f.read(27),raw[13:40])
            pump.output.close();pump.index.close();s._PUMPS.pop(str(path),None)
            decoded=subprocess.check_output(['zstd','-d','-c',str(s.physical(path))])
            self.assertEqual(decoded,raw)
            self.assertEqual(list(a.iter_tagged(path,'VALIDATION_STEP',lambda x:x))[0]['seq'],1)
    def test_legacy_gzip_still_readable(self):
        with tempfile.TemporaryDirectory() as d:
            path=s.LogPath(Path(d)/'old.log');raw=b'old failure evidence\n';packed=gzip.compress(raw)
            Path(str(path)+'.gz').write_bytes(packed)
            Path(str(path)+'.gz.idx').write_bytes(s.ENTRY.pack(0,0,len(raw),len(packed)))
            self.assertEqual(path.read_bytes(),raw)
    def test_checksum_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            path=s.LogPath(Path(d)/'bad.log');pump=s.Pump(path);pump.emit(b'evidence\n');pump.output.close();pump.index.close();s._PUMPS.pop(str(path),None)
            packed=bytearray(s.physical(path).read_bytes());packed[-1]^=1;s.physical(path).write_bytes(packed)
            with self.assertRaises(ValueError):path.read_text()
    def test_no_retry_and_close_header_preserves_body(self):
        async def check():
            calls=[];sent=[]
            async def app(scope,receive,send):
                calls.append(scope)
                await send({'type':'http.response.start','status':200,'headers':[(b'content-type',b'application/json')]})
                await send({'type':'http.response.body','body':b'{"result":"same"}'})
            async def send(message):sent.append(message)
            await CloseCompletionConnections(app)({'type':'http','path':'/v1/completions','headers':[(b'x-request-id',b'518')]},None,send)
            self.assertEqual(len(calls),1)
            self.assertIn((b'connection',b'close'),sent[0]['headers'])
            self.assertEqual(sent[1]['body'],b'{"result":"same"}')
        asyncio.run(check())
if __name__=='__main__':unittest.main()
