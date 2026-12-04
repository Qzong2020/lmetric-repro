import gzip,hashlib,io,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
import seekable_logs as s
import stream_audit as a

def decoded(path):
    return subprocess.check_output(['zstd','-d','-c',str(s.physical(path))])

class LogTests(unittest.TestCase):
    def test_standard_gzip_random_seeks_utf8_and_incremental_index(self):
        with tempfile.TemporaryDirectory() as d:
            path=s.LogPath(Path(d)/'engine.log');pump=s.Pump(path)
            first='VALIDATION_STEP {"seq":1,"text":"中文"}\n'.encode()
            second=b'AGENT_QUEUE {"seq":2,"waiting":3}\n'
            # Split inside UTF-8, then leave the next JSON record incomplete.
            payload=first+second
            for cut in [first[:34],first[34:],second[:15]]:pump.emit(cut)
            strip=lambda x:x
            self.assertEqual(a.iter_tagged(path,'VALIDATION_STEP',strip).__next__()['seq'],1)
            self.assertEqual(list(a.iter_tagged(path,'AGENT_QUEUE',strip)),[])
            pump.emit(second[15:]);pump.output.close();pump.index.close()
            self.assertEqual(decoded(path),payload)
            self.assertEqual(path.read_text(),payload.decode())
            with path.open('rb') as reader:
                for offset in [0,13,len(first)-1,len(first),len(payload)-2]:
                    reader.seek(offset);self.assertEqual(reader.read(9),payload[offset:offset+9])
            self.assertEqual(list(a.iter_tagged(path,'AGENT_QUEUE',strip)),[dict(seq=2,waiting=3)])
            self.assertEqual(path.stat().st_size,len(payload))
    def test_pipe_eof_keeps_last_partial_line_and_hash(self):
        with tempfile.TemporaryDirectory() as d:
            path=s.LogPath(Path(d)/'gateway.log');pump=s.Pump(path)
            read,write=os.pipe();pump.start(os.fdopen(read,'rb'))
            payload=b'complete\nlast line without newline'
            os.write(write,payload);os.close(write);record=pump.join()
            self.assertEqual(decoded(path),payload)
            self.assertEqual(record['original_sha256'],hashlib.sha256(payload).hexdigest())
            self.assertEqual(record['original_bytes'],len(payload))
    def test_member_crc_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=s.LogPath(Path(d)/'bad.log');pump=s.Pump(path);pump.emit(b'evidence\n');pump.output.close();pump.index.close()
            raw=bytearray(s.physical(path).read_bytes());raw[-8]^=1;s.physical(path).write_bytes(raw)
            with self.assertRaises(ValueError):path.read_text()
    def test_real_child_pipe_large_json_crosses_member_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            path=s.LogPath(Path(d)/'large.log');pump=s.Pump(path)
            code="import json,sys;sys.stdout.buffer.write(('VALIDATION_STEP '+json.dumps({'seq':7,'text':'中'*6000000},ensure_ascii=False)+'\\n').encode())"
            child=subprocess.Popen([sys.executable,'-c',code],stdout=subprocess.PIPE)
            pump.start(child.stdout);self.assertEqual(child.wait(timeout=10),0);record=pump.join()
            rows=list(a.iter_tagged(path,'VALIDATION_STEP',lambda x:x))
            self.assertEqual(len(rows),1);self.assertEqual(rows[0]['text'],'中'*6000000)
            raw=decoded(path)
            self.assertEqual(hashlib.sha256(raw).hexdigest(),record['original_sha256'])
            self.assertGreater(len(s.meta(path)[0]),1)
if __name__=='__main__':unittest.main()
