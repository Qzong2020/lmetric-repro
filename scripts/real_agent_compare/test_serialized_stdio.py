import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
class StdioTests(unittest.TestCase):
    def test_multiprocess_large_records_and_both_streams_remain_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            code='''import os,sys,json,multiprocessing,builtins
from serialized_stdio import install
install()
assert getattr(sys.modules[builtins.print.__module__],builtins.print.__name__) is builtins.print
def child(i):
 for seq in range(8):
  row={'worker':i,'seq':seq,'payload':'中'*200000}
  print('EVIDENCE '+json.dumps(row,ensure_ascii=False),flush=True)
  sys.stderr.write('SIDE '+json.dumps({'worker':i,'seq':seq})+'\\n');sys.stderr.flush()
if __name__=='__main__':
 multiprocessing.set_start_method('fork')
 ps=[multiprocessing.Process(target=child,args=(i,)) for i in range(4)]
 for p in ps:p.start()
 for p in ps:p.join();assert p.exitcode==0
'''
            env=dict(os.environ,PYTHONPATH=str(Path(__file__).parent.resolve()),WEKA_LOG_LOCKFILE=directory+'/records.lock')
            result=subprocess.run([sys.executable,'-u','-c',code],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=30)
            self.assertEqual(result.returncode,0,result.stdout[-1000:])
            evidence=[];side=[]
            for line in result.stdout.decode().splitlines():
                if line.startswith('EVIDENCE '):
                    row=json.loads(line[9:]);self.assertEqual(row.pop('payload'),'中'*200000);evidence.append((row['worker'],row['seq']))
                elif line.startswith('SIDE '):
                    row=json.loads(line[5:]);side.append((row['worker'],row['seq']))
                else:self.assertTrue(line.startswith('VALIDATION_LOGGING '))
            expected={(i,j) for i in range(4) for j in range(8)}
            self.assertEqual(set(evidence),expected);self.assertEqual(len(evidence),32)
            self.assertEqual(set(side),expected);self.assertEqual(len(side),32)
if __name__=='__main__':unittest.main()
