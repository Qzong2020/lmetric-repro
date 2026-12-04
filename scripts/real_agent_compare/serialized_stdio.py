"""Serialize complete Python log records across one backend's processes."""
import builtins
from contextlib import contextmanager
import fcntl
import json
import os
import sys
import threading

class ProcessGate:
    def __init__(self, path):
        self.path=path;self.mutex=threading.RLock();self.depth=0
        self.pid=os.getpid();self.fd=os.open(path,os.O_CREAT|os.O_RDWR,0o600)
        os.register_at_fork(after_in_child=self.after_fork)
    def after_fork(self):
        self.mutex=threading.RLock();self.depth=0;self.pid=os.getpid()
        os.close(self.fd);self.fd=os.open(self.path,os.O_CREAT|os.O_RDWR,0o600)
    @contextmanager
    def hold(self):
        with self.mutex:
            if self.pid!=os.getpid():self.after_fork()
            if self.depth==0:fcntl.flock(self.fd,fcntl.LOCK_EX)
            self.depth+=1
            try:yield
            finally:
                self.depth-=1
                if self.depth==0:fcntl.flock(self.fd,fcntl.LOCK_UN)

class LockedStream:
    _weka_serialized=True
    def __init__(self, stream, gate):self.stream=stream;self.gate=gate
    def write(self, value):
        with self.gate.hold():return self.stream.write(value)
    def flush(self):
        with self.gate.hold():return self.stream.flush()
    def __getattr__(self, name):return getattr(self.stream,name)

_gate=None
_original_print=builtins.print

def atomic_print(*args,**kwargs):
    # A module-level function preserves vLLM worker function registration.
    with _gate.hold():return _original_print(*args,**kwargs)

def install():
    global _gate,_original_print
    path=os.environ.get('WEKA_LOG_LOCKFILE')
    if not path or getattr(sys.stdout,'_weka_serialized',False):return
    gate=ProcessGate(path);_gate=gate;_original_print=builtins.print
    sys.stdout=LockedStream(sys.stdout,gate);sys.stderr=LockedStream(sys.stderr,gate)
    builtins.print=atomic_print
    print('VALIDATION_LOGGING '+json.dumps(dict(pid=os.getpid(),mode='process_serialized_stdio',lockfile=path)),flush=True)
