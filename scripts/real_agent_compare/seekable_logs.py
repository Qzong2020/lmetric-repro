"""Standard concatenated zstd frames with a small random-access side index.

New .zst files are independently readable by zstd -dc; legacy .gz stays readable; the index changes only audit
access cost. Raw bytes are preserved, including UTF-8 and partial pipe writes.
"""
import bisect,collections,gzip,hashlib,io,os,select,struct,subprocess,threading,time
import zstd_codec
from pathlib import Path,PosixPath
ENTRY=struct.Struct('<QQQQ')
_META={};_BLOCKS=collections.OrderedDict();_PUMPS={}
def physical(path):
    zst=Path(str(path)+'.zst')
    return zst if zst.exists() or str(path) in _PUMPS else Path(str(path)+'.gz')
def meta(path):
    pump=_PUMPS.get(str(path))
    if pump is not None:pump.flush()
    p=Path(str(physical(path))+'.idx');stat=p.stat();key=str(p.resolve())
    value=_META.get(key)
    if value is None or value['inode']!=stat.st_ino or stat.st_size<value['read']:
        value=dict(inode=stat.st_ino,read=0,entries=[],starts=[]);_META[key]=value
    size=stat.st_size//ENTRY.size*ENTRY.size
    if size>value['read']:
        with p.open('rb') as f:f.seek(value['read']);data=f.read(size-value['read'])
        assert len(data)%ENTRY.size==0
        for entry in ENTRY.iter_unpack(data):
            if value['entries']:
                last=value['entries'][-1];assert entry[0]==last[0]+last[2] and entry[1]==last[1]+last[3]
            else:assert entry[0]==entry[1]==0
            value['entries'].append(entry);value['starts'].append(entry[0])
        value['read']=size
    entries=list(value['entries']);starts=list(value['starts'])
    return entries,starts,(entries[-1][0]+entries[-1][2] if entries else 0)

class Reader(io.RawIOBase):
    def __init__(self,path):
        super().__init__();self.path=physical(path);self.entries,self.starts,self.size=meta(path)
        self.file=self.path.open('rb');self.pos=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else (self.pos+offset if whence==1 else self.size+offset)
        if self.pos<0:raise ValueError('negative seek')
        return self.pos
    def block(self,entry):
        begin,offset,size,compressed=entry;key=(str(self.path),offset,compressed)
        if key in _BLOCKS:_BLOCKS.move_to_end(key);return _BLOCKS[key]
        self.file.seek(offset);raw=self.file.read(compressed);assert len(raw)==compressed
        value=zstd_codec.decompress(raw,size) if self.path.suffix=='.zst' else gzip.decompress(raw);assert len(value)==size
        _BLOCKS[key]=value
        while len(_BLOCKS)>32:_BLOCKS.popitem(last=False)
        return value
    def readinto(self,target):
        view=memoryview(target);written=0
        while written<len(view) and self.pos<self.size:
            i=bisect.bisect_right(self.starts,self.pos)-1;entry=self.entries[i]
            offset=self.pos-entry[0];data=self.block(entry);count=min(len(view)-written,len(data)-offset)
            view[written:written+count]=data[offset:offset+count];written+=count;self.pos+=count
        return written
    def close(self):
        if not self.closed:self.file.close()
        super().close()

class LogPath(PosixPath):
    def compressed(self):return self.suffix=='.log' and physical(self).exists()
    def open(self,mode='r',buffering=-1,encoding=None,errors=None,newline=None):
        if mode.startswith('r') and self.compressed():
            reader=io.BufferedReader(Reader(self),buffer_size=256*1024)
            if 'b' in mode:return reader
            return io.TextIOWrapper(reader,encoding=encoding or 'utf-8',errors=errors or 'strict',newline=newline)
        return super().open(mode,buffering,encoding,errors,newline)
    def read_text(self,encoding=None,errors=None):
        if not self.compressed():return super().read_text(encoding=encoding,errors=errors)
        parts=[]
        with self.open('r',encoding=encoding,errors=errors) as f:
            while part:=f.read(1024*1024):parts.append(part)
        return ''.join(parts)
    def stat(self,*,follow_symlinks=True):
        if self.compressed():
            actual=physical(self).stat();values=list(actual);values[6]=meta(self)[2]
            return os.stat_result(values)
        return super().stat(follow_symlinks=follow_symlinks)

class Pump:
    def __init__(self,path):
        self.path=Path(str(path));self.lock=threading.RLock();self.buffer=bytearray()
        self.output=Path(str(path)+'.zst').open('xb');self.index=Path(str(path)+'.zst.idx').open('xb')
        _PUMPS[str(path)]=self
        self.sha=hashlib.sha256();self.bytes=0;self.compressed_bytes=0;self.error=None;self.thread=None
    def emit(self,block):
        if not block:return
        raw=zstd_codec.compress(block)
        self.output.write(raw);self.output.flush()
        self.index.write(ENTRY.pack(self.bytes,self.compressed_bytes,len(block),len(raw)));self.index.flush()
        self.sha.update(block);self.bytes+=len(block);self.compressed_bytes+=len(raw)
    def flush(self):
        # Readers request a committed frame; ordinary capture uses 16 MiB
        # frames so repeated full KV maps fit in the compressor's window.
        with self.lock:
            if self.buffer:
                self.emit(bytes(self.buffer));self.buffer.clear()
    def run(self,pipe):
        try:
            fd=pipe.fileno()
            while True:
                data=os.read(fd,1024*1024)
                if not data:break
                with self.lock:
                    self.buffer.extend(data)
                    if len(self.buffer)>=16*1024*1024:
                        self.emit(bytes(self.buffer));self.buffer.clear()
            self.flush()
        except BaseException as e:self.error=repr(e)
        finally:
            pipe.close();self.output.close();self.index.close();_PUMPS.pop(str(self.path),None)
    def start(self,pipe):
        self.thread=threading.Thread(target=self.run,args=(pipe,),daemon=True);self.thread.start()
    def join(self):
        self.thread.join(60);assert not self.thread.is_alive(),('log pump did not close',str(self.path))
        assert self.error is None,(str(self.path),self.error)
        with physical(self.path).open('rb') as f:compressed_sha=hashlib.file_digest(f,'sha256').hexdigest()
        return dict(original=self.path.name,original_bytes=self.bytes,original_sha256=self.sha.hexdigest(),
            archive=physical(self.path).name,archive_bytes=self.compressed_bytes,archive_sha256=compressed_sha,
            index=self.path.name+'.zst.idx',format='standard concatenated zstd frames, level 9, <=17 MiB raw/frame; side index optional for decompression')

def spawn(session,cmd,name,env):
    pump=Pump(session.out/name)
    p=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
    session.processes.append(p);session.log_pumps.append(pump);pump.start(p.stdout);return p
