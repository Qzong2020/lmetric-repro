"""Complete-session Weka pilot, with pinned upstream context-chain detection."""
import ast,hashlib,json,math,sys,types
from pathlib import Path
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parents[2]
REF=ROOT/'data/weka/aiperf_reference'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def chain_detector():
    # Execute the unchanged upstream algorithm with a minimal request DTO;
    # only its import of AIPerf's Pydantic DTOs is replaced. No AIPerf install.
    tree=ast.parse((REF/'weka_agent_chains.py').read_text())
    tree.body=[n for n in tree.body if not (isinstance(n,ast.ImportFrom) and n.module=='aiperf.dataset.loader.weka_trace_models')]
    m=types.ModuleType('pinned_weka_chain_reference');sys.modules[m.__name__]=m
    m.WekaNormalRequest=types.SimpleNamespace;m.WekaStreamingRequest=types.SimpleNamespace
    exec(compile(tree,str(REF/'weka_agent_chains.py'),'exec'),m.__dict__)
    return m.detect_agent_chains
def dto(r):return types.SimpleNamespace(**r,input_length=r['in'],output_length=r['out'])
def flatten(rs):
    for r in rs:
        if r['type']=='subagent':yield from flatten(r['requests'])
        else:yield r

def topology(trace,detect):
    nodes={};edges={};agents={};branch_records=[]
    normals=[(i,dto(r)) for i,r in enumerate(trace['requests']) if r['type']!='subagent']
    top=detect(normals);main=top.chains[top.main_index].requests
    for i,r in normals:nodes[('root',i)]=trace['requests'][i];edges[('root',i)]=set()
    def install_chains(detection,prefix,keyfn):
        live=[detection.main_index]+detection.worker_indices
        for cidx in live:
            chain=detection.chains[cidx]
            for p,(i,r) in enumerate(chain.requests):
                key=keyfn(i);agents[key]=f'{prefix}:chain{cidx}'
                if p:edges[key].add(keyfn(chain.requests[p-1][0]))
        return live
    install_chains(top,'main',lambda i:('root',i))
    # Flat root chains use the upstream preceding-main / first-later-join anchors.
    for cidx in top.worker_indices:
        chain=top.chains[cidx];first=chain.requests[0][0]
        preceding=max((i for i,r in main if i<first),default=main[0][0])
        firstkey=('root',first)
        if ('root',preceding)!=firstkey:edges[firstkey].add(('root',preceding))
        end=max(r.t+max(0,r.api_time or 0) for i,r in chain.requests)
        following=next((i for i,r in main if i>first and r.t+1e-6>=end),None)
        if following is not None:edges[('root',following)].add(('root',chain.requests[-1][0]))
        branch_records.append(dict(kind='inferred_root_chain',chain=cidx,preceding=preceding,join=following))
    for outer,entry in enumerate(trace['requests']):
        if entry['type']!='subagent':continue
        assert all(r['type']!='subagent' for r in entry['requests']),'deeper explicit nesting unsupported; reject whole trace'
        # An explicit marker belongs to the preceding retained SOURCE call,
        # even when a short title call caused chain detection to label the
        # actual long-running parent as a flat chain. Keep that spawn/join
        # relation instead of silently turning the child into background work.
        preceding=max((i for i,r in normals if i<outer),default=None)
        assert preceding is not None,'orphan subagent; reject whole session rather than drop load'
        for j,r in enumerate(entry['requests']):
            assert r['t']+1e-6>=entry['t'],'known published corpus uses absolute nested timestamps'
            nodes[(outer,j)]=r;edges[(outer,j)]=set()
        inner=detect([(j,dto(r)) for j,r in enumerate(entry['requests'])])
        live=install_chains(inner,entry['agent_id'],lambda j:(outer,j))
        ends=[]
        for cidx in live:
            c=inner.chains[cidx];edges[(outer,c.requests[0][0])].add(('root',preceding));ends.append((outer,c.requests[-1][0]))
        if entry.get('duration_ms') is not None:end=entry['t']+max(0,entry['duration_ms']/1000)
        else:end=max(r['t']+max(0,r.get('api_time') or 0) for r in entry['requests'])
        following=next((i for i,r in normals if i>outer and r.t+1e-6>=end),None)
        if following is not None:edges[('root',following)].update(ends)
        branch_records.append(dict(kind='explicit_subagent',outer=outer,agent_id=entry['agent_id'],chains=len(live),preceding=preceding,join=following))
    assert len(nodes)==sum(1 for _ in flatten(trace['requests']))
    # Prove acyclic, without assuming source serialization order equals dependency order.
    remaining=set(nodes);finished=set()
    while remaining:
        ready={k for k in remaining if edges[k]<=finished}
        assert ready,('dependency cycle',trace['id'])
        remaining-=ready;finished|=ready
    return nodes,edges,agents,branch_records

def main(out):
    source=ROOT/'data/weka/traces.jsonl';provenance=json.loads((source.parent/'provenance.json').read_text())
    assert sha(source)==provenance['sha256']
    detect=chain_detector();inventory=[];selected=[]
    for i,line in enumerate(source.open()):
        r=json.loads(line);flat=list(flatten(r['requests']))
        assert r['block_size']==64 and r['hash_id_scope']=='local'
        for q in flat:
            assert math.isfinite(q['t']) and q['t']>=0
            assert q['in']==len(q['hash_ids'])*64
        maximum=max(q['in']+q['out'] for q in flat)
        markers=[q for q in r['requests'] if q['type']=='subagent']
        intervals=[]
        for q in markers:
            end=q['t']+(q.get('duration_ms') or 0)/1000
            intervals.extend([(q['t'],1),(end,-1)])
        active=peak=0
        for _,delta in sorted(intervals):active+=delta;peak=max(peak,active)
        record=dict(index=i,id=r['id'],requests=len(flat),subagents=len(markers),peak_recorded_explicit_subagents=peak,
            max_context=maximum,output_tokens=sum(q['out'] for q in flat),
            zero_input_or_output_requests=sum(q['in']<=0 or q['out']<=0 for q in flat))
        record['context_eligible']=maximum<=131072 and record['subagents']>0 and record['zero_input_or_output_requests']==0
        record['eligible']=record['context_eligible'] and peak>=3
        inventory.append(record)
        if record['eligible'] and not selected:
            graph=topology(r,detect);selected.append((i,r,graph))
    assert len(inventory)==393 and len(selected)==1
    # One complete recorded parallel fork/join workflow, eight independent
    # instances. Root arrivals are open loop; no input or output truncation.
    tokpath=Path('/models/Qwen2.5-7B-Instruct/tokenizer.json');tok=Tokenizer.from_file(str(tokpath))
    alphabet=[' '+chr(97+i) for i in range(16)]
    alphabet_ids=[tok.encode(x,add_special_tokens=False).ids for x in alphabet]
    assert all(len(x)==1 for x in alphabet_ids)
    block_cache={};block_reverse={};fixtures=[];mapping={};source_graphs=[]
    span=max(max(q['t'] for q in graph[0].values()) for _,r,graph in selected)
    for instance,(i,r,graph) in enumerate(selected*8):
        nodes,edges,agents,branches=graph;namespace=f'{r["id"]}:instance{instance}'
        keymap={k:len(fixtures)+j for j,k in enumerate(nodes)}
        mapping[namespace]=dict(source_index=i,id=r['id'],instance=instance,branches=branches,requests=len(nodes),
            original_models=r['models'],root_arrival_index=instance)
        source_graphs.append(dict(namespace=namespace,edges={str(keymap[k]):[keymap[p] for p in sorted(ps,key=str)] for k,ps in edges.items()}))
        for key,q in nodes.items():
            ids=[]
            for hid in q['hash_ids']:
                cachekey=(namespace,hid)
                if cachekey not in block_cache:
                    digest=hashlib.sha256(json.dumps(cachekey,separators=(',',':')).encode()).hexdigest()[:62]
                    block=[151644]+[alphabet_ids[int(c,16)][0] for c in digest]+[151645]
                    assert len(block)==64 and block_reverse.setdefault(tuple(block),cachekey)==cachekey
                    block_cache[cachekey]=block
                ids.extend(block_cache[cachekey])
            assert len(ids)==q['in'];text=tok.decode(ids,skip_special_tokens=False)
            assert tok.encode(text,add_special_tokens=False).ids==ids
            fixtures.append(dict(source_index=keymap[key],source_trace_index=i,source_trace_id=r['id'],namespace=namespace,
                source_node=list(key),agent_id=namespace+':'+agents[key],parents=sorted(keymap[p] for p in edges[key]),
                workflow_index=instance,timestamp_seconds=q['t'],source_timestamp_seconds=q['t'],input_tokens=ids,input_length=len(ids),
                output_length=q['out'],text=text,hash_ids=q['hash_ids'],original_model=q['model']))
    # Both complete source blocks and two-block backend prefixes are injective.
    forward={64:{},128:{}};reverse={64:{},128:{}};repeats={64:0,128:0}
    for r in fixtures:
        for size in (64,128):
            a=hashlib.sha256(r['namespace'].encode());b=hashlib.sha256()
            for j in range(len(r['input_tokens'])//size):
                a.update(json.dumps(r['hash_ids'][j*(size//64):(j+1)*(size//64)],separators=(',',':')).encode()+b'\n')
                b.update(b''.join(t.to_bytes(4,'little') for t in r['input_tokens'][j*size:(j+1)*size]))
                ah=a.copy().hexdigest();bh=b.copy().hexdigest()
                if ah in forward[size]:repeats[size]+=1
                assert forward[size].setdefault(ah,bh)==bh
                assert reverse[size].setdefault(bh,ah)==ah
    target=out/'weka.jsonl'
    with target.open('x') as f:
        for r in fixtures:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    for name,value in [('weka_inventory.json',inventory),('weka_sessions.json',mapping),('weka_dependencies.json',source_graphs)]:
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2))
    result=dict(passed=True,source=provenance,source_sessions_total=len(inventory),eligible_sessions=sum(x['eligible'] for x in inventory),
        selection='first complete session with >=3 simultaneous explicit subagents, positive input/output lengths, and every prompt+full output <=131072; eight independent namespaces; frozen before any Weka inference. Zero-output sessions excluded whole; no node dropped or capped',
        context_eligible_sessions=sum(x['context_eligible'] for x in inventory),
        selected_source_indices=[i for i,r,g in selected],instances=8,requests_per_workflow=len(selected[0][2][0]),requests=len(fixtures),
        max_context=max(len(r['input_tokens'])+r['output_length'] for r in fixtures),input_tokens=sum(len(r['input_tokens']) for r in fixtures),
        output_tokens=sum(r['output_length'] for r in fixtures),fixture_sha256=sha(target),tokenizer_sha256=sha(tokpath),
        prefix_checks=repeats,chain_detection_revision=(REF/'revision.txt').read_text().strip(),
        chain_detection_sha256=sha(REF/'weka_agent_chains.py'),
        explicit_anchor_rule='preceding source normal request spawns each explicit marker; first later source normal at/after recorded child end joins all child-chain tails. Source anchors remain attached when chain partitioning labels a real parent as a flat chain because of a disjoint title-generation request',
        timing='uniform open-loop workflow starts at nominal_llm_rps / requests_per_workflow. Within each complete workflow, release every node when all its actual parents finish; recorded tool waits are disabled (ignore-trace-delays mode). Planned and actual request rates are reported separately',
        scope='complete-session, anonymous hash-reconstructed Weka pilot on one local model; not a full-corpus or official AgentX score; separate replay instances cannot share artificial cache prefixes')
    (out/'weka_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
