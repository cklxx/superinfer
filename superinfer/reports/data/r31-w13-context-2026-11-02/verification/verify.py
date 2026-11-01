"""Independent CPU-only run31 evidence audit. Never imports artifact code."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import statistics

p = argparse.ArgumentParser()
p.add_argument('raw', type=Path)
p.add_argument('pack', type=Path)
p.add_argument('output', type=Path)
p.add_argument('--archive', type=Path, default=Path('/data/tmp/si-gemm-r31.tgz'))
a = p.parse_args()
r, pack = a.raw.resolve(), a.pack.resolve()
c = r / 'context'
errors = []
checks = collections.Counter()
def check(condition, label):
    checks[label] += 1
    if not condition:
        errors.append(label)
def read(p):
    return json.loads(p.read_text())
def jsonl(p):
    return [json.loads(line) for line in p.read_text().splitlines()]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def close(x, y):
    return math.isclose(x, y, rel_tol=0, abs_tol=1e-8)
def stats(xs):
    xs = list(xs)
    return dict(n=len(xs), median=statistics.median(xs), min=min(xs), max=max(xs))
def manifest(root, path):
    paths = []
    for line in path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        f = (root / name).resolve()
        check(f.is_relative_to(root), 'manifest path safety')
        check(f.is_file() and sha(f) == digest, 'manifest file hash')
        paths.append(f)
    check(len(set(paths)) == len(paths), 'manifest unique entries')
    actual = {f.resolve() for f in root.rglob('*') if f.is_file() and f != path}
    return dict(count=len(paths), unlisted=sorted(str(x) for x in actual-set(paths)), missing=sorted(str(x) for x in set(paths)-actual))
report = {}
report['archive_sha256'] = sha(a.archive)
check(report['archive_sha256'] == '0b770d6064888619c8a3b0ecf034ada72694841009b34ce47bd5be19eacf0fc3', 'immutable archive SHA256')
report['pull_manifest'] = manifest(r, r/'PULL_SHA256SUMS')
# The outer transport manifest uses out/... names relative to its parent.
report['outer_pull_manifest'] = manifest(r.parent.parent, r.parent/'PULL_SHA256SUMS')
report['pack_manifest'] = manifest(pack, pack/'SHA256SUMS')
check(set(report['outer_pull_manifest']['unlisted']) == {str(r/'PULL_SHA256SUMS'), str(r.parent.parent/'batch.log')}, 'outer manifest unlisted files limited to nested manifest and wrapper batch log')
routes = read(pack/'routes-d22.json')
check(len(routes['rows']) == 40, 'forty frozen route rows')
for row in routes['rows']:
    original, ids = row['original_ids'], row['ids']
    check(len(original) == len(ids) == 36 and len(set(original)) == len(set(ids)) == 22, 'route D22 top6 six-token shape')
    check(all(type(i) is int and 0 <= i < 64 for i in ids), 'route E64 domain')
    check(all((original[i] == original[j]) == (ids[i] == ids[j]) for i in range(36) for j in range(36)), 'exact route multiplicity relabeling')
report['route_source_rows'] = [x['source_row'] for x in routes['rows']]
check(not report['pull_manifest']['unlisted'], 'pull manifest exhaustive')
check(not report['pack_manifest']['unlisted'], 'pack manifest exhaustive')
outer, meta, result = read(r/'config.json'), read(c/'config.json'), read(c/'result.json')
check(outer['source_manifest'] == (pack/'SHA256SUMS').read_text(), 'recorded source manifest equals frozen pack')
check(meta['routes_sha256'] == sha(pack/'routes-d22.json'), 'route hash')
check(result['metadata'] == meta, 'result metadata')
build = read(r/'build-evidence/build-identity.json')
check(build['sha256'] == sha(r/'build-evidence'/Path(build['module_path']).name), 'actual binary hash')
report['node_binary_sha256'] = build['sha256']
rows = jsonl(c/'samples.jsonl')
banks = jsonl(c/'warp_stamps.jsonl')
exported_events = jsonl(c/'kernel_events.jsonl')
by_sample = {x['sample_id']: x for x in rows}
bank_map = {x['sample_id']: x['stamps'] for x in banks}
event_map = collections.defaultdict(list)
for e in exported_events:
    event_map[e['sample_id']].append(e)
arms = ('standalone', 'graph_no_shared', 'graph_shared')
expected = {f'context-p{i:02d}-{arm}' for i in range(20) for arm in arms}
check(len(rows)==60 and set(by_sample)==expected, 'complete unique samples')
check(len(banks)==60 and set(bank_map)==expected, 'complete unique exported banks')
check(set(event_map)==expected, 'complete event sample identities')
check({f.name[:-11] for f in c.glob('*.trace.json')}==expected, 'exact raw trace files')
check({f.name[:-12] for f in c.glob('*.stamps.json')}==expected, 'exact raw stamp files')
order = []
for i in range(20):
    arm_order=arms[i%3:]+arms[:i%3]
    if i%2: arm_order=arm_order[::-1]
    order.extend(f'context-p{i:02d}-{arm}' for arm in arm_order)
check([x['sample_id'] for x in rows]==order, 'frozen cyclic reversed order')
resources=collections.Counter()
resource_examples={}
metrics={}
evidence=[]
trace_ids=set()
all_graph_nodes={arm: [] for arm in arms}
all_stamp_digests=set()
last_stamp_end=None
all_ts=[]
occupancy_zero=collections.Counter()
name_counts=collections.Counter()

def role(name):
    if 'w13_ring<' in name: return 'routed W13'
    if 'w2_ring<' in name: return 'routed W2'
    if 'w13_act<' in name: return 'routed activation'
    if 'w2_sum<' in name: return 'routed sum'
    if 'humming<' in name:
        if 'Shape<0u, 1280u, 5120u>' in name: return 'shared W13'
        if 'Shape<0u, 5120u, 640u>' in name: return 'shared W2'
        return 'unknown Humming'
    if 'CUDAFunctorOnSelf_add<int>' in name:return 'route IDs'
    if 'CUDAFunctorOnSelf_add<float>' in name:return 'route weights'
    if 'vllm::act_and_mul_kernel' in name:return 'shared activation'
    if 'CUDAFunctor_add<c10::BFloat16>' in name:return 'shared sum'
    return 'unknown'

for s in rows:
    sid=s['sample_id']; arm=s['arm']; pair=s['pair']
    check(sid==f'context-p{pair:02d}-{arm}', 'row arm pair identity')
    trace=read(c/f'{sid}.trace.json')
    stamps=read(c/f'{sid}.stamps.json')
    check(stamps['sample_id']==sid, 'raw stamp sample identity')
    check(stamps['metadata']==dict(meta, arm=arm, pair=pair), 'raw stamp metadata')
    check(stamps['stamps']==bank_map[sid], 'all raw versus exported stamp fields')
    check(stamps['grid13']==stamps['grid2']==264, 'active stamp grids')
    check(len(stamps['stamps'])==2 and all(len(b)==8192 for b in stamps['stamps']), 'full banks retained')
    bank_digest=hashlib.sha256(json.dumps(stamps['stamps']).encode()).hexdigest()
    check(bank_digest not in all_stamp_digests, 'no reused raw bank')
    all_stamp_digests.add(bank_digest)
    active=[]
    for b in stamps['stamps']:
        check(all(len(v)==5 and all(type(x) is int for x in v) for v in b), 'integer five-column bank')
        act=b[:264*8]
        check(all(0<v[0]<=v[1]<=v[2] and v[3]>=0 and v[4]>=0 for v in act), 'active timestamps ordered')
        check(all(v==[0]*5 for v in b[264*8:]), 'unused bank slots zero')
        active.append(act)
    begin=min(v[0] for b in active for v in b)
    end=max(v[2] for b in active for v in b)
    if last_stamp_end is not None:check(begin>last_stamp_end, 'stamp replay monotonic nonoverlap')
    last_stamp_end=end
    evs=[(i,e) for i,e in enumerate(trace['traceEvents']) if e.get('cat')=='kernel']
    check(len(evs)=={'standalone':6,'graph_no_shared':240,'graph_shared':400}[arm], 'raw kernel count')
    check(len(evs)==len(event_map[sid]), 'all raw kernel rows exported')
    trace_ids.add(trace['trace_id'])
    annotations=[e for e in trace['traceEvents'] if e.get('cat')=='user_annotation']
    launches=[e for e in trace['traceEvents'] if e.get('cat')=='cuda_runtime' and e.get('name')=='cudaGraphLaunch']
    check(len(annotations)==1 and annotations[0]['name']==f'run31/{sid}' and annotations[0]['pid']==meta['process_id'], 'trace replay annotation')
    check(len(launches)==1 and launches[0]['pid']==meta['process_id'], 'single graph replay per trace')
    check(trace['traceName']==s['trace']==f'/workspace/out/r31/context/{sid}.trace.json', 'trace path correspondence')
    check(trace['deviceProperties'][0]['name']=='NVIDIA H200' and trace['deviceProperties'][0]['numSms']==132, 'raw device identity')
    nodes=[]
    for (idx,e), exported in zip(evs,event_map[sid]):
        args=e['args']; st=e['ts']*1000; en=st+e['dur']*1000
        check(e['ph']=='X' and math.isfinite(e['dur']) and e['dur']>0,'complete positive kernel event')
        check(exported['sample_id']==exported['replay_id']==sid and exported['process_id']==meta['process_id'] and exported['run_uuid']==meta['run_uuid'], 'exported event provenance')
        check(exported['trace_event_index']==idx and exported['name']==e['name'] and exported['args']==args and exported['pid']==e['pid'] and exported['tid']==e['tid'], 'lossless raw exported event correspondence')
        check(exported['start_ns']==st and exported['end_ns']==en and close(exported['duration_us'],e['dur']), 'raw exported timing correspondence')
        check(exported['stream']==args['stream'] and exported['device']==args['device'] and exported['correlation']==args['correlation'] and exported['graph_id']==args['graph id'] and exported['graph_node_id']==args['graph node id'], 'raw exported launch identity')
        check(args['correlation']==launches[0]['args']['correlation'], 'all kernels correlate to one graph launch')
        nodes.append((args['graph id'],args['graph node id']))
        rr=role(e['name']); name_counts[rr]+=1
        resource={k:args.get(k) for k in ['grid','block','registers per thread','shared memory','static shared memory','dynamic shared memory']}
        key=(rr,json.dumps(resource,sort_keys=True))
        resources[key]+=1
        resource_examples[rr]=args
        if args.get('occupancy',{}).get('activeBlocksPerMultiprocessor')==0:occupancy_zero[rr]+=1
    check(len(set(nodes))==len(nodes),'unique graph node identities within replay')
    all_graph_nodes[arm].append(sorted(nodes))
    rings=sorted([e for _,e in evs if role(e['name'])=='routed W13'],key=lambda e:e['ts'])
    check(len(rings)==(1 if arm=='standalone' else 40),'one or forty routed W13 launches')
    check(len({e['name'] for e in rings})==1,'unambiguous routed W13 specialization')
    ring=rings[-1]
    # Use native raw duration, not exported ns endpoints or stored sample metrics.
    duration=ring['dur']
    a0=active[0]
    starts=sorted(v[0] for v in a0); streams=sorted(v[1] for v in a0); ends=sorted(v[2] for v in a0); h=len(a0)//2
    m=dict(duration=duration,span=(ends[-1]-starts[0])/1000,wave=(starts[-1]-starts[0])/1000,prologue=(streams[h]-starts[h])/1000,streaming=(ends[h]-streams[h])/1000,tail=(ends[-1]-ends[h])/1000)
    m['edge']=duration-m['span'];m['edge_wave']=m['edge']+m['wave'];m['duration_over_span']=duration/m['span']
    for key,value in s['metrics'].items():check(close(value,m[key]),'raw recomputed sample metric '+key)
    check(all(close(x,y['dur']) for x,y in zip(s['all_layer_w13_durations_us'],rings)) and len(s['all_layer_w13_durations_us'])==len(rings),'all layer duration list from raw')
    metrics[(pair,arm)]=m
    prev=rings[-2]['ts'] if len(rings)>1 else -math.inf
    producers=sorted([e for _,e in evs if role(e['name']) in ['route IDs','route weights'] and prev<e['ts']<ring['ts']], key=lambda e:e['ts'])
    check(len(producers)==2 and [role(e['name']) for e in producers]==['route IDs','route weights'],'unambiguous last-layer producers')
    ns=lambda e:e['ts']*1000
    endns=lambda e:ns(e)+e['dur']*1000
    check(producers[0]['pid']==producers[1]['pid']==ring['pid'] and endns(producers[0])<=ns(producers[1]) and endns(producers[1])<=ns(ring),'producer and W13 ordering')
    ready=endns(producers[1]);rs=ns(ring)
    hs=sorted([e for _,e in evs if role(e['name']) in ['shared W13','shared W2'] and ns(e)>=ready],key=lambda e:e['ts'])
    check(len(hs)==(2 if arm=='graph_shared' else 0),'final shared W13 W2 pair')
    h13=hs[0] if hs else None
    live=bool(h13 and ns(h13)<=rs<endns(h13))
    check(live==s['shared_live'],'shared live flag')
    check(s['routes_ready_ns']==ready and s['ring_start_ns']==rs,'recorded final producer and ring boundary')
    if h13:
        er=next(e for e in event_map[sid] if e['trace_event_index']==next(i for i,e in evs if e is h13))
        check(er==s['shared_w13'],'recorded final shared W13 event')
    else:check(s['shared_w13'] is None,'no shared W13 in no-shared arms')
    check(s['correct'] is True and s['valid'] is True,'retained correctness and validity flags')
    # Independent summaries, retaining stamp-only W2 and sample-level identity.
    w2=active[1]
    evidence.append(dict(sample_id=sid,arm=arm,pair=pair,metrics=m,shared_live=live,producer_to_ring_us=(rs-ready)/1000,shared_start_to_ring_us=(rs-ns(h13))/1000 if h13 else None,shared_w13_duration_us=h13['dur'] if h13 else None,shared_remaining_us=(endns(h13)-rs)/1000 if h13 else None,sm_ids=[sorted({v[3] for v in b}) for b in active],items_sum=[sum(v[4] for v in b) for b in active],w2_span_us=(max(v[2] for v in w2)-min(v[0] for v in w2))/1000,trace_path=str(c/f'{sid}.trace.json'),stamp_path=str(c/f'{sid}.stamps.json')))
    all_ts.append((min(e['ts'] for _,e in evs), max(e['ts']+e['dur'] for _,e in evs)))
check(len(trace_ids)==60,'unique trace IDs')
check(all(x[1]<y[0] for x,y in zip(all_ts,all_ts[1:])),'trace replay nonoverlap and collection order')
for arm, seq in all_graph_nodes.items():check(all(x==seq[0] for x in seq),'consistent graph nodes across '+arm)
report['raw_counts']=dict(samples=len(rows),traces=len(trace_ids),stamp_files=len(all_stamp_digests),kernel_events=len(exported_events),kernel_roles=dict(name_counts),correct_flags=sum(s['correct'] is True for s in rows),warp_rows_total=len(rows)*2*8192,active_warp_rows_total=len(rows)*2*264*8)
report['resources']=[dict(role=k[0],count=count,observed=json.loads(k[1])) for k,count in sorted(resources.items())]
report['occupancy_zero_rows']=dict(occupancy_zero)
report['resource_example_args']=resource_examples
report['arm_metrics']={arm:{key:stats(metrics[(i,arm)][key] for i in range(20)) for key in next(iter(metrics.values()))} for arm in arms}
deltas=[]
for i in range(20):
    s,n,g=[metrics[(i,arm)] for arm in arms]
    d={'pair':i,'predecessor_context':n['duration']-s['duration'],'co_running_context':g['duration']-n['duration'],'total_context':g['duration']-s['duration']}
    for label,left,right in [('predecessor',s,n),('co_running',n,g),('total',s,g)]:
        for phase in ['edge','wave','edge_wave','prologue','span','streaming','tail']:
            d[f'{label}_{phase}']=right[phase]-left[phase]
    d['P_over_T']=d['predecessor_context']/d['total_context']
    d['C_over_T']=d['co_running_context']/d['total_context']
    d['co_running_edge_wave_over_C']=d['co_running_edge_wave']/d['co_running_context']
    d['shared_over_standalone_duration']=g['duration']/s['duration']
    d['no_shared_over_standalone_duration']=n['duration']/s['duration']
    d['shared_over_no_shared_duration']=g['duration']/n['duration']
    deltas.append(d)
    stored=result['paired_deltas_us'][i]
    check(stored['pair']==i and all(close(v,d[k]) for k,v in stored.items()),'recomputed paired result')
summary={key:stats(d[key] for d in deltas) for key in deltas[0] if key!='pair'}
for k,v in result['median_deltas_us'].items():check(close(v,summary[k]['median']),'recomputed result median '+k)
P,C,T=[summary[key]['median'] for key in ['predecessor_context','co_running_context','total_context']]
live=sum(s['shared_live'] for s in evidence)
in_range=7<=T<=11
pred=in_range and P>=.7*T and abs(C)<=2 and summary['predecessor_edge_wave']['median']>=P-2
corun=in_range and C>=.7*T and abs(P)<=2 and live>=18
verdict='PREDECESSOR/LAUNCH EDGE' if pred else 'CO-RUNNING WORK' if corun else 'UNEXPLAINED'
check(result['verdict'].split(':')[0]==verdict and result['shared_live_count']==live and result['total_context_in_range']==in_range,'frozen numerical grade')
report['paired_stats']=summary
report['ratios_of_medians']={'P_over_T':P/T,'C_over_T':C/T,'co_running_edge_wave_over_C':summary['co_running_edge_wave']['median']/C}
ring_resource_match = all(json.loads(k[1])['registers per thread'] == 92 and json.loads(k[1])['block'] == [256,1,1] and json.loads(k[1])['shared memory'] == 102960 for k in resources if k[0] == 'routed W13')
shared_resource_match = all(json.loads(k[1])['registers per thread'] == 96 and json.loads(k[1])['block'] == [640,1,1] and json.loads(k[1])['grid'] == [132,1,1] and json.loads(k[1])['shared memory'] == 152576 for k in resources if k[0] == 'shared W13')
report['grade']=dict(numerical_grade=verdict,total_in_range=in_range,shared_live=live,total_count_in_range=sum(7<=d['total_context']<=11 for d in deltas),total_excess_above_upper_us=T-11,resource_gate_match=ring_resource_match and shared_resource_match,ring_resource_match=ring_resource_match,shared_resource_match=shared_resource_match,resource_gate_note='Every W13 trace has 89 registers/thread; frozen addendum/raw_capture.resource_check expects 92. context_probe never invokes resource_check.')
report['discrepancies'] = [
    'Observed routed W13 uses 89 registers/thread, not frozen reference 92. Numerical B grade omits the resource check.',
    'Chrome occupancy estimates claim zero active blocks for executed routed W13/W2 and shared W13; not valid residency evidence.',
]
report['limitations'] = [
    '60 correctness flags are true; no output tensors/hashes retained, so bitwise equality cannot be independently recalculated on CPU.',
    'One graph launch and identity/bank checks establish retained same-replay correspondence, not independently calibrated cross-clock placement.',
    'No CUPTI/globaltimer common-epoch calibration; compare durations only. All sampled stamp timestamp differences have GCD 32 ns.',
    'Only final-layer stamp banks survive; final input clamped to common fixture, no next-layer pressure. Synthetic weights, route weights and inputs.',
    'PULL hashes prove byte integrity, not independent authenticity of node assertions. Original run26 route source hash not independently verified.',
    'Driver/config gives initial 345 MHz SM, 3201 MHz memory; no during-sample clock stabilization or performance calibration retained.',
    'Frozen ADDENDUM intentionally blocks A. B numerical UNEXPLAINED is not unconditional resource-compatible acceptance or a speed/removable-time claim.',
]
report['boundary_stats']={arm:{k:stats(s[k] for s in evidence if s['arm']==arm) for k in ['producer_to_ring_us']+(['shared_start_to_ring_us','shared_w13_duration_us','shared_remaining_us'] if arm=='graph_shared' else [])} for arm in arms}
report['metadata']=dict(context=meta,device=outer['device'],trace={k:v for k,v in trace.items() if k!='traceEvents'},calibration_note='No retained CUPTI/globaltimer epoch calibration. Raw durations and stamp deltas compared without cross-clock subtraction.')
report['sample_evidence']=evidence
report['paired_values']=deltas
report['checks']=dict(checks)
report['check_count']=sum(checks.values())
report['errors']=errors
a.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ['sample_evidence','paired_values','checks','resource_example_args','metadata']},indent=2))
raise SystemExit(bool(errors))
