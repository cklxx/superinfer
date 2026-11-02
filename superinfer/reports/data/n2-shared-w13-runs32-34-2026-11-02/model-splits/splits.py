"""CPU-only translation of pinned Humming dense Stream-K scheduler.

No Humming/torch imports, dependency execution, GPU calls, or numerical simulation.
Run with repository .venv/bin/python -I and pass the output JSON path.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

ROOT = Path('/data/tmp/kdeps/pkgs/humming-0.1.17/wheel/humming')
TRACE89 = Path('/data/tmp/si-moe-n2-fixture-local-out-v2/trace.json')
TRACE90 = Path('/data/tmp/run31/pull/out/out/r31/context/context-p00-graph_shared.trace.json')
CACHE89 = Path('/data/tmp/si-moe-n2-local-cache/409aacd3cd6196ae9165815ca3d67568/kernel.cu')


def ceildiv(a, b):
    return (a + b - 1) // b


def model(name, grid, block, warp, stages, provenance):
    m, n, k = 6, 1280, 5120
    bm, bn, bk = block
    # Dense; multicast A/B and UMMA CTA group size all 1; scales A=0, B=32;
    # no block-scaled MMA. scheduler.cuh:25-41, 147-150.
    alignment = max(1, 32 // bk)
    k_blocks = k // bk
    sk_blocks = ceildiv(k_blocks, alignment) * alignment
    mn_blocks = ceildiv(m, bm) * (n // bn)
    sk_mn = mn_blocks
    if mn_blocks > grid:
        sk_mn = mn_blocks % grid
        if sk_mn and sk_mn * 10 <= grid:
            sk_mn += grid
    dp = (mn_blocks - sk_mn) // grid
    assert dp == 0, 'This investigation expects the all-Stream-K regime'
    unaligned = max(ceildiv(sk_mn * sk_blocks, grid), ceildiv(sk_blocks - 1, 9))
    stage_alignment = math.lcm(alignment, stages)
    quota = ceildiv(unaligned, stage_alignment) * stage_alignment
    tiles = [[] for _ in range(mn_blocks)]
    active_ctas = 0
    for cta in range(grid):
        cursor = grid * dp * sk_blocks + quota * cta
        remaining = max(0, min(mn_blocks * sk_blocks - cursor, quota))
        active_ctas += bool(remaining)
        while remaining:
            tile = cursor // sk_blocks
            begin = cursor - tile * sk_blocks
            scheduled = min(sk_blocks - begin, remaining)
            iters = min(k_blocks - begin, scheduled)
            # Exact slice_count and reversed slice_id: scheduler.cuh:295-308.
            if begin == 0:
                sid = 0
                count = ceildiv(sk_blocks - scheduled, quota) + 1
            else:
                sid = begin // quota
                first_iters = begin - sid * quota
                count = ceildiv(sk_blocks - first_iters, quota)
                if first_iters:
                    sid += 1
                    count += 1
            sid = count - 1 - sid
            tiles[tile].append(dict(cta=cta, k_block_start=begin,
                                    k_block_end=begin + iters,
                                    k_element_start=begin * bk,
                                    k_element_end=(begin + iters) * bk,
                                    slice_id=sid, slice_count=count))
            cursor += scheduled
            remaining -= scheduled
    rows = []
    for tile, slices in enumerate(tiles):
        assert sorted(x['slice_id'] for x in slices) == list(range(len(slices)))
        assert all(x['slice_count'] == len(slices) for x in slices)
        assert slices[0]['k_block_start'] == 0
        assert slices[-1]['k_block_end'] == k_blocks
        assert all(a['k_block_end'] == b['k_block_start'] for a, b in zip(slices, slices[1:]))
        rows.append(dict(tile=tile, n_start=tile * bn, n_end=(tile + 1) * bn,
                         real_output=tile * bn < 1152, slice_count=len(slices), slices=slices))
    counts = [r['slice_count'] for r in rows]
    valid = [r['slice_count'] for r in rows if r['real_output']]
    return dict(label='MODEL: exact integer scheduler translation, not measured CTA execution',
                name=name, grid=grid, block=block, warp=warp, stages=stages,
                provenance=provenance, k_blocks=k_blocks, alignment=alignment,
                stage_alignment=stage_alignment, quota_k_blocks=quota,
                quota_k_elements=quota * bk, active_ctas=active_ctas,
                output_tiles=mn_blocks, slice_counts=counts,
                slice_histogram=dict(Counter(counts)), mean_slices=sum(counts) / len(counts),
                real_output_mean_slices=sum(valid) / len(valid),
                real_output_slice_histogram=dict(Counter(valid)),
                k_partitions_within_cta=bk // warp[2], tiles=rows)


def trace_evidence(path):
    data = json.loads(path.read_text())
    events = [e for e in data['traceEvents']
              if e.get('cat') == 'kernel' and 'humming<' in e.get('name', '')
              and 'Shape<0u, 1280u, 5120u>' in e['name']]
    assert events
    return dict(label='MEASURED: retained trace launch identity, not slice counts',
                path=str(path), event_count=len(events), name=events[0]['name'],
                args=events[0]['args'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cases = []
    for grid in (66, 132):
        for k in (32, 64):
            for stages in (2, 3):
                cases.append(model(f'n64k{k}s{stages}', grid, (16, 64, k),
                                   (16, 32, 32), stages,
                                   'Explicit N2 tuning_configs; generated cache confirms scale group32'))
    cases.append(model('baseline_sm89', 66, (16, 64, 256), (16, 64, 32), 3,
                       f'Trace verifies tile/grid; generated source {CACHE89}:186-223 verifies stages3/Stream-K/multicast1'))
    cases.append(model('baseline_h200', 132, (8, 128, 256), (8, 32, 64), 4,
                       'Run31 trace verifies tile/grid/threads/smem. Stages4 inferred from pinned sm90_policies.py:827-850 seed; trace itself does not encode stages. No historical generated source recovered.'))
    cases.append(model('baseline_h200_stage3_sensitivity', 132, (8, 128, 256),
                       (8, 32, 64), 3,
                       'Counterfactual sensitivity only: if historical stage count differed from pinned seed'))
    sources = [ROOT / p for p in ('include/humming/scheduler.cuh',
               'include/humming/epilogue/gmem_writer.cuh', 'include/humming/epilogue/pipeline.cuh',
               'include/humming/epilogue/smem_writer.cuh', 'include/humming/arith/epilogue_arith.cuh',
               'config/config.py', 'kernel/humming.py', 'utils/smem.py',
               'include/humming/epilogue/smem_reducer.cuh',
               'tune/sm90_policies.py', 'tune/sm90.py')]
    sources += [CACHE89, TRACE89, TRACE90, Path(__file__)]
    result = dict(assumptions=['M6, paddedN1280, actualN1152, K5120',
                  'Dense GEMM, Stream-K true, CTA cluster/multicast1',
                  'Input scale group0, weight scale group32, block-scaled MMA false',
                  'All slice counts are source-derived MODEL, no GPU execution',
                  'Pinned package contents hashed; version label alone is not source identity',
                  'Historical H200 stages4 is heuristic inference corroborated by trace smem, not a trace stage field'],
                  h200_stage_corroboration={
                      'label': 'MODEL sizing matches MEASURED trace shared bytes',
                      'source': str(ROOT / 'utils/smem.py') + ':31-108,194-253',
                      'stage_bytes': 8 * 256 * 2 + 128 * 256 + (256 // 32) * 128,
                      'stage4_payload_plus_barrier_alignment': 4 * 37888 + 1024,
                      'stage3_payload_plus_barrier_alignment': 3 * 37888 + 1024,
                      'trace_shared_bytes': 152576,
                      'assumptions': 'BF16 A, FP8 B, E8M0 group32 scales; no bias/input scales; all-stages storage reuse, TMA + warp specialization; stage storage dominates reduction storage'},
                  precision_findings={
                      'inter_cta': 'BF16 partial narrowing then BF16 output reduction; not FP32 scratch',
                      'legacy_gt3': 'slice_count>3 uses BF16 atomicAdd; <=3 ordered BF16 add',
                      'use_f16_accum': 'controls MMA accumulator; false already uses FP32 in CTA, not FP32 inter-CTA',
                      'public_fp32_partial_option': False,
                      'causality': 'More slices/atomic-threshold crossing support hypothesis but do not establish cause or guarantee larger numerical error'},
                  trace_evidence=[trace_evidence(TRACE89), trace_evidence(TRACE90)],
                  hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  cases=cases)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    for c in cases:
        print(c['name'], c['grid'], 'quota', c['quota_k_blocks'], 'hist',
              c['slice_histogram'], 'mean', c['mean_slices'], 'real_mean',
              c['real_output_mean_slices'], 'active_ctas', c['active_ctas'])


if __name__ == '__main__':
    main()
