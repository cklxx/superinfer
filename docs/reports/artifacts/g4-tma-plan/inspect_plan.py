import json
from collections import Counter

import torch

from tests.mpk.test_tma_native_plan import _alignment_counts, _emit_plan, _planning_kernel, _plans
from superinfer.mpk.adapters.mirage import wire


summary = {}
for label, plan in _plans():
    graph, source = _emit_plan(plan)
    checked, bad = _alignment_counts(graph)
    tasks = [t for t in graph['all_tasks'] if t['task_type'] in (155, 156)]
    sliced = [t for t in tasks if t['outputs'][0]['offset']]
    summary[label] = {
        'tma_tasks': sum(checked.values()), 'unaligned': len(bad),
        'swapab_tasks': len(tasks), 'sliced_outputs': len(sliced),
        'first_outputs': [
            {'type': t['task_type'], 'weight_offset': t['inputs'][1]['offset'],
             'output': t['outputs'][0], 'task_offset': t.get('task_offset')}
            for t in tasks[:3]],
        'output_offset_counts': dict(Counter(t['outputs'][0]['offset'] for t in tasks)),
        'codegen_uses_task_offset': 'task_desc->task_metadata.task_offset' in source,
    }
for residual in (False, True):
    pk, pkm, _ = _planning_kernel()
    x = pk.attach_input(torch.empty((1, 128), dtype=torch.bfloat16, device='meta'), 'x')
    weight = pk.attach_input(torch.empty((64, 128), dtype=torch.bfloat16, device='meta'), 'weight')
    allocation = pk.new_tensor(dims=(3, 128), dtype=pkm.bfloat16, name='output_allocation')
    output = pk.narrow(pk.narrow(allocation, 0, 1, 1), 1, 8, 64)
    kwargs = dict(input=x, weight=weight, output=output, grid_dim=(8, 1, 1), block_dim=wire.BLOCK)
    if residual:
        kwargs['residual'] = pk.attach_input(torch.empty((1, 64), dtype=torch.bfloat16, device='meta'), 'residual')
        pk.linear_with_residual_layer(**kwargs)
    else:
        pk.linear_layer(**kwargs)
    graph = json.loads(pk.kn_graph.generate_task_graph(1, 0)['json_file'])
    tasks = [t for t in graph['all_tasks'] if t['task_type'] in (155, 156)]
    summary[f'view_residual_{residual}'] = [
        {'output': t['outputs'][0], 'task_offset': t.get('task_offset')} for t in tasks]
print(json.dumps(summary, indent=2))
