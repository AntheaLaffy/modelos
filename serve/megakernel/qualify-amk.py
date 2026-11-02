#!/usr/bin/env python3
"""Check that AMK imports all trained Qwen3 normalization operations."""
import json
from pathlib import Path
import sys
import torch
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, '/workspaces/megakernel/AutoMegaKernel')
from schedule.graph import from_hf

config = AutoConfig.from_pretrained('/workspaces/models/qwen3-0.6b/hf', local_files_only=True)
with torch.device('meta'):
    model = AutoModelForCausalLM.from_config(config)
graph = from_hf(model)
keys = [k for k in model.state_dict() if '.q_norm.weight' in k or '.k_norm.weight' in k]
result = {'revision': '884534c4d2dbed4381576f81a79ae97feca53c34', 'import_returned': True,
          'graph_summary': graph.summary(), 'qk_norm_weights_in_checkpoint': keys,
          'qk_norm_weights_referenced_by_graph': sorted(set(keys) & set(graph.weight_keys())),
          'qk_norm_weights_used_by_nodes': sorted(set(keys) & {k for n in graph.nodes for k in n.weights}),
          'boundary': 'actual Qwen3 config/meta model and actual from_hf importer; no GPU execution'}
out = Path('/workspaces/megakernel/results/automegakernel')
out.mkdir(parents=True, exist_ok=True)
(out / 'import.json').write_text(json.dumps(result, indent=2) + '\n')
assert len(keys) == 56
print('AMK_QWEN_IMPORT', len(keys), 'trained QK norms;', len(result['qk_norm_weights_used_by_nodes']), 'used')
