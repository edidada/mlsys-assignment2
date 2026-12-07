import json
from pathlib import Path
import tvm
from tvm import tir
from gemm_relu_add import gemm_relu_add, manual_schedule
from reference import reference_gemm_relu_add
from auto_tuning import auto_tuning_schedule

out = Path('validation-results')
out.mkdir(exist_ok=True)
sch = manual_schedule()
actual = sch.mod['main'].without_attr('global_symbol')
expected = reference_gemm_relu_add.without_attr('global_symbol')
tvm.ir.assert_structural_equal(actual, expected, map_free_vars=True)
(out / 'manual.py').write_text(sch.mod.script())
print('Manual schedule matches original reference structurally.')
mods = set()
for seed in range(1, 65):
    candidate = auto_tuning_schedule(tir.Schedule(gemm_relu_add, seed=seed, debug_mask='all'))
    replay = tir.Schedule(gemm_relu_add, debug_mask='all')
    candidate.trace.apply_to_schedule(replay, remove_postproc=False)
    tvm.ir.assert_structural_equal(candidate.mod, replay.mod)
    mods.add(candidate.mod.script())
assert len(mods) == 12, f'Expected all 12 configurations, observed {len(mods)}'
for index, mod in enumerate(sorted(mods)):
    (out / f'candidate-{index}.py').write_text(mod)
(out / 'summary.json').write_text(json.dumps({
    'tvm': tvm.__version__, 'manual_matches_reference': True,
    'trace_replays': 64, 'distinct_configurations': len(mods),
    'cuda_numerical_test': 'NOT RUN', 'gpu_tuning_trials': 0,
    'gpu_performance': 'NOT MEASURED', 'best_trace': 'PENDING GPU MEASUREMENT'
}, indent=2) + '\n')
print('64 traces replayed; all 12 distinct configurations generated. GPU checks pending.')
