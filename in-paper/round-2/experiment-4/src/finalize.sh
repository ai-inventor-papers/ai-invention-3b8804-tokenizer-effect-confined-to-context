#!/usr/bin/env bash
# Finalisation after restore_grid.py has exited. Usage: ./finalize.sh      (all steps)
#                                                      ./finalize.sh a    (only step a)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python

step() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] step $*"; }

step "a: results/restore_check.json from logs/restore_grid.log"
$PY - <<'EOF'
import json, os, re
from pathlib import Path

c = dict(n_restored=0, n_restored_identical=0, n_restored_differing=0, differing_uids=[],
         max_abs_diff_ce_test=0.0, n_new=0, failed_uids=[], groups_done=[])
differing, failed, groups = set(), set(), []
for line in Path('logs/restore_grid.log').read_text().splitlines():
    parts = line.split(' | ', 2)
    if len(parts) < 3:
        continue
    msg = parts[2]
    if m := re.match(r'job (restore|new|skip|failed) (\S+)', msg):
        mode, uid = m.groups()
        if mode == 'failed':
            failed.add(uid)
            continue
        failed.discard(uid)  # done after an earlier failure
        if mode == 'new':
            c['n_new'] += 1
        elif mode == 'restore':
            d = re.search(r' differing=(\d+) max\|dce\|=(\S+)', msg)
            if d is None:  # truncated line
                continue
            c['n_restored'] += 1
            if int(d[1]) == 0:
                c['n_restored_identical'] += 1
            else:
                c['n_restored_differing'] += 1
                differing.add(uid)
            c['max_abs_diff_ce_test'] = max(c['max_abs_diff_ce_test'], float(d[2]))
    elif m := re.match(r'GROUP (\S+) done', msg):
        if m[1] not in groups:
            groups.append(m[1])
c.update(differing_uids=sorted(differing), failed_uids=sorted(failed), groups_done=groups)
Path('results/restore_check.json.tmp').write_text(json.dumps(c, indent=1))
os.replace('results/restore_check.json.tmp', 'results/restore_check.json')
print(json.dumps(c))
EOF
if [[ "${1:-}" == "a" ]]; then exit 0; fi

step "b: results/grid_stop_epoch"
$PY - <<'EOF'
from datetime import datetime, timezone
from pathlib import Path

last = [l for l in Path('logs/restore_grid.log').read_text().splitlines() if '| job ' in l][-1]
t = datetime.strptime(last[:19], '%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc)
Path('results/grid_stop_epoch').write_text(f'{int(t.timestamp())}\n')
print(int(t.timestamp()), last[:19])
EOF

step "c: residual_check.py"
$PY residual_check.py --config configs/full.json

step "d: run_units.py --verify"
$PY run_units.py --config configs/full.json --verify wikitext_r0_optional_unigram_V1000

step "e1: analyze.py"
$PY analyze.py --config configs/full.json
step "e2: results/audit.py"
$PY results/audit.py --config configs/full.json
step "e3: analyze.py --finalize-checks"
$PY analyze.py --config configs/full.json --finalize-checks
step "e4: make_mini_preview.py"
$PY make_mini_preview.py --config configs/full.json

step "e5: add the output-schema check line"
$PY /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py --format exp_gen_sol_out --file "$PWD/full_method_out.json"
$PY - <<'EOF'
import json
from pathlib import Path

line = {'name': 'output_schema_exp_gen_sol_out', 'value': 'passed', 'limit': 'passes aii-json validation',
        'note': 'full_method_out.json, validated in finalize.sh', 'pass': True}
for path in (Path('results/checks.json'), Path('full_method_out.json')):
    obj = json.loads(path.read_text())
    checks = obj if isinstance(obj, list) else obj['metadata']['checks']
    checks[:] = [c for c in checks if c['name'] != line['name']] + [line]
    path.write_text(json.dumps(obj, indent=1, allow_nan=False))
print(sum(c['pass'] for c in checks), 'of', len(checks), 'checks pass')
EOF
$PY make_mini_preview.py --config configs/full.json

step "f: make_figures.py"
CHART_GEN=/ai-inventor/.claude/skills/aii-data-fig-gen/scripts/chart_gen.py $PY make_figures.py --config configs/full.json

step "g: schema validation"
$PY /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py --format exp_gen_sol_out --file "$PWD/full_method_out.json"
step "done"
