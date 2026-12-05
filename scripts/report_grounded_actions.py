#!/usr/bin/env python3
"""Build a development-only table from bound inference and complete agent reviews."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'docs/grounded-action-results'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rows, sources = [], {}
    for name, variant, folder, review_name in (
        ('Structured v1, compatible', 'grounded4', 'probe-v1-json-compatible', 'probe-v1-review'),
        ('Minimal v2', 'minimal4', 'probe-v2-compatible', 'probe-v2-review'),
    ):
        rpath, spath = DATA/folder/'results.json', DATA/(review_name+'-summary.json')
        if not spath.exists():
            raise ValueError('missing completed review: '+str(spath))
        mpath, vpath = DATA/folder/'manifest.json', DATA/(review_name+'.json')
        result, summary = read(rpath), read(spath)
        if (result['manifest_sha256'] != sha(mpath)
                or summary['source_sha256']['manifest_sha256'] != sha(mpath)
                or summary['source_sha256']['results_sha256'] != sha(rpath)
                or summary['review_sha256'] != sha(vpath)):
            raise ValueError('unbound report sources')
        actual = [r for r in result['rows'] if r['variant'] == variant]
        if len(actual) != 24 or summary['cohorts']['systematic']['case_count'] != 20:
            raise ValueError('unexpected denominator')
        c = summary['cohorts']['systematic']['comparisons'][variant]
        rows.append({'method':name, 'valid_of_24':sum(not r['error'] for r in actual),
                     'gains_of_20':c['gain_cases'], 'losses_of_20':c['loss_cases'],
                     'unsupported_of_20':c['variant_unsupported_cases'],
                     'failures_of_20':c['variant_failures'],
                     'passes_gate':c['passes_development_gate']})
        for p in (rpath, spath, mpath, vpath):
            sources[str(p.relative_to(ROOT))] = sha(p)
    with (DATA/'comparison.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
    (DATA/'table-provenance.json').write_text(json.dumps({'sources':sources, 'report_script_sha256':sha(Path(__file__)),
        'reviewer_type':'agent_visual_review', 'scope':'20 systematic development cases; four regressions separate',
        'missing_output_policy':'Generation failures stay in denominators; unsupported-case counts do not credit silence as quality.'},indent=2)+'\n')
    lines = [r'\begin{table}[t]', r'\centering\small', r'\begin{tabular}{lrrrr}', r'\toprule',
             r'Method & Gain & Loss & Unsupported & Failed\\', r'\midrule',
             r'Direct4 & -- & -- & 6 & 0\\']
    for r in rows:
        label = 'Structured v1' if r['method'].startswith('Structured') else 'Minimal v2'
        lines.append(f"{label} & {r['gains_of_20']} & {r['losses_of_20']} & {r['unsupported_of_20']} & {r['failures_of_20']}"+r'\\')
    lines += [r'\bottomrule', r'\end{tabular}',
              r'\caption{Evidence-indexed captions on twenty systematic development windows. Both variants include their uniformly declared serialization correction. Failures remain in denominators. The four known regressions are separate. Agent visual review; no human ratings.}\label{tab:grounded}', r'\end{table}']
    (ROOT/'docs/information-value-report/grounded-table.tex').write_text('\n'.join(lines)+'\n')
    account_path = DATA/'compute-accounting.json'
    account = read(account_path)
    if (account['active_jobs'] or account['receipts_sha256'] != sha(DATA/'job-receipts.json')
            or account['raw_sacct_sha256'] != sha(DATA/'compute-accounting.sacct.txt')
            or {r['JobIDRaw'] for r in account['jobs']} != {'58791', '58796', '58814'}
            or any(r['State'] != 'COMPLETED' or r['ExitCode'] != '0:0' for r in account['jobs'])):
        raise ValueError('unfinished or unbound follow-up accounting')
    old = read(ROOT/'docs/information-value-results/compute-accounting.json')
    combined = {'batch_jobs':len(old['jobs'])+len(account['jobs']),
                'gpu_allocation_hours':old['gpu_allocation_hours']+account['gpu_allocation_hours'],
                'cpu_allocation_hours':old['cpu_allocation_hours']+account['cpu_allocation_hours'],
                'earlier_accounting_sha256':sha(ROOT/'docs/information-value-results/compute-accounting.json'),
                'followup_accounting_sha256':sha(account_path),
                'scope':account['scope'], 'requeue_limit':account['requeue_limit']}
    (DATA/'combined-accounting.json').write_text(json.dumps(combined,indent=2)+'\n')
    compute = (f"The evidence-indexed follow-up adds three completed batch jobs, with "
               f"{account['gpu_allocation_hours']:.3f} allocated GPU-hours and "
               f"{account['cpu_allocation_hours']:.2f} CPU-hours. Together with the earlier "
               f"37 jobs, the total is {combined['batch_jobs']} jobs, "
               f"{combined['gpu_allocation_hours']:.2f} GPU-hours and "
               f"{combined['cpu_allocation_hours']:.2f} CPU-hours. The second GPU job has "
               "one recorded cloud-startup requeue; Slurm's current allocation record may "
               "exclude that earlier startup interval. The temporary command allocation "
               "is excluded and is confirmed ended. All three batch jobs completed with exit 0:0.\n")
    (ROOT/'docs/information-value-report/grounded-compute.tex').write_text(compute)
    print(json.dumps(rows,indent=2))


if __name__ == '__main__':
    main()
