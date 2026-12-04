#!/usr/bin/env python
"""Collect Slurm allocation accounting for explicit, receipt-verified jobs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

FIELDS = ('JobIDRaw', 'JobName', 'Account', 'Partition', 'State', 'ExitCode',
          'ElapsedRaw', 'AllocCPUS', 'AllocTRES', 'Start', 'End', 'Restarts')
ACTIVE = {'PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'SUSPENDED', 'REQUEUED'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--require-terminal', action='store_true')
    args = parser.parse_args()
    receipts = json.loads(args.receipts.read_text())
    expected = {str(r['job_id']): r for r in receipts}
    if len(expected) != len(receipts) or any(not i.isdigit() for i in expected):
        raise ValueError('duplicate or invalid job identities')
    command = ['sacct', '-j', ','.join(sorted(expected, key=int)), '-X', '-n', '-P',
               '-o', ','.join(FIELDS)]
    raw = subprocess.check_output(command, text=True)
    rows = []
    for line in raw.splitlines():
        parts = line.split('|')
        if len(parts) != len(FIELDS):
            raise ValueError('unexpected sacct columns')
        row = dict(zip(FIELDS, parts))
        receipt = expected[row['JobIDRaw']]
        if row['JobName'] != receipt['tag'] or row['Partition'] != receipt['partition']:
            raise ValueError('accounting does not match submission receipt')
        if row['Account'] != 'csci_ga_2271-2026fa':
            raise ValueError('unexpected course account')
        for key in ('ElapsedRaw', 'AllocCPUS', 'Restarts'):
            row[key] = int(row[key])
        tres = dict(item.split('=', 1) for item in row['AllocTRES'].split(',') if item)
        row['allocated_gpus'] = int(tres.get('gres/gpu', '0'))
        row['gpu_allocation_hours'] = row['allocated_gpus'] * row['ElapsedRaw'] / 3600
        row['cpu_allocation_hours'] = row['AllocCPUS'] * row['ElapsedRaw'] / 3600
        row['directory'] = receipt['directory']
        rows.append(row)
    if {r['JobIDRaw'] for r in rows} != set(expected) or len(rows) != len(expected):
        raise ValueError('missing or duplicate accounting record')
    active = [r['JobIDRaw'] for r in rows if r['State'].split()[0] in ACTIVE]
    if args.require_terminal and active:
        raise ValueError('jobs still active: ' + ','.join(active))
    result = {
        'retrieved_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Explicit added-experiment batch receipts only; command allocations and historical cache preparation excluded',
        'measurement': 'Allocated resources times reported elapsed time, not GPU utilization or a billing invoice',
        'requeue_limit': 'sacct current allocation records may omit earlier startup/requeue attempts; restart counts are retained',
        'command': command,
        'receipts_sha256': hashlib.sha256(args.receipts.read_bytes()).hexdigest(),
        'raw_sacct_sha256': hashlib.sha256(raw.encode()).hexdigest(),
        'active_jobs': active,
        'gpu_allocation_hours': sum(r['gpu_allocation_hours'] for r in rows),
        'cpu_allocation_hours': sum(r['cpu_allocation_hours'] for r in rows),
        'jobs': rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    args.output.with_suffix('.sacct.txt').write_text(raw)
    print(json.dumps({k: result[k] for k in ('active_jobs', 'gpu_allocation_hours', 'cpu_allocation_hours')}))


if __name__ == '__main__':
    main()
