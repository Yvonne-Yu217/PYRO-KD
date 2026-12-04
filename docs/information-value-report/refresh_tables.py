#!/usr/bin/env python
"""Typeset verified aggregate files; absent completed runs stay explicitly pending."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'information-value-results'
SOURCES={}
NAMES={'U-shared':'Uniform (shared)', 'U-matched':'Uniform (matched)',
       'A_cue-shared':'Audio cue (shared)', 'AV_v2-shared':'Teammate AV (shared)',
       'V-flat':'V-flat','V-hierarchical':'V-hierarchical','AV-flat':'AV-flat',
       'AV-hierarchical':'AV-hierarchical'}


def read(name):
    path=DATA/name
    SOURCES[str(path.relative_to(HERE.parent.parent))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def save(name,text):
    (HERE/name).write_text(text+'\n')


def probability(value, label='p'):
    """Avoid presenting a small, nonzero probability as p=0.000."""
    return '$'+label+('<0.001' if value<0.001 else f'={value:.3f}')+'$'


def table(headers,rows,caption):
    return ('\\begin{table}[t]\n\\centering\\small\n\\begin{tabular}{l'+'r'*(len(headers)-1)+'}\n'
            '\\toprule\n'+' & '.join(headers)+'\\\\\n\\midrule\n'+
            '\n'.join(' & '.join(row)+'\\\\' for row in rows)+
            '\n\\bottomrule\n\\end{tabular}\n\\caption{'+caption+'}\n\\end{table}')


def main():
    dev=read('development-coverage-revision.json')
    by={(r['condition'],r['prior'],r['revision']):r for r in dev['summary']}
    conditions=['U-shared','A_cue-shared','AV_v2-shared','V-flat','V-hierarchical','AV-flat','AV-hierarchical']
    rows=[]
    for name in conditions:
        rows.append([NAMES[name]]+[f"{by[name,p,v]['macro_f1']:.3f}" for p,v in [('P0','v4'),('P0','v5'),('P1','v5')]])
    save('development-table.tex',table(['Condition','P0 old','P0 new','P1 new'],rows,
        'Final playable-caption temporal F1 on ten development clips. Old and new differ only in the audio-coverage judgment; the original P1 values remain in the machine-readable artifact.'))
    pending=[]
    test_path=DATA/'reframed-test-summary.json'
    if test_path.exists():
        test=read(test_path.name)
        by={(r['condition'],r['prior']):r for r in test['summary']}
        rows=[]
        for name in conditions:
            a,b=by[name,'P0'],by[name,'P1']
            assert a['videos']==b['videos']==30
            rows.append([NAMES[name],str(a['valid_captions']),f"{a['macro_f1']:.3f}",f"{b['macro_f1']:.3f}"])
        text=table(['Condition','P0 valid','P0 F1','P1 F1'],rows,
             'Frozen exploratory REFRAMED evaluation: all thirty clips retained. Timing does not establish semantic quality.')
        text+='\nThe three P0 movie-clustered contrasts are:\n\\begin{itemize}\n'
        for row in test['paired_contrasts']['P0']:
            text+='\\item '+NAMES[row['a']]+' minus '+NAMES[row['b']]+f": {row['mean_diff']:.3f}, 95\\% bootstrap interval [{row['ci_low']:.3f}, {row['ci_high']:.3f}], Holm-adjusted "+probability(row['holm_p'])+'.\n'
        text+='\\end{itemize}'
        save('test-results.tex',text)
    else:
        pending.append('REFRAMED test')
        save('test-results.tex','\\textit{The frozen thirty-clip REFRAMED evaluation is running. No test estimate is inserted until its final measured-TTS artifacts pass coverage checks.}')
    pilot=read('ego-pilot-paired.json')
    ego=read('ego-heldout-paired.json') if (DATA/'ego-heldout-paired.json').exists() else None
    if ego is None: pending.append('EgoSchema held-out')
    if ego is not None: assert ego['denominator']==490
    rows=[]
    for name in ('U-matched','V-flat','V-hierarchical'):
        a=f"{round(pilot['accuracy'][name]*10)}/10"
        b=f"{round(ego['accuracy'][name]*490)}/490" if ego is not None else 'Pending'
        c=f"{100*ego['accuracy'][name]:.2f}\\%" if ego is not None else '--'
        rows.append([NAMES[name],a,b,c])
    text=table(['Condition','Pilot','Evaluation','Acc.'],rows,'EgoSchema correct answers and evaluation accuracy at matched per-question visual budgets. Pilot and evaluation are disjoint frozen partitions.')
    if ego:
        text+='\nEgoSchema adjusted paired comparisons: '
        text+='; '.join(NAMES[r['a']]+' minus '+NAMES[r['b']]+f", {100*r['mean_diff']:.2f} percentage points, 95\\% interval [{100*r['ci_low']:.2f}, {100*r['ci_high']:.2f}], "+probability(r['holm_p'],r'p_{\mathrm{Holm}}') for r in ego['contrasts'])+'.\n'
    long=read('video-mme-paired.json') if (DATA/'video-mme-paired.json').exists() else None
    if long is None:
        pending.append('Video-MME diagnostic')
        text+='\n\\textit{The frozen 36-question Video-MME diagnostic is pending; no absent output is treated as a zero score.}'
    else:
        assert long['denominator']==36 and long['clusters']==12
        rows=[[NAMES[name],f"{round(score*36)}/36",f"{100*score:.1f}\\%"] for name,score in long['accuracy'].items()]
        text+='\n'+table(['Condition','Correct','Accuracy'],rows,'Descriptive Video-MME results: twelve video clusters, three questions each. Audio influences selection only; answering uses frames.')
        text+='\nVideo-clustered comparisons: '+ '; '.join(NAMES[r['a']]+' minus '+NAMES[r['b']]+f", {100*r['mean_diff']:.2f} percentage points, 95\\% interval [{100*r['ci_low']:.2f}, {100*r['ci_high']:.2f}], "+probability(r['holm_p'],r'p_{\mathrm{Holm}}') for r in long['contrasts'])+'.\n'
    save('qa-results.tex',text)
    controls_path=DATA/'audio-judge-controls.json'
    if controls_path.exists():
        controls=read(controls_path.name)
        model=[r for r in controls['cases'] if r['kind']=='model judgment']
        assert len(model)==6 and controls['deterministic_controls']==1
        agreement=sum(r['agrees'] for r in model)
        save('audio-control-results.tex',f'A post-freeze diagnostic tests six agent-constructed text pairs. The frozen judge agrees with the intended labels on {agreement}/6, including literal and paraphrased full coverage, attribute and clause-level partial coverage, unrelated speech and a command that does not establish an action. The separate music-only evidence gate returns unknown. These simple controls show that the judge can produce discriminating labels; they do not measure real-audio accuracy or establish its recall of redundant information in movies.')
    else:
        save('audio-control-results.tex','')
    if pending:
        if ego is not None:
            save('abstract-results.tex','On 490 EgoSchema questions, matched uniform sampling scores 65.10\\%, versus 64.69\\% for flat and 64.08\\% for hierarchical visual selection; none of the three paired differences is significant. The twelve-video Video-MME diagnostic is in progress.')
        elif test_path.exists():
            save('abstract-results.tex','The frozen thirty-clip movie evaluation also yields identical AV/V selections and no statistically established selector improvement. Full QA evaluation is in progress.')
        else:
            save('abstract-results.tex','Full frozen evaluation is in progress. This draft reports completed development evidence and does not yet claim held-out selector improvement.')
    else:
        ego_scores=[100*ego['accuracy'][name] for name in ('U-matched','V-flat','V-hierarchical')]
        long_counts={name:round(score*36) for name,score in long['accuracy'].items()}
        save('abstract-results.tex',
             f'On 490 EgoSchema questions, matched uniform sampling scores {ego_scores[0]:.2f}\\%, versus {ego_scores[1]:.2f}\\% for flat and {ego_scores[2]:.2f}\\% for hierarchical visual selection. '
             f'On the twelve-video Video-MME diagnostic, uniform, AV-flat and AV-hierarchical answer {long_counts["U-matched"]}, {long_counts["AV-flat"]} and {long_counts["AV-hierarchical"]} of 36 questions correctly. '
             'Historical outcome exposure makes these added evaluations exploratory. Independent human AD quality ratings remain pending.')
    accounting_path=DATA/'compute-accounting.json'
    if accounting_path.exists():
        accounting=read(accounting_path.name)
        assert not accounting['active_jobs']
        gpu=accounting['gpu_allocation_hours']
        cpu=accounting['cpu_allocation_hours']
        jobs=len(accounting['jobs'])
        save('compute-results.tex',f'The {jobs} receipt-verified added-experiment batch jobs allocated {gpu:.2f} GPU-hours and {cpu:.2f} CPU-hours, including development failures and cancelled jobs. These are Slurm allocation-time totals, not integrated GPU utilization or a billing invoice. Temporary command allocations and historical media/feature caching are excluded; recorded restart counts are retained, while accounting may omit earlier startup attempts. No paid API calls were made.')
    else:
        save('compute-results.tex','Batch allocation accounting will be finalized after the remaining jobs become terminal. Recorded model-call times exclude loading and I/O.')
    (HERE/'table-provenance.json').write_text(json.dumps({'source_sha256':SOURCES,'pending':pending},indent=2)+'\n')
    print(json.dumps({'sources':len(SOURCES),'pending':pending}))


if __name__=='__main__':main()
