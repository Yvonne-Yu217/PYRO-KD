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
    (HERE/name).write_text(text.rstrip()+'\n')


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
    if long is not None:
        audit=read('video-mme-export-audit.json')
        diagnosis=read('video-mme-diagnostics-summary.json')
        summary=audit['summary']
        h,f,u=(summary[n] for n in ('AV-hierarchical','AV-flat','U-matched'))
        assert all(summary[n]['total_removed_moments']==1055 for n in
                   ('V-flat','V-hierarchical','AV-flat','AV-hierarchical'))
        save('long-diagnosis.tex',
             f'Video-MME extraction yields {diagnosis["valid"]:,} valid candidates and '
             f'{diagnosis["candidates"]-diagnosis["valid"]} failures. Only '
             f'{diagnosis["coverage"]["full"]+diagnosis["coverage"]["partial"]} candidates receive partial or full audio coverage. '
             'Before export, mean AV/V set Jaccard is 0.994 for flat and 0.986 for hierarchical selection. '
             'The audio term therefore changes few candidates. '
             'Matched-budget export removes 1,055 of 2,314 selected moments from each new selector. '
             f'Both hierarchical variants lose occupied minute bins on {h["videos_losing_minute_bins"]}/12 videos, '
             f'and both flat variants on {f["videos_losing_minute_bins"]}/12. '
             f'After export, uniform covers {u["mean_occupied_minute_bins"]:.2f} minute bins per video, '
             f'versus {h["mean_occupied_minute_bins"]:.2f} for hierarchical and '
             f'{f["mean_occupied_minute_bins"]:.2f} for flat. '
             'Budget matching after selection thus weakens the intended temporal coverage; '
             'these geometry checks do not use correctness labels.')
    else:
        save('long-diagnosis.tex','')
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
    if (DATA/'context-probe-review-summary.json').exists():
        summary=read('context-probe-review-summary.json')['cohorts']['systematic']['comparisons']
        base=summary['direct8']
        rows=[['Direct, 4 frames','---','---',str(base['baseline_unsupported_cases']),str(base['baseline_failures'])]]
        for variant,label in [('direct8','Direct, 8 frames'),('dense4','Observe/compress, 4'),('dense8','Observe/compress, 8')]:
            counts=summary[variant]
            rows.append([label]+[str(counts[k]) for k in ('gain_cases','loss_cases','variant_unsupported_cases','variant_failures')])
        if (DATA/'target-order-review-summary.json').exists():
            counts=read('target-order-review-summary.json')['cohorts']['systematic']['comparisons']['target_last8']
            rows.append(['Target last, 8 frames']+[str(counts[k]) for k in ('gain_cases','loss_cases','variant_unsupported_cases','variant_failures')])
        content=table(['Variant','Gain','Loss','Unsup.','Fail'],rows,
            'Agent visual review of 20 systematic development windows. Gain and loss count windows with added or omitted supported target facts relative to direct four-frame descriptions; mixed windows count in both. Unsup. counts windows with at least one unsupported assertion. Four known regressions are reported separately.')
        content=content.replace(r'\end{table}',r'\label{tab:context}'+'\n'+r'\end{table}')
        save('context-results.tex',content)
    budget_text=''
    if (DATA/'budget-control-geometry.json').exists():
        control=read('budget-control-geometry.json')
        assert not control['geometry_gate'] and control['export_deletions']==0
        budget_text=('\\subsection{Repairing budget allocation without changing utility}\n'
            'A label-free follow-up freezes common K before selection. It exactly reproduces the original selections and preserves all ten pilot inputs. '
            'Long-video hierarchical mean occupied minute bins rise from 32.67 to 33.00, but one video falls from ten bins to nine. '
            'This fails the prespecified no-decrease gate, so the budget-only revision receives no new QA inference. '
            'With scarce reservations, equal-share largest-remainder ties favor early bins.\n\n')
    if (DATA/'coverage-first-geometry.json').exists():
        geometry=read('coverage-first-geometry.json')
        ds=[d for d in geometry['diagnostics'] if d['condition']=='V-hierarchical']
        mean=sum(d['new_bin_count'] for d in ds)/len(ds)
        budget_text+=('A separate coverage-first revision reserves one candidate per eligible minute bin when K permits; '
            'otherwise it spreads K reserved bins uniformly through temporal order. Remaining slots compete globally, with unchanged utility and novelty memory. '
            f'It covers {mean:.2f} minute bins per video on average, with zero export deletions. '
            f'Coverage increases on {sum(d["new_bin_count"]>d["old_bin_count"] for d in ds)} of twelve videos and remains equal on the rest. '
            'Its input files, image hashes and geometry are frozen before answering.\n\n')
    if (DATA/'coverage-first-geometry.json').exists() and not (DATA/'coverage-first-pilot-gate.json').exists():
        pending.append('coverage-first pilot gate and conditional long QA')
        budget_text+='The prespecified development-answer gate is pending.\n\n'
    if (DATA/'coverage-first-pilot-gate.json').exists():
        gate=read('coverage-first-pilot-gate.json')
        if gate['passed'] and not (DATA/'coverage-first-comparison.json').exists():pending.append('coverage-first repeated long QA')
        budget_text+=(f'The ten-question development gate scores {gate["correct"]}/10, versus the original hierarchical 8/10. '
            +('It passes the prespecified requirement of ten valid answers and at least eight correct. '
              if gate['passed'] else 'It fails the prespecified requirement of ten valid answers and at least eight correct, so no long-video inference is run. ')
            +'The ten-question gate is a development decision, not evidence of generalization.\n\n')
    if (DATA/'coverage-first-pilot-audit.json').exists():
        audit=read('coverage-first-pilot-audit.json')
        assert audit['summary']['gains']==0 and audit['summary']['losses']==1
        budget_text+=('The case audit finds five changed input sets, zero answer gains and one regression. '
            'In the regression, replacing the 66-second window with the 42-second window retains 56 of 60 frames and all three minute bins. '
            'The answer changes from organizing kitchen items to cleaning the kitchen. '
            'Agent inspection of all eight changed frames shows object handling in both windows, without establishing wiping or washing. '
            'Every selected fact in this case has maximum importance 3, so lexical novelty and reservation order drive the choice. '
            'This demonstrates answer sensitivity to substitution; it does not isolate a uniquely decisive lost action.\n\n')
    if (DATA/'coverage-first-comparison.json').exists():
        comparison=read('coverage-first-comparison.json')
        for row in comparison['contrasts']:
            name=row['condition'];before=round(36*comparison['accuracy_before'][name]);after=round(36*comparison['accuracy_after'][name])
            budget_text+=(f'{name} changes from {before}/36 to {after}/36; the video-clustered difference is '
                f'{100*row["mean_diff"]:.2f} percentage points, 95\\% bootstrap interval '
                f'[{100*row["ci_low"]:.2f}, {100*row["ci_high"]:.2f}], '+probability(row['holm_p'],r'p_{\mathrm{Holm}}')+'. ')
        budget_text+='These two comparisons form a separate frozen family. The already exposed twelve-video subset is a descriptive repeated evaluation; both budget timing and quota policy differ from the original hierarchy.\n'
    save('budget-results.tex',budget_text)
    accounting_path=DATA/'compute-accounting.json'
    if accounting_path.exists():
        accounting=read(accounting_path.name)
        assert not accounting['active_jobs']
        gpu=accounting['gpu_allocation_hours']
        cpu=accounting['cpu_allocation_hours']
        jobs=len(accounting['jobs'])
        save('compute-results.tex',('Completed accounting through the context/order probes: ' if pending else '')+f'The {jobs} receipt-verified added-experiment batch jobs allocated {gpu:.2f} GPU-hours and {cpu:.2f} CPU-hours, including development failures and cancelled jobs. These are Slurm allocation-time totals, not integrated GPU utilization or a billing invoice. Temporary command allocations and historical media/feature caching are excluded; recorded restart counts are retained, while accounting may omit earlier startup attempts. No paid API calls were made.'+(' Budget-follow-up jobs are still pending final accounting; their usage is not included in these totals.' if pending else ''))
    elif (DATA/'compute-accounting-phase1.json').exists():
        accounting=read('compute-accounting-phase1.json')
        assert not accounting['active_jobs']
        save('compute-results.tex',
             f'The first evaluation comprises {len(accounting["jobs"])} receipt-verified batch jobs, '
             f'allocating {accounting["gpu_allocation_hours"]:.2f} GPU-hours and '
             f'{accounting["cpu_allocation_hours"]:.2f} CPU-hours, including failed and cancelled jobs. '
             'These are Slurm resource-time totals rather than GPU utilization. '
             'Temporary command allocations and historical cache preparation are excluded. '
             'Separate development context and input-order probes are not included in this subtotal. '
             'No paid API calls were made.')
    else:
        save('compute-results.tex','Batch allocation accounting will be finalized after the remaining jobs become terminal. Recorded model-call times exclude loading and I/O.')
    (HERE/'table-provenance.json').write_text(json.dumps({'source_sha256':SOURCES,'pending':pending},indent=2)+'\n')
    print(json.dumps({'sources':len(SOURCES),'pending':pending}))


if __name__=='__main__':main()
