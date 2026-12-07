#!/usr/bin/env python3
"""Bounded stage driver for the complete frozen semantic-selector matrix."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_semantic_matrix import (REPO, ENCODER, REVISION, read, sha,
    prepare, embed, matrix_select, export_qa, write_bound, verify)
from scripts.prepare_information_fixed_budget import rows
from src.generation.outputs import split_rows
from src.generation.provenance import check_provenance


def run(script, *arguments, python=None, allowed=(0,)):
    command = [str(python or sys.executable), str(REPO / 'scripts' / script), *map(str, arguments)]
    print(json.dumps({'command': command}), flush=True)
    result = subprocess.run(command, cwd=REPO)
    if result.returncode not in allowed:
        raise RuntimeError(f'{script} exited {result.returncode}')
    return result.returncode


def answer_qa(root, settings, model):
    manifest = read(root / 'qa-export.json')
    completion = {}
    for name in manifest['conditions']:
        ip = root / 'qa-inputs' / (name + '.jsonl')
        op = root / 'qa-predictions' / (name + '.jsonl')
        if sha(ip) != manifest['input_sha256'][name]:
            raise ValueError('changed QA inputs')
        expected = {r['id'] for r in rows(ip)}
        if len(expected) != settings['questions']:
            raise ValueError('wrong frozen question membership')
        reused = manifest['reused_control_artifacts'].get(name)
        if reused:
            for path, fingerprint in reused.items():
                if sha(path) != fingerprint:
                    raise ValueError('changed reused control artifact')
            provenance = read(op.with_suffix('.jsonl.provenance.json'))
            check_provenance(provenance)
            if provenance['input_sha256'] != sha(ip):
                raise ValueError('control predictions do not bind these exact inputs')
            if (provenance['settings']['model_id'] != model or
                    provenance['settings']['max_side'] != settings['max_side']):
                raise ValueError('control model or resolution differs')
            for path, fingerprint in provenance['frame_sha256'].items():
                if not isinstance(fingerprint, str) or sha(path) != fingerprint:
                    raise ValueError('reused control pixels differ')
        else:
            run('run_qa_vlm.py', '--input', ip, '--output', op, '--model', model,
                '--max-side', settings['max_side'], '--max-new-tokens', 16, allowed=(0, 1))
        final, superseded = split_rows(rows(op))
        if len(final) != len(expected) or {r['id'] for r in final} != expected:
            raise ValueError('incomplete QA run; preserve outputs and resume')
        completion[name] = {'questions': len(final), 'errors': sum('error' in r for r in final),
                            'superseded_attempts': len(superseded), 'prediction_sha256': sha(op),
                            'reused': bool(reused)}
    write_bound(root / 'qa-complete.json', completion)


def evaluate_qa(root, settings):
    complete = read(root / 'qa-complete.json')
    data_python = Path('/scratch/yy5919/pyro-data-env/bin/python')
    for name, evidence in complete.items():
        op = root / 'qa-predictions' / (name + '.jsonl')
        evaluation = root / 'qa-evaluation' / (name + '.json')
        if sha(op) != evidence['prediction_sha256']:
            raise ValueError('predictions changed after completion')
        if evaluation.exists():
            if read(evaluation)['input_sha256'] != sha(op):
                raise ValueError('stale QA evaluation')
            continue
        if settings['split'] == 'long':
            run('evaluate_video_mme_qa.py', '--input', op, '--annotations',
                '/scratch/yy5919/pyro-kd-derived/video-mme/annotations.parquet',
                '--output', evaluation, python=data_python)
        else:
            run('evaluate_egoschema_qa.py', '--input', op, '--answers',
                '/scratch/yy5919/pyro-kd-derived/datasets/egoschema/subset_answers.json',
                '--split', settings['split'], '--output', evaluation)


def completed_audio_stage(directory, input_path, rows_name):
    """Reuse verified complete stages; preserve interrupted directories separately."""
    if not directory.exists():
        return False
    rp, output = directory / 'report.json', directory / rows_name
    if not rp.exists() or not output.exists():
        preserved = directory.with_name(directory.name + '.interrupted-' +
                    datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
        directory.rename(preserved)
        print(json.dumps({'preserved_incomplete_audio_stage': str(preserved)}), flush=True)
        return False
    if read(rp)['input_sha256'] != sha(input_path):
        raise ValueError('completed audio stage has different input')
    for row in rows(output):
        if sha(row['tts_audio']) != row['tts_audio_sha256']:
            raise ValueError('completed audio waveform changed')
    return True


def evaluate_ad(root, settings):
    for prior in ('P0', 'P1'):
        tts = root / ('tts-' + prior)
        final = root / ('final-' + prior)
        generated = root / f'generations-{prior}.jsonl'
        if not completed_audio_stage(tts, generated, 'rendered.jsonl'):
            run('render_ad_piper.py', '--input', generated,
                '--voice-dir', '/scratch/yy5919/pyro-kd-derived/models/piper-ljspeech-medium',
                '--output-dir', tts, python='/scratch/yy5919/pyro-tts-env/bin/python')
        if not completed_audio_stage(final, tts / 'rendered.jsonl', 'final.jsonl'):
            run('finalize_information_value_tts.py', '--root', root, '--rendered', tts / 'rendered.jsonl',
                '--prior', prior, '--output', final)
        run('evaluate_information_captions.py', '--config', settings['config'], '--root', root,
            '--input', final / 'final.jsonl', '--output', root / 'analysis' / f'captions-{prior}.json',
            '--bertscore')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'gpu', 'evaluate'])
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--datasets', nargs='+', required=True)
    parser.add_argument('--config', type=Path, default=REPO / 'configs/semantic_matrix.json')
    args = parser.parse_args()
    config = args.config.resolve()
    config.relative_to(REPO)  # executable policy must be part of the source tree
    cfg = read(config)
    if any(name not in cfg['datasets'] for name in args.datasets):
        parser.error('unknown dataset')
    args.base.mkdir(parents=True, exist_ok=True)
    write_bound(args.base / 'suite-config.json', cfg)
    if args.stage == 'prepare':
        from huggingface_hub import snapshot_download
        path = snapshot_download(ENCODER, revision=REVISION, allow_patterns=[
            'config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
            'special_tokens_map.json', 'vocab.txt'])
        write_bound(args.base / 'encoder.json', {'model': ENCODER, 'revision': REVISION, 'path': path})
    for name in args.datasets:
        settings = cfg['datasets'][name]
        root = args.base / name
        if args.stage == 'prepare':
            source = Path(cfg['source_base']) / settings['source']
            data = read(source / 'prepared.json')
            if len(data['videos']) != settings['videos'] or data['qa'] != (settings['kind'] == 'qa'):
                raise ValueError('wrong source membership/task')
            extras = [config, Path(__file__), REPO / 'scripts/report_semantic_matrix.py']
            if 'selection_policy' in cfg:
                extras.extend([REPO / 'src/selection/occurrence_information.py',
                               REPO / 'scripts/audit_selection_mechanisms.py'])
            prepare(source, root, policy=cfg.get('selection_policy'), additional_sources=extras)
        elif args.stage == 'gpu':
            embed(root, Path(read(args.base / 'encoder.json')['path']))
            matrix_select(root)
            if 'selection_policy' in cfg:
                from scripts.audit_selection_mechanisms import audit
                audit(root, root / 'mechanism-audit')
            if settings['kind'] == 'qa':
                export_qa(root)
                answer_qa(root, settings, cfg['model'])
            else:
                for prior in ('P0', 'P1'):
                    run('run_information_value.py', '--stage', 'generate', '--config', settings['config'],
                        '--output', root, '--prior', prior)
        else:
            verify(root)
            if settings['kind'] == 'qa': evaluate_qa(root, settings)
            else: evaluate_ad(root, settings)
            run('report_semantic_matrix.py', '--root', root, '--dataset', name, '--config', config)
        print(json.dumps({'dataset': name, 'stage': args.stage, 'complete': True}), flush=True)


if __name__ == '__main__':
    main()
