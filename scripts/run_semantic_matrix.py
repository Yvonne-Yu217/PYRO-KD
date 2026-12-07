#!/usr/bin/env python3
"""Frozen lexical/semantic novelty/coverage comparison using existing facts.

Stages never open QA answers or reference AD. Heavy captioning and evaluation
use the existing run_information_value and TTS drivers after this preparation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.run_information_value import digest, read, uses_audio
from scripts.prepare_information_fixed_budget import fixed_budgets, rows
from src.experiments.io import write_json
from src.generation.qa import reject_labels, FORBIDDEN
from src.generation.qa import build_qa_prompt
from src.selection.information_value import select
from src.selection.semantic_information import SemanticObjective

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
REPO = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_bound(path, value):
    value = json.loads(json.dumps(value, allow_nan=False))
    if path.exists():
        if read(path) != value:
            raise ValueError("changed artifact; use a new output directory: " + str(path))
    else:
        write_json(path, value)


def source_facts(source, data):
    result, bindings = {}, {}
    for video in data['videos']:
        cs = []
        for c in video['candidates']:
            path = source / 'facts' / (digest(c['id']) + '.json')
            f = read(path)
            if f['input_hash'] != digest(c):
                raise ValueError('changed candidate: ' + c['id'])
            cs.append(f)
            bindings[str(path)] = sha(path)
        result[video['video_id']] = cs
    return result, bindings


def validate_source_labels(data):
    """Permit detector event.label only; QA answers remain prohibited everywhere."""
    def visit(value, path=()):
        if isinstance(value, dict):
            for key, child in value.items():
                event_path = (len(path) == 7 and path[0] == 'videos' and
                              type(path[1]) is int and path[2] == 'candidates' and
                              type(path[3]) is int and path[4:6] == ('audio_evidence', 'events') and
                              type(path[6]) is int)
                if key in FORBIDDEN:
                    if not (event_path and key == 'label' and isinstance(child, str) and child.strip()):
                        raise ValueError('answer-like field outside a detector event: ' +
                                         '/'.join(map(str, path + (key,))))
                visit(child, path + (key,))
        elif isinstance(value, list):
            for i, child in enumerate(value): visit(child, path + (i,))
    visit(data)


def prepare(source, root, *, policy=None, additional_sources=()):
    source, root = source.resolve(), root.resolve()
    if source == root:
        raise ValueError('source must be preserved')
    data = read(source / 'prepared.json')
    validate_source_labels(data)
    if len({v['video_id'] for v in data['videos']}) != len(data['videos']):
        raise ValueError('duplicate videos')
    _, bindings = source_facts(source, data)
    paths = [source / 'prepared.json', source / 'selection.json']
    budgets = {v['video_id']: v['k'] for v in data['videos']}
    if data['qa']:
        inputs = sorted((source / 'qa-inputs').glob('*.jsonl'))
        if not inputs:
            raise ValueError('frozen matched QA inputs are required before selection')
        budgets = fixed_budgets({p.stem: rows(p) for p in inputs}, list(budgets))
        paths.extend(inputs)
    freeze = {
        'source': str(source), 'source_sha256': {str(p): sha(p) for p in paths},
        'fact_sha256': bindings, 'budgets': budgets,
        'encoder': ENCODER, 'encoder_revision': REVISION,
        'code_sha': subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
        'code_sha256': {str(p.relative_to(REPO)): sha(p) for p in [
            Path(__file__), REPO / 'src/selection/semantic_information.py',
            REPO / 'src/selection/information_value.py', *additional_sources]},
        'status': 'inputs frozen before new inference; exploratory full matrix',
        'failed_extractor_promoted': False,
    }
    if policy is not None:
        freeze['selection_policy'] = policy
    root.mkdir(parents=True, exist_ok=True)
    write_bound(root / 'input-freeze.json', freeze)
    write_bound(root / 'prepared.json', data)
    print(json.dumps({'stage': 'prepare', 'videos': len(data['videos']),
                      'facts': len(bindings), 'qa': data['qa']}), flush=True)


def verify(root):
    freeze = read(root / 'input-freeze.json')
    for key in ('source_sha256', 'fact_sha256'):
        for path, expected in freeze[key].items():
            if sha(path) != expected:
                raise ValueError('changed frozen input: ' + path)
    for path, expected in freeze['code_sha256'].items():
        if sha(REPO / path) != expected:
            raise ValueError('changed execution source: ' + path)
    data = read(root / 'prepared.json')
    if data != read(Path(freeze['source']) / 'prepared.json'):
        raise ValueError('copied preparation changed')
    return freeze, data


def embed(root, model_path):
    import torch
    from transformers import AutoModel, AutoTokenizer
    freeze, data = verify(root)
    if model_path.name != REVISION:
        raise ValueError('use the pinned snapshot directory')
    if not torch.cuda.is_available():
        raise ValueError('embedding inference requires the requested GPU allocation')
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_path), local_files_only=True).eval().to('cuda')
    facts, _ = source_facts(Path(freeze['source']), data)
    for video, cs in facts.items():
        valid = [c for c in cs if not c.get('error')]
        if any(len(c.get('facts', [])) != 1 for c in valid):
            raise ValueError('expected the unchanged one-description extraction')
        ids = [c['id'] for c in valid]
        texts = [c['facts'][0]['text'] for c in valid]
        binding = {'ids': ids, 'texts_sha256': digest(texts), 'encoder_revision': REVISION,
                   'freeze_sha256': sha(root / 'input-freeze.json'),
                   'pooling': 'attention-mask mean, L2 norm, max_length 256'}
        path = root / 'embeddings' / (video + '.npz')
        meta = path.with_suffix('.json')
        if meta.exists():
            old = read(meta)
            if {k: old[k] for k in binding} != binding or sha(path) != old['array_sha256']:
                raise ValueError('stale embedding checkpoint')
            continue
        vectors = []
        for offset in range(0, len(texts), 64):
            batch = tokenizer(texts[offset:offset + 64], padding=True, truncation=True,
                              max_length=256, return_tensors='pt').to('cuda')
            with torch.inference_mode():
                hidden = model(**batch).last_hidden_state
                mask = batch['attention_mask'].unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                vectors.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
        array = np.concatenate(vectors) if vectors else np.empty((0, 384), dtype=np.float32)
        if array.shape != (len(ids), 384):
            raise ValueError('unexpected encoder dimensions')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, embeddings=array)
        write_json(meta, {**binding, 'array_sha256': sha(path)})
        print(json.dumps({'stage': 'embed', 'video': video, 'valid': len(ids),
                          'failed_candidates': len(cs) - len(ids)}), flush=True)


def matrix_select(root):
    freeze, data = verify(root)
    source = Path(freeze['source'])
    facts, _ = source_facts(source, data)
    policy = freeze.get('selection_policy', {})
    kinds = policy.get('objectives', ['lexical', 'novelty', 'coverage'])
    if (not kinds or len(kinds) != len(set(kinds)) or
            set(kinds) - {'lexical', 'novelty', 'coverage', 'occurrence', 'weighted-occurrence'}):
        raise ValueError('invalid frozen selection objectives')
    output = []
    audio = uses_audio(data)
    for video in data['videos']:
        vid = video['video_id']
        cs = facts[vid]
        valid = [c for c in cs if not c.get('error') and 0 <= c['event_time'] <= video['duration']]
        path = root / 'embeddings' / (vid + '.npz')
        meta = read(path.with_suffix('.json'))
        if meta['freeze_sha256'] != sha(root / 'input-freeze.json') or meta['array_sha256'] != sha(path):
            raise ValueError('unbound embedding file')
        if meta['ids'] != [c['id'] for c in cs if not c.get('error')]:
            raise ValueError('embedding membership differs')
        if (meta['encoder_revision'] != REVISION or meta['texts_sha256'] != digest(
                [c['facts'][0]['text'] for c in cs if not c.get('error')])):
            raise ValueError('embedding text or model binding differs')
        vectors = dict(zip(meta['ids'], np.load(path, allow_pickle=False)['embeddings']))
        for kind in kinds:
            for modality in (('V', 'AV') if audio else ('V',)):
                for mode in ('flat', 'hierarchical'):
                    penalty = modality == 'AV'
                    if kind in ('occurrence', 'weighted-occurrence'):
                        from src.selection.occurrence_information import OccurrenceObjective
                        objective = OccurrenceObjective(
                            valid, vectors, audio_penalty=penalty,
                            weighted=kind == 'weighted-occurrence',
                            seconds=policy['occurrence_seconds'])
                    else:
                        objective = None if kind == 'lexical' else SemanticObjective(
                            valid, vectors, kind=kind, audio_penalty=penalty)
                    result = select(cs, k=freeze['budgets'][vid], duration=video['duration'],
                                    gaps=video['gaps'], mode=mode, audio_penalty=penalty,
                                    qa=data['qa'], cache_novelty=kind == 'lexical', objective=objective)
                    output.append({'video_id': vid, 'condition': f'{modality}-{kind}-{mode}',
                                   'partial': False, 'objective': kind, **result})
        print(json.dumps({'stage': 'select', 'video': vid, 'k': freeze['budgets'][vid]}), flush=True)
    # AD controls retain their exact preexisting selections. QA controls are
    # copied from previously matched question inputs by the export stage.
    if not data['qa']:
        old = read(source / 'selection.json')
        for name in ('U-shared', 'A_cue-shared', 'AV_v2-shared'):
            control = [r for r in old if r['condition'] == name]
            if {r['video_id'] for r in control} != {v['video_id'] for v in data['videos']}:
                raise ValueError('missing control: ' + name)
            output.extend(control)
    write_bound(root / 'selection.json', output)
    # Only reuse final-caption requests, not a different representation prompt.
    reused = {}
    for row in output:
        for c in row['selected']:
            for prior in ('P0', 'P1'):
                for suffix in ('', ':shorten'):
                    filename = digest(c['id'] + ':' + prior + suffix) + '.json'
                    old = source / 'requests' / filename
                    new = root / 'requests' / filename
                    if old.exists():
                        reused[str(old)] = sha(old)
                        new.parent.mkdir(exist_ok=True)
                        if new.exists() and sha(new) != sha(old):
                            raise ValueError('existing request differs from source')
                        if not new.exists():
                            shutil.copyfile(old, new)
    write_bound(root / 'reused-request-hashes.json', reused)
    write_bound(root / 'selection-audit.json', {
        'videos': len(data['videos']), 'rows': len(output),
        'conditions': sorted({r['condition'] for r in output}),
        'shortfalls': [{'video_id': r['video_id'], 'condition': r['condition'],
                        'requested': r['requested_k'], 'realized': r['realized_k']}
                       for r in output if r['realized_k'] != r['requested_k']],
        'selection_sha256': sha(root / 'selection.json'), 'reused_requests': len(reused)})


def export_qa(root):
    freeze, data = verify(root)
    if not data['qa']:
        raise ValueError('QA source required')
    source = Path(freeze['source'])
    reference = rows(source / 'qa-inputs/U-matched.jsonl')
    selection = read(root / 'selection.json')
    selection_sha256 = sha(root / 'selection.json')
    by = {(r['condition'], r['video_id']): r for r in selection}
    conditions = sorted({r['condition'] for r in selection})
    out = root / 'qa-inputs'
    out.mkdir(exist_ok=True)
    bindings, shortfalls = {}, []
    for name in conditions:
        exported = []
        for q in reference:
            selected = by[name, q['video_id']]['selected']
            k = len(selected)
            if not k:
                raise ValueError('zero-evidence selection; preserve as missing QA, do not drop: ' + name + ':' + q['id'])
            cs = sorted(selected, key=lambda c: (c['event_time'], c['id']))
            if any(len(c['frames']) != 4 or len(c['frame_times']) != 4 for c in cs):
                raise ValueError('four original frames per candidate required')
            r = {**q, 'selector': name, 'selection_condition': name,
                 'selected_times': [c['event_time'] for c in cs],
                 'frames': [p for c in cs for p in c['frames']],
                 'frame_times': [t for c in cs for t in c['frame_times']],
                 'k_realized': k, 'k_shortfall': q['k_requested'] - k,
                 'protocol_status': 'exploratory; common K before selection; no export trimming',
                 'source_sha256': {**q['source_sha256'], str(root / 'selection.json'): selection_sha256}}
            if k != freeze['budgets'][q['video_id']]:
                shortfalls.append({'id': q['id'], 'condition': name,
                                   'expected_k': freeze['budgets'][q['video_id']], 'actual_k': k})
            reject_labels(r)
            build_qa_prompt(r)
            exported.append(r)
        path = out / (name + '.jsonl')
        text = ''.join(json.dumps(r) + '\n' for r in exported)
        if path.exists() and path.read_text() != text:
            raise ValueError('QA inputs changed')
        path.write_text(text)
        bindings[name] = sha(path)
    reused = {}
    controls = ['U-matched'] + (['A_cue-shared', 'AV_v2-shared'] if uses_audio(data) else [])
    for name in controls:
        old = source / 'qa-inputs' / (name + '.jsonl')
        shutil.copyfile(old, out / old.name)
        bindings[name] = sha(old)
        copied = {}
        for directory in ('qa-predictions', 'qa-evaluation'):
            (root / directory).mkdir(exist_ok=True)
            for p in (source / directory).glob(name + '.*'):
                destination = root / directory / p.name
                if destination.exists() and sha(destination) != sha(p):
                    raise ValueError('existing control output changed')
                shutil.copyfile(p, destination)
                copied[str(destination)] = sha(p)
        if (root / 'qa-predictions' / (name + '.jsonl')).exists():
            reused[name] = copied
    write_bound(root / 'qa-export.json', {
        'questions': len(reference), 'conditions': sorted(bindings), 'input_sha256': bindings,
        'shortfalls': shortfalls, 'export_deletions': 0, 'reused_control_artifacts': reused})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'embed', 'select', 'export-qa'])
    parser.add_argument('--source', type=Path)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--model', type=Path)
    args = parser.parse_args()
    if args.stage == 'prepare':
        if args.source is None: parser.error('--source required')
        prepare(args.source, args.root)
    elif args.stage == 'embed':
        if args.model is None: parser.error('--model required')
        embed(args.root, args.model)
    elif args.stage == 'select':
        matrix_select(args.root)
    else:
        export_qa(args.root)


if __name__ == '__main__':
    main()
