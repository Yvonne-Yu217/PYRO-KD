#!/usr/bin/env python3
"""Reuse identical frozen encoder arrays without changing selector/model inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

POOLING = 'attention-mask mean, L2 norm, max_length 256'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reuse_one(source, target, binding, old_freeze_sha, verify_only=False):
    meta_path = source.with_suffix('.json')
    old = read(meta_path)
    for key in ('ids', 'texts_sha256', 'encoder_revision', 'pooling'):
        if old.get(key) != binding[key]:
            raise ValueError('incompatible encoder input: ' + key)
    if old['freeze_sha256'] != old_freeze_sha or old['array_sha256'] != sha(source):
        raise ValueError('unbound source embeddings')
    new = {**binding, 'array_sha256': old['array_sha256']}
    target_meta = target.with_suffix('.json')
    if target.exists() or target_meta.exists():
        if not (target.exists() and target_meta.exists()):
            raise ValueError('partial destination; inspect before repair')
        if sha(target) != old['array_sha256'] or read(target_meta) != new:
            raise ValueError('existing destination differs')
    elif verify_only:
        raise ValueError('verification destination absent')
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha(target) != old['array_sha256']:
            raise ValueError('copy differs')
        target_meta.write_text(json.dumps(new, indent=2) + '\n')
    return {'source': str(source), 'source_array_sha256': old['array_sha256'],
            'source_metadata_sha256': sha(meta_path), 'destination': str(target),
            'destination_metadata_sha256': sha(target_meta), 'byte_identical_arrays': True}


def reuse(old_root, root, old_code, output, verify_only=False):
    from scripts.run_semantic_matrix import verify, source_facts, digest, REVISION, ENCODER
    new_freeze, data = verify(root)
    old_freeze = read(old_root / 'input-freeze.json')
    for group in ('source_sha256', 'fact_sha256'):
        for path, expected in old_freeze[group].items():
            if sha(Path(path)) != expected:
                raise ValueError('old frozen input changed: ' + path)
    for path, expected in old_freeze['code_sha256'].items():
        if sha(old_code / path) != expected:
            raise ValueError('old source changed: ' + path)
    if read(old_root / 'prepared.json') != data:
        raise ValueError('prepared candidates differ')
    for freeze in (old_freeze, new_freeze):
        if freeze['encoder'] != ENCODER or freeze['encoder_revision'] != REVISION:
            raise ValueError('encoder differs')
    facts, _ = source_facts(Path(new_freeze['source']), data)
    rows = []
    for video, candidates in facts.items():
        valid = [c for c in candidates if not c.get('error')]
        binding = {'ids': [c['id'] for c in valid],
                   'texts_sha256': digest([c['facts'][0]['text'] for c in valid]),
                   'encoder_revision': REVISION, 'pooling': POOLING,
                   'freeze_sha256': sha(root / 'input-freeze.json')}
        rows.append(reuse_one(old_root / 'embeddings' / (video + '.npz'),
                              root / 'embeddings' / (video + '.npz'), binding,
                              sha(old_root / 'input-freeze.json'), verify_only))
    result = {'adapter_sha256': sha(Path(__file__)), 'verify_only': verify_only,
              'old_freeze_sha256': sha(old_root / 'input-freeze.json'),
              'new_freeze_sha256': sha(root / 'input-freeze.json'),
              'video_count': len(rows), 'all_byte_identical': True, 'rows': rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and read(output) != result:
        raise ValueError('changed reuse manifest')
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'videos': len(rows), 'all_byte_identical': True, 'verify_only': verify_only}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old-root', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--old-code', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--verify-only', action='store_true')
    a = p.parse_args()
    reuse(a.old_root, a.root, a.old_code, a.output, a.verify_only)
