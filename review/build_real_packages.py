#!/usr/bin/env python3
"""Render disjoint clips on CPU, verify decoding, then build private reviewer ZIPs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import zipfile

from render_tracks import render
from review_tool import dump, load, prepare, digest, ROOT


def render_one(task):
    clip, work = task
    folder = Path(work) / clip['clip_id']
    folder.mkdir(parents=True, exist_ok=True)
    inputs = folder / 'input.json'
    dump(inputs, {'clips': [clip]})
    output = folder / 'rendered'
    receipt = folder / 'verified.json'
    if receipt.exists():
        saved = load(receipt)
        if saved['input_sha256'] != digest(inputs):
            raise ValueError('Input changed since verified render.')
        for name, sha in saved['media_sha256'].items():
            if digest(Path(name)) != sha:
                raise ValueError('Verified media changed.')
        return load(output / 'clips.json')['clips'][0]
    if output.exists():
        raise ValueError(f'Incomplete render directory: {output}; preserve it and use a new work directory.')
    render(inputs, output)
    record = load(output / 'clips.json')['clips'][0]
    hashes = {}
    for path in [record['original'], *record['variants'].values()]:
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '1',
                        '-i', path, '-f', 'null', '-'], check=True)
        hashes[path] = digest(Path(path))
    dump(receipt, {'input_sha256': digest(inputs), 'media_sha256': hashes})
    print('VERIFIED ' + clip['clip_id'], flush=True)
    return record


def build(input_path, work, workers):
    work.mkdir(parents=True, exist_ok=True)
    data = load(input_path)
    # Check all frozen source inputs before spending rendering time.
    if len(data['clips']) != 30:
        raise ValueError('Expected thirty frozen clips.')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        clips = list(pool.map(render_one, [(c, str(work / 'clips')) for c in data['clips']]))
    combined = work / 'clips.json'
    dump(combined, {'clips': clips})
    study = work / 'study-v2'
    prepare(combined, study, 'pyro-revision15-human-v2', 20261123,
            ROOT.parent / 'configs/reframed_splits.json')
    archives = work / 'reviewer-zips'
    archives.mkdir()
    receipts = []
    for folder in sorted((study / 'reviewers').iterdir()):
        archive = archives / (folder.name + '-human-review-v2.zip')
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for path in sorted(folder.rglob('*')):
                if path.is_file():
                    z.write(path, str(Path(folder.name) / path.relative_to(folder)))
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError('ZIP CRC verification failed.')
        receipts.append({'reviewer': folder.name, 'archive': str(archive),
                         'bytes': archive.stat().st_size, 'sha256': digest(archive)})
    dump(work / 'package-receipt.json', {'clips': len(clips), 'packages': receipts,
         'status': 'mechanically_verified',
         'human_check': 'Coordinator must listen to representative real mixes before distribution. No ratings generated.'})
    print(json.dumps({'status': 'mechanically_verified', 'receipt': str(work / 'package-receipt.json')}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    if not 1 <= a.workers <= 12:
        p.error('--workers must be between 1 and 12')
    build(a.input.resolve(), a.work.resolve(), a.workers)
