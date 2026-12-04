#!/usr/bin/env python3
"""Package completed QA evidence with bounded transfer chunks and byte hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    paired_path = args.root / 'qa-paired.json'
    paired = json.loads(paired_path.read_text())
    files = [paired_path]
    for name in paired['accuracy']:
        files.extend([args.root / 'qa-inputs' / (name + '.jsonl'),
                      args.root / 'qa-evaluation' / (name + '.json')])
        files.extend(args.root / 'qa-predictions' / (name + suffix) for suffix in
                     ('.jsonl', '.jsonl.provenance.json', '.jsonl.attempts.jsonl'))
        for path, expected in paired['source_sha256'][name].items():
            assert sha(Path(path).read_bytes()) == expected, path
    assert len({path.relative_to(args.root) for path in files}) == len(files)
    args.output.mkdir(parents=True, exist_ok=False)
    archive = args.output / 'qa-results.zip'
    members = {}
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(files):
            data = path.read_bytes()
            name = str(path.relative_to(args.root))
            members[name] = {'bytes': len(data), 'sha256': sha(data)}
            z.writestr(name, data)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist()) == set(members)
    raw = archive.read_bytes()
    chunks = []
    for offset in range(0, len(raw), 700000):
        data = raw[offset:offset+700000]
        name = f'part-{len(chunks):03}.bin'
        (args.output / name).write_bytes(data)
        chunks.append({'name': name, 'bytes': len(data), 'sha256': sha(data)})
    result = {'root': str(args.root), 'packager_sha256': sha(Path(__file__).read_bytes()),
              'archive': {'name': archive.name, 'bytes': len(raw), 'sha256': sha(raw)},
              'chunks': chunks, 'members': members}
    (args.output / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'members'}))


if __name__ == '__main__':
    main()
