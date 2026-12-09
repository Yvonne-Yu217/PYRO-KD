"""Build PR22 cue views from verified HPC caches; no model inference or raw writes.

Uses explicit frozen dev, test or long membership; preserves cached ASR, CLAP
and acoustic tracks. Tagger
onset extraction uses PR22's declared default policy, which remains untuned.
Speech cues are NOT computed like src/audio/speech_cues.py: they come from
src/utils/speech_cues.cue_tracks (see docs/AUDIO_STACK.md, "Bridged speech
cues"), and the record's config describes that method rather than the native
speech-cue settings.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.audio.cues_io import malformed_cues, write_cues, merged_config
from src.audio.salience import class_onsets
from src.utils.audio_features import load_current_features, resolve_audio_path
from src.utils.media import load_manifest, cache_is_current
from src.utils.speech_cues import DEICTIC_PHRASES, speech_chunks
from src.datasets.frozen_membership import frozen_video_ids


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bridge_config(config, speech_report=None):
    """The settings that actually produced a bridged record.

    Only config["nse"] (event onsets) is applied here. The speech cues are copied from
    the speech-cue report, so the native speech-cue settings (window, threshold, local
    maxima) are replaced by a description of what ran. ASR, tagger, CLAP and acoustic
    settings belong to the upstream caches and are recorded under "backends".
    """
    report = speech_report or {}
    settings = report.get('settings') or {}
    return {
        'source': 'bridge_hpc_audio_caches',
        'nse': config['nse'],
        'sc': {
            'semantic_shift': {
                'method': 'src.utils.speech_cues.cue_tracks',
                'strength': '(1 - cosine(chunk embedding, previous chunk embedding)) / 2',
                'first_chunk_strength': 0.0, 'emitted': 'every speech chunk',
                'window': None, 'threshold': None, 'local_maxima_only': False,
                'max_words_per_chunk': settings.get('max_words'),
                'model': report.get('model'), 'revision': report.get('revision'),
            },
            'deictic': {
                'method': 'exact phrase match per speech chunk (strength 0 or 1)',
                'phrases': list(settings.get('phrases') or DEICTIC_PHRASES),
                'emitted': 'every speech chunk',
            },
            'long_silence': 'not bridged; selectors derive it from the VAD gaps',
        },
        'upstream': 'asr, tagger, clap and acoustic settings: see backends',
    }


def bridge(cache, speech_record, config, speech_report=None):
    manifest = load_manifest(cache)
    if not cache_is_current(manifest):
        raise ValueError('stale media cache')
    vad, reason = load_current_features(cache, manifest)
    if vad is None:
        raise ValueError(reason)
    wavhash = sha(resolve_audio_path(manifest, cache))
    sources = {name: cache / name for name in ('speech_features.json', 'event_features.json',
               'event_features.npz', 'onset_features.json', 'audio_features.json')}
    speech = json.loads(sources['speech_features.json'].read_text())
    event = json.loads(sources['event_features.json'].read_text())
    onset = json.loads(sources['onset_features.json'].read_text())
    for data in (speech, event, onset):
        if not data['complete'] or data['provenance']['audio_sha256'] != wavhash:
            raise ValueError('incomplete or stale feature cache')
    if sha(sources['event_features.npz']) != event['arrays_sha256']:
        raise ValueError('event array hash mismatch')
    if speech_record['speech_sha256'] != sha(sources['speech_features.json']) or speech_record['vad_config_hash'] != vad['config_hash']:
        raise ValueError('stale speech cue tracks')
    with np.load(sources['event_features.npz'], allow_pickle=False) as arrays:
        tracks = {k: arrays[k] for k in arrays.files}
    times = tracks['times'].tolist()
    if times != onset['times']:
        raise ValueError('onset/event grid mismatch')
    segments = speech_chunks(speech['words'], speech['windows'])
    for segment in segments:
        segment['words'] = [{**w, 'word': w['text']} for w in speech['words']
                            if segment['start'] <= w['start'] <= w['end'] <= segment['end']]
    cues = []
    for row in speech_record['tracks']['speech']:
        for kind, key in [('semantic_shift', 'semantic_shift'), ('deictic', 'deictic')]:
            cues.append({'time': row['time'], 'strength': row[key], 'kind': kind,
                         'text': row['text'], 'timing': 'segment'})
    source_hashes = {str(p.resolve()): sha(p) for p in sources.values()}
    recorded = bridge_config(config, speech_report)
    identity = {'sources': source_hashes, 'speech_record': speech_record, 'config': recorded}
    record = {
        'version': 1, 'duration': event['duration'], 'config': recorded,
        'config_hash': hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
        'audio_sha256': wavhash, 'vad_hash': vad['config_hash'],
        'bridge_sources': source_hashes,
        'backends': {'source': 'verified HPC feature reuse', 'event': event['provenance'],
                     'speech': speech['provenance']},
        'streams': {key: 'ok' for key in ('asr', 'tagger', 'clap', 'acoustic', 'semantic')},
        'asr': {'source': 'whisper-vad-gated', 'segments': segments},
        'tagger': {'model': 'pinned AST (see backends)', 'times': times, 'labels': event['labels'],
                   'posteriors': tracks['probabilities'].tolist()},
        'clap': {'model': 'pinned CLAP (see backends)', 'times': times, 'change': tracks['clap_change'].tolist()},
        'acoustic': {'times': times, 'loudness_jump': tracks['loudness_rise_db'].tolist(),
                     'onset_strength': onset['normalized']},
        'events': [e.to_dict() for e in class_onsets(times, tracks['probabilities'], event['labels'], config['nse'])],
        'speech_cues': cues,
    }
    record['streams']['diarization'] = 'missing: optional diarization not computed'
    problem = malformed_cues(record)
    if problem:
        raise ValueError(problem)
    return record


def validate_speech_membership(speech, ids, subset, split_hash):
    if not speech.get('complete') or speech.get('split_sha256') != split_hash:
        raise ValueError('speech cue split mismatch')
    if speech.get('subset', 'dev') != subset:
        raise ValueError('speech cue subset mismatch')
    rows = speech.get('videos', [])
    by_id = {r['video_id']: r for r in rows}
    if len(by_id) != len(rows) or set(by_id) != set(ids):
        raise ValueError('speech cue membership differs from frozen IDs')
    return by_id


def source_copy(source, target):
    """Where the output root keeps its own copy of a source, and the bytes to put there.

    Records name this copy, not the original, so another account can verify the bridge
    even when the original sits in a private folder.
    """
    data = Path(source).read_bytes()
    if target.exists() and target.read_bytes() != data:
        raise ValueError('changed bridge; choose new output-root')
    return target.resolve(), data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-root', required=True, type=Path)
    p.add_argument('--speech-cues', required=True, type=Path)
    p.add_argument('--splits', type=Path, default=Path('configs/reframed_splits.json'))
    p.add_argument('--output-root', required=True, type=Path)
    p.add_argument('--subset', choices=('dev', 'test', 'long'), default='dev')
    args = p.parse_args()
    split = json.loads(args.splits.read_text())
    speech = json.loads(args.speech_cues.read_text())
    ids = frozen_video_ids(split, args.subset)
    by_id = validate_speech_membership(speech, ids, args.subset, sha(args.splits))
    copies = [source_copy(args.speech_cues, args.output_root / 'source-speech-cues.json'),
              source_copy(args.splits, args.output_root / 'source-splits.json')]
    # Build and compare every record before writing, so a refused run leaves the root alone.
    built = []
    for ident in ids:
        cache = args.cache_root / ident
        record = bridge(cache, by_id[ident], merged_config(None), speech)
        for copy, data in copies:
            record['bridge_sources'][str(copy)] = hashlib.sha256(data).hexdigest()
        output = args.output_root / ident / 'audio_cues.json'
        if output.exists() and json.loads(output.read_text()) != record:
            raise ValueError('changed bridge; choose new output-root')
        built.append((ident, cache, record))
    args.output_root.mkdir(parents=True, exist_ok=True)
    for copy, data in copies:
        copy.write_bytes(data)
    records = []
    for ident, cache, record in built:
        target = args.output_root / ident
        target.mkdir(parents=True, exist_ok=True)
        for source in cache.iterdir():
            if source.name.startswith('audio_cues'):
                continue
            link = target / source.name
            if not link.exists():
                link.symlink_to(source.resolve(), target_is_directory=source.is_dir())
        if not (target / 'audio_cues.json').exists():
            write_cues(target, record)
        records.append({'video_id': ident, 'events': len(record['events']), 'speech_cues': len(record['speech_cues'])})
    (args.output_root / 'bridge-report.json').write_text(json.dumps({'complete': True, 'scope': 'frozen membership; untuned onset extraction; no label inspection', 'subset': args.subset, 'split_sha256': sha(args.splits), 'videos': records}, indent=2)+'\n')
    print(json.dumps(records))

if __name__ == '__main__':
    main()
