#!/usr/bin/env python
"""Reject QA answers while recognizing the validated audio-event label schema."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.generation.qa import FORBIDDEN


def audit(value):
    sound_labels = 0

    def walk(node, path=()):
        nonlocal sound_labels
        if isinstance(node, dict):
            for key, child in node.items():
                here = path + (key,)
                sound_label = (key == 'label' and len(here) == 8 and
                               here[0] == 'videos' and type(here[1]) is int and
                               here[2] == 'candidates' and type(here[3]) is int and
                               here[4:6] == ('audio_evidence', 'events') and
                               type(here[6]) is int)
                if key in FORBIDDEN and not sound_label:
                    raise ValueError('answer-like field in candidate inputs: ' + repr(here))
                if sound_label:
                    if not isinstance(child, str) or not child.strip():
                        raise ValueError('invalid audio event class')
                    sound_labels += 1
                walk(child, here)
        elif isinstance(node, list):
            for index, child in enumerate(node):
                walk(child, path + (index,))
    walk(value)
    return {'passed': True, 'audio_event_class_fields': sound_labels,
            'scope': 'schema audit; only audio_evidence.events[].label is a permitted sound-class field'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(audit(json.loads(args.input.read_text()))))


if __name__ == '__main__':
    main()
