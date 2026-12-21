"""How often a generated description names a sound the soundtrack already carries.

Exploratory, added after the first dev results (dialogue redundancy was at its floor for every
selector). Defined before it was computed; see docs/results/soundtrack-residual/RUN_LOG.md.

A description at time t *mentions* a sound concept when one of the concept's words (LEXICON, matched
after the same light stemming as dialogue redundancy) appears in it. The mention is *heard* when any
AudioSet label paired with that concept in configs/soundtrack_residual.json reaches the method's
posterior threshold (audio.posterior_saturation, 0.2) within +-audio.window_seconds (1.5 s) of t.
A description is *sound-redundant* when it has at least one heard mention.

Caveat: the concept-sound pairs and the tagger are the ones the AV_sr selector uses, so this measures
whether the generated text follows the selector's intent, not redundancy as a listener perceives it.
"""

from __future__ import annotations

from typing import Sequence

from src.evaluation.soundtrack_redundancy import _TOKEN, stem

# Words that name the sound-producing event of each sound-paired concept. Fixed before computing.
LEXICON: dict[str, tuple[str, ...]] = {
    "fight": ("fight", "fights", "fighting", "punch", "punches", "punched", "slap", "slaps", "slapped",
              "kick", "kicks", "kicked", "hit", "hits", "struggle", "struggles", "brawl"),
    "gun": ("gun", "guns", "gunfire", "pistol", "rifle", "shoot", "shoots", "shooting", "shot", "shots",
            "fire", "fires", "fired", "firing"),
    "explosion": ("explosion", "explosions", "explode", "explodes", "exploded", "blast", "blasts", "fire",
                  "fires", "flame", "flames", "burn", "burns", "burning", "boom"),
    "car": ("car", "cars", "truck", "trucks", "vehicle", "vehicles", "van", "engine", "engines", "drive",
            "drives", "driving", "speeds", "motorcycle"),
    "aircraft": ("plane", "planes", "airplane", "aircraft", "helicopter", "helicopters", "jet", "jets"),
    "phone": ("phone", "phones", "telephone", "rings", "ringing"),
    "door": ("door", "doors", "knock", "knocks", "knocked", "slam", "slams", "slammed"),
    "crowd": ("crowd", "crowds", "cheer", "cheers", "cheering", "applaud", "applauds", "applause", "clap",
              "claps", "clapping", "audience"),
    "dog": ("dog", "dogs", "bark", "barks", "barking", "horse", "horses", "cat", "cats", "bird", "birds",
            "animal", "animals", "lion"),
    "laugh": ("laugh", "laughs", "laughing", "laughter", "giggle", "giggles", "chuckle", "chuckles"),
    "cry": ("cry", "cries", "crying", "sob", "sobs", "sobbing", "weep", "weeps", "weeping"),
    "scream": ("scream", "screams", "screaming", "shout", "shouts", "shouting", "yell", "yells", "yelling"),
    "glass": ("glass", "shatter", "shatters", "shattered", "crash", "crashes", "crashed", "smash", "smashes"),
    "music_play": ("sing", "sings", "singing", "song", "guitar", "piano", "drum", "drums", "violin",
                   "music", "band", "choir"),
    "water": ("rain", "raining", "sea", "ocean", "wave", "waves", "water", "splash", "splashes", "river",
              "storm", "thunder"),
    "running": ("run", "runs", "running", "footsteps", "walk", "walks", "walking"),
}

_STEMMED = {concept: frozenset(stem(w) for w in words) for concept, words in LEXICON.items()}


def mentioned_concepts(text: str) -> list[str]:
    """Sound concepts the text names, in LEXICON order."""
    words = {stem(w) for w in _TOKEN.findall(text.lower())}
    return [c for c, lex in _STEMMED.items() if words & lex]


def sound_redundancy(text: str, t: float, tracks, pairs: dict[str, list[str]], window: float,
                     threshold: float) -> dict:
    """Mentions in one description and which of them the tagger hears near t.

    tracks: an object with max_near(labels, t, half) (src.selection.soundtrack_residual.AudioTracks).
    """
    mentions = [c for c in mentioned_concepts(text) if pairs.get(c)]
    heard = [c for c in mentions if tracks.max_near(pairs[c], t, window) >= threshold]
    return {"mentions": mentions, "heard": heard, "redundant": bool(heard)}


def summarize(items: Sequence[dict]) -> dict:
    n = len(items)
    if not n:
        return {"n": 0, "redundant_rate": None, "mention_rate": None, "heard_share": None}
    mentions = sum(len(i["mentions"]) for i in items)
    heard = sum(len(i["heard"]) for i in items)
    return {"n": n,
            "redundant_rate": round(sum(i["redundant"] for i in items) / n, 4),
            "mention_rate": round(sum(bool(i["mentions"]) for i in items) / n, 4),
            "heard_share": round(heard / mentions, 4) if mentions else None}
