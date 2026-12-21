"""Deterministic scoring and randomized paired experiment design."""
import json
import random
from decimal import Decimal, InvalidOperation

def normalize(text, kind):
    if kind == 'json':
        def reject_duplicates(pairs):
            result = dict(pairs)
            if len(result) != len(pairs):
                raise ValueError('duplicate JSON key')
            return result
        def reject_constant(value):
            raise ValueError(value)
        return json.dumps(json.loads(text, object_pairs_hook=reject_duplicates,
                                    parse_constant=reject_constant), sort_keys=True, separators=(',', ':'))
    if kind == 'number':
        value = Decimal(text.strip())
        if not value.is_finite():
            raise ValueError('nonfinite number')
        return str(value.normalize()) if value else '0'
    return ' '.join(text.casefold().split())

def score(text, task):
    try:
        normalized = normalize(text, task['kind'])
        if not normalized:
            raise ValueError('empty answer')
        return normalized, normalized == normalize(task['answer'], task['kind'])
    except (ValueError, TypeError, InvalidOperation):
        return None, False

def schedule(tasks, models, repeats, seed):
    jobs = [(task, model, trial) for task in tasks for model in models for trial in range(1, repeats+1)]
    random.Random(seed).shuffle(jobs)
    return jobs
