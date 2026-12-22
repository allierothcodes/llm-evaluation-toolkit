"""Post-hoc sensitivity analysis of an immutable completed experiment."""
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from .evaluate import score
from .metrics import paired_bootstrap


def relaxed_score(response, task):
    """Remove only a complete JSON fence or a period after a yes/no answer."""
    strict = score(response, task)
    if strict[1]:
        return strict
    cleaned = response.strip()
    if task['kind'] == 'json':
        match = re.fullmatch(r'\x60\x60\x60(?:json)?[ \t]*\n(.*?)\n?\x60\x60\x60',
                             cleaned, flags=re.IGNORECASE | re.DOTALL)
        if match:
            cleaned = match.group(1).strip()
    elif task['kind'] == 'text' and task['answer'].casefold() in ('yes', 'no'):
        match = re.fullmatch(r'(yes|no)\.', cleaned, flags=re.IGNORECASE)
        if match:
            cleaned = match.group(1)
    return score(cleaned, task)


def audited_rows(directory, dataset):
    """Verify dataset identity, trial grid and all recorded strict scores."""
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    raw = Path(dataset).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest['dataset_sha256']:
        raise ValueError('Dataset SHA-256 mismatch; use the original answer key.')
    tasks = {t['id']: t for t in map(json.loads, raw.splitlines())}
    if set(tasks) != set(manifest['task_ids']):
        raise ValueError('Dataset task IDs differ from manifest.')
    rows = [json.loads(line) for line in (directory / 'responses.jsonl').read_text().splitlines()]
    expected = {(t, m, r) for t in manifest['task_ids'] for m in manifest['models']
                for r in range(1, manifest['repeats'] + 1)}
    actual = {(r['task_id'], r['model'], r['trial']) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError('Incomplete or duplicate trial records; resume first.')
    for row in rows:
        task = tasks[row['task_id']]
        if task['category'] != row['category']:
            raise ValueError('Recorded task category mismatch.')
        eligible = row['success'] and row.get('finish_reason') == 'stop'
        n, correct = score(row['response'], task) if eligible else (None, False)
        if (n, correct) != (row['normalized'], row['correct']):
            raise ValueError(f"Stored strict score mismatch: {row['task_id']}, "
                             f"{row['model']}, trial {row['trial']}")
        _, relaxed = relaxed_score(row['response'], task) if eligible else (None, False)
        row['relaxed_correct'] = relaxed
        row['format_recovered'] = relaxed and not correct
        row['json_task'] = task['kind'] == 'json'
        row['valid_json'] = bool(eligible and row['json_task'] and n is not None)
    return rows


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def sensitivity_summary(df):
    summaries = []
    for model, g in df.groupby('model', sort=True):
        successes = int(g.success.sum())
        strict = int(g.correct.sum())
        relaxed = int(g.relaxed_correct.sum())
        json_rows = g[g.json_task]
        summaries.append(dict(
            model=model, attempts=len(g), successful_requests=successes,
            strict_correct=strict, relaxed_correct=relaxed,
            strict_accuracy=strict / len(g), relaxed_accuracy=relaxed / len(g),
            strict_conditional_accuracy=_ratio(strict, successes),
            relaxed_conditional_accuracy=_ratio(relaxed, successes),
            reliability=successes / len(g),
            recovered_answers=int(g.format_recovered.sum()),
            json_attempts=len(json_rows), valid_json=int(json_rows.valid_json.sum()),
            json_format_compliance=_ratio(int(json_rows.valid_json.sum()), int(json_rows.success.sum())),
            reported_tokens=sum((u or {}).get('totalTokenCount', 0) for u in g['usage'])
            if 'usage' in g and g['usage'].map(lambda u: u is None or isinstance(u, dict)).all()
            else sum(u.get('totalTokenCount', 0) for u in g.get('usage', []) if isinstance(u, dict)),
        ))
    return pd.DataFrame(summaries)


def analyze(directory, dataset='data/evaluation_tasks.jsonl'):
    """Write derived results separately; never modify the source records."""
    directory = Path(directory)
    df = pd.DataFrame(audited_rows(directory, dataset))
    dest = directory / 'analysis'
    dest.mkdir(exist_ok=True)
    summary = sensitivity_summary(df)
    summary.to_csv(dest / 'sensitivity.csv', index=False)
    category = df.groupby(['model', 'category']).agg(
        attempts=('correct', 'size'), strict_correct=('correct', 'sum'),
        relaxed_correct=('relaxed_correct', 'sum'), recovered=('format_recovered', 'sum'))
    category.to_csv(dest / 'by_category.csv')
    if 'error' in df:
        errors = df.loc[~df.success, ['model', 'error']].copy()
        errors['error'] = errors['error'].fillna('unspecified')
    else:
        errors = pd.DataFrame(columns=['model', 'error'])
    errors.groupby(['model', 'error']).size().rename('count').to_csv(dest / 'errors.csv')
    strict_ci = paired_bootstrap(df)
    relaxed_ci = paired_bootstrap(df.assign(correct=df.relaxed_correct))
    (dest / 'paired_intervals.json').write_text(json.dumps(
        {'strict': strict_ci, 'relaxed_post_hoc': relaxed_ci}, indent=2) + '\n')
    ax = summary.set_index('model')[['strict_accuracy', 'relaxed_accuracy',
                                     'strict_conditional_accuracy', 'relaxed_conditional_accuracy']].plot.bar(
        rot=0, ylim=(0, 1), figsize=(10, 5), color=['#355C7D', '#6C9F90', '#7893B0', '#A1C7BA'])
    ax.set_ylabel('Accuracy')
    ax.set_title('Strict vs. post-hoc normalized accuracy')
    ax.set_xlabel('')
    ax.legend(['Strict (all)', 'Relaxed (all)', 'Strict (successful)', 'Relaxed (successful)'],
              loc='lower center', ncol=2, fontsize=9)
    ax.grid(axis='y', alpha=.2)
    ax.figure.tight_layout()
    ax.figure.savefig(dest / 'sensitivity.png', dpi=160)
    plt.close(ax.figure)
    lines = ['# Post-hoc sensitivity analysis', '',
             'Dataset hash, complete trial grid and original strict scores verified.', '',
             'This analysis removes only full JSON code fences and periods after yes/no responses.',
             'It was specified after viewing the outputs; no answer keys were changed.', '',
             '| Model | Strict (all) | Relaxed (all) | Strict (successful) | Relaxed (successful) | Reliability |',
             '|---|---:|---:|---:|---:|---:|']
    def fmt(value):
        return f'{value:.1%}' if pd.notna(value) else 'N/A'
    for row in summary.itertuples():
        lines.append('| ' + ' | '.join([row.model, fmt(row.strict_accuracy),
                     fmt(row.relaxed_accuracy), fmt(row.strict_conditional_accuracy),
                     fmt(row.relaxed_conditional_accuracy), fmt(row.reliability)]) + ' |')
    for name, ci in [('Strict', strict_ci), ('Relaxed (post-hoc)', relaxed_ci)]:
        lines += ['', f"{name}: {ci['model_b']} minus {ci['model_a']} = {ci['difference']:+.1%}; "
                  f"95% paired task bootstrap interval [{ci['lower']:+.1%}, {ci['upper']:+.1%}]."]
    lines += ['', 'Conditional accuracy excludes failed requests and can be selection-biased.',
              'JSON format compliance is parseable bare JSON among successful JSON requests; it is not schema correctness.',
              'The dataset is small and purposive; intervals are exploratory, not equivalence tests.', '']
    (dest / 'README.md').write_text('\n'.join(lines))
    print(f'Validated {len(df)} original records. Sensitivity analysis saved to {dest}', flush=True)
    return summary
