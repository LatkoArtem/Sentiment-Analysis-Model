"""One test for every model: the same 5,000 reviews and the same phrases with a negation.

    python evaluation.py                counts the tables of results/compare/ and the numbers of the page from the saved answers.
                                        What a model has just left in out/answers/ is added to them or takes the place of the old
    python evaluation.py --write-list   writes eval/test_reviews.csv, done once, before any model of the comparison was trained

Every model hands its probabilities to save_answers(). Nothing here is used to choose settings: that is what the 5,000
validation reviews and eval/negation_dev.csv are for.
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

LIST = Path('eval/test_reviews.csv')
ANSWERS = Path('out/answers')
RESULTS = Path('results/compare')


def digest(text):
    return hashlib.sha1(text.encode()).hexdigest()


def reviews(check=True):
    """Train, validation and test parts with the columns text and positive. Fails if the test part is not the saved one."""
    from train import read_reviews, split
    df = read_reviews()
    df = pd.DataFrame({'text': df['review'], 'positive': (df['sentiment'] == 'positive').astype(int)})
    parts = split(df)
    if check:
        saved, test = pd.read_csv(LIST), parts[2]
        if saved['row'].tolist() != test.index.tolist() or saved['sha1'].tolist() != test['text'].map(digest).tolist():
            raise SystemExit(f'The test reviews are not the ones in {LIST}. Another file or another version of scikit-learn?')
    return parts


def runs_of(text, size=10):
    """Every run of ten words in a row, without case, tags and punctuation. A shorter text is one run."""
    from model import clean_text
    words = clean_text(text).split()
    return {tuple(words[i:i + size]) for i in range(max(1, len(words) - size + 1))}


def is_copy(texts, train):
    """1 if at least half of the runs of a text occur in one training review: a repeat or a slightly edited repeat."""
    runs = [runs_of(text) for text in texts]
    wanted, found = set().union(*runs), {}
    for i, text in enumerate(train):
        for run in runs_of(text) & wanted:
            found.setdefault(run, []).append(i)
    most = [max(Counter(i for run in own for i in found.get(run, ())).values(), default=0) for own in runs]
    return [int(n >= len(own) / 2) for n, own in zip(most, runs)]


def write_list():
    """Row in the dataset, hash of the text, answer, and whether the review is also in the training part."""
    train, _, test = reviews(check=False)
    pd.DataFrame({'row': test.index, 'sha1': test['text'].map(digest), 'positive': test['positive'],
                  'copy': is_copy(test['text'], train['text'])}).to_csv(LIST, index=False, lineterminator='\n')


def phrases(part=''):
    """The test phrases, or the ones for choosing settings with part='_dev'."""
    return pd.read_csv(f'eval/negation{part}.csv')


def examples():
    """The longer texts of the page, written for it. They are shown, not scored."""
    return json.loads(Path('demo/examples.json').read_text('utf-8'))


def save_answers(model, predict, test):
    """predict takes a list of texts and returns the probability that each one is positive."""
    ANSWERS.mkdir(parents=True, exist_ok=True)
    np.savetxt(ANSWERS / f'{model}.reviews.txt', predict(test['text'].tolist()), fmt='%.5f')
    np.savetxt(ANSWERS / f'{model}.phrases.txt', predict(phrases()['text'].tolist()), fmt='%.5f')
    np.savetxt(ANSWERS / f'{model}.examples.txt', predict([e['text'] for e in examples()]), fmt='%.5f')


def interval(right, groups=None, times=10_000, seed=0):
    """95% interval of the mean by bootstrap. Rows of one group are drawn together, because the two phrases of a pair are alike."""
    groups = np.arange(len(right)) if groups is None else np.asarray(groups)
    ids = np.unique(groups, return_inverse=True)[1]
    total, size = np.bincount(ids, weights=right), np.bincount(ids)
    rng, means = np.random.default_rng(seed), []
    for _ in range(times):
        draw = rng.integers(len(total), size=len(total))
        means.append(total[draw].sum() / size[draw].sum())
    return np.percentile(means, [2.5, 97.5])


def score(reviews_p, phrases_p):
    """Tables with the probabilities of a positive answer, one column for every training of the same model. The accuracy is
    the average of the trainings, and the interval says how much it depends on which reviews and phrases were asked."""
    test, neg = pd.read_csv(LIST), phrases()
    right = (np.asarray(reviews_p) > .5) == test[['positive']].to_numpy()
    new = right[test['copy'] == 0].mean(1)
    n_right = (np.asarray(phrases_p) > .5) == neg[['positive']].to_numpy()
    pairs = pd.DataFrame(n_right).groupby(neg['pair']).min()
    low, high = interval(new)
    n_low, n_high = interval(n_right.mean(1), neg['pair'])
    return {'reviews': right.mean(), 'reviews_without_copies': new.mean(), 'low': low, 'high': high,
            'phrases': n_right.mean(), 'phrases_low': n_low, 'phrases_high': n_high, 'pairs': pairs.to_numpy().mean()}


# What the page shows: the average of these trainings, and the answers of the one that was best on the validation reviews.
PAGE = {'first': 'first-', 'linear': 'linear', 'network': 'network-', 'distilbert': 'distilbert-int8'}


def for_page(on_reviews, on_phrases, on_examples, training):
    """The content of demo/compare.json: the numbers and the recorded answers."""
    test, neg, models, shown = pd.read_csv(LIST), phrases(), {}, {}
    for name, start in PAGE.items():
        runs = [c for c in on_reviews if re.fullmatch(start + r'\d*', c)]
        if not runs:
            continue
        s = score(on_reviews[runs], on_phrases[runs])
        shown[name] = max(runs, key=lambda r: training['val_acc'].get(r, 0))
        models[name] = {'runs': len(runs), 'reviews': s['reviews_without_copies'], 'reviews_range': [s['low'], s['high']], 'phrases': s['phrases'],
                        'phrases_range': [s['phrases_low'], s['phrases_high']], 'pairs': s['pairs'], 'mb': training['mb'].get(shown[name])}
    page = {'reviews': int((test['copy'] == 0).sum()), 'copies': int(test['copy'].sum()), 'models': models}
    if 'distilbert' in shown:
        new = test['copy'] == 0
        p, positive = on_reviews[shown['distilbert']][new], test['positive'][new]
        right, sure = (p > .5) == positive, np.maximum(p, 1 - p)
        page['calibration'] = {'from': .95, 'right': right[sure >= .95].mean(), 'reviews': int((sure >= .95).sum()),
                               'below': {'right': right[sure < .95].mean(), 'said': sure[sure < .95].mean()}}
    answers = lambda table, i: {name: float(table[run][i].round(4)) for name, run in shown.items()}
    page['phrases'] = [{**row, 'answers': answers(on_phrases, i)} for i, row in enumerate(neg.to_dict('records'))]
    page['examples'] = [{'key': e['key'], 'answers': answers(on_examples, i)} for i, e in enumerate(examples())]
    tidy = lambda x: {k: tidy(v) for k, v in x.items()} if isinstance(x, dict) else [tidy(v) for v in x] if isinstance(x, list) else round(x, 6) if isinstance(x, float) else x
    return json.dumps(tidy(page), ensure_ascii=False, separators=(',', ':')) + '\n'


def read_first(path, name):
    """The answers of the first network, out/model.pt of train.py. If it knows none of the words, it has no answer: 0.5."""
    import torch
    from model import to_ids, words_of
    from predict import load
    model, vocab, stop_words = load(path)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)

    @torch.no_grad()
    def predict(texts):
        words = [words_of(text, stop_words) for text in texts]
        ids = torch.tensor([to_ids(w, vocab) for w in words])
        p = torch.cat([torch.sigmoid(model(part.to(device))).cpu() for part in ids.split(64)]).numpy()
        return np.where([any(x in vocab for x in w) for w in words], p, .5)
    save_answers(name, predict, reviews()[2])


def trainings(names):
    """The table of results/compare/training.csv: one line for every training, with its size in MB as the file people would keep."""
    saved = RESULTS / 'training.csv'
    old = pd.read_csv(saved) if saved.exists() else pd.DataFrame({'name': []})
    rows = []
    for name in names:
        folder = Path('out') / name
        if (folder / 'done.csv').exists():
            row = pd.read_csv(folder / 'done.csv').iloc[0]
            rows.append({'name': name, **row[['seed', 'epochs', 'best_epoch', 'val_acc', 'dev_phrases', 'temperature', 'minutes']]})
        elif (folder / 'runs.csv').exists():
            row = pd.read_csv(folder / 'runs.csv').iloc[-1]
            rows.append({'name': name, **row[['seed', 'epochs', 'best_epoch', 'val_acc']]})
        if rows and rows[-1]['name'] == name:
            rows[-1]['mb'] = round((folder / 'model.pt').stat().st_size / 1e6, 1)
    for name, path in ('linear', Path('demo/linear.json')), ('distilbert-int8', Path('out/release/distilbert-int8.onnx')):
        if path.exists() and name in names:
            rows.append({'name': name, 'mb': round(path.stat().st_size / 1e6, 1)})
            if path.suffix == '.onnx':
                rows[-1]['made_from'] = json.loads(path.with_name('distilbert.json').read_text('utf-8'))['training']
    table = pd.concat([old[~old['name'].isin([row['name'] for row in rows])], pd.DataFrame(rows)]).sort_values('name')
    return table.astype({c: 'Int64' for c in ('seed', 'epochs', 'best_epoch') if c in table})


def answers(part, rows):
    """rows with a column of answers for every model: the saved ones, and the new ones from out/answers/ added or in their place."""
    saved = RESULTS / f'{part}.csv'
    table = rows.merge(pd.read_csv(saved), how='left') if saved.exists() else rows
    new = {f.name.removesuffix(f'.{part}.txt'): np.loadtxt(f).round(4) for f in ANSWERS.glob(f'*.{part}.txt')}
    table = table.assign(**new)
    table = table[[*rows, *sorted(set(table) - set(rows))]]
    if table.isna().any(axis=None):
        raise SystemExit(f'No answers to some of the {part} from: {", ".join(table.columns[table.isna().any()])}')
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--write-list', action='store_true')
    p.add_argument('--read', nargs=2, metavar=('MODEL', 'NAME'), help='save the answers of a network trained by train.py')
    args = p.parse_args()
    if args.write_list:
        return write_list()
    if args.read:
        return read_first(*args.read)

    tables = {part: answers(part, rows) for part, rows in {'reviews': pd.read_csv(LIST)[['row']], 'phrases': phrases(),
                                                           'examples': pd.DataFrame({'example': [e['key'] for e in examples()]})}.items()}
    names = list(tables['reviews'].columns[1:])
    on_reviews, on_phrases, on_examples = (table[names] for table in tables.values())
    groups = {n: [n] for n in names} | {f'{g}, average': runs for g in dict.fromkeys(re.sub(r'-\d+$', '', n) for n in names)
                                        if len(runs := [n for n in names if re.fullmatch(re.escape(g) + r'-\d+', n)]) > 1}
    # Rounded here only so far that the last digit people read is not rounded twice.
    tables['metrics'] = pd.DataFrame([{'model': g, **score(on_reviews[runs], on_phrases[runs])} for g, runs in groups.items()]).round(6)
    tables['training'] = trainings(names)
    page = for_page(on_reviews, on_phrases, on_examples, tables['training'].set_index('name'))

    # Everything is counted by now, so a failure above leaves the saved files as they were.
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(RESULTS / f'{name}.csv', index=False, lineterminator='\n')
    Path('demo/compare.json').write_text(page, 'utf-8', newline='\n')
    print(tables['metrics'].to_string(index=False))


if __name__ == '__main__':
    main()
