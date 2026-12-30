"""One test for every model: the same 5,000 reviews and the same phrases with a negation.

    python evaluation.py                writes results/compare/ from the answers the models left in out/answers/
    python evaluation.py --write-list   writes eval/test_reviews.csv, done once, before any model of the comparison was trained

Every model hands its probabilities to save_answers(). Nothing here is used to choose settings: that is what the 5,000
validation reviews and eval/negation_dev.csv are for.
"""
import argparse
import hashlib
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


def save_answers(model, predict, test):
    """predict takes a list of texts and returns the probability that each one is positive."""
    ANSWERS.mkdir(parents=True, exist_ok=True)
    np.savetxt(ANSWERS / f'{model}.reviews.txt', predict(test['text'].tolist()), fmt='%.5f')
    np.savetxt(ANSWERS / f'{model}.phrases.txt', predict(phrases()['text'].tolist()), fmt='%.5f')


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
    """reviews_p and phrases_p are the probabilities of a positive answer, in the order of the saved lists."""
    test, neg = pd.read_csv(LIST), phrases()
    right = ((np.asarray(reviews_p) > .5) == test['positive']).to_numpy(float)
    new = right[test['copy'] == 0]
    n_right = ((np.asarray(phrases_p) > .5) == neg['positive']).to_numpy(float)
    pairs = pd.Series(n_right).groupby(neg['pair']).min()
    low, high = interval(new)
    n_low, n_high = interval(n_right, neg['pair'])
    return {'reviews': right.mean(), 'reviews_without_copies': new.mean(), 'low': low, 'high': high,
            'phrases': n_right.mean(), 'phrases_low': n_low, 'phrases_high': n_high, 'pairs': pairs.mean()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--write-list', action='store_true')
    if p.parse_args().write_list:
        return write_list()

    names = sorted(f.name.removesuffix('.reviews.txt') for f in ANSWERS.glob('*.reviews.txt'))
    on_reviews = pd.DataFrame({n: np.loadtxt(ANSWERS / f'{n}.reviews.txt') for n in names})
    on_phrases = pd.DataFrame({n: np.loadtxt(ANSWERS / f'{n}.phrases.txt') for n in names})
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.concat([pd.read_csv(LIST)[['row']], on_reviews.round(4)], axis=1).to_csv(RESULTS / 'reviews.csv', index=False, lineterminator='\n')
    pd.concat([phrases(), on_phrases.round(4)], axis=1).to_csv(RESULTS / 'phrases.csv', index=False, lineterminator='\n')
    table = pd.DataFrame([{'model': n, **score(on_reviews[n], on_phrases[n])} for n in names]).round(4)
    table.to_csv(RESULTS / 'metrics.csv', index=False, lineterminator='\n')
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
