"""The linear model: words and pairs of words, with "not" and "n't" kept. Small enough to answer in the browser at once.

    python linear.py                writes demo/linear.json, results/compare/linear.csv and the answers for evaluation.py
    python linear.py --compare      also the same model with other word lists and other settings

It is logistic regression on "is this word in the review", where every word is first scaled by how much more often it occurs
in positive than in negative reviews (Wang and Manning, 2012, "Baselines and Bigrams"). The settings were chosen on the
validation reviews.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression

from evaluation import phrases, reviews, save_answers

WORD = re.compile(r"[a-z0-9à-ÿ]+(?:'[a-z]+)*")
FEATURES, ALPHA = 20_000, 30


def words_of(text):
    return WORD.findall(re.sub(r'<[^>]*>', ' ', text).replace('İ', 'i').lower().replace('’', "'").replace('‘', "'"))


def counter(texts, pairs=True, without=()):
    """Which words and pairs occur in at least eight reviews, and in which reviews."""
    def split(text):
        return [w for w in words_of(text) if w not in without]
    count = CountVectorizer(tokenizer=split, token_pattern=None, lowercase=False, ngram_range=(1, 2 if pairs else 1),
                            min_df=8, binary=True, dtype=np.float32)
    return count, count.fit_transform(texts)


def fit(found, positive, features=FEATURES, alpha=ALPHA):
    """Returns the chosen columns, one weight for each and the bias."""
    keep = np.sort(np.argsort(-chi2(found, positive)[0], kind='stable')[:features])
    found, up = found[:, keep], np.asarray(positive) == 1
    in_up, in_down = found[up].sum(0).A1 + 1, found[~up].sum(0).A1 + 1
    ratio = np.log(in_up / in_up.sum() / (in_down / in_down.sum()))
    model = LogisticRegression(alpha=alpha, max_iter=1000).fit(found @ sp.diags(ratio.astype(np.float32)), positive)
    return keep, model.coef_[0] * ratio, float(model.intercept_[0])


def accuracy(count, fitted, part):
    keep, weights, bias = fitted
    return ((count.transform(part['text'])[:, keep] @ weights + bias > 0) == part['positive']).mean()


class Linear:
    """The saved model, the same sums as in demo/models.js."""
    def __init__(self, path='demo/linear.json'):
        saved = json.loads(Path(path).read_text('utf-8'))
        self.bias = saved['bias']
        self.weights = dict(zip(saved['words'].split('|'), np.array(saved['weights']) / 1000))

    def logit(self, text):
        words = words_of(text)
        return self.bias + sum(self.weights.get(w, 0) for w in {*words, *(f'{a} {b}' for a, b in zip(words, words[1:]))})

    def predict(self, texts):
        return 1 / (1 + np.exp(-np.array([self.logit(t) for t in texts])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--compare', action='store_true')
    compare = p.parse_args().compare
    train, val, test = reviews()
    dev, y = phrases('_dev'), train['positive'].to_numpy()

    count, found = counter(train['text'])
    fitted = fit(found, y)
    keep, weights, bias = fitted
    names = count.get_feature_names_out()[keep]
    whole = np.round(weights * 1000).astype(int)
    seen = whole != 0
    Path('demo/linear.json').write_text(json.dumps({'bias': round(bias, 4), 'words': '|'.join(names[seen]), 'weights': whole[seen].tolist()},
                                                   ensure_ascii=False, separators=(',', ':')) + '\n', 'utf-8', newline='\n')
    save_answers('linear', Linear().predict, test)
    print(f'{seen.sum():,} words and pairs, validation {accuracy(count, fitted, val):.4f}, other phrases {accuracy(count, fitted, dev):.4f}')
    if not compare:
        return

    from train import read_stop_words
    stop = read_stop_words()
    negations = {w for w in stop if w in ('no', 'nor', 'not') or w.endswith("n't")}
    rows = []

    def add(what, count, found, **settings):
        fitted = fit(found, y, **settings)
        rows.append({'what': what, 'features': len(fitted[0]), 'alpha': settings.get('alpha', ALPHA), 'validation': accuracy(count, fitted, val),
                     'other_phrases': accuracy(count, fitted, dev), 'test': accuracy(count, fitted, test), 'phrases': accuracy(count, fitted, phrases())})
        print(rows[-1], flush=True)
    for features, alpha in (10_000, 30), (20_000, 10), (20_000, 30), (20_000, 100), (40_000, 30):
        add('words and pairs', count, found, features=features, alpha=alpha)
    for what, pairs, without in (("words and pairs, negations removed", True, negations), ('words and pairs, all common words removed', True, stop),
                                 ('words', False, ()), ('words, negations removed', False, negations)):
        add(what, *counter(train['text'], pairs, without))
    pd.DataFrame(rows).round(4).to_csv('results/compare/linear.csv', index=False, lineterminator='\n')


if __name__ == '__main__':
    main()
