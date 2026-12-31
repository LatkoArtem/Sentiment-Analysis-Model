"""python -m unittest -v test_new        The comparison itself: copies, intervals, preparation, a training that was interrupted."""
import contextlib
import io
import os
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch

import evaluation
import linear
import train_new


class OneNumberPerWord:
    """Stands in for the tokenizer, so that no download is needed."""
    def encode_batch(self, texts, add_special_tokens):
        assert not add_special_tokens
        return [types.SimpleNamespace(ids=[1000 + sum(map(ord, w)) % 500 for w in text.split()]) for text in texts]


def made_up(n, seed):
    r = np.random.default_rng(seed)
    good, words = r.integers(0, 2, n), ['film', 'plot', 'actor', 'scene', 'song']
    return pd.DataFrame({'text': [' '.join([*r.choice(words, r.integers(2, 9)), 'great' if g else 'awful', *r.choice(words, 2)]) for g in good], 'positive': good})


class Preparation(unittest.TestCase):
    def test_long_review_keeps_its_start_and_end(self):
        tok = types.SimpleNamespace(encode_batch=lambda texts, add_special_tokens: [types.SimpleNamespace(ids=list(range(1, 1001)))])
        ids = train_new.encode(['x'], tok, 40)[0].tolist()
        self.assertEqual(ids, [train_new.CLS, *range(1, 11), *range(973, 1001), train_new.SEP])

    def test_line_break_is_a_space(self):
        a, b = train_new.encode(['slow.<br /><br />Good', 'slow. Good'], OneNumberPerWord())
        self.assertEqual(a.tolist(), b.tolist())

    def test_only_negations_are_dropped(self):
        for text, left in {"It's not good, I didn't laugh": "It's  good, I did laugh", 'No. Nor another note': '.  another note', 'I can’t': 'I ca', 'nothing never': 'nothing never'}.items():
            self.assertEqual(train_new.NEGATIONS.sub('', text), left)

    def test_padding_changes_nothing(self):
        torch.manual_seed(0)
        model, items = train_new.Network().eval(), [np.array([101, *range(5, 5 + n), 102]) for n in (3, 60)]
        together = train_new.logits_of(model, items, 'cpu')
        np.testing.assert_allclose(together, [train_new.logits_of(model, [x], 'cpu')[0] for x in items], atol=1e-5)

    def test_every_review_once_in_an_epoch(self):
        lengths = np.random.default_rng(1).integers(3, 500, 1003)
        order = train_new.batches(lengths, 16, [0, 1])
        self.assertEqual(sorted(np.concatenate(order)), list(range(1003)))
        self.assertTrue(all((a == b).all() for a, b in zip(order, train_new.batches(lengths, 16, [0, 1]))))

    def test_short_parts_are_whole_sentences(self):
        item = np.array([101, 7, 8, 9, 1012, 10, 11, 12, 13, 999, 14, 15, 16, 1029, 17, 18, 19, 102])
        rng, seen = np.random.default_rng(0), set()
        for _ in range(300):
            seen.add(tuple(train_new.short(item, rng).tolist()[1:-1]))
        a, b, c, d = (7, 8, 9, 1012), (10, 11, 12, 13, 999), (14, 15, 16, 1029), (17, 18, 19)
        self.assertEqual(seen, {a, b, c, d, a + b, b + c, c + d, a + b + c, b + c + d})
        self.assertEqual(train_new.short(np.array([101, 7, 8, 102]), rng).tolist(), [101, 7, 8, 102])

    def test_temperature(self):
        r = np.random.default_rng(0)
        logits = r.normal(0, 2, 20_000)
        answers = r.random(20_000) < train_new.sigmoid(logits)
        self.assertAlmostEqual(train_new.find_temperature(logits * 1.8, answers), 1.8, delta=.1)


class PairsOfWords(unittest.TestCase):
    def test_a_pair_can_turn_the_answer(self):
        r = np.random.default_rng(0)
        texts, answers = [], []
        for _ in range(400):
            good, turned = r.integers(0, 2, 2)
            texts.append(f"{r.choice(['A film', 'The plot', 'It'])} <br />is {'not ' if turned else ''}{'good' if good != turned else 'bad'}, {r.choice(['really', 'I think', 'so'])}")
            answers.append(int(good))
        table = pd.DataFrame({'text': texts, 'positive': answers})
        for pairs, low, high in ((True, 1, 1), (False, .4, .8)):
            count, found = linear.counter(texts, pairs)
            self.assertTrue(low <= linear.accuracy(count, linear.fit(found, answers, alpha=.01), table) <= high, f'pairs {pairs}')
        count, found = linear.counter(texts, without={'not'})
        self.assertNotIn('not good', count.get_feature_names_out())


class Interrupted(unittest.TestCase):
    def train(self, folder, stop_after=None):
        """Runs train_new.py in the folder on made-up reviews. Returns the weights of the best epoch and the table of epochs."""
        parts, real, calls = (made_up(160, 1), made_up(40, 2), made_up(20, 3)), train_new.collate, 0

        def collate(items, device):
            nonlocal calls
            calls += 1
            if calls == stop_after:
                raise KeyboardInterrupt
            return real(items, device)
        here = os.getcwd()
        answers = {}
        with mock.patch.multiple(train_new, reviews=lambda: parts, tokenizer=OneNumberPerWord, collate=collate, phrases=lambda part: made_up(8, 4),
                                 save_answers=lambda name, predict, test: answers.update({name: predict(test['text'])}), SETTINGS={'network': dict(epochs=2, batch=16, lr=3e-3, decay=.01, warmup=.1)}), \
                mock.patch('torch.cuda.is_available', return_value=False), mock.patch('sys.argv', ['train_new.py', 'network', '--save-minutes', '0', '--short', '--name', 'network-0']), contextlib.redirect_stdout(io.StringIO()) as said:
            os.chdir(folder)
            try:
                train_new.main()
            except KeyboardInterrupt:
                return None
            finally:
                os.chdir(here)
        return torch.load(f'{folder}/out/network-0/model.pt'), pd.read_csv(f'{folder}/out/network-0/epochs.csv'), answers, said.getvalue()

    def test_goes_on_to_the_same_weights(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as whole, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as broken:
            weights, epochs, answers, _ = self.train(whole)
            self.assertIsNone(self.train(broken, stop_after=7))       # in the first epoch
            self.assertIsNone(self.train(broken, stop_after=12))       # in the second
            again, epochs2, answers2, said = self.train(broken)
        self.assertIn('Going on from epoch 2', said)
        for name in weights:
            self.assertTrue(torch.equal(weights[name], again[name]), name)
        np.testing.assert_array_equal(epochs['val_acc'], epochs2['val_acc'])
        np.testing.assert_array_equal(answers['network-0'], answers2['network-0'])


class Test(unittest.TestCase):
    def test_copies(self):
        old = ['It was a very good film and I liked the ending a lot.', 'Something else entirely, with other words in another order than before.']
        self.assertEqual(evaluation.is_copy(['It was a VERY good film, and I liked the ending a lot', 'It was a very good film and I liked the ending a lot, they say.',
                                             'It was a very bad film and I hated the ending a lot.', 'Other words'], old), [1, 1, 0, 0])

    def test_interval(self):
        right = np.r_[np.ones(900), np.zeros(100)]
        low, high = evaluation.interval(right, times=4000)
        self.assertAlmostEqual(low, .9 - 1.96 * (.09 / 1000) ** .5, delta=.003)
        self.assertAlmostEqual(high, .9 + 1.96 * (.09 / 1000) ** .5, delta=.003)
        wide = evaluation.interval(right, np.arange(1000) // 100, times=4000)      # ten groups of the same kind say much less
        self.assertGreater(wide[1] - wide[0], 5 * (high - low))

    def test_score(self):
        test, neg = pd.read_csv(evaluation.LIST), evaluation.phrases()
        perfect = evaluation.score(test[['positive']], neg[['positive']])
        self.assertEqual([perfect[k] for k in ('reviews', 'reviews_without_copies', 'phrases', 'pairs')], [1, 1, 1, 1])
        always = evaluation.score(np.ones((5000, 2)), np.ones((112, 2)))
        self.assertEqual((always['reviews'], always['phrases'], always['pairs']), (test['positive'].mean(), .5, 0))


if __name__ == '__main__':
    unittest.main()
