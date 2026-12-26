"""python -m unittest -v        No dataset needed: the reviews here are made up.

The code cells of the notebook are run as they are and compared with train.py and model.py.
If train.py has already downloaded data/imdb.zip, the lengths and the vocabulary are also compared with what the notebook printed.
"""
import contextlib
import csv
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

import predict
import train
from model import LSTM, MAX_LEN, clean_text, to_ids

HERE = Path(__file__).parent
CELLS = json.loads((HERE / 'SentimentClassificationModel.ipynb').read_text('utf-8'))['cells']
STOP_WORDS = train.read_stop_words(str(HERE / 'data'))
torch.set_num_threads(1)      # faster on batches this small
quiet = lambda: contextlib.redirect_stdout(io.StringIO())


def reviews(n=100, seed=0):
    """Made-up reviews with the things found in the real ones: tags, apostrophes, underscores, capitals, accents, very long texts."""
    r = np.random.default_rng(seed)
    common = ['slow.<br /><br />And', '<i>plot</i>', '_acting_', 'The', "didn't", 'NOT', 'very', 'café', '10/10', 'actors;', '(all)', "it's", 'a', 'film...', 'story', '\U0001F600']
    rows = []
    for i in range(n):
        positive = r.random() < .5
        opinion = ['great', 'Wonderful!', 'loved'] if positive else ['awful', 'Boring.', 'worst']
        length = 700 if i % 20 == 0 else r.integers(5, 60)
        rows.append((' '.join(r.choice(common + opinion * 3 + [f'word{i}', f'pair{i // 2}'], length)), 'positive' if positive else 'negative'))
    return pd.DataFrame(rows, columns=['review', 'sentiment'])


def run_cells(ns, *numbers, **changes):
    with quiet(), mock.patch('nltk.download'):
        for i in numbers:
            source = ''.join(CELLS[i]['source'])
            for old, new in changes.items():
                source = source.replace(old, new)
            exec(source, ns)
    return ns


def notebook(df):
    """The notebook from the raw reviews to the three loaders and the functions."""
    with mock.patch.object(pd, 'read_csv', lambda path: df.copy()):
        return run_cells({}, 5, 7, 8, 10, 11, 13, 14, 16, 17, 19, 20, 24, 26, 28, 30, 34, 35)


class SameAsNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = reviews()
        cls.ns, cls.df = notebook(raw), train.prepare(raw, STOP_WORDS)
        cls.vocab = train.build_vocab(cls.df['words'])
        cls.parts = train.split(cls.df)

    def test_words_and_numbers(self):
        self.assertEqual(self.vocab, self.ns['vocab'])
        for ours, theirs in zip(self.parts, ('train', 'val', 'test')):
            rows = self.ns[theirs + '_dataset']
            self.assertEqual(ours.index.tolist(), self.ns[theirs + '_df'].index.tolist())
            for i, words in enumerate(ours['words']):
                self.assertEqual(to_ids(words, self.vocab), rows[i][0].tolist())
                self.assertEqual(ours['positive'].iloc[i], rows[i][1].item())

    def compare_training(self, epochs, evaluate=None):
        """Trains both from the same seed. `evaluate` replaces the check on validation data in both."""
        ns = dict(self.ns)
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder), mock.patch('torch.cuda.is_available', return_value=False):
            if evaluate:
                ns['evaluate'] = evaluate(lambda loss, accuracy: (loss, accuracy))
            torch.manual_seed(1)
            run_cells(ns, 32, 38, **{'num_epochs = 10': f'num_epochs = {epochs}'})
            theirs = torch.load('best_model.pt')
        plt = mock.MagicMock()      # matplotlib is only needed for the notebook
        with mock.patch.dict('sys.modules', {'matplotlib': mock.Mock(pyplot=plt), 'matplotlib.pyplot': plt}):
            run_cells(ns, 40)
        torch.manual_seed(1)
        model = LSTM(len(self.vocab))
        batches = train.loader(self.parts[0], self.vocab, shuffle=True), train.loader(self.parts[1], self.vocab)
        fake = mock.patch.object(train, 'evaluate', evaluate(lambda loss, accuracy: (loss, torch.tensor([accuracy])))) if evaluate else contextlib.nullcontext()
        with quiet(), fake:
            history, best = train.fit(model, *batches, epochs, 'cpu')
        for name, column in (('train_losses', 'train_loss'), ('val_losses', 'val_loss'), ('val_accuracies', 'val_acc')):
            np.testing.assert_allclose([row[column] for row in history], ns[name], atol=1e-5, err_msg=name)
        for name, weights in model.state_dict().items():
            np.testing.assert_allclose(weights, theirs[name], atol=1e-4, err_msg=name)
        # Three lines are drawn. Each has a point for every epoch that was trained, also when training stopped early.
        self.assertEqual([[len(values) for values in line.args] for line in plt.plot.call_args_list], [[len(history)] * 2] * 3)
        return history, best

    def test_training(self):
        self.compare_training(4)

    def test_early_stopping_and_best_epoch(self):
        def evaluate(answer):
            losses = iter([.6, .5, .55, .4, .45, .41, .42, .1])
            return lambda *_: answer(next(losses), .5)
        history, best = self.compare_training(10, evaluate)
        self.assertEqual((len(history), best['epoch']), (7, 4))


class SavedNumbers(unittest.TestCase):
    """results/ repeats what the notebook printed."""
    def test_numbers(self):
        rows = list(csv.DictReader((HERE / 'results/notebook.csv').read_text('utf-8').splitlines()))
        self.assertGreater(len(rows), 5)
        for row in rows:
            output = ''.join(''.join(o.get('text', '')) for o in CELLS[int(row['cell'])]['outputs'])
            self.assertIn(row['printed'], output)
            self.assertIn(row['value'], row['printed'])

    def test_epochs(self):
        printed = re.findall(r'Epoch (\d+)/10 — Train loss: ([\d.]+), Val loss: ([\d.]+), Val acc: ([\d.]+)', ''.join(CELLS[38]['outputs'][0]['text']))
        saved = list(csv.reader((HERE / 'results/notebook_epochs.csv').read_text('utf-8').splitlines()))
        self.assertEqual([tuple(row) for row in saved[1:]], printed)
        self.assertEqual(len(printed), 10)

    @unittest.skipUnless((HERE / 'data/imdb.zip').exists(), 'data/imdb.zip is not there')
    def test_real_dataset(self):
        df = train.prepare(train.read_reviews(HERE / 'data/imdb.zip'), STOP_WORDS)
        printed = ''.join(CELLS[22]['outputs'][0]['text']).split('count', 1)[1].split('Name:')[0].split()
        lengths = (df['words'].str.len() + 2).describe()
        self.assertEqual([f'{value:.6f}' for value in lengths], printed[::2])
        self.assertEqual(f'Vocab size: {len(train.build_vocab(df["words"]))}', CELLS[36]['outputs'][0]['text'][0].strip())


class WholeRun(unittest.TestCase):
    def run_train(self, df, *options):
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder), quiet() as output, \
                mock.patch.object(train, 'read_stop_words', return_value=STOP_WORDS):
            df.to_csv('reviews.csv', index=False)
            with mock.patch('sys.argv', ['train.py', '--data', 'reviews.csv', '--epochs', '2', '--device', 'cpu', *options]):
                train.main()
            return predict.load('out/model.pt'), pd.read_csv('out/runs.csv').iloc[0], pd.read_csv('out/epochs.csv'), output.getvalue()

    def test_test_reviews_change_nothing_but_the_score(self):
        df = reviews()
        train_rows, _, test_rows = (part.index.tolist() for part in train.split(df))
        other = df.copy()
        other.loc[test_rows, 'review'] = 'unseen unseen awful'
        other.loc[test_rows, 'sentiment'] = df.loc[train_rows, 'sentiment'].value_counts().index[-1]      # the rarer answer
        with mock.patch.object(train, 'linear_model', return_value=.123) as linear:
            (model, vocab, stop_words), result, epochs, printed = self.run_train(df)
        (model_2, vocab_2, _), result_2, epochs_2, printed_2 = self.run_train(other)
        self.assertEqual(vocab, vocab_2)
        self.assertEqual(stop_words, STOP_WORDS)
        for a, b in zip(model.state_dict().values(), model_2.state_dict().values()):
            self.assertTrue(torch.equal(a, b))
        pd.testing.assert_frame_equal(epochs, epochs_2)
        self.assertEqual(len(epochs), 2)
        self.assertIn('the same answer every time 0.0000', printed_2)
        self.assertNotEqual(result['test_loss'], result_2['test_loss'])
        self.assertFalse(model.training)      # or dropout makes every answer of predict.py different
        self.assertEqual([part.index.tolist() for part in linear.call_args.args], [train_rows, test_rows])
        self.assertIn('linear model on word counts 0.1230', printed)
        _, vocab_all, _ = self.run_train(other, '--vocab', 'all', '--seed', '7')[0]
        self.assertIn('unseen', vocab_all)
        self.assertEqual(torch.initial_seed(), 7)

    def test_linear_model(self):
        known = pd.DataFrame({'words': [['good', 'film']] * 7 + [['bad', 'film']] * 4 + [['bad', 'once']], 'positive': [1] * 7 + [0] * 5})
        other = pd.DataFrame({'words': [['good']] * 2 + [['bad']] * 2, 'positive': [0, 0, 1, 1]})
        self.assertEqual(train.linear_model(known, other), 0)      # learned from the first table only
        once = pd.DataFrame({'words': [['once']], 'positive': [1]})
        self.assertEqual(train.linear_model(known, once), 1)      # a word from a single review is ignored, or the answer would be 0

    def test_copies_and_long_reviews_are_counted(self):
        df = reviews()
        train_rows, _, test_rows = (part.index for part in train.split(df))
        df.loc[test_rows[:3], 'review'] = df.loc[train_rows[:3], 'review'].tolist()
        df.loc[train_rows[3:5], 'review'] = ['good ' * 254, 'good ' * 255]      # the first one fits into 256 positions
        cut = np.mean([len(words) > 254 for words in train.prepare(df, STOP_WORDS)['words']])
        answers = torch.arange(len(test_rows)) >= 3      # wrong on the three copies, right on the rest
        with mock.patch.object(train, 'evaluate', return_value=(.5, answers)):
            _, result, _, printed = self.run_train(df)
        self.assertIn(' 3 test reviews also occur', printed)
        self.assertIn(f'{cut:.1%} of reviews are longer', printed)
        self.assertEqual((result['test_acc'], result['test_acc_without_copies']), (.7, 1))


class Data(unittest.TestCase):
    def test_only_the_default_file_is_downloaded(self):
        df = reviews(5)
        save = lambda url, path: df.to_csv(path, index=False, compression={'method': 'zip', 'archive_name': 'IMDB_dataset.csv'})
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder), quiet(), \
                mock.patch('urllib.request.urlretrieve', side_effect=save) as download:
            with self.assertRaisesRegex(SystemExit, 'my.csv not found'):
                train.read_reviews('my.csv')
            self.assertEqual((list(Path().iterdir()), download.call_count), ([], 0))
            for _ in range(2):
                pd.testing.assert_frame_equal(train.read_reviews(), df)
            self.assertEqual(download.call_count, 1)


class Predict(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.vocab = train.build_vocab([['good', 'film']] * 2)
        self.model = LSTM(len(self.vocab)).eval(), self.vocab, STOP_WORDS

    def test_not_is_lost(self):
        """A limit of the notebook's word list that README names."""
        good, words = predict.predict('A good film.', *self.model)
        self.assertEqual((good, words), predict.predict('Not a good film.', *self.model))
        self.assertEqual(words, ['good', 'film'])

    def test_line_break_glues_words(self):
        """The same: README names it."""
        self.assertEqual(clean_text('Slow.<br /><br />Good film'), 'slowgood film')

    def test_nothing_known(self):
        for text in ('', 'It was not.', 'Чудовий фільм', '<br />'):
            self.assertIsNone(predict.predict(text, *self.model)[0])

    def test_answer_is_the_score_from_training(self):
        """The same number as evaluate() works with, for short and for cut reviews."""
        for text in ('good', 'good film ' * 300):
            probability, _ = predict.predict(text, *self.model)
            df = train.prepare(pd.DataFrame({'review': [text], 'sentiment': ['positive']}), STOP_WORDS)
            loss, right = train.evaluate(self.model[0], train.loader(df, self.vocab), torch.nn.BCEWithLogitsLoss(), 'cpu')
            self.assertAlmostEqual(-np.log(probability), loss, places=5)
            self.assertEqual(right.tolist(), [probability > 0.5])

    def test_command(self):
        torch.nn.init.zeros_(self.model[0].fc.weight)
        for bias, answer in ((.2, 'positive, probability of positive 0.5498'), (-.2, 'negative, probability of positive 0.4502')):
            torch.nn.init.constant_(self.model[0].fc.bias, bias)
            with quiet() as output, mock.patch.object(predict, 'load', return_value=self.model), \
                    mock.patch('sys.argv', ['predict.py', 'A <b>good</b> film, really', 'It was not.']):
                predict.main()
            lines = output.getvalue().splitlines()
            self.assertEqual(lines[0], 'A <b>good</b> film, really')
            self.assertIn(answer, lines[1])
            self.assertEqual(lines[2].strip(), 'words it read: good film')
            self.assertIn('no answer', lines[4])

    def test_length(self):
        for n in (0, 1, 254, 255, 5000):
            self.assertEqual(len(to_ids(['good'] * n, self.vocab)), MAX_LEN)


if __name__ == '__main__':
    unittest.main()
