"""python -m unittest -v test_demo        The page: its JavaScript against Python, and the files that are shipped. Needs Node."""
import contextlib
import io
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import evaluation
import linear

HERE = Path(__file__).parent
NODE = """
import fs from 'node:fs'
import { LinearModel, WordPiece, foreign, linearWords, sentences } from './demo/models.js'
let text = ''
for await (const part of process.stdin) text += part
const { texts, vocab } = JSON.parse(text)
const m = new LinearModel(JSON.parse(fs.readFileSync('demo/linear.json', 'utf8')))
const w = vocab && new WordPiece(fs.readFileSync(vocab, 'utf8'))
console.log(JSON.stringify(texts.map(text => ({ ...m.read(text), bias: m.bias, split: linearWords(text).map(x => x.word),
  foreign: foreign(text, m.vocabulary), sentences: sentences(text).map(s => text.slice(s.start, s.end)), ids: w && w.input(text).ids }))))
"""
HARD = ["I didn't like it, it’s NOT good", 'One<br /><br />two. Café naïve İstanbul façade', 'No. 1 of 10: 8/10!!! (really?) "yes"…', 'a\tb\nc\r\nd', '',
        '   ', 'не добре, але good', 'x' * 120 + ' end', 'emoji 🎬 and 電影 film', "rock'n'roll 'quoted' don't-stop o'clock", 'It was ﬁne ½ price\u200b zero', 'not not not not bad']


def javascript(texts, vocab=None):
    run = subprocess.run(['node', '--input-type=module', '-e', NODE], input=json.dumps({'texts': texts, 'vocab': vocab}), capture_output=True, text=True, encoding='utf-8', cwd=HERE)
    assert run.returncode == 0, f'node exited with {run.returncode}: {run.stderr}'
    return json.loads(run.stdout)


def texts():
    return HARD + evaluation.phrases()['text'].tolist() + [e['text'] for e in evaluation.examples()]


class LinearInTheBrowser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texts, cls.model = texts(), linear.Linear()
        cls.got = javascript(cls.texts)

    def test_same_words_and_same_answers(self):
        for text, got in zip(self.texts, self.got):
            self.assertEqual(got['split'], linear.words_of(text), text)
            self.assertAlmostEqual(got['logit'], self.model.logit(text), places=9, msg=text)

    def test_shares_of_the_words_add_up(self):
        for text, got in zip(self.texts, self.got):
            self.assertAlmostEqual(got['bias'] + sum(w['effect'] for w in got['words']), got['logit'], places=9, msg=text)

    def test_words_are_marked_at_their_place(self):
        for text, got in zip(self.texts, self.got):
            for w in got['words']:
                if text.isascii():      # places are counted in UTF-16 in JavaScript, an emoji takes two
                    self.assertEqual(text[w['start']:w['end']].lower(), w['word'])

    def test_not_is_kept(self):
        good, bad = javascript(['I would recommend it.', 'I would not recommend it.'])
        self.assertGreater(good['logit'], bad['logit'] + 1)


class Sentences(unittest.TestCase):
    def test_places(self):
        cases = {'One. Two! Three?': ['One.', 'Two!', 'Three?'], 'It cost $3.50 to see. Fine.': ['It cost $3.50 to see.', 'Fine.'], 'Mr. Smith is in it. He is good.': ['Mr. Smith is in it.', 'He is good.'],
                 'He said "Go." She went.': ['He said "Go."', 'She went.'], 'first line\nsecond line': ['first line', 'second line'], 'Is it good? No. Skip it.': ['Is it good?', 'No.', 'Skip it.'],
                 'Wait... what is this': ['Wait... what is this'], '...': [],
                 # typed in a hurry
                 'the plot is bad. the acting is worse. i hated it.': ['the plot is bad.', 'the acting is worse.', 'i hated it.'],
                 'i loved it! go see it. really good': ['i loved it!', 'go see it.', 'really good'], 'Great start.Terrible ending.': ['Great start.', 'Terrible ending.'],
                 # stops that end nothing
                 'Good songs, jokes, etc. but dull.': ['Good songs, jokes, etc. but dull.'], 'e.g. the one vs. the other, at 9 p.m. or so': ['e.g. the one vs. the other, at 9 p.m. or so'],
                 'Airplane! is funny. "Why?" she asks.': ['Airplane! is funny.', '"Why?" she asks.'], 'See imdb.com for more. "Mr. Deeds" too.': ['See imdb.com for more.', '"Mr. Deeds" too.'],
                 "It can't. He won't.": ["It can't.", "He won't."],
                 # no space after the stop
                 'great movie!great cast!': ['great movie!', 'great cast!'], 'bad film?yes.': ['bad film?', 'yes.'], 'Best film of 2019.It was great.': ['Best film of 2019.', 'It was great.'],
                 'so dull.i fell asleep.': ['so dull.', 'i fell asleep.'], '10/10!!would watch again': ['10/10!!', 'would watch again'],
                 'This is cr!p, P!nk don?t care.': ['This is cr!p, P!nk don?t care.'], 'Mrs.Doubtfire and Airplane!is funny': ['Mrs.Doubtfire and Airplane!is funny'],
                 'It took 3.5 hours, see www.imdb.com or youtube.com/watch?v=ab.': ['It took 3.5 hours, see www.imdb.com or youtube.com/watch?v=ab.'],
                 '1. The plot is thin. 2.The cast is fine.': ['1. The plot is thin.', '2.The cast is fine.']}
        for (text, expected), got in zip(cases.items(), javascript(list(cases))):
            self.assertEqual(got['sentences'], expected, text)

    def test_nothing_is_lost(self):
        for e, got in zip(evaluation.examples(), javascript([e['text'] for e in evaluation.examples()])):
            self.assertEqual(' '.join(got['sentences']), e['text'])


class Language(unittest.TestCase):
    """The page warns when a text is not in English. The neutral sentences use few words the linear model knows."""
    def test_english_and_other_languages(self):
        english = ['The blender broke after two days and the shop refused a refund.', 'He walks into a bar and orders a drink before the credits roll.', 'Boring.', "It's ok", 'Amélie is a café film',
                   # short, in words the linear model does not know, or with a foreign title
                   'Instant classic', 'Overhyped garbage', 'Loved Pacino.', 'Meh, overrated', 'Tom Hanks. Brilliant!', 'Total snoozefest', 'Pure cliché', 'An enjoyably warped treat.',
                   'Legally blonde was an excellent film.', 'Das Boot rocks', 'La Dolce Vita aged beautifully']
        other = ['Una película maravillosa', 'Ce film est magnifique. Les acteurs sont formidables.', 'Ein wunderbarer Film', 'Świetny film, polecam', 'Nicht gut', "C'était génial", 'Filmul este foarte bun', 'Цей фільм мені дуже сподобався', 'Фільм Inception чудовий']
        for text, got in zip(english + other, javascript(english + other)):
            self.assertEqual(got['foreign'], text in other, text)
        ours = evaluation.phrases()['text'].tolist() + [e['text'] for e in evaluation.examples()]
        self.assertEqual([text for text, got in zip(ours, javascript(ours)) if got['foreign']], [])


class PiecesOfWords(unittest.TestCase):
    """The tokenizer of demo/models.js against the library, on the vocabulary of DistilBERT."""
    def test_same_numbers(self):
        try:
            from huggingface_hub import hf_hub_download
            from train_new import BASE, REVISION, encode, tokenizer
            vocab = hf_hub_download(BASE, 'vocab.txt', revision=REVISION)
        except Exception as error:      # no network: the rest of the page can still be tested
            self.skipTest(f'the vocabulary is not here: {error}')
        long = ' '.join(['The film goes on and on, unbelievably so.'] * 90)
        some = texts() + [long]
        for text, ours, theirs in zip(some, javascript(some, vocab), encode(some, tokenizer())):
            self.assertEqual(ours['ids'], theirs.tolist(), text[:80])
        self.assertEqual(len(ours['ids']), 512)


class Export(unittest.TestCase):
    """export.py on a DistilBERT of the same shape but tiny and untrained: the file must answer like PyTorch."""
    def test_onnx_answers_like_torch(self):
        import torch
        from transformers import DistilBertConfig
        import export
        from train_new import CLS, DistilBert, SEP, logits_of
        torch.manual_seed(3)
        model = DistilBert(DistilBertConfig(vocab_size=30522, dim=64, n_layers=2, n_heads=2, hidden_dim=128, num_labels=1)).eval()
        rng = np.random.default_rng(0)
        items = [np.array([CLS, *rng.integers(1000, 3000, n), SEP]) for n in (1, 5, 5, 40, 130)]      # short and long
        expected = logits_of(model, items, 'cpu')
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            for int8, off in ((False, 1e-4), (True, .05)):
                path = Path(folder) / f'{int8}.onnx'
                export.to_onnx(model, path, int8)
                onnx = export.Onnx.__new__(export.Onnx)
                import onnxruntime
                onnx.session = onnxruntime.InferenceSession(str(path), providers=['CPUExecutionProvider'])
                np.testing.assert_allclose(onnx.read(items), expected, atol=off, err_msg=f'int8 {int8}')
                del onnx
            import onnx
            left = [t.name for t in onnx.load(path).graph.initializer if t.data_type == onnx.TensorProto.FLOAT and np.prod(t.dims) > 1000]
            self.assertEqual(left, [], 'tables of weights still in 32 bits')


class ShippedModel(unittest.TestCase):
    """The file from the release, run by Node with the runtime of the page, against the answers recorded in Python."""
    @unittest.skipUnless((HERE / 'demo/model/distilbert-int8.onnx').exists(), 'python demo_files.py fetches the model when the release is there')
    def test_same_answers_as_recorded(self):
        run = subprocess.run(['node', '--input-type=module', '-e', """
          import fs from 'node:fs'
          import { pathToFileURL } from 'node:url'
          import * as ort from './demo/vendor/ort.wasm.min.js'
          import { WordPiece, positive } from './demo/models.js'
          ort.env.wasm.numThreads = 1
          const vendor = name => new URL(`./demo/vendor/ort-wasm-simd-threaded.${name}`, pathToFileURL(process.cwd() + '/')).href
          ort.env.wasm.wasmPaths = { mjs: vendor('js'), wasm: vendor('wasm') }
          const { temperature } = JSON.parse(fs.readFileSync('demo/model/distilbert.json', 'utf8'))
          const pieces = new WordPiece(fs.readFileSync('demo/model/vocab.txt', 'utf8'))
          const session = await ort.InferenceSession.create(new Uint8Array(fs.readFileSync('demo/model/distilbert-int8.onnx')))
          const out = []
          for (const { text } of JSON.parse(fs.readFileSync('demo/compare.json', 'utf8')).phrases) out.push((await positive(ort, session, [pieces.input(text)], temperature))[0])
          console.log(JSON.stringify(out))"""], capture_output=True, text=True, encoding='utf-8', cwd=HERE)
        self.assertEqual(run.returncode, 0, run.stderr[-500:])
        # The two engines round a few numbers in another way, and on some phrases that moves the answer by a few points.
        off = np.abs(np.array(json.loads(run.stdout)) - pd.read_csv(evaluation.RESULTS / 'phrases.csv')['distilbert-int8'])
        self.assertLess(off.median(), .01)
        self.assertLess(off.max(), .1)


class Results(unittest.TestCase):
    """The numbers of the page and the tables are worked out from the saved answers, so nobody can type them in."""
    def test_test_was_not_changed(self):
        neg, dev, test = evaluation.phrases(), evaluation.phrases('_dev'), pd.read_csv(evaluation.LIST)
        self.assertEqual((len(test), test['sha1'].nunique() > 4980, int(test['copy'].sum())), (5000, True, 70))
        self.assertTrue((neg.groupby('pair')['positive'].agg(['sum', 'size']) == [1, 2]).all().all())
        self.assertFalse(set(neg['text']) & set(dev['text']))

    def test_metrics_follow_from_the_answers(self):
        table = pd.read_csv(evaluation.RESULTS / 'metrics.csv').set_index('model')
        on_reviews, on_phrases = (pd.read_csv(evaluation.RESULTS / f'{part}.csv') for part in ('reviews', 'phrases'))
        for name, row in table.iterrows():
            runs = [name] if name in on_reviews else [c for c in on_reviews if re.fullmatch(re.escape(name.removesuffix(', average')) + r'-\d+', c)]
            got = evaluation.score(on_reviews[runs], on_phrases[runs])
            np.testing.assert_allclose([got[k] for k in table], row, atol=1e-6, err_msg=name)

    def test_evaluation_keeps_the_saved_answers(self):
        """A clone has no out/answers/, or only those of one new training. The tables must come out whole all the same."""
        def files():
            return {f.as_posix(): f.read_text('utf-8') for f in [*Path('results/compare').glob('*.csv'), Path('demo/compare.json')]}
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder), contextlib.redirect_stdout(io.StringIO()), mock.patch('sys.argv', ['evaluation.py']):
            for part in 'eval', 'results/compare':
                shutil.copytree(HERE / part, part)
            Path('demo').mkdir()
            for name in 'compare.json', 'examples.json', 'linear.json':
                shutil.copy(HERE / 'demo' / name, 'demo')
            saved = files()
            evaluation.main()
            self.assertEqual(files(), saved)

            save = lambda part, p: np.savetxt(f'out/answers/linear.{part}.txt', p, fmt='%.5f')
            Path('out/answers').mkdir(parents=True)
            for part in 'reviews', 'phrases', 'examples':
                save(part, 1 - pd.read_csv(f'results/compare/{part}.csv')['linear'])
            evaluation.main()
            models = json.loads(Path('demo/compare.json').read_text('utf-8'))['models']
            self.assertEqual(list(models), ['first', 'linear', 'network', 'distilbert'])
            self.assertLess(models['linear']['reviews'], .1)
            self.assertEqual(models['distilbert'], json.loads(saved['demo/compare.json'])['models']['distilbert'])

            save('phrases', [.5] * 111)      # something is wrong with the new answers: nothing is written
            now = files()
            with self.assertRaises(ValueError):
                evaluation.main()
            self.assertEqual(files(), now)

    def test_described_mistakes_are_the_most_confident_ones(self):
        test, p = pd.read_csv(evaluation.LIST), pd.read_csv(evaluation.RESULTS / 'reviews.csv')['distilbert-int8']
        wrong = test[((p > .5) != test['positive']) & (test['copy'] == 0)].assign(sure=np.maximum(p, 1 - p)).nlargest(20, 'sure')
        described = pd.read_csv(evaluation.RESULTS / 'mistakes.csv')
        self.assertEqual(described['row'].tolist(), wrong['row'].tolist())
        self.assertEqual(described['label'].tolist(), wrong['positive'].map({1: 'positive', 0: 'negative'}).tolist())

    def test_page_shows_them(self):
        page = json.loads((HERE / 'demo/compare.json').read_text('utf-8'))
        table = pd.read_csv(evaluation.RESULTS / 'metrics.csv').set_index('model')
        for key, name in {'first': 'first, average', 'linear': 'linear', 'network': 'network, average', 'distilbert': 'distilbert-int8'}.items():
            shown = page['models'][key]
            np.testing.assert_allclose([shown['reviews'], shown['phrases'], shown['pairs']], table.loc[name, ['reviews_without_copies', 'phrases', 'pairs']].astype(float), atol=1e-6)
        self.assertEqual([p['text'] for p in page['phrases']], evaluation.phrases()['text'].tolist())

    def test_both_languages_say_the_same_things(self):
        run = subprocess.run(['node', '--input-type=module', '-e', """import { TEXT } from './demo/text.js'
          const shape = x => typeof x === 'object' ? Object.fromEntries(Object.entries(x).map(([k, v]) => [k, shape(v)])) : typeof x
          console.log(JSON.stringify([shape(TEXT.en), shape(TEXT.uk)]))"""], capture_output=True, text=True, encoding='utf-8', cwd=HERE)
        en, uk = json.loads(run.stdout)
        self.assertEqual(en, uk)


if __name__ == '__main__':
    unittest.main()
