<p>
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/header.webp">
  <img src="assets/header-motion.webp" alt="IMDB Sentiment: two faces looking at each other, one blue and one orange, drawn with the project's own code" width="100%">
</picture>
</p>

Reads a film review in English and says whether it is positive or negative, sentence by sentence, and marks the words that moved the answer. The models were trained here on 40,000 IMDB reviews and run in your browser, without a server.

**[Open the live demo](https://latkoartem.github.io/Sentiment-Analysis-Model/)**, in English or Ukrainian.

<img src="assets/screens/review.webp" alt="The answer of the page to a review of seven sentences: Positive, 95% sure. Below it every sentence with a sign, its share of positive and the words that moved it underlined, then a table of the sentences that mattered most for the whole answer" width="100%">

| **94.5%** | **76.8%** | **68 MB** |
|---|---|---|
| of 4,930 test reviews judged right. The first network of this project gets 85.8%, always saying "positive" gets 51.0% | of 112 phrases with a negation judged right. The first network gets 46.1%, guessing gets 50% | to download once. Until it arrives a linear model of 0.3 MB answers, 92.3% right |

> [!NOTE]
> This is a study project. The models know film reviews and nothing else, and irony still fools them.

<img src="assets/divider.webp" alt="" width="100%">

## What you can do with it

- Paste a review or choose an example. The answer, a mark for every sentence and the coloured words follow at once from a small linear model, then from DistilBERT when it has loaded (68 MB, kept by the browser).
- Point at a word, tap it or reach it with the keyboard to see what the sentence would be without it.
- Compare pairs such as "A good film." and "Not a good film." DistilBERT tells these two apart. With "Two hours without a single dull moment" it still fails.
- Open "Compare models" to see how four models answered the same text and all 112 phrases of the negation test.

<img src="assets/screens/not.webp" alt="The answer to Not a good film: Negative, 94% sure. A table shows that without the word Not the sentence would be 83% positive" width="100%">

The text you paste stays in the browser. The models know only English and only film reviews. To a text in another alphabet the page gives no answer, and when a text does not look like English it says that the answer may mean nothing. Two or three words are often too few to tell, so there it speaks up only at a clear sign of another language, and a short foreign phrase can slip through. Now and then an English sentence of rare words gets the warning too: 41 of the 62,116 sentences in the 5,000 validation reviews did.

## Four models on the same test

The 5,000 reviews and the 112 phrases were [chosen](results/README.md#the-test-fixed-before-any-training) and [committed](https://github.com/LatkoArtem/Sentiment-Analysis-Model/commit/b801a58108735e20ec1a2d08f644a7917db85dc4) before any new model was trained. The phrases come in pairs with almost the same words and opposite answers, so a model that only collects good and bad words gets about half of them.

| Model | Reviews judged right | Phrases judged right | Both of a pair | Size |
|---|---|---|---|---|
| First network, "not" removed, 3 runs | 85.8% (84.9 to 86.6) | 46.1% (41 to 51) | 6.5% | 40 MB |
| Linear, words and pairs of words | 92.3% (91.6 to 93.1) | 56.3% (47 to 65) | 28.6% | 0.3 MB |
| New network from nothing, "not" kept, 3 runs | 92.1% (91.4 to 92.8) | 54.2% (47 to 62) | 22.6% | 17 MB |
| **DistilBERT, in the browser** | **94.5%** (93.9 to 95.2) | **76.8%** (69 to 85) | **60.7%** | 68 MB |

In brackets are 95% intervals. 70 of the 5,000 reviews repeat a training review and are not counted here. Several runs are averaged.

**What keeping "not" gave.** Less than I had hoped. In the linear model, where nothing else changes, it moved the reviews from 92.1 to 92.4% of all 5,000 and the phrases from 49 to 56%. It learned the plain "not good": 17 of 20 such phrases. On everything harder it stayed at a coin toss, 46 of 92, and so did the new network. A review gives its opinion away in many other words, so the training rarely punishes a missed negation: this is my guess, not a measurement. DistilBERT had read a lot of English before it saw a review and gets 67 of those 92. The trials are in [results/README.md](results/README.md#what-keeping-not-gave).

**Where DistilBERT is still wrong.** It gets 6 of 12 phrases with two negations, such as "There isn't a scene that doesn't work", and 11 of 20 where something was expected and something else came. I also read its 20 most confident mistakes on reviews: four are irony, and in eight the answer in the dataset contradicts the text. [All 20 in a table](results/README.md#where-distilbert-is-wrong).

**The 76.8% may be a little too high.** DistilBERT was trained twice. I planned the second training after I had seen how the first one did on these phrases (72.3%), so for the version in the page they are no longer a test it had no part in. It also did not meet one rule I had set for it beforehand. [Why I took it all the same](results/README.md#distilbert-twice). The 5,000 reviews were not used for this choice.

## How it works

```mermaid
flowchart LR
  A["Review"]:::warm --> B["Pieces of words, negations kept"]:::soft --> C["DistilBERT, 8 bits"]:::soft --> D["How sure it is"]:::cool
  C --> E["Again without each word"]:::soft --> D ~~~ F[" "]:::gap ~~~ G[" "]:::gap
  classDef warm fill:#0C0F18,stroke:#FF4A1C,color:#F4F6FF
  classDef soft fill:#0C0F18,stroke:#FFB35C,color:#F4F6FF
  classDef cool fill:#0C0F18,stroke:#2F6BFF,color:#F4F6FF
  classDef gap fill:none,stroke:none
```

- **DistilBERT** is a small language model that had read books and Wikipedia before. [train_new.py](train_new.py) trained all of its 67 million parameters further on the reviews and on single sentences from them, twice through. A review longer than 512 pieces of words keeps its first quarter and its end.
- **The colours are measured, not guessed.** The page takes a word out, reads its sentence again and compares the two answers. This is called occlusion. For the linear model the colour is the exact weight of the word.
- **How sure it is.** One number, chosen on 5,000 validation reviews, brings the percentages closer to how often the model is right. Answers it calls at least 95% sure are right in 98.7% of the test reviews. Doubtful answers still look surer than they are: below 95% it says 85% on average and is right in 74%.
- **The same answers everywhere.** [demo/models.js](demo/models.js) prepares the text and runs the linear model without libraries. Tests compare it with Python word by word, and the 8-bit file with PyTorch.

## The original network

The project began as a [notebook](SentimentClassificationModel.ipynb) that I ran on Kaggle: an LSTM with attention, **87.4%** of 5,000 test reviews judged right. `train.py` and `predict.py` repeat it with one command and stay as they were. It removes "not" before it reads, so it gave "A good film." and "Not a good film." the same 72%. The accuracy by epoch, nine more runs and the differences between the notebook and the script are in [results/README.md](results/README.md#the-original-network).

## Run it

The page needs no build. The first command fetches the model and the runtime (83 MB):

```bash
git clone https://github.com/LatkoArtem/Sentiment-Analysis-Model
cd Sentiment-Analysis-Model
python demo_files.py
python -m http.server 4185 --directory demo      # http://localhost:4185
```

To train the models, use Python 3.12. The reviews download without an account:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1 in PowerShell, source .venv/Scripts/activate in Git Bash
pip install -r requirements.txt -r requirements-new.txt
python linear.py                                  # the linear model, writes demo/linear.json, about a minute
python train_new.py network                       # the new network
python train_new.py distilbert --short            # DistilBERT, half an hour on an RTX 3050 laptop GPU
python export.py out/distilbert-short-0 --check   # the 8-bit file for the page and its score
python evaluation.py                              # adds the new answers to the saved ones and counts the tables again
```

On Windows this installs PyTorch without GPU support. For an NVIDIA GPU, first run `pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126`. A training that was interrupted goes on from its last save with the same command.

The original network: `python train.py`, then `python predict.py "A good film."` All its options are in `python train.py --help`.

In a fresh clone `python evaluation.py` counts the table above from the saved answers, without any training.

The tests use made-up reviews and the saved answers. They need Node for the JavaScript part:

```bash
python -m unittest -v
```

## What it does not do yet

- Irony often fools it. A review that thanks the director for a masterpiece best watched on fast forward counts as praise.
- The mark of a single sentence is less certain than the answer for the whole text. In training a sentence got the answer of its whole review, and there is no test for sentences inside reviews.
- The phrase test is small and written by one person. Its interval is about 16 points wide.
- DistilBERT was trained once in its final form, so how much another seed would change is unknown.
- The page was checked in desktop Chrome, also at phone width. On a real phone the time of an answer has not been measured.

## License

[MIT](LICENSE) for the code. DistilBERT is [distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased) by Hugging Face, [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The reviews are from the [IMDB dataset on Kaggle](https://www.kaggle.com/datasets/bhavikjikadara/imdb-dataset-sentiment-analysis), published by Bhavik Jikadara, and belong to their authors: the repository holds only their row numbers and hashes. The Noto Sans font is under the [SIL Open Font License](demo/fonts/LICENSE).
