<p>
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/header.webp">
  <img src="assets/header-motion.webp" alt="IMDB Sentiment: two faces looking at each other, one blue and one orange, drawn with the project's own code" width="100%">
</picture>
</p>

Reads a film review in English and says whether it is positive or negative. It is a small neural network, an LSTM with attention, written in PyTorch and trained on 40,000 IMDB reviews. You can train it yourself and try it on your own text.

I wrote it as a [notebook](SentimentClassificationModel.ipynb) and ran it on Kaggle. The scripts `train.py` and `predict.py` repeat that notebook, so that you can train the network with one command and compare it with a simpler model.

| **87.4%** | **83.3 to 87.1%** | **90.1%** |
|---|---|---|
| of 5,000 other reviews judged right by the network in the notebook, guessing gives about 50% | the same network trained by `train.py`, three runs with different random seeds | a simple linear model on the same 5,000 reviews |

The first number is printed in the notebook, and [results/notebook.csv](results/notebook.csv) lists it with its cell. The other two come from `train.py`, and you can repeat them: [results/runs.csv](results/runs.csv) and [results/run.txt](results/run.txt).

**A simple linear model does better than this network.** It counts the words that occur in at least two training reviews, gives rare words more weight and fits a logistic regression. Nothing was tuned. None of the runs here reached its 90.1%.

<img src="assets/divider.webp" alt="" width="100%">

## What it answers

```text
$ python predict.py "I expected a masterpiece and got two hours of nothing." \
    "A good film." "Not a good film."

I expected a masterpiece and got two hours of nothing.
  negative, probability of positive 0.0778
  words it read: expected masterpiece got two hours nothing
A good film.
  positive, probability of positive 0.7224
  words it read: good film
Not a good film.
  positive, probability of positive 0.7224
  words it read: good film
```

These sentences are made up, the model is the one `python train.py` gives. Output: [results/predict.txt](results/predict.txt).

The last answer is wrong. The word "not" is removed before the network sees the text, so both sentences look the same to it. This part is kept as it was in the notebook.

## How it works

```mermaid
flowchart LR
  A["Review"]:::warm --> B["Words"]:::soft --> C["256 numbers"]:::soft --> D["LSTM and attention"]:::soft --> E["Probability"]:::cool ~~~ F[" "]:::gap ~~~ G[" "]:::gap
  classDef warm fill:#0C0F18,stroke:#FF4A1C,color:#F4F6FF
  classDef soft fill:#0C0F18,stroke:#FFB35C,color:#F4F6FF
  classDef cool fill:#0C0F18,stroke:#2F6BFF,color:#F4F6FF
  classDef gap fill:none,stroke:none
```

1. **Words.** The text becomes lower case. Tags, punctuation and common words such as "the" are removed.
2. **Numbers.** Every word that occurs at least twice in the training reviews has a number: 73,778 words and four special tokens for padding, an unknown word, the start and the end. A review is cut or padded to 256 numbers.
3. **LSTM.** This network reads the words in order and keeps a memory of what it has read. Here it has two layers and reads in both directions.
4. **Attention.** It gives every position a weight and adds the positions up, so the answer is built from the whole text and not only from its end.
5. **Probability.** One last layer turns the sum into the probability that the review is positive.

The network has 9,651,457 parameters. 98% of them are the vectors of single words.

## Accuracy was still rising after ten epochs

<img src="assets/val-accuracy.webp" alt="Validation accuracy by epoch in the notebook: 80.5, 82.6, 84.4, 85.6, 86.2, 86.6, 87.3 and 87.4 per cent for epochs 3 to 10" width="100%">

The run in the notebook, accuracy on 5,000 validation reviews, %, epochs 3 to 10. An epoch is one pass over the training reviews. The first two gave 71.3 and 77.3. Source: [results/notebook_epochs.csv](results/notebook_epochs.csv), printed by cell In [22].

The notebook trains for ten epochs at most. `train.py --epochs 30` goes on until validation loss has not improved for three epochs. With two seeds of three this helped: accuracy on the test reviews rose from 87.1 to 88.1% and from 86.7 to 89.3%. With the third, training stops at epoch 8 either way.

## Results

Accuracy on the same 5,000 test reviews. In brackets is the epoch with the lowest validation loss: its weights are the ones tested.

| | Seed 42 | Seed 1 | Seed 2 |
|---|---|---|---|
| `train.py`, up to 10 epochs | 83.3% (epoch 5) | 87.1% (epoch 10) | 86.7% (epoch 10) |
| the same with `--vocab all` | 86.4% (epoch 9) | 86.4% (epoch 10) | 86.8% (epoch 10) |
| `train.py --epochs 30` | 83.3% (epoch 5) | 88.1% (epoch 15) | 89.3% (epoch 19) |

For comparison: 87.4% in the notebook (epoch 10), 90.1% for the simple linear model, 49.2% for the same answer every time. All nine runs: [results/runs.csv](results/runs.csv).

- **The seed matters a lot.** It sets the first weights and the order of the reviews. With the default seed, 42, validation loss stops improving after epoch 5 and the training ends early. The result stays here as it is: to pick a seed by its test score would be cheating.
- **Vocabulary.** The notebook builds it from all 50,000 reviews, the test ones included. No answers leak this way, only the fact that a word exists. On average the second row is 0.8 points higher than the first. All of that comes from seed 42: with seed 1 it is 0.7 points lower, with seed 2 it is 0.1 higher. Three runs are too few to say whether the vocabulary is the reason.
- **Repeated reviews.** 61 test reviews also occur in training, because the dataset has repeats. Without them the accuracy changes by at most 0.14 points.
- **Test reviews are not used to choose anything.** 40,000 reviews train the network, 5,000 validation reviews choose the epoch and lower the learning rate, and 5,000 are scored once at the end of a run.

## Run it

Python 3.12, no account needed.

```bash
git clone https://github.com/LatkoArtem/Sentiment-Analysis-Model
cd Sentiment-Analysis-Model
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py
python predict.py "I expected a masterpiece and got two hours of nothing."
```

In Git Bash on Windows the fourth line is `source .venv/Scripts/activate`. If PowerShell answers that running scripts is disabled, use cmd.

`train.py` downloads the reviews (26 MB) into `data/`, trains the network and writes it to `out/model.pt`, about 40 MB. It is not in this repository. With an RTX 3050 laptop GPU the training took 5 minutes ([output](results/run.txt)). A CPU is much slower: one epoch took 31 minutes on a busy laptop ([output](results/cpu.txt)). To try it without a GPU, add `--epochs 1`, but such a model is right only about two times out of three.

On Windows the command above installs PyTorch without GPU support. To use an NVIDIA GPU, run this right before `pip install -r requirements.txt`:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
```

Other runs from the table: `python train.py --vocab all`, `--seed 1`, `--epochs 30`. All options: `python train.py --help`. The same command on the same computer gave the same numbers every time. On a CPU they differ a little from the GPU ones.

**Data.** The [IMDB dataset on Kaggle](https://www.kaggle.com/datasets/bhavikjikadara/imdb-dataset-sentiment-analysis), published by Bhavik Jikadara, the same file the notebook used. If the download fails, save `IMDB_dataset.csv` from that page and add `--data IMDB_dataset.csv`.

**The notebook** needs two more packages and the reviews next to it. After `train.py` has downloaded them:

```bash
pip install notebook matplotlib
python -c "import shutil; shutil.unpack_archive('data/imdb.zip')"
jupyter notebook SentimentClassificationModel.ipynb
```

The notebook sets no seed, so your numbers will differ from the saved ones, and training may stop before the tenth epoch. The cell that draws the plots failed in that case. One line of it was corrected after the run on Kaggle, the saved outputs are from that run.

Tests use made-up reviews. They run the notebook's own cells next to the scripts and check that both give the same words, the same split, and the same weights after training:

```bash
python -m unittest -v
```

## How the scripts differ from the notebook

The text preparation, the network and the training settings are the same. On the real dataset the scripts get the same review lengths and the same vocabulary size, 83,171, as the notebook printed. Three things are different:

- The vocabulary comes from the training reviews only. `--vocab all` brings back the notebook's way.
- The best epoch is tested. The notebook tests the last one, which in its run was also the best.
- The seed is fixed. The notebook does not set one, so its 87.4% cannot be repeated exactly.

## What it does not do yet

- **It does not understand "not".** "Not", "no" and "nor" are on the list of common words that are removed.
- **It glues some words together.** A line break in a review is deleted and not replaced with a space, so `slow.<br /><br />Good` becomes one word, `slowgood`.
- **It drops the end of long reviews.** 8.4% of the reviews are longer than 256 positions.
- **Padding is not hidden.** The LSTM and the attention also read the empty positions after a short review. What the attention looks at has not been checked.
- **It knows only film reviews in English.** If it knows none of the words, it gives no answer. How well it works on other texts has not been measured.
- **It cannot be compared with published results.** The dataset has a standard split of 25,000 and 25,000 reviews. This project makes its own, 80/10/10, as the notebook did.

## License

[MIT](LICENSE) for the code. The reviews belong to their authors.
