# Results in detail

The short version is in the [main README](../README.md). This page keeps the comparison of the four models and the original run of the project.

## The test, fixed before any training

- **5,000 reviews.** The same ones the first version of the project was tested on. [eval/test_reviews.csv](../eval/test_reviews.csv) holds their row numbers in the dataset, a hash of the text and the answer. 70 of them repeat a training review, 61 word for word and 9 with small edits. The main number leaves those 70 out.
- **112 phrases with a negation.** [eval/negation.csv](../eval/negation.csv): 56 pairs written for this project, such as "Two hours without a single dull moment" and "Two hours without a single laugh". The two phrases of a pair share most words and have opposite answers, so a model that only collects good and bad words gets about half of them. Seven kinds, from a plain "not good" to a negation that turns nothing around.
- **44 other phrases**, [eval/negation_dev.csv](../eval/negation_dev.csv), for looking at during the work.

The files were [committed on 30 December, 21:08 UTC](https://github.com/LatkoArtem/Sentiment-Analysis-Model/commit/b801a58108735e20ec1a2d08f644a7917db85dc4), before the first new model was trained. The main branch holds the whole comparison as one commit, the steps are in [pull request 2](https://github.com/LatkoArtem/Sentiment-Analysis-Model/pull/2/commits). The interval is the middle 95% of 10,000 resamples; phrases are drawn in pairs. It shows how much the result depends on which reviews and phrases were asked. Every answer of every model is in [compare/reviews.csv](compare/reviews.csv) and [compare/phrases.csv](compare/phrases.csv), and `python evaluation.py` counts the tables and the numbers of the page from them. After a new training it first adds the answers of that model.

## Four models

| | 4,930 reviews | 112 phrases | Both of a pair |
|---|---|---|---|
| First network, average of 3 runs | 85.8% (84.9 to 86.6) | 46.1% (41 to 51) | 6.5% |
| Linear model | 92.3% (91.6 to 93.1) | 56.3% (47 to 65) | 28.6% |
| New network, average of 3 runs | 92.1% (91.4 to 92.8) | 54.2% (47 to 62) | 22.6% |
| DistilBERT, whole reviews only | 94.2% (93.6 to 94.9) | 72.3% (64 to 79) | 50.0% |
| DistilBERT, also single sentences | 94.5% (93.8 to 95.1) | 78.6% (71 to 86) | 62.5% |
| **The same in 8 bits, in the page** | **94.5%** (93.9 to 95.2) | **76.8%** (69 to 85) | **60.7%** |

Always answering "positive" gives 51.0% of the reviews and half of the phrases. Every run on its own: [compare/metrics.csv](compare/metrics.csv).

Phrases judged right, by kind:

| | First network | Linear | New network | DistilBERT, whole reviews | DistilBERT in the page | Of |
|---|---|---|---|---|---|---|
| "A good film." and "Not a good film." | 10.7 | 17 | 17.0 | 20 | 19 | 20 |
| "The acting is bad." and "Not a bad film at all." | 9.7 | 11 | 9.7 | 17 | 18 | 20 |
| two negations | 4.7 | 4 | 3.0 | 6 | 6 | 12 |
| hardly, barely, far from | 7.0 | 7 | 7.0 | 10 | 11 | 14 |
| without, nothing, none | 5.7 | 9 | 7.7 | 9 | 11 | 14 |
| expected one thing, got another | 6.3 | 6 | 8.3 | 9 | 11 | 20 |
| a negation that turns nothing around | 7.7 | 9 | 8.0 | 10 | 10 | 12 |

## What keeping "not" gave

The linear model shows it best, because nothing else changes between the rows and a training takes a minute:

| The linear model reads | Test reviews | Phrases |
|---|---|---|
| **words and pairs, everything kept** | **92.4%** | **56.3%** |
| words and pairs, without "not", "no", "nor" and endings in "n't" | 92.1% | 49.1% |
| words and pairs, without the 198 common words the first network drops | 91.2% | 47.3% |
| single words | 90.3% | 44.6% |
| single words, without the negations | 90.2% | 44.6% |

These are all 5,000 reviews. Source: [compare/linear.csv](compare/linear.csv), `python linear.py --compare`. The 20,000 features and the strength of the smoothing were chosen on the validation reviews: 40,000 features gave 0.2 points more and a file twice as large.

So most of the gain over single words comes from pairs of words, and keeping the negations adds 0.3 points on reviews, less than the interval of the test. On the phrases it adds 7 points, nearly all of them in the plain kind, "not good".

The new network was trained only with the negations kept. The same network without them (`--drop-negations`) was planned and left out: the GPU time set aside for this comparison had run out.

### DistilBERT, twice

The page reads single sentences, and in training DistilBERT had only seen whole reviews. So a second training also got one to three sentences in a row from every review, with the answer of the whole review (`python train_new.py distilbert --short`). The idea came after the first DistilBERT had been scored on the phrases, where it missed many short ones.

| On data for choosing | Whole reviews | Also single sentences |
|---|---|---|
| 5,000 validation reviews | 93.8% | **94.6%** |
| 44 other phrases | 79.5% | 79.5% |

**The rule I had set was not met.** Before the run I wrote [in the commit](https://github.com/LatkoArtem/Sentiment-Analysis-Model/commit/9db1d81ec42afeb51154a6febd43690bec395390), 31 December, 00:55 UTC, that the second version would be used if it was better on the 44 phrases and lost at most 0.3 points on the validation reviews. It is not better on the phrases, both get 35 of 44. I took it all the same, because it is 0.8 points better on the validation reviews, the measure every other choice here was made by. This was decided and [committed](https://github.com/LatkoArtem/Sentiment-Analysis-Model/commit/6aef944042a5515cd1cce5e190983c8333be67b1) before I saw its result on the test. The first version stays in the tables.

## Where DistilBERT is wrong

In 271 of the 4,930 reviews. It knows when it is likely to be wrong, but not how likely: of the answers it calls at least 95% sure 98.7% are right, of the rest 74%, while it says 85% on average.

I read the 20 mistakes it was most sure of. The words are mine, the rows are those of the dataset:

| Row | In the dataset | | What the review does |
|---|---|---|---|
| 7776 | negative | label against the text | recommends the film and rates it 8 out of 10 |
| 49486 | negative | label against the text | calls a prison horror film one of its director's best and tells horror fans to watch it |
| 25224 | positive | not about the film | retells real rescues by fighter pilots to argue with another reviewer |
| 2982 | negative | label against the text | praises a series of video games after saying sorry to disagree |
| 35009 | negative | label against the text | admits many faults but enjoys the film and tells horror fans to own it |
| 11597 | negative | joking | praises a promotional film for a video disc player as if it were a drama |
| 15311 | negative | joking | wants every award for the film and rates it 20 out of 10 |
| 37622 | negative | irony | compliments the actors of a film it calls propaganda and lists what the film leaves out |
| 24551 | negative | label against the text | admires the lead of an early sound film and asks for it to be released |
| 42415 | positive | label against the text | likes two actors but finds the film a waste that needs a new cut |
| 29752 | negative | irony | calls the film a crowning achievement and then describes the brain damage it causes |
| 46901 | negative | label against the text | praises the actors of an old adventure romance and is glad it was found |
| 6927 | negative | mixed | finds a silent comedy weaker than others by the same pair and still worth a look |
| 47082 | negative | irony | congratulates the director on a parody that is best watched on fast forward |
| 27955 | negative | mixed | remembers a teen film fondly and says it was better in memory |
| 40714 | negative | irony | thanks the director for violence and says he deserves a medal |
| 17280 | negative | label against the text | came to enjoy a short film after watching it five times |
| 28079 | negative | mixed | retells the plot and the cast at length and calls the film adequate at the very end |
| 200 | negative | mixed | finds a television film interesting and some of its acting perfunctory |
| 10434 | negative | mixed | enjoys old films of this kind and explains only later why not this one |

In eight of them the answer in the dataset contradicts the text, by my reading. So part of the mistakes, of this model and of the others, belong to the dataset.

## The file for the page

The page gets the weights in 8 bits instead of 32: 67.6 MB instead of 267.9. On all 5,000 reviews the small file is right in 94.56% and the full model in 94.54%, and they take different sides on 35 reviews. On the phrases it is 76.8 against 78.6%. `python export.py out/distilbert-short-0 --check` counts this on the CPU, one text at a time like the page.

This is the second small file. The first had one scale for a whole table of weights and lost 0.7 points on the reviews and 4.5 on the phrases of the test. That sent me to compare ways of packing, on 400 validation reviews and the 44 other phrases, not on the test:

| | Size | How far the answer moved, log odds |
|---|---|---|
| One scale for a table | 67.3 MB | 0.97 |
| **A scale for every column** | **67.6 MB** | **0.17** |
| The same, word vectors in 32 bits | 139.1 MB | 0.16 |

Source: [compare/quantization.csv](compare/quantization.csv).

## Training

All on one laptop with an RTX 3050 (4 GB), beside other work. Each training chose its best epoch and its scale of confidence on the 5,000 validation reviews.

| | Runs | Epochs | Minutes a run |
|---|---|---|---|
| First network, `train.py` | 3 | up to 10 | 4 to 9 |
| New network, `train_new.py network` | 3 | 5 | 6 |
| DistilBERT, whole reviews | 1 | 2 | 19 |
| DistilBERT, also single sentences | 1 | 2 | 33 |

- **New network.** 4.2 million parameters: pieces of words, a two-way LSTM, the largest and the average value over the text. "Not" and punctuation stay, padding is hidden, a review is read up to 512 pieces.
- **DistilBERT.** 67 million parameters, learning rate 3e-5, 16 reviews at a time. A longer review keeps its first quarter and its end.
- **A training goes on after a stop.** The state is saved every few minutes. The last one was stopped by hand when the laptop ran short of memory, and went on from the save. A test checks on a small network that a stopped training ends with the same weights.
- Every training: [compare/training.csv](compare/training.csv).

## The original network

I wrote it as a [notebook](../SentimentClassificationModel.ipynb) and ran it on Kaggle: **87.4%** of 5,000 test reviews judged right. The number is printed in cell In [25], [notebook.csv](notebook.csv) lists it. `train.py` and `predict.py` repeat that notebook with one command. The text becomes lower case, tags, punctuation and common words are removed, every word gets a number, and a two-layer LSTM with attention reads up to 256 of them. The network has 9,651,457 parameters, 98% of them are the vectors of single words.

### What it answers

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

These sentences are made up, the model is the one `python train.py` gives. Output: [predict.txt](predict.txt).

The last answer is wrong. The word "not" is removed before the network sees the text, so both sentences look the same to it. This part is kept as it was in the notebook.

### What this first version gets wrong

- **It does not understand "not".** "Not", "no" and "nor" are on the list of common words that are removed before the network reads.
- **It glues some words together.** A line break in a review is deleted and not replaced with a space, so `slow.<br /><br />Good` becomes one word, `slowgood`.
- **It drops the end of long reviews.** 8.4% of the reviews are longer than 256 positions.
- **Padding is not hidden.** The LSTM and the attention also read the empty positions after a short review.

### Accuracy was still rising after ten epochs

<img src="../assets/val-accuracy.webp" alt="Validation accuracy by epoch in the notebook: 80.5, 82.6, 84.4, 85.6, 86.2, 86.6, 87.3 and 87.4 per cent for epochs 3 to 10" width="100%">

The run in the notebook, accuracy on 5,000 validation reviews, %, epochs 3 to 10. An epoch is one pass over the training reviews. The first two gave 71.3 and 77.3. Source: [notebook_epochs.csv](notebook_epochs.csv), printed by cell In [22].

The notebook trains for ten epochs at most. `train.py --epochs 30` goes on until validation loss has not improved for three epochs. With two seeds of three this helped: accuracy on the test reviews rose from 87.1 to 88.1% and from 86.7 to 89.3%. With the third, training stops at epoch 8 either way.

### Nine runs of the scripts

Accuracy on the same 5,000 test reviews. In brackets is the epoch with the lowest validation loss: its weights are the ones tested.

| | Seed 42 | Seed 1 | Seed 2 |
|---|---|---|---|
| `train.py`, up to 10 epochs | 83.3% (epoch 5) | 87.1% (epoch 10) | 86.7% (epoch 10) |
| the same with `--vocab all` | 86.4% (epoch 9) | 86.4% (epoch 10) | 86.8% (epoch 10) |
| `train.py --epochs 30` | 83.3% (epoch 5) | 88.1% (epoch 15) | 89.3% (epoch 19) |

For comparison: 87.4% in the notebook (epoch 10), 90.1% for the simple linear model, 49.2% for the same answer every time. All nine runs: [runs.csv](runs.csv).

- **The seed matters a lot.** It sets the first weights and the order of the reviews. With the default seed, 42, validation loss stops improving after epoch 5 and the training ends early. The result stays here as it is: to pick a seed by its test score would be cheating.
- **Vocabulary.** The notebook builds it from all 50,000 reviews, the test ones included. No answers leak this way, only the fact that a word exists. On average the second row is 0.8 points higher than the first. All of that comes from seed 42: with seed 1 it is 0.7 points lower, with seed 2 it is 0.1 higher. Three runs are too few to say whether the vocabulary is the reason.
- **Repeated reviews.** 61 test reviews also occur in training, because the dataset has repeats. Without them the accuracy changes by at most 0.14 points.
- **Test reviews are not used to choose anything.** 40,000 reviews train the network, 5,000 validation reviews choose the epoch and lower the learning rate, and 5,000 are scored once at the end of a run.

### How `train.py` differs from the notebook

The text preparation, the network and the training settings are the same. On the real dataset the scripts get the same review lengths and the same vocabulary size, 83,171, as the notebook printed. Three things are different:

- The vocabulary comes from the training reviews only. `--vocab all` brings back the notebook's way.
- The best epoch is tested. The notebook tests the last one, which in its run was also the best.
- The seed is fixed. The notebook does not set one, so its 87.4% cannot be repeated exactly.
