# Results in detail

The short version is in the [main README](../README.md). This page keeps the comparison of the four models and the original run of the project.

## The test, fixed before any training

- **5,000 reviews.** The same ones the first version of the project was tested on. [eval/test_reviews.csv](../eval/test_reviews.csv) holds their row numbers in the dataset, a hash of the text and the answer. 70 of them repeat a training review, 61 word for word and 9 with small edits. The main number leaves those 70 out.
- **112 phrases with a negation.** [eval/negation.csv](../eval/negation.csv): 56 pairs written for this project, such as "Two hours without a single dull moment" and "Two hours without a single laugh". The two phrases of a pair share most words and have opposite answers, so a model that only collects good and bad words gets about half of them. Seven kinds, from a plain "not good" to a negation that turns nothing around.
- **44 other phrases**, [eval/negation_dev.csv](../eval/negation_dev.csv), for looking at during the work.

The files were committed before the first new model was trained. The interval is the middle 95% of 10,000 resamples; phrases are drawn in pairs. It shows how much the result depends on which reviews and phrases were asked. Every answer of every model is in [compare/reviews.csv](compare/reviews.csv) and [compare/phrases.csv](compare/phrases.csv), `python evaluation.py` counts the tables from them.

## Four models

@@MODELS@@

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

@@NEGATION@@

### DistilBERT, twice

The page reads single sentences, and in training DistilBERT had only seen whole reviews. So a second training also got one to three sentences in a row from every review, with the answer of the whole review (`python train_new.py distilbert --short`). The idea came after the first DistilBERT had been scored on the phrases, where it missed many short ones.

| On data for choosing | Whole reviews | Also single sentences |
|---|---|---|
| 5,000 validation reviews | 93.8% | **94.6%** |
| 44 other phrases | 79.5% | 79.5% |

**The rule I had set was not met.** Before the run I wrote in the commit that the second version would be used if it was better on the 44 phrases and lost at most 0.3 points on the validation reviews. It is not better on the phrases, both get 35 of 44. I took it all the same, because it is 0.8 points better on the validation reviews, the measure every other choice here was made by. This was decided and committed before I saw its result on the test. The first version stays in the tables.

## Where DistilBERT is wrong

@@WRONG@@

## The file for the page

@@INT8@@

## Training

@@TRAINING@@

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
