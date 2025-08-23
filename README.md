# IMDB Sentiment Classification using BiLSTM with Attention

## Description

This project implements a sentiment classification model for IMDB movie reviews.
The model takes raw text reviews, cleans and tokenizes them, removes stopwords,
and converts them into sequences of integers using a vocabulary.

The model predicts the sentiment of a review as **positive** or **negative** and outputs a probability score from 0 to 1.

## Dataset

The model is trained on the **IMDB Movie Reviews dataset** from Kaggle:  
[https://www.kaggle.com/datasets/bhavikjikadara/imdb-dataset-sentiment-analysis](https://www.kaggle.com/datasets/bhavikjikadara/imdb-dataset-sentiment-analysis)

It contains **50,000 reviews** labeled as positive or negative.

**⚠️ Note:** You can download the dataset directly from Kaggle using the link above.

## Architecture

- **Embedding Layer** – Converts token indices into dense vectors.
- **Layer Normalization + Dropout** – Stabilizes training and prevents overfitting.
- **Bidirectional LSTM (2 layers)** – Captures context from both past and future words.
- **Attention Mechanism** – Learns to focus on the most relevant words in the review.
- **Fully Connected Layer** – Outputs a single logit for binary classification.

## Training

- **Loss function:** BCEWithLogitsLoss (for binary classification with raw logits)
- **Optimizer:** Adam with weight decay
- **Scheduler:** ReduceLROnPlateau (reduces learning rate when validation loss stops improving)
- **Early stopping:** Prevents overfitting

The model is trained with an **80/10/10 train/validation/test split**.

## Author

Latko Artem
