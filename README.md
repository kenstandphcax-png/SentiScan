# SentiScan — Sentiment Analysis of Customer Reviews

An end-to-end machine learning project that reads a product review and predicts whether
it is **Positive** or **Negative**, with a confidence score. It includes the full training
pipeline, a trained model, a Streamlit web app, and a small API for connecting the model
to other websites.

All results in this project come from actually running the code on real review data.
The model was trained on CPU. Nothing is fabricated.

## What's in this repo

```
app.py            Streamlit web app (the main demo you can run and click)
api/              A small FastAPI wrapper that serves the model as a JSON endpoint
src/              The pipeline: preprocessing, model, training, evaluation, inference
artifacts/        The trained model, vocabulary, and config
data/             Cleaned data and the train/validation/test splits
figures/          Charts from the exploratory data analysis
```

## The model, briefly

- Trained on ~7,851 cleaned Amazon reviews across four categories (books, dvd, electronics, kitchen).
- Architecture: an Embedding layer initialised with **GloVe** word vectors, a **bidirectional LSTM**, and a classifier, built in **PyTorch**.
- Result on a held-out test set the model never saw during training: **~74% accuracy** (F1 0.74, ROC-AUC 0.82).

## Quick start — run the web app

```bash
pip install torch streamlit pandas
streamlit run app.py
```

Your browser opens to the app. Type a review, click Analyse, and see the result.
(On some Macs, use `python3 -m pip ...` and `python3 -m streamlit run app.py`.)

## Run the API (optional)

The API lets an external website send a review and get back the sentiment as JSON.

```bash
cd api
pip install -r requirements.txt
pip install torch
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000/docs to try it in your browser, or send:

```
POST http://127.0.0.1:8000/predict
{ "text": "excellent product, fast shipping" }
```

which returns:

```json
{ "label": "Positive", "confidence": 96, "prob_positive": 0.96, "score": 0.96,
  "explanation": "The model is very confident this review is positive." }
```

See `api/README.md` for more detail.

## Reproduce the training (optional)

```bash
cd src
python preprocess.py                                   # clean the data
python train.py --arch lstm --run_name glove --use_glove --budget 8 --fresh
python evaluate.py --split test --model_path ../artifacts/model_glove.pt
```

Training downloads GloVe word vectors once (via the `gensim` library).

## Honest limitations

- The model recognises patterns, it does not truly understand language. Subtle or
  technical complaints, sarcasm, and negation can fool it.
- Some training labels were derived from star ratings, which do not always match the
  words in a review. The rating was deliberately **not** used as a model input, because
  the labels came from it (that would be data leakage).
- ~74% reflects a small model trained on a laptop. A larger model or a pretrained
  transformer would likely do better.

## Tech

Python, PyTorch, GloVe embeddings, scikit-learn, Streamlit, FastAPI. Random seed 42.
