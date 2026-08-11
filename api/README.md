# SentiScan API

A small FastAPI wrapper around the trained sentiment model. One endpoint takes review
text and returns the sentiment label and confidence, so an external website can call it.

## Run it locally

From the repository root:

```bash
cd api
pip install -r requirements.txt
pip install torch
uvicorn main:app --reload
```

- Interactive test page: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/

## Endpoint

`POST /predict`

Request body:

```json
{ "text": "The quality is excellent and delivery was fast." }
```

Response:

```json
{
  "label": "Positive",
  "confidence": 96,
  "prob_positive": 0.96,
  "score": 0.96,
  "explanation": "The model is very confident this review is positive."
}
```

`confidence` is 0-100. `score` is 0..1 where 1 means fully positive (useful for a gauge).

## Calling it from a website

CORS is enabled, so a browser front end can call it directly:

```js
const res = await fetch("http://127.0.0.1:8000/predict", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ text: reviewText }),
});
const data = await res.json();   // { label, confidence, ... }
```

To use the real model from a deployed website, host this API somewhere that runs Python
and replace the URL above with the hosted address.

## Notes

- The model and code are loaded from the repository's `artifacts/` and `src/` folders
  (one level up from this folder), so run it from inside `api/` as shown.
- This serves the real trained BiLSTM + GloVe model, not a heuristic.
