# 🌌 Word Galaxy — Setup Guide

## Structure

```
word_galaxy/
├── kaggle_train.ipynb  ← run on Kaggle to generate artifacts
├── app.py              ← streamlit app
├── requirements.txt
└── (download from Kaggle output)
    ├── embeddings.parquet
    ├── vectors.npy
    └── words.pkl
```

## Steps

### 1\. Train on Kaggle

*   Upload `kaggle_train.ipynb` to [kaggle.com/code](https://kaggle.com/code)
*   Enable **GPU (T4)** and **Internet** in Settings
*   Run all cells (~30–60 min on full dataset)
*   For a quick test first, set `SAMPLE_SIZE = 50_000` in the Config cell (~3 min)
*   Download the 3 output files from **Output → Data** tab on the right

### 2\. Set up locally

```
pip install -r requirements.txt
```

Place `embeddings.parquet`, `vectors.npy`, `words.pkl` next to `app.py`.

### 3\. Launch

```
streamlit run app.py
```

---

## App Features

| Tab | What it does |
| --- | --- |
| 🌌 Galaxy View | Full 3D sphere of all words, coloured by preset cluster |
| 🔍 Word Explorer | Type any word → see its 15 closest neighbours highlighted on the globe |
| ⚖️ Compare Words | Enter 2–4 custom word groups → visualise + cosine similarity matrix |
| 📚 How to Read | Explains clusters, cosine similarity, axes, exploration tips |

### Sidebar controls

*   **Preset clusters** — toggle Royalty / Nature / Science / Emotion / Action / Time
*   **Show labels** — toggle word text on points
*   **Frequency filter** — focus on common or rare words
*   **Point scale / opacity** — tune the visual density