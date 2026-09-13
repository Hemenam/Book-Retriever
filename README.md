<p align="center">
  <img src="docs/assets/banner.png" alt="Goodreads Search — Find the story. Understand the score." width="100%">
</p>

<p align="center">
  <strong>Custom retrieval algorithms. Real book data. A search interface you can actually use.</strong>
</p>

<p align="center">
  <a href="#quickstart">Run it locally</a> ·
  <a href="#under-the-hood">Under the hood</a> ·
  <a href="#python-api">Python API</a> ·
  <a href="#project-map">Explore the code</a>
</p>

# Goodreads Search

What makes one book a better match for a query than another? This project makes that question inspectable: build the indexes, choose a ranking model, change the importance of each field, and see which books rise to the top.

Built for the **MIR course at Sharif University of Technology**, it brings together a complete lexical search pipeline over a Goodreads-derived book dataset. The retrieval logic lives in Python: inverted indexes, scoring, spell correction, and snippet extraction are implemented in the project, with Streamlit providing the interface.

## See it in action

![Live Streamlit search interface showing a search for magic adventure](docs/assets/search-demo.jpg)

*A real search from the local app. Select a ranking method, adjust field weights, and inspect relevance scores and highlighted descriptions. Displayed timings vary by machine and query.*

## What you can explore

| Capability | What it does |
| :--- | :--- |
| **Three ranking families** | Compare SMART-style vector-space scoring, BM25, and unigram language models. |
| **Field-aware retrieval** | Search descriptions, genres, and characters through separate inverted indexes, then combine their scores with adjustable weights. |
| **Query spell correction** | Generate candidates using character bigrams and Jaccard similarity, then rerank them using corpus frequency. |
| **Contextual snippets** | Match normalized query terms, merge nearby context windows, and highlight words in the original description. |
| **Tiered retrieval** | Explore an early-stopping ranking path using three tiers of term-frequency postings. |
| **Near-duplicate experiments** | Use a standalone MinHash/LSH implementation to find candidate pairs of similar descriptions. |
| **Evaluation utilities** | Calculate precision, recall, F1, AP/MAP, DCG/NDCG, and RR/MRR from supplied relevance judgments. |

The interface exposes **`ltn.lnn`**, **`ltc.lnc`**, and **`OkapiBM25`**, plus field weights and a result limit. Unigram models and tiered ranking are available through the Python API.

## Quickstart

Use **Python 3.11**; the project was verified locally with Python 3.11.4. Clone the repository, then run the following commands from its root:

```bash
git clone https://github.com/Hemenam/Book-Retriever.git
cd Book-Retriever
```

### 1. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on **Windows PowerShell**:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on **macOS / Linux**:

```bash
source .venv/bin/activate
```

### 2. Install dependencies and prepare the text resources

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader wordnet
```

WordNet enables lemmatization. If it is unavailable, preprocessing falls back to Porter stemming. Build the indexes and run queries with the same NLTK resources so their token normalization agrees.

### 3. Build the indexes

```bash
python build_indexes.py
```

The source CSV, **`top_3000_rated_books.csv`**, is included at the repository root. The build converts it to JSON, preprocesses the searchable text, and writes the inverted, document-length, metadata, and tiered indexes. Generated JSON files, indexes, and local caches are excluded from version control.

### 4. Launch the app

```bash
python -m streamlit run UI/main.py
```

Open **[localhost:8501](http://localhost:8501)**. Try `magic adventure`, `sherlock holmes`, or `historical fiction`. Expand **Advanced Search Settings** to compare methods or give one field more influence.

For a terminal-only search demo:

```bash
python -m Logic.Search
```

## Under the hood

```mermaid
flowchart LR
    A[Book CSV] --> B[Raw book records]
    B --> C[Text preprocessing]
    C --> D[Indexes by field]
    D --> E[Ranking model]
    Q[Search query] --> S[Spell correction]
    S --> N[Query preprocessing]
    N --> E
    E --> W[Weighted score aggregation]
    W --> R[Ranked books + snippets]
    B --> R
    R --> U[Streamlit interface]
```

**At build time**, the pipeline strips links and punctuation, lowercases text, removes custom stopwords, and normalizes words. It creates a separate posting list for each searchable field, represented as `term → {book_id: term_frequency}`, along with document lengths and collection metadata.

**At query time**, the app corrects unfamiliar words against the corpus vocabulary, applies text preprocessing, scores candidate books in each field, and combines the results:

<p align="center">
  <strong>score(d, q) = ∑<sub>f ∈ F</sub> w<sub>f</sub> · score<sub>f</sub>(d, q)</strong>
</p>

Here, <strong>F = {characters, genres, description}</strong>.

Weights are direct multipliers; they do not have to sum to one. Setting a field's weight to zero excludes its contribution. Titles and authors are displayed as metadata; they do not have their own retrieval indexes.

### Ranking choices

| Model | Implementation details | Where to use it |
| :--- | :--- | :--- |
| **Vector space** | SMART `document.query` notation; TF transforms, IDF weighting, and optional cosine normalization. | UI and API |
| **BM25** | Term-frequency saturation and document-length normalization; `k1 = 1.5`, `b = 0.75`, with this implementation's `log10(N / df)` IDF. | UI and API |
| **Unigram** | Log-probability scoring with `naive`, `bayes` (Dirichlet-style), or `mixture` smoothing. | API |

By default, search scores all documents that match at least one query term in each enabled field. With `safe_ranking=False`, it visits posting tiers and can stop early once enough candidates are collected. This is an approximate path: its scores and ordering can differ from full-index ranking.

## Python API

Use the engine directly to get ranked `(book_id, score)` pairs. This lower-level API preprocesses the query; spell correction and snippets are added by the UI's utility layer.

```python
from Logic.Search import SearchEngine
from Logic.indexer import Indexes

engine = SearchEngine(path="indexes/")
weights = {
    Indexes.CHARACTERS: 0.2,
    Indexes.GENRES: 0.3,
    Indexes.DESCRIPTIONS: 0.5,
}

results = engine.search(
    query="magic adventure",
    method="OkapiBM25",
    weights=weights,
    max_results=5,
)

for book_id, score in results:
    print(book_id, round(score, 3))
```

Switch to a language model using the same engine:

```python
results = engine.search(
    query="magic adventure",
    method="unigram",
    weights=weights,
    smoothing_method="mixture",
    lamda=0.5,  # Parameter spelling used by the current API.
    max_results=5,
)
```

## Evaluation and duplicate detection

The evaluation module accepts relevant book IDs and predicted rankings, grouped by query:

```python
from Logic.Evaluation import Evaluation

# Small illustrative IDs, not a benchmark over the book corpus.
actual = [["book-a", "book-b"], ["book-c"]]
predicted = [["book-a", "book-x", "book-b"], ["book-c", "book-y"]]

metrics = Evaluation("example").calculate_evaluation(actual, predicted)
print(metrics["map"], metrics["ndcg"], metrics["mrr"])
```

Metrics use binary relevance. The repository includes the metric implementations, but does not include a labeled query benchmark or a measured comparison of the ranking models.

Run the standalone near-duplicate demonstration with:

```bash
python -m Logic.LSH
```

It uses the supplied synthetic fixture, word bigrams, MinHash signatures, and banded LSH buckets. LSH produces candidate groups for similarity checks; it is a separate experiment and does not automatically remove books during `build_indexes.py`.

## Project map

```text
.
├── UI/
│   └── main.py                 # Streamlit search interface
├── Logic/
│   ├── Search.py               # Query orchestration and score aggregation
│   ├── Scorer.py               # Vector space, BM25, and unigram scoring
│   ├── preprocess.py           # CSV conversion and text normalization
│   ├── spell_correction.py     # Bigram candidates and frequency reranking
│   ├── snippet.py              # Original-text context windows
│   ├── LSH.py                  # MinHash and locality-sensitive hashing
│   ├── LSHFakeData.json        # Synthetic near-duplicate fixture
│   ├── Evaluation.py           # Retrieval metrics
│   ├── utils.py                # App-facing search and data helpers
│   ├── stopwords.txt           # Fallback stopword list
│   └── indexer/                # Inverted, tiered, length, and metadata indexes
├── docs/assets/                # README banner and live-app screenshot
├── build_indexes.py            # Rebuild the retrieval pipeline
├── requirements.txt            # Pinned Python dependencies
├── stopwords.txt               # Default custom stopword list
└── top_3000_rated_books.csv     # Source book dataset
```

## Dataset and practical notes

- **3,000 source rows; 2,991 unique book IDs.** Indexes are keyed by book ID, so repeated IDs collapse to one indexed record. This is separate from the LSH experiment.
- **Local execution.** The app loads JSON indexes into memory and builds a spell-correction cache on first launch. Rebuild the indexes after changing the dataset or preprocessing, and remove `indexes/spell_correction.pkl` after changing the corpus so its vocabulary is regenerated.
- **Search setup.** If startup reports missing index files, run `python build_indexes.py` from the repository root before launching Streamlit. Restart the app after rebuilding so it reloads the data.
- **Project context.** This is an educational implementation for experimenting with classical retrieval. The bundled book metadata and descriptions are third-party dataset content; the supplied files do not document an upstream dataset license.

---

<p align="center"><strong>From a CSV of books to a search engine you can take apart.</strong></p>
