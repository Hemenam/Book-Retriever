import json
import os
import sys
from typing import Dict


try:
    from .Search import SearchEngine
    from .spell_correction import SpellCorrection
    from .snippet import Snippet
    from .preprocess import Preprocessor
    from .indexer.indexes_enum import Indexes
except ImportError:
    
    _HERE = os.path.dirname(os.path.abspath(__file__))
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    _INDEXER_DIR = os.path.join(_HERE, 'indexer')
    if _INDEXER_DIR not in sys.path:
        sys.path.insert(0, _INDEXER_DIR)
    from Search import SearchEngine
    from spell_correction import SpellCorrection
    from snippet import Snippet
    from preprocess import Preprocessor
    from indexer.indexes_enum import Indexes



def _resolve_data_path(filename):
 
    candidates = [
        os.path.join(os.getcwd(), filename),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), filename),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


_DATA_PATH = _resolve_data_path('crawled.json')

try:
    with open(_DATA_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    data = []

books_dataset = {book['id']: book for book in data if isinstance(book, dict) and 'id' in book}



def _doc_to_corpus_string(book):
    parts = []
    desc = book.get('description')
    if isinstance(desc, str):
        parts.append(desc)
    genres = book.get('genres', [])
    if isinstance(genres, list):
        parts.append(' '.join(str(g) for g in genres))
    characters = book.get('characters', [])
    if isinstance(characters, list):
        parts.append(' '.join(str(c) for c in characters))
    title = book.get('title')
    if isinstance(title, str):
        parts.append(title)
    return ' '.join(parts)


corpus = [_doc_to_corpus_string(book) for book in data]

_INDEX_DIR = os.path.dirname(_resolve_data_path('indexes')) or '.'
_INDEX_DIR = os.path.join(_INDEX_DIR, 'indexes')
os.makedirs(_INDEX_DIR, exist_ok=True)
_SPELL_PKL = os.path.join(_INDEX_DIR, 'spell_correction.pkl')

spell_correction_obj = SpellCorrection(
    all_documents=corpus,
    load_path=_SPELL_PKL,
    save_path=_SPELL_PKL,
)


try:
    search_engine = SearchEngine(path=_INDEX_DIR + '/')
    _SEARCH_INIT_ERROR = None
except Exception as e:
    search_engine = None
    _SEARCH_INIT_ERROR = e

_preprocessor = Preprocessor()


def _snippet_remove_stopwords(query_str):
    return _preprocessor.remove_stopwords(query_str)


snippet_generator = Snippet(
    normalize_function=_preprocessor.normalize,
    remove_stopword_function=_snippet_remove_stopwords,
    number_of_words_on_each_side=5,
)



def search(
    query: str,
    max_result_count: int,
    method: str = "lnc.ltc",
    weights: list = (0.3, 0.3, 0.4),
    should_print: bool = False,
    preferred_genre: str = None,
):

    if search_engine is None:
        raise RuntimeError(
            "Search engine failed to initialize — did you build the indexes? "
            f"Original error: {_SEARCH_INIT_ERROR}"
        )

    corrected = spell_correction_obj.spell_check(query) if query else query

    weights_dict = {
        Indexes.CHARACTERS: float(weights[0]),
        Indexes.GENRES: float(weights[1]),
        Indexes.DESCRIPTIONS: float(weights[2]),
    }

    max_results = None if max_result_count == -1 else max_result_count
    raw_results = search_engine.search(
        corrected, method, weights_dict, max_results=max_results, safe_ranking=True
    )

    if preferred_genre:
        boosted = []
        target = preferred_genre.lower()
        for doc_id, score in raw_results:
            book = books_dataset.get(doc_id, {})
            genres = book.get('genres', []) if isinstance(book, dict) else []
            text = ' '.join(g if isinstance(g, str) else '' for g in genres).lower()
            bonus = 0.5 if target in text else 0.0
            boosted.append((doc_id, score + bonus))
        boosted.sort(key=lambda kv: kv[1], reverse=True)
        raw_results = boosted

    enriched = []
    for doc_id, score in raw_results:
        book = books_dataset.get(doc_id, {})
        desc = book.get('description', '') if isinstance(book, dict) else ''
        snippet_text, missing = snippet_generator.find_snippet(desc, corrected)
        enriched.append({
            'id': doc_id,
            'score': score,
            'snippet': snippet_text,
            'missing_query_terms': missing,
        })

    if should_print:
        print(f"Query: {query!r}  (corrected: {corrected!r})")
        for r in enriched:
            print(f"  {r['id']}  score={r['score']:.4f}  {r['snippet'][:120]}")

    return enriched


def get_book_by_id(id: str, books_dataset: Dict[str, Dict[str, str]] = books_dataset):
    return books_dataset.get(id)