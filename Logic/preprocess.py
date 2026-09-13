import re
import string
import json
import csv
import os

# To avoid routing peoblems when testing modules independently.
try:
    from nltk.stem import PorterStemmer, WordNetLemmatizer
    _NLTK_AVAILABLE = True
except ImportError:
    _NLTK_AVAILABLE = False


class Preprocessor:

    def __init__(self, custom_stopwords_path='./stopwords.txt'):
        
        
        self._link_pattern = re.compile(
            r'\S*https?://\S*|\S*www\.\S*|\S+\.ir\b\S*|\S+\.com\b\S*|\S+\.org\b\S*|\S*@\S*'
        )
        
        self._punct_table = str.maketrans('', '', string.punctuation)
        self._whitespace_pattern = re.compile(r'\s+')

        self.stopwords = self._load_stopwords(custom_stopwords_path)


        self._lemmatizer = None
        self._stemmer = None
        if _NLTK_AVAILABLE:
            try:
                self._lemmatizer = WordNetLemmatizer()
                self._lemmatizer.lemmatize('running')
            except LookupError:
                self._lemmatizer = None
            try:
                self._stemmer = PorterStemmer()
            except Exception:
                self._stemmer = None

    # Helpers
    
    def _load_stopwords(self, path):
        words = set()
        try:
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    w = line.strip().lower()
                    if w and not w.startswith('#'):
                        words.add(w)
        except (FileNotFoundError, OSError):
            
            
            here = os.path.dirname(os.path.abspath(__file__))
            fallback = os.path.join(here, 'stopwords.txt')
            if os.path.exists(fallback) and fallback != path:
                try:
                    with open(fallback, 'r', encoding='utf-8') as f:
                        for line in f:
                            w = line.strip().lower()
                            if w and not w.startswith('#'):
                                words.add(w)
                except OSError:
                    pass
        return words

    # Public API
    def preprocess_text(self, text):

        if not isinstance(text, str) or not text:
            return ''
        text = self._link_pattern.sub(' ', text)
        text = text.lower()
        text = text.translate(self._punct_table)
        text = self._whitespace_pattern.sub(' ', text).strip()
        if not text:
            return ''
        tokens = [t for t in text.split(' ') if t and t not in self.stopwords]
        tokens = [self.normalize(t) for t in tokens]
        tokens = [t for t in tokens if t]  
        return ' '.join(tokens)

    def remove_stopwords(self, text):

        if isinstance(text, list):
            return [t for t in text if isinstance(t, str) and t.lower() not in self.stopwords]
        if not isinstance(text, str):
            return []
        cleaned = text.lower().translate(self._punct_table)
        return [t for t in cleaned.split() if t and t not in self.stopwords]

    def normalize(self, word):

        if not word:
            return word
        if self._lemmatizer is not None:
            try:
                noun = self._lemmatizer.lemmatize(word, pos='n')
                verb = self._lemmatizer.lemmatize(word, pos='v')
                return verb if len(verb) < len(noun) else noun
            except Exception:
                pass
        if self._stemmer is not None:
            try:
                return self._stemmer.stem(word)
            except Exception:
                pass
        return word

    def preprocess_many(self, documents):
        return [self.preprocess_text(doc) for doc in documents]


# Module-level helpers
def preprocess_docs(docs):
    """
    Apply preprocessing to specific fields in a list of documents in-place.
    
    Args:
        docs (list): List of document dictionaries to preprocess
        
    Returns:
        None: Modifies the input list in-place
    
    Notes:
        Preprocesses the following fields: title, description, author
        Handles both string and list field types
    """
    pre = Preprocessor()
    string_fields = ('title', 'description', 'author')
    list_fields = ('characters', 'genres')

    for doc in docs:
        if not isinstance(doc, dict):
            continue

        for field in string_fields:
            val = doc.get(field)
            if isinstance(val, str):
                doc[field] = pre.preprocess_text(val)
            elif isinstance(val, list):
                doc[field] = [pre.preprocess_text(v) if isinstance(v, str) else v for v in val]

        for field in list_fields:
            val = doc.get(field)
            if isinstance(val, list):
                doc[field] = [pre.preprocess_text(v) if isinstance(v, str) else v for v in val]
            elif isinstance(val, str):
                parts = [p.strip() for p in val.split(',') if p.strip()]
                doc[field] = [pre.preprocess_text(p) for p in parts]


def csv_to_json(csv_file_path, json_file_path):

    rows = []
    with open(csv_file_path, 'r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            def split_field(val):
                if val is None:
                    return []
                cleaned = val.strip().strip('[]')
                if not cleaned:
                    return []
                parts = [p.strip().strip("'\"") for p in cleaned.split(',')]
                return [p for p in parts if p]

            try:
                num_pages = int(row.get('pages') or row.get('num_pages') or 0)
            except (TypeError, ValueError):
                num_pages = 0
            try:
                avg_rating = float(row.get('rating') or row.get('avg_rating') or 0.0)
            except (TypeError, ValueError):
                avg_rating = 0.0

            rows.append({
                'id': row.get('bookId') or row.get('id') or '',
                'title': row.get('title', ''),
                'author': row.get('author', ''),
                'description': row.get('description', ''),
                'genres': split_field(row.get('genres')),
                'characters': split_field(row.get('characters')),
                'languages': split_field(row.get('language') or row.get('languages')),
                'publish_date': row.get('publishDate') or row.get('publish_date') or '',
                'num_pages': num_pages,
                'avg_rating': avg_rating,
            })

    with open(json_file_path, 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    csv_to_json('top_3000_rated_books.csv', 'crawled.json')

    with open('crawled.json', 'r', encoding='utf-8') as f:
        docs = json.load(f)

    preprocess_docs(docs)

    with open('preprocessed.json', 'w', encoding='utf-8') as f:
        json.dump(docs, f, ensure_ascii=False)