try:
    from .preprocess import Preprocessor
    from .Scorer import Scorer
    from .indexer import Indexes, Index_types, Index_reader
except ImportError:
    from preprocess import Preprocessor
    from Scorer import Scorer
    from indexer import Indexes, Index_types, Index_reader


class SearchEngine:
    

    def __init__(self, path="indexes/"):
        self.path = path
        self.fields = [Indexes.CHARACTERS, Indexes.GENRES, Indexes.DESCRIPTIONS]

       
        self._preprocessor = None

        self.document_indexes = {
            Indexes.CHARACTERS: Index_reader(path, Indexes.CHARACTERS).index,
            Indexes.GENRES: Index_reader(path, Indexes.GENRES).index,
            Indexes.DESCRIPTIONS: Index_reader(path, Indexes.DESCRIPTIONS).index,
        }

        
        self.tiered_index = {}
        for field in self.fields:
            try:
                self.tiered_index[field] = Index_reader(path, field, Index_types.TIERED).index
            except Exception:
                self.tiered_index[field] = {
                    "first_tier": self.document_indexes[field],
                    "second_tier": {},
                    "third_tier": {},
                }

        self.document_lengths_index = {
            Indexes.CHARACTERS: Index_reader(path, Indexes.CHARACTERS, Index_types.DOCUMENT_LENGTH).index,
            Indexes.GENRES: Index_reader(path, Indexes.GENRES, Index_types.DOCUMENT_LENGTH).index,
            Indexes.DESCRIPTIONS: Index_reader(path, Indexes.DESCRIPTIONS, Index_types.DOCUMENT_LENGTH).index,
        }

        self.documents_index = Index_reader(path, Indexes.DOCUMENTS).index

        try:
            self.metadata_index = Index_reader(
                path, Indexes.DOCUMENTS, Index_types.METADATA
            ).index
        except Exception:
            self.metadata_index = {
                "document_count": len(self.documents_index),
                "average_document_length": {
                    field.value: (
                        sum(self.document_lengths_index[field].values())
                        / len(self.document_lengths_index[field])
                        if len(self.document_lengths_index[field]) > 0 else 0.0
                    )
                    for field in self.fields
                },
            }

   
    def _ensure_preprocessor(self):
        if self._preprocessor is None:
            self._preprocessor = Preprocessor()
        return self._preprocessor

    def _prepare_query(self, query):
        
        if isinstance(query, list):
            return [t for t in query if isinstance(t, str) and t]
        if not isinstance(query, str):
            return []
        pre = self._ensure_preprocessor()
        processed = pre.preprocess_text(query)
        return processed.split() if processed else []

   
    def search(
        self,
        query,
        method,
        weights,
        safe_ranking=True,
        max_results=10,
        smoothing_method=None,
        alpha=0.5,
        lamda=0.5,
    ):
        tokens = self._prepare_query(query)
        if not tokens:
            return []

        weights = self._normalize_weights(weights)

        scores = {field: {} for field in self.fields}

        method_lower = (method or '').lower()
        if method_lower in ('unigram', 'unigram_model', 'lm'):
            self.find_scores_with_unigram_model(
                tokens, smoothing_method, weights, scores, alpha=alpha, lamda=lamda
            )
        elif safe_ranking:
            self.find_scores_with_safe_ranking(tokens, method, weights, scores)
        else:
            self.find_scores_with_unsafe_ranking(
                tokens, method, weights, max_results, scores
            )

        final_scores = {}
        self.aggregate_scores(weights, scores, final_scores)

        ranked = sorted(final_scores.items(), key=lambda kv: kv[1], reverse=True)
        if max_results is not None and max_results > 0:
            ranked = ranked[:max_results]
        return ranked

    @staticmethod
    def _normalize_weights(weights):
       
        if not weights:
            return {f: 1.0 for f in (Indexes.CHARACTERS, Indexes.GENRES, Indexes.DESCRIPTIONS)}
        out = {}
        for key, value in weights.items():
            if isinstance(key, Indexes):
                out[key] = value
            else:
                try:
                    out[Indexes(key)] = value
                except ValueError:
                    continue
        return out

   
    def aggregate_scores(self, weights, scores, final_scores):
        for field, weight in weights.items():
            if weight == 0 or field not in scores:
                continue
            for doc_id, score in scores[field].items():
                final_scores[doc_id] = final_scores.get(doc_id, 0.0) + weight * score

    
    def find_scores_with_safe_ranking(self, query, method, weights, scores):
        doc_count = self.metadata_index.get('document_count', len(self.documents_index))
        for field in self.fields:
            if weights.get(field, 0) == 0:
                continue
            scorer = Scorer(self.document_indexes[field], doc_count)
            scores[field] = self._score_one_field(scorer, field, query, method)

   
    def find_scores_with_unsafe_ranking(self, query, method, weights, max_results, scores):
        doc_count = self.metadata_index.get('document_count', len(self.documents_index))
        target = (max_results or 10) * 3  

        for field in self.fields:
            if weights.get(field, 0) == 0:
                continue

            tiers = self.tiered_index[field]
            accumulated = {}

            for tier_name in ('first_tier', 'second_tier', 'third_tier'):
                tier_index = tiers.get(tier_name, {})
                if not tier_index:
                    continue
                scorer = Scorer(tier_index, doc_count)
                tier_scores = self._score_one_field(scorer, field, query, method)
                accumulated = self.merge_scores(accumulated, tier_scores)
                if len(accumulated) >= target:
                    break

            scores[field] = accumulated

    def find_scores_with_unigram_model(
        self, query, smoothing_method, weights, scores, alpha=0.5, lamda=0.5
    ):
        doc_count = self.metadata_index.get('document_count', len(self.documents_index))
        for field in self.fields:
            if weights.get(field, 0) == 0:
                continue
            scorer = Scorer(self.document_indexes[field], doc_count)
            scores[field] = scorer.compute_scores_with_unigram_model(
                query,
                smoothing_method or 'mixture',
                self.document_lengths_index[field],
                alpha=alpha,
                lamda=lamda,
            )

    def _score_one_field(self, scorer, field, query, method):
        method_norm = (method or '').lower().replace('-', '').replace('_', '')
        if method_norm in ('okapibm25', 'bm25', 'okapi'):
            return scorer.compute_socres_with_okapi_bm25(
                query,
                self._get_average_length(field),
                self.document_lengths_index[field],
            )
        return scorer.compute_scores_with_vector_space_model(query, method)

   
    def merge_scores(self, scores1, scores2):
        merged = dict(scores1)
        for doc_id, score in scores2.items():
            merged[doc_id] = merged.get(doc_id, 0.0) + score
        return merged

    def _get_average_length(self, field):
        avg_lengths = self.metadata_index.get("average_document_length", {})
        if not avg_lengths:
            avg_lengths = self.metadata_index.get("averge_document_length", {})
        if field.value in avg_lengths:
            return avg_lengths[field.value]
        if field in avg_lengths:
            return avg_lengths[field]
        lengths = self.document_lengths_index[field]
        return sum(lengths.values()) / len(lengths) if len(lengths) > 0 else 0.0


if __name__ == "__main__":
    import os
    import sys

   
    HERE = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(HERE)
    index_path = os.path.join(PROJECT_ROOT, "indexes") + os.sep
    if not os.path.isdir(index_path):
        index_path = "indexes/"

    if not os.path.isdir(index_path):
        print(
            f"[error] No index directory found at {index_path!r}. "
            "Build the indexes first:\n"
            "    python build_indexes.py\n"
            "(run from the project root with top_3000_rated_books.csv present)."
        )
        sys.exit(1)

    search_engine = SearchEngine(path=index_path)
    query = "magic adventure"
    method = "lnc.ltc"
    weights = {
        Indexes.CHARACTERS: 1,
        Indexes.GENRES: 1,
        Indexes.DESCRIPTIONS: 1,
    }
    result = search_engine.search(query, method, weights)
    print(result)