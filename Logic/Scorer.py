import math
from collections import Counter


class Scorer:
 

    _BM25_K1 = 1.5
    _BM25_B = 0.75

    def __init__(self, index, number_of_documents):
        self.index = index
        self.idf = {}
        self.N = max(int(number_of_documents), 1)
        self._collection_frequencies = None
        self._collection_length = None
        self._doc_norm_cache = {}

   
    def get_list_of_documents(self, query):
       
        docs = set()
        for term in query:
            postings = self.index.get(term)
            if postings:
                docs.update(postings.keys())
        return list(docs)

    def get_idf(self, term):
        
        if term in self.idf:
            return self.idf[term]
        postings = self.index.get(term)
        if not postings:
            self.idf[term] = 0.0
            return 0.0
        df = len(postings)
        self.idf[term] = math.log10(self.N / df)
        return self.idf[term]

    def get_query_tfs(self, query):
        return dict(Counter(query))


    def _apply_tf(self, tf, mode):
        
        if tf <= 0:
            return 0.0
        if mode == 'n':
            return float(tf)
        if mode == 'l' or mode == 'L':
            return 1.0 + math.log10(tf)
        if mode == 'a':
            return 0.5 + 0.5 * float(tf)
        if mode == 'b':
            return 1.0
        return float(tf)

    def _apply_idf(self, term, mode):
        
        if mode == 'n':
            return 1.0
        if mode == 't':
            return self.get_idf(term)
        if mode == 'p':
            postings = self.index.get(term)
            df = len(postings) if postings else 0
            if df == 0 or df >= self.N:
                return 0.0
            return max(0.0, math.log10((self.N - df) / df))
        return 1.0

    @staticmethod
    def _cosine_normalize(weights):
        if not weights:
            return weights
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0:
            return weights
        return {k: v / norm for k, v in weights.items()}

    
    def compute_scores_with_vector_space_model(self, query, method):
        
        doc_scheme, q_scheme = self._parse_method(method)

        query_tfs = self.get_query_tfs(query)
        query_weights = self._weight_query(query_tfs, q_scheme)

        candidate_docs = self.get_list_of_documents(list(query_tfs.keys()))
        scores = {}
        for doc_id in candidate_docs:
            scores[doc_id] = self.get_vector_space_model_score(
                list(query_tfs.keys()), query_weights, doc_id, doc_scheme, q_scheme
            )
        return scores

    @staticmethod
    def _parse_method(method):
        
        parts = method.split('.')
        if len(parts) != 2 or any(len(p) != 3 for p in parts):
            raise ValueError(f"Invalid SMART method string: {method!r}")
        return parts[0], parts[1]

    def _weight_query(self, query_tfs, q_scheme):
        q_tf_m, q_idf_m, q_norm_m = q_scheme
        weights = {}
        for term, tf in query_tfs.items():
            weights[term] = self._apply_tf(tf, q_tf_m) * self._apply_idf(term, q_idf_m)
        if q_norm_m == 'c':
            weights = self._cosine_normalize(weights)
        return weights

    def get_vector_space_model_score(
        self, query, query_tfs, document_id, document_method, query_method
    ):
        
        doc_tf_m, doc_idf_m, doc_norm_m = document_method[0], document_method[1], document_method[2]

        doc_weights = {}
        for term in query:
            postings = self.index.get(term)
            if not postings or document_id not in postings:
                continue
            tf = postings[document_id]
            doc_weights[term] = self._apply_tf(tf, doc_tf_m) * self._apply_idf(term, doc_idf_m)

        if not doc_weights:
            return 0.0

        if doc_norm_m == 'c':
            doc_norm = self._get_document_norm(document_id, doc_tf_m, doc_idf_m)
            if doc_norm > 0:
                doc_weights = {k: v / doc_norm for k, v in doc_weights.items()}

        return sum(query_tfs.get(t, 0.0) * w for t, w in doc_weights.items())

    def _get_document_norm(self, document_id, tf_mode, idf_mode):
        
        key = (document_id, tf_mode, idf_mode)
        if key in self._doc_norm_cache:
            return self._doc_norm_cache[key]
        total = 0.0
        for term, postings in self.index.items():
            tf = postings.get(document_id)
            if tf is None:
                continue
            w = self._apply_tf(tf, tf_mode) * self._apply_idf(term, idf_mode)
            total += w * w
        norm = math.sqrt(total)
        self._doc_norm_cache[key] = norm
        return norm

    def compute_socres_with_okapi_bm25(
        self, query, average_document_field_length, document_lengths
    ):
       
        candidate_docs = self.get_list_of_documents(query)
        scores = {}
        for doc_id in candidate_docs:
            scores[doc_id] = self.get_okapi_bm25_score(
                query, doc_id, average_document_field_length, document_lengths
            )
        return scores

    def get_okapi_bm25_score(
        self, query, document_id, average_document_field_length, document_lengths
    ):
        if average_document_field_length is None or average_document_field_length <= 0:
            average_document_field_length = 1.0

        dl = document_lengths.get(document_id, 0) if document_lengths else 0
        if dl <= 0:
            dl = 1

        k1 = self._BM25_K1
        b = self._BM25_B
        length_factor = k1 * (1 - b + b * dl / average_document_field_length)

        score = 0.0
        
        query_tfs = self.get_query_tfs(query)
        for term, q_tf in query_tfs.items():
            postings = self.index.get(term)
            if not postings or document_id not in postings:
                continue
            tf = postings[document_id]
            idf = self.get_idf(term)
            if idf <= 0:
                continue
            score += q_tf * idf * (tf * (k1 + 1)) / (tf + length_factor)
        return score

 
    def _prepare_collection_stats(self):
        
        if self._collection_frequencies is not None:
            return
        cf = {}
        total = 0
        for term, postings in self.index.items():
            s = sum(postings.values())
            cf[term] = s
            total += s
        self._collection_frequencies = cf
        self._collection_length = total

    def compute_scores_with_unigram_model(
        self, query, smoothing_method, document_lengths=None, alpha=0.5, lamda=0.5
    ):
        self._prepare_collection_stats()
        candidate_docs = self.get_list_of_documents(query)
        scores = {}
        for doc_id in candidate_docs:
            scores[doc_id] = self.compute_score_with_unigram_model(
                query, doc_id, smoothing_method, document_lengths, alpha, lamda
            )
        return scores

    def compute_score_with_unigram_model(
        self, query, document_id, smoothing_method, document_lengths, alpha, lamda
    ):
        
        dl = document_lengths.get(document_id, 0) if document_lengths else 0
        cl = self._collection_length or 1
        EPS = 1e-12

        mu = alpha if alpha and alpha > 1 else 2000

        log_prob = 0.0
        for term in query:
            tf = self.index.get(term, {}).get(document_id, 0)
            cf = self._collection_frequencies.get(term, 0)
            p_c = cf / cl if cl > 0 else 0.0

            if smoothing_method == 'naive':
                p = (tf / dl) if dl > 0 else 0.0
                log_prob += math.log(p) if p > 0 else math.log(EPS)

            elif smoothing_method == 'bayes':
                denom = dl + mu
                p = (tf + mu * p_c) / denom if denom > 0 else 0.0
                log_prob += math.log(p) if p > 0 else math.log(EPS)

            elif smoothing_method == 'mixture':
                p_d = (tf / dl) if dl > 0 else 0.0
                p = lamda * p_d + (1.0 - lamda) * p_c
                log_prob += math.log(p) if p > 0 else math.log(EPS)

            else:
                p = (tf / dl) if dl > 0 else 0.0
                log_prob += math.log(p) if p > 0 else math.log(EPS)

        return log_prob