import hashlib
import itertools
import json
import random

import numpy as np


class MinHashLSH:
   
    _LARGE_PRIME = (1 << 31) - 1

    def __init__(self, documents, num_hashes):
        self.documents = documents
        self.num_hashes = num_hashes
        self._shingled_docs = None
        self._shingle_to_idx = None
        self._hash_a = None
        self._hash_b = None


    def shingle_document(self, document, k=2):
        
        shingles = set()
        if not document:
            return shingles
        tokens = document.split() if isinstance(document, str) else list(document)
        if len(tokens) < k:
            if tokens:
                shingles.add(' '.join(tokens))
            return shingles
        for i in range(len(tokens) - k + 1):
            shingles.add(' '.join(tokens[i:i + k]))
        return shingles

    def build_characteristic_matrix(self):
    
        all_shingles = set()
        doc_shingles = []
        for doc in self.documents:
            s = self.shingle_document(doc)
            doc_shingles.append(s)
            all_shingles |= s

        shingle_list = sorted(all_shingles)
        shingle_to_idx = {sh: i for i, sh in enumerate(shingle_list)}
        self._shingled_docs = doc_shingles
        self._shingle_to_idx = shingle_to_idx

        matrix = np.zeros((len(shingle_list), len(self.documents)), dtype=np.uint8)
        for j, shingles in enumerate(doc_shingles):
            for sh in shingles:
                matrix[shingle_to_idx[sh], j] = 1
        return matrix


    def _ensure_shingled(self):
        if self._shingled_docs is None:
            self.build_characteristic_matrix()

    def _ensure_hash_params(self):
     
        if self._hash_a is not None:
            return
        rng = np.random.default_rng(42)
        self._hash_a = rng.integers(1, self._LARGE_PRIME, size=self.num_hashes)
        self._hash_b = rng.integers(0, self._LARGE_PRIME, size=self.num_hashes)

    @staticmethod
    def _shingle_to_int(shingle):
        return int(hashlib.md5(shingle.encode('utf-8')).hexdigest(), 16)

    def min_hash_signature(self):
     
        self._ensure_shingled()
        self._ensure_hash_params()
        num_docs = len(self._shingled_docs)
        sig = np.full((self.num_hashes, num_docs), self._LARGE_PRIME, dtype=np.int64)

        for j, shingles in enumerate(self._shingled_docs):
            if not shingles:
                continue
            shingle_hashes = np.array(
                [self._shingle_to_int(sh) % self._LARGE_PRIME for sh in shingles],
                dtype=np.int64,
            )
            hashed = (self._hash_a[:, None] * shingle_hashes[None, :] + self._hash_b[:, None]) % self._LARGE_PRIME
            sig[:, j] = hashed.min(axis=1)
        return sig


    def lsh_buckets(self, signature, bands=10, rows_per_band=10):

        buckets = {}
        num_rows, num_docs = signature.shape
        for band_idx in range(bands):
            start = band_idx * rows_per_band
            end = min(start + rows_per_band, num_rows)
            if start >= end:
                break
            for doc_idx in range(num_docs):
                band_slice = tuple(int(x) for x in signature[start:end, doc_idx])
                key = (band_idx, band_slice)
                buckets.setdefault(key, []).append(doc_idx)
        return buckets

    def perform_lsh(self):
   
        num_bands = 25
        if self.num_hashes % num_bands != 0:
            num_bands = max(1, self.num_hashes // max(1, self.num_hashes // 25))
        signature = self.min_hash_signature()
        return self.lsh_buckets(signature, num_bands, self.num_hashes // num_bands)

   
    def jaccard_score(self, first_set, second_set):
    
        
        if not first_set and not second_set:
            return 1.0
        union = first_set | second_set
        if not union:
            return 0.0
        return len(first_set & second_set) / len(union)

    def jaccard_similarity_test(self, buckets, all_documents):

        
        correct_near_duplicates = 0
        all_near_duplicates = 0

        for bucket_id in buckets.keys():
            docs_in_this_bucket = buckets[bucket_id]
            unique_doc_ids = set(docs_in_this_bucket)
            if len(unique_doc_ids) > 1:
                combinations = list(itertools.combinations(unique_doc_ids, 2))
                for comb in combinations:
                    all_near_duplicates += 1
                    first_doc_id, second_doc_id = comb

                    first_shingled = self.shingle_document(all_documents[first_doc_id], 2)
                    second_shingled = self.shingle_document(all_documents[second_doc_id], 2)
                    near_score = self.jaccard_score(first_shingled, second_shingled)

                    current_score = 0
                    for _ in range(5):
                        random_doc_id = first_doc_id
                        while random_doc_id == first_doc_id or random_doc_id == second_doc_id:
                            random_doc_id = random.randint(0, len(all_documents) - 1)
                        random_shingled = self.shingle_document(all_documents[random_doc_id], 2)
                        random_score = self.jaccard_score(first_shingled, random_shingled)
                        if near_score > random_score:
                            current_score += 1

                    if current_score == 5:
                        correct_near_duplicates += 1

        denom = max(all_near_duplicates, 1)
        print("your final score in near duplicate detection:", correct_near_duplicates / denom)


def main():
    
    try:
        with open('./Logic/LSHFakeData.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
        documents = []
        print("Found the json file.")
        for d in data:
            desc_list = d.get('descriptions', [])
            if desc_list and isinstance(desc_list, list):
                documents.append(desc_list[0])
            else:
                documents.append(d.get('description', '') or d.get('text', ''))
    except FileNotFoundError:
        print("LSHFakeData.json not found — running on a tiny built-in demo.")
        documents = [
            "the quick brown fox jumps over the lazy dog",
            "the quick brown fox leaps over the lazy dog",
            "completely unrelated text about cooking pasta",
            "completely unrelated content about cooking pasta",
            "a third unique document with nothing in common",
            "a third unique document with absolutely nothing in common",
        ]

    lsh = MinHashLSH(documents, num_hashes=100)
    buckets = lsh.perform_lsh()
    lsh.jaccard_similarity_test(buckets, documents)


if __name__ == '__main__':
    main()