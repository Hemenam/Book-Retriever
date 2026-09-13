import os
import pickle
import re

_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


class SpellCorrection:


    def __init__(self, all_documents=None, load_path=None, save_path=None):
        if load_path and os.path.exists(load_path):
            self.load(load_path)
        elif all_documents is not None:
            self.all_k_gram_words, self.word_counter = self.k_gramming_and_counting(all_documents)
            if save_path:
                try:
                    self.save(save_path)
                except OSError:
                    pass
        else:
            self.all_k_gram_words = {}
            self.word_counter = {}

    # K-gram helpers
    def k_gram_word(self, word, k=2):
  
        if not word:
            return set()
        padded = '$' + word + '$'
        if len(padded) < k:
            return {padded}
        return {padded[i:i + k] for i in range(len(padded) - k + 1)}

    def jaccard_score(self, first_set, second_set):
        if not first_set and not second_set:
            return 1.0
        union = first_set | second_set
        if not union:
            return 0.0
        return len(first_set & second_set) / len(union)

    # Index construction
    def k_gramming_and_counting(self, all_documents):


        all_k_gram_words = {}
        word_counter = {}

        for doc in all_documents:
            if isinstance(doc, str):
                words = _TOKEN_RE.findall(doc.lower())
            elif isinstance(doc, list):
                words = []
                for item in doc:
                    if isinstance(item, str):
                        words.extend(_TOKEN_RE.findall(item.lower()))
            else:
                continue

            for w in words:
                if not w:
                    continue
                word_counter[w] = word_counter.get(w, 0) + 1
                if w not in all_k_gram_words:
                    all_k_gram_words[w] = self.k_gram_word(w)

        return all_k_gram_words, word_counter


    def save(self, path):
        data = {
            'all_k_gram_words': self.all_k_gram_words,
            'word_counter': self.word_counter,
        }
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(data, f)

    def load(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.all_k_gram_words = data['all_k_gram_words']
            self.word_counter = data['word_counter']

  
    def find_nearest_words(self, word):

        if not word or not self.all_k_gram_words:
            return []

        query_grams = self.k_gram_word(word)
        if not query_grams:
            return []

        scored = []
        for vocab_word, vocab_grams in self.all_k_gram_words.items():
            score = self.jaccard_score(query_grams, vocab_grams)
            if score > 0:
                scored.append((vocab_word, score))

        if not scored:
            return []

        scored.sort(key=lambda x: x[1], reverse=True)
        top5 = scored[:5]

        max_tf = max((self.word_counter.get(w, 0) for w, _ in top5), default=0) or 1
        reranked = []
        for w, jacc in top5:
            tf_norm = self.word_counter.get(w, 0) / max_tf
            reranked.append((w, jacc + tf_norm))

        reranked.sort(key=lambda x: x[1], reverse=True)
        return [w for w, _ in reranked]

    def spell_check(self, query):

        if not isinstance(query, str) or not query:
            return query

        out = []
  
        for raw in query.split():
            stripped = raw.strip(".,!?;:\"'()[]{}").lower()
            if not stripped:
                out.append(raw)
                continue
            if stripped in self.word_counter:
                out.append(raw)
                continue
            candidates = self.find_nearest_words(stripped)
            out.append(candidates[0] if candidates else raw)
        return ' '.join(out)