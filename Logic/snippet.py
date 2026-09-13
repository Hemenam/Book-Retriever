import string
from collections import deque
from typing import Callable, List, Tuple


_PUNCT_CHARS = set(string.punctuation)


def _strip_outer_punct(token: str) -> str:
    return token.strip(string.punctuation)


class Snippet:


    def __init__(
        self,
        normalize_function: Callable,
        remove_stopword_function: Callable,
        number_of_words_on_each_side: int = 5,
    ):
        self.number_of_words_on_each_side = number_of_words_on_each_side
        self.normalize = normalize_function
        self.remove_stopword = remove_stopword_function
        self.win_size = (2 * number_of_words_on_each_side) + 1

 
    def find_snippet(self, raw_doc: str, query: str) -> Tuple[str, List[str]]:
        if not raw_doc:
            return "", []
        if not query:
            return "", []

        if callable(self.remove_stopword):
            query_tokens = self.remove_stopword(query)
        elif isinstance(query, str):
            query_tokens = query.split()
        else:
            query_tokens = list(query)

        if not query_tokens:
            return "", []

        query_norm_map = {}  
        for t in query_tokens:
            if not isinstance(t, str) or not t:
                continue
            stem = self.normalize(_strip_outer_punct(t).lower()) if callable(self.normalize) else t.lower()
            if stem:
                query_norm_map.setdefault(stem, t)
        query_set = set(query_norm_map.keys())
        if not query_set:
            return "", list(query_tokens)

        doc_tokens = raw_doc.split()
        if callable(self.normalize):
            normalized_cache = [
                self.normalize(_strip_outer_punct(tok).lower()) for tok in doc_tokens
            ]
        else:
            normalized_cache = [_strip_outer_punct(tok).lower() for tok in doc_tokens]

        present_stems = set(normalized_cache)
        not_exist_words = [
            orig for stem, orig in query_norm_map.items() if stem not in present_stems
        ]

        if not (query_set & present_stems):
            return "", not_exist_words

        windows = self._identify_best_windows(doc_tokens, normalized_cache, query_set)
        merged = self._merge_windows(windows)
        snippet_text = self._create_snippet_text(doc_tokens, normalized_cache, merged, query_set)
        return snippet_text, not_exist_words

    
    def _identify_best_windows(
        self, doc_tokens: list, normalized_cache: list, query_set: set
    ) -> List[Tuple[int, int]]:

        if not doc_tokens:
            return []
        n = len(doc_tokens)
        k = self.number_of_words_on_each_side

        windows = []
        for i, norm in enumerate(normalized_cache):
            if norm in query_set:
                start = max(0, i - k)
                end = min(n - 1, i + k)
                windows.append((start, end))
        return windows

    def _merge_windows(self, windows: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        if not windows:
            return []
        sorted_w = sorted(windows)
        merged = [sorted_w[0]]
        for start, end in sorted_w[1:]:
            last_start, last_end = merged[-1]
            
            if start <= last_end + 1:
                merged[-1] = (last_start, max(last_end, end))
            else:
                merged.append((start, end))
        return merged

    def _create_snippet_text(
        self,
        doc_tokens: list,
        normalized_cache: list,
        merged_windows: List[Tuple[int, int]],
        query_set: set,
    ) -> str:
        if not merged_windows:
            return ""

        n = len(doc_tokens)
        pieces = []
        for start, end in merged_windows:
            s = max(0, start)
            e = min(n - 1, end)
            buf = []
            for j in range(s, e + 1):
                tok = doc_tokens[j]
                if normalized_cache[j] in query_set:
                    buf.append(f"***{tok}***")
                else:
                    buf.append(tok)
            pieces.append(' '.join(buf))

        first_start = merged_windows[0][0]
        last_end = merged_windows[-1][1]
        result = ' ... '.join(pieces)
        if first_start > 0:
            result = '... ' + result
        if last_end < n - 1:
            result = result + ' ...'
        return result