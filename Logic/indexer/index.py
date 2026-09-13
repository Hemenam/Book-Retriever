import time
import os
import json
import copy

try:
    from .indexes_enum import Indexes
except ImportError:
    from indexes_enum import Indexes


class Index:


    def __init__(self, preprocessed_documents: list):
        self.preprocessed_documents = preprocessed_documents

        self.index = {
            Indexes.DOCUMENTS.value: self.index_documents(),
            Indexes.CHARACTERS.value: self.index_characters(),
            Indexes.GENRES.value: self.index_genres(),
            Indexes.DESCRIPTIONS.value: self.index_descriptions(),
        }

    @staticmethod
    def _tokens_from_field(field_value):
        
        if field_value is None:
            return
        if isinstance(field_value, str):
            for tok in field_value.split():
                if tok:
                    yield tok
        elif isinstance(field_value, list):
            for item in field_value:
                if isinstance(item, str):
                    for tok in item.split():
                        if tok:
                            yield tok
                elif isinstance(item, list):
                    for tok in item:
                        if isinstance(tok, str) and tok:
                            yield tok
                else:
                    s = str(item)
                    if s:
                        yield s

    def index_documents(self):
        
        current_index = {}
        for doc in self.preprocessed_documents:
            doc_id = doc.get('id') if isinstance(doc, dict) else None
            if doc_id is None:
                continue
            current_index[str(doc_id)] = doc
        return current_index

    def _build_field_index(self, field_name):
        
        index = {}
        for doc in self.preprocessed_documents:
            if not isinstance(doc, dict):
                continue
            doc_id = str(doc.get('id', ''))
            if not doc_id:
                continue
            for tok in self._tokens_from_field(doc.get(field_name)):
                if tok not in index:
                    index[tok] = {}
                index[tok][doc_id] = index[tok].get(doc_id, 0) + 1
        return index

    def index_characters(self):
        return self._build_field_index('characters')

    def index_genres(self):
        return self._build_field_index('genres')

    def index_descriptions(self):
        return self._build_field_index('description')

    def get_posting_list(self, word: str, index_type: str):

        try:
            return list(self.index[index_type][word].keys())
        except (KeyError, AttributeError):
            return []

    def add_document_to_index(self, document: dict):
        
        if not isinstance(document, dict):
            return
        doc_id = document.get('id')
        if doc_id is None:
            return
        doc_id = str(doc_id)

        self.index[Indexes.DOCUMENTS.value][doc_id] = document

        for field_name, idx_key in (
            ('characters', Indexes.CHARACTERS.value),
            ('genres', Indexes.GENRES.value),
            ('description', Indexes.DESCRIPTIONS.value),
        ):
            for tok in self._tokens_from_field(document.get(field_name)):
                if tok not in self.index[idx_key]:
                    self.index[idx_key][tok] = {}
                self.index[idx_key][tok][doc_id] = (
                    self.index[idx_key][tok].get(doc_id, 0) + 1
                )

    def remove_document_from_index(self, document_id: str):
        
        doc_id = str(document_id)
        self.index[Indexes.DOCUMENTS.value].pop(doc_id, None)

        for idx_key in (
            Indexes.CHARACTERS.value,
            Indexes.GENRES.value,
            Indexes.DESCRIPTIONS.value,
        ):
            empty_terms = []
            for term, postings in self.index[idx_key].items():
                if doc_id in postings:
                    del postings[doc_id]
                    if not postings:
                        empty_terms.append(term)
            for term in empty_terms:
                del self.index[idx_key][term]

    def delete_dummy_keys(self, index_before_add, index, key):
        if len(index_before_add[index][key]) == 0:
            del index_before_add[index][key]

    def check_if_key_exists(self, index_before_add, index, key):
        if not index_before_add[index].__contains__(key):
            index_before_add[index].setdefault(key, {})

    def check_add_remove_is_correct(self):
        
        dummy_document = {
            'id': '100',
            'characters': ['sandman', 'robin'],
            'genres': ['mystery', 'crime'],
            'description': 'good'
        }

        index_before_add = copy.deepcopy(self.index)
        self.add_document_to_index(dummy_document)
        index_after_add = copy.deepcopy(self.index)

        if index_after_add[Indexes.DOCUMENTS.value]['100'] != dummy_document:
            print('Add is incorrect, document')
            return

        self.check_if_key_exists(index_before_add, Indexes.CHARACTERS.value, 'sandman')
        if (set(index_after_add[Indexes.CHARACTERS.value]['sandman']).difference(
                set(index_before_add[Indexes.CHARACTERS.value]['sandman']))
                != {dummy_document['id']}):
            print('Add is incorrect, sandman')
            return

        self.check_if_key_exists(index_before_add, Indexes.CHARACTERS.value, 'robin')
        if (set(index_after_add[Indexes.CHARACTERS.value]['robin']).difference(
                set(index_before_add[Indexes.CHARACTERS.value]['robin']))
                != {dummy_document['id']}):
            print('Add is incorrect, robin')
            return

        self.check_if_key_exists(index_before_add, Indexes.GENRES.value, 'mystery')
        if (set(index_after_add[Indexes.GENRES.value]['mystery']).difference(
                set(index_before_add[Indexes.GENRES.value]['mystery']))
                != {dummy_document['id']}):
            print('Add is incorrect, mystery')
            return

        self.check_if_key_exists(index_before_add, Indexes.GENRES.value, 'crime')
        if (set(index_after_add[Indexes.GENRES.value]['crime']).difference(
                set(index_before_add[Indexes.GENRES.value]['crime']))
                != {dummy_document['id']}):
            print('Add is incorrect, crime')
            return

        self.check_if_key_exists(index_before_add, Indexes.DESCRIPTIONS.value, 'good')
        if (set(index_after_add[Indexes.DESCRIPTIONS.value]['good']).difference(
                set(index_before_add[Indexes.DESCRIPTIONS.value]['good']))
                != {dummy_document['id']}):
            print('Add is incorrect, good')
            return

        self.delete_dummy_keys(index_before_add, Indexes.CHARACTERS.value, 'sandman')
        self.delete_dummy_keys(index_before_add, Indexes.CHARACTERS.value, 'robin')
        self.delete_dummy_keys(index_before_add, Indexes.GENRES.value, 'mystery')
        self.delete_dummy_keys(index_before_add, Indexes.GENRES.value, 'crime')
        self.delete_dummy_keys(index_before_add, Indexes.DESCRIPTIONS.value, 'good')

        print('Add is correct')

        self.remove_document_from_index('100')
        index_after_remove = copy.deepcopy(self.index)

        if index_after_remove == index_before_add:
            print('Remove is correct')
        else:
            print('Remove is incorrect')

    
    def store_index(self, path: str = './indexes/', index_name: str = None):
        
        if not os.path.exists(path):
            os.makedirs(path)

        if index_name not in self.index:
            raise ValueError('Invalid index name')

        file_path = os.path.join(path, f'{index_name}_index.json')
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.index[index_name], f, indent=2, ensure_ascii=False)

    def load_index(self, path: str):

        if not os.path.isdir(path):
            return
        for fname in os.listdir(path):
            if not fname.endswith('_index.json'):
                continue
            name = fname[: -len('_index.json')]
            if name not in (
                Indexes.DOCUMENTS.value,
                Indexes.CHARACTERS.value,
                Indexes.GENRES.value,
                Indexes.DESCRIPTIONS.value,
            ):
                continue
            with open(os.path.join(path, fname), 'r', encoding='utf-8') as f:
                self.index[name] = json.load(f)

    def check_if_index_loaded_correctly(self, index_type: str, loaded_index: dict):
        print('comparing indexes')
        return self.index[index_type] == loaded_index

    def check_if_indexing_is_good(self, index_type: str, check_word: str = 'good'):

        def _contains_token(field, token):
            
            if isinstance(field, str):
                return token in field.split()
            if isinstance(field, list):
                return token in field
            return False

        start = time.time()
        docs = []
        for document in self.preprocessed_documents:
            if index_type not in document or document[index_type] is None:
                continue

            for field in document[index_type]:
                if _contains_token(field, check_word):
                    docs.append(document['id'])
                    break

            if len(docs) == 3:
                break
        brute_force_time = time.time() - start

        start = time.time()
        posting_list = self.get_posting_list(check_word, index_type)
        implemented_time = time.time() - start

        print('Brute force time: ', brute_force_time)
        print('Implemented time: ', implemented_time)

        if set(docs).issubset(set(posting_list)):
            print('Indexing is correct')
            if implemented_time < brute_force_time:
                print('Indexing is good')
                return True
            print('Indexing is bad')
            return False
        print('Indexing is wrong')
        return False


def main():
   
    with open('preprocessed.json', 'r', encoding='utf-8') as f:
        documents = json.load(f)

    indexer = Index(documents)
    indexer.check_add_remove_is_correct()
    print(indexer.check_if_indexing_is_good(Indexes.CHARACTERS.value))
    for name in (
        Indexes.DOCUMENTS.value,
        Indexes.CHARACTERS.value,
        Indexes.GENRES.value,
        Indexes.DESCRIPTIONS.value,
    ):
        indexer.store_index(path='../../indexes/', index_name=name)


if __name__ == '__main__':
    main()