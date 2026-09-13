import json

try:
    from .indexes_enum import Indexes, Index_types
    from .index_reader import Index_reader
except ImportError:
    from indexes_enum import Indexes, Index_types
    from index_reader import Index_reader


class DocumentLengthsIndex:
    """
    For every (field, document) pair, computes and stores |field_value|
    in tokens. BM25 and length-normalized scoring need this.
    """

    def __init__(self, path='indexes/'):
        self.documents_index = Index_reader(path, index_name=Indexes.DOCUMENTS).index

        self.document_length_index = {
            Indexes.CHARACTERS: self.get_documents_length(Indexes.CHARACTERS.value),
            Indexes.GENRES: self.get_documents_length(Indexes.GENRES.value),
            Indexes.DESCRIPTIONS: self.get_documents_length(Indexes.DESCRIPTIONS.value),
        }
        self.store_document_lengths_index(path, Indexes.CHARACTERS)
        self.store_document_lengths_index(path, Indexes.GENRES)
        self.store_document_lengths_index(path, Indexes.DESCRIPTIONS)

    def get_documents_length(self, where):
        
        lengths = {}
        for doc_id, doc in self.documents_index.items():
            if not isinstance(doc, dict):
                lengths[doc_id] = 0
                continue
            value = doc.get(where)
            lengths[doc_id] = self._field_length(value)
        return lengths

    @staticmethod
    def _field_length(value):
        if value is None:
            return 0
        if isinstance(value, str):
            return len(value.split())
        if isinstance(value, list):
            total = 0
            for item in value:
                if isinstance(item, str):
                    total += len(item.split())
                elif isinstance(item, list):
                    total += len(item)
                else:
                    total += 1
            return total
        return 0

    def store_document_lengths_index(self, path, index_name):
        
        file_path = (
            path + index_name.value + '_' + Index_types.DOCUMENT_LENGTH.value + '_index.json'
        )
        with open(file_path, 'w', encoding='utf-8') as file:
            json.dump(self.document_length_index[index_name], file, indent=4)


if __name__ == '__main__':
    document_lengths_index = DocumentLengthsIndex('../../indexes/')
    print('Document lengths index stored successfully.')