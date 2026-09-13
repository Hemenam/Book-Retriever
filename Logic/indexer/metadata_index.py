import json

try:
    from .index_reader import Index_reader
    from .indexes_enum import Indexes, Index_types
except ImportError:
    from index_reader import Index_reader
    from indexes_enum import Indexes, Index_types


class Metadata_index:


    def __init__(self, path='indexes/'):
        self.path = path
        self.documents = self.read_documents(path)
        self.metadata_index = self.create_metadata_index()
        self.store_metadata_index(path)

    def read_documents(self, path):
        return Index_reader(path, index_name=Indexes.DOCUMENTS).index

    def create_metadata_index(self):
        
        avg = {
            'characters':  self.get_average_document_field_length('characters'),
            'genres':      self.get_average_document_field_length('genres'),
            'description': self.get_average_document_field_length('description'),
        }
        return {
            'averge_document_length': avg,           
            'average_document_length': avg,         
            'document_count': len(self.documents),
        }

    def get_average_document_field_length(self, where):
       
        if not self.documents:
            return 0.0
        total = 0
        count = 0
        for _, doc in self.documents.items():
            if not isinstance(doc, dict):
                continue
            total += self._field_length(doc.get(where))
            count += 1
        return total / count if count else 0.0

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

    def store_metadata_index(self, path):
        file_path = (
            path + Indexes.DOCUMENTS.value + '_' + Index_types.METADATA.value + '_index.json'
        )
        with open(file_path, 'w', encoding='utf-8') as file:
            json.dump(self.metadata_index, file, indent=4)


if __name__ == "__main__":
    meta_index = Metadata_index('../../indexes/')