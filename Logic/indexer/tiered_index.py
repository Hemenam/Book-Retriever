
import json
 
try:
    from .indexes_enum import Indexes, Index_types
    from .index_reader import Index_reader
except ImportError:
    from indexes_enum import Indexes, Index_types
    from index_reader import Index_reader
 
 
class Tiered_index:

 
    def __init__(self, path="indexes/"):
        self.index = {
            Indexes.CHARACTERS:   Index_reader(path, index_name=Indexes.CHARACTERS).index,
            Indexes.GENRES:       Index_reader(path, index_name=Indexes.GENRES).index,
            Indexes.DESCRIPTIONS: Index_reader(path, index_name=Indexes.DESCRIPTIONS).index,
        }
        
        self.tiered_index = {
            Indexes.CHARACTERS:   self.convert_to_tiered_index(3,  2, Indexes.CHARACTERS),
            Indexes.DESCRIPTIONS: self.convert_to_tiered_index(10, 5, Indexes.DESCRIPTIONS),
            Indexes.GENRES:       self.convert_to_tiered_index(1,  0, Indexes.GENRES),
        }
        self.store_tiered_index(path, Indexes.CHARACTERS)
        self.store_tiered_index(path, Indexes.DESCRIPTIONS)
        self.store_tiered_index(path, Indexes.GENRES)
 
    def convert_to_tiered_index(
        self, first_tier_threshold: int, second_tier_threshold: int, index_name
    ):
        if index_name not in self.index:
            raise ValueError("Invalid index type")
        if second_tier_threshold > first_tier_threshold:
            raise ValueError("second_tier_threshold must be <= first_tier_threshold")
 
        current_index = self.index[index_name]
        first_tier, second_tier, third_tier = {}, {}, {}
 
        for term, postings in current_index.items():
            first, second, third = {}, {}, {}
            for doc_id, tf in postings.items():
                if tf >= first_tier_threshold:
                    first[doc_id] = tf
                elif tf >= second_tier_threshold:
                    second[doc_id] = tf
                else:
                    third[doc_id] = tf
            if first:
                first_tier[term] = first
            if second:
                second_tier[term] = second
            if third:
                third_tier[term] = third
 
        return {
            "first_tier":  first_tier,
            "second_tier": second_tier,
            "third_tier":  third_tier,
        }
 
    def store_tiered_index(self, path, index_name):
        file_path = (
            path + index_name.value + "_" + Index_types.TIERED.value + "_index.json"
        )
        with open(file_path, "w", encoding='utf-8') as file:
            json.dump(self.tiered_index[index_name], file, indent=4)
 
 
if __name__ == "__main__":
    tiered = Tiered_index(path="../../indexes/")
 
