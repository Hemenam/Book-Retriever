
import json
import os
import sys

from Logic.preprocess import csv_to_json, preprocess_docs
from Logic.indexer import (
    Index,
    Indexes,
    DocumentLengthsIndex,
    Metadata_index,
    Tiered_index,
)


def main(
    csv_path='top_3000_rated_books.csv',
    crawled_json='crawled.json',
    preprocessed_json='preprocessed.json',
    index_dir='indexes/',
):
    # 1. CSV -> JSON
    if os.path.exists(csv_path):
        print(f"[1/4] Converting {csv_path} -> {crawled_json}")
        csv_to_json(csv_path, crawled_json)
    elif os.path.exists(crawled_json):
        print(f"[1/4] {csv_path} not found; using existing {crawled_json}.")
    else:
        print(
            f"[error] Neither {csv_path} nor {crawled_json} exists. "
            "Extract top_3000_rated_books.csv from the .rar and place it "
            "in the project root, then re-run."
        )
        sys.exit(1)

    # 2. Preprocess
    print(f"[2/4] Preprocessing documents in {crawled_json}")
    with open(crawled_json, 'r', encoding='utf-8') as f:
        docs = json.load(f)
    preprocess_docs(docs)
    with open(preprocessed_json, 'w', encoding='utf-8') as f:
        json.dump(docs, f, ensure_ascii=False)

    # 3.base inverted indexes
    print(f"[3/4] Building inverted indexes -> {index_dir}")
    os.makedirs(index_dir, exist_ok=True)
    indexer = Index(docs)

    # sanity checks 
    indexer.check_add_remove_is_correct()

    for name in (
        Indexes.DOCUMENTS.value,
        Indexes.CHARACTERS.value,
        Indexes.GENRES.value,
        Indexes.DESCRIPTIONS.value,
    ):
        indexer.store_index(path=index_dir, index_name=name)

    # 4.indexes
    print("[4/4] Building document-length, metadata, and tiered indexes")
    DocumentLengthsIndex(index_dir)
    Metadata_index(index_dir)
    Tiered_index(path=index_dir)

    print()
    print(f"Done. Indexes are in {index_dir}.")
    print("Run the demo:  python Logic/Search.py")
    print("Or launch UI:  streamlit run UI/main.py")


if __name__ == '__main__':
    main()


    