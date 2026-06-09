import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))

from loader import load_file, load_directory, split_documents
from vectorstore import build_index

DATA_DIR = Path(__file__).parent.parent / "data"


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into FAISS index")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--file", type=str, help="Path to a single PDF or TXT file")
    group.add_argument("--dir",  type=str, help="Path to a directory of documents")
    args = parser.parse_args()

    if args.file:
        print(f"Loading file: {args.file}")
        docs = load_file(args.file)
    elif args.dir:
        print(f"Loading directory: {args.dir}")
        docs = load_directory(args.dir)
    else:
        print(f"Loading default data directory: {DATA_DIR}")
        if not any(DATA_DIR.iterdir()):
            print("ERROR: data/ folder is empty. Add some PDF or TXT files first.")
            sys.exit(1)
        docs = load_directory(str(DATA_DIR))

    if not docs:
        print("ERROR: No documents loaded. Check your files.")
        sys.exit(1)

    chunks = split_documents(docs)
    build_index(chunks)
    print("Done! You can now run: streamlit run app/dashboard.py")


if __name__ == "__main__":
    main()
