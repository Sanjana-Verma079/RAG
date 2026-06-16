from pathlib import Path
from typing import List, Any

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    Docx2txtLoader,
    JSONLoader,
)
from langchain_community.document_loaders.excel import (
    UnstructuredExcelLoader,
)


def load_all_documents(data_dir: str) -> List[Any]:
    """
    Load all supported files from the data directory and convert
    them into LangChain Document objects.

    Supported formats:
    - PDF
    - TXT
    - CSV
    - Excel (.xlsx, .xls)
    - Word (.docx)
    - JSON
    """

    data_path = Path(data_dir).resolve()

    print(f"[DEBUG] Data path: {data_path}")

    documents = []

    # ---------------- PDF ----------------
    pdf_files = list(data_path.glob("**/*.pdf"))

    print(
        f"[DEBUG] Found {len(pdf_files)} PDF files: {[str(f) for f in pdf_files]}"
    )

    for pdf_file in pdf_files:
        try:
            loader = PyPDFLoader(str(pdf_file))
            docs = loader.load()

            for doc in docs:
                doc.metadata["source_file"] = pdf_file.name
                doc.metadata["file_type"] = "pdf"

            documents.extend(docs)

        except Exception as e:
            print(f"Error loading {pdf_file}: {e}")

    # ---------------- TXT ----------------
    txt_files = list(data_path.glob("**/*.txt"))

    for txt_file in txt_files:
        try:
            loader = TextLoader(str(txt_file), encoding="utf-8")
            docs = loader.load()

            for doc in docs:
                doc.metadata["source_file"] = txt_file.name
                doc.metadata["file_type"] = "txt"

            documents.extend(docs)

        except Exception as e:
            print(f"Error loading {txt_file}: {e}")

    # ---------------- CSV ----------------
    csv_files = list(data_path.glob("**/*.csv"))

    for csv_file in csv_files:
        try:
            loader = CSVLoader(str(csv_file))
            docs = loader.load()

            for doc in docs:
                doc.metadata["source_file"] = csv_file.name
                doc.metadata["file_type"] = "csv"

            documents.extend(docs)

        except Exception as e:
            print(f"Error loading {csv_file}: {e}")

    # ---------------- Excel ----------------
    excel_files = list(data_path.glob("**/*.xlsx")) + list(
        data_path.glob("**/*.xls")
    )

    for excel_file in excel_files:
        try:
            loader = UnstructuredExcelLoader(str(excel_file))
            docs = loader.load()

            for doc in docs:
                doc.metadata["source_file"] = excel_file.name
                doc.metadata["file_type"] = "excel"

            documents.extend(docs)

        except Exception as e:
            print(f"Error loading {excel_file}: {e}")

    # ---------------- Word ----------------
    docx_files = list(data_path.glob("**/*.docx"))

    for docx_file in docx_files:
        try:
            loader = Docx2txtLoader(str(docx_file))
            docs = loader.load()

            for doc in docs:
                doc.metadata["source_file"] = docx_file.name
                doc.metadata["file_type"] = "docx"

            documents.extend(docs)

        except Exception as e:
            print(f"Error loading {docx_file}: {e}")

    # ---------------- JSON ----------------
    json_files = list(data_path.glob("**/*.json"))

    for json_file in json_files:
        try:
            loader = JSONLoader(
                file_path=str(json_file),
                jq_schema=".",
                text_content=False,
            )

            docs = loader.load()

            for doc in docs:
                doc.metadata["source_file"] = json_file.name
                doc.metadata["file_type"] = "json"

            documents.extend(docs)

        except Exception as e:
            print(f"Error loading {json_file}: {e}")

    print(f"\nLoaded {len(documents)} documents successfully.")

    return documents