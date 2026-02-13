# MLflow Chunking Experiments

This project contains 4 different approaches to processing PDF files, each logged as a separate experiment in MLflow.

## Approaches

1.  **Structure Aware Chunker** (`approach_structure_aware.py`): Uses PyMuPDF and Tesseract OCR to identify headings, lists, and paragraphs for semantic chunking.
2.  **Unstructured Semantic Chunker** (`approach_unstructured_semantic.py`): Uses the `unstructured` library's `hi_res` strategy and `chunk_by_title`.
3.  **Unstructured Tesseract Chunker** (`approach_unstructured_tesseract.py`): specifically uses Tesseract with the `unstructured` library.
4.  **Optimized RAG Chunker** (`approach_optimized_rag.py`): A refined version of the Unstructured chunker featuring text cleaning, recursive splitting, and deduplication.

## Logging

-   **Console Logging**: Real-time progress updates.
-   **File Logging**: Detailed logs stored in the `logs/` directory.
-   **MLflow**: Metrics (total chunks, execution time), parameters, and markdown reports are logged to MLflow.

## How to Run

1.  Ensure your PDF files are in the `data/` folder.
2.  Run the PowerShell script to execute all experiments:
    ```powershell
    .\run_experiments.ps1
    ```
3.  View the results in MLflow UI:
    ```bash
    .\venv\Scripts\mlflow ui
    ```

## Reports
Individual markdown reports for each run are saved in the `reports/` folder and also uploaded to MLflow as artifacts.
