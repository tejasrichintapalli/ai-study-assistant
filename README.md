\# AI Study Assistant (RAG)



Ask questions about your PDF notes in English or Telugu and get answers with page citations.



\## Features

\- PDF upload and chunking with page numbers

\- Gemini embeddings with ChromaDB search

\- Gemini Vision OCR for garbled Telugu text

\- Refuses when the notes don't contain the answer

\- Streamlit interface



\## Tech stack

Python, Gemini API, ChromaDB, PyMuPDF, Streamlit



\## Run on Windows



&#x20;   python -m venv .venv

&#x20;   .venv\\Scripts\\python.exe -m pip install -r requirements.txt

&#x20;   copy .env.example .env

&#x20;   .venv\\Scripts\\streamlit.exe run app.py



Add your Gemini API key to `.env` before running.



\## Limitations

\- OCR text may contain mistakes

\- Accuracy has not yet been formally evaluated

\- Intended for local use



\## Credits

Telugu sample: from Telugu Wikipedia (https://te.wikipedia.org/wiki/తెలుగు), CC BY-SA.

