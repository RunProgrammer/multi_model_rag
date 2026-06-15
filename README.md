# Agentic Multimodal RAG System

Learning assignment for an end-to-end multimodal RAG app using Streamlit and Gemini.

## Features

- PDF upload with text extraction
- Image upload with OCR
- Audio upload with speech-to-text
- Video upload with audio extraction plus speech-to-text
- Persistent Chroma vector database with metadata
- Built-in local hash embeddings by default, so indexing works without API keys or model downloads
- Unified searchable knowledge base
- Gemini grounded chat answers
- Retrieved evidence, source references, and agent decision flow
- Cache survives app reloads in `.rag_cache`

## Run

```powershell
python -m venv venv
.\venv\Scripts\activate
set GOOGLE_API_KEY=your_gemini_api_key
streamlit run app.py
```

Optional model settings:

```powershell
set GEMINI_CHAT_MODEL=gemini-1.5-flash
```

Optional Gemini embeddings instead of local embeddings:

```powershell
set USE_GEMINI_EMBEDDINGS=1
set GEMINI_EMBEDDING_MODEL=text-embedding-004
```

## Notes

- OCR uses Tesseract. Install the Tesseract desktop program if image OCR fails.
- Video audio and frame extraction use PyAV, so no separate `ffmpeg.exe` PATH setup is needed.
- Speech-to-text uses `faster-whisper`; the first run may download the selected Whisper model.
- If no Gemini key is configured, the app still stores files and retrieves evidence, but chat synthesis asks you to add the API key.
