import hashlib
import gc
import json
import math
import os
import re
import shutil
import tempfile
import wave
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import av
import chromadb
import fitz
import pytesseract
import streamlit as st
from faster_whisper import WhisperModel
from google import genai
from google.genai import errors as genai_errors
from PIL import Image
from PIL import ImageOps
from dotenv import load_dotenv

load_dotenv() 


APP_DIR = Path(__file__).parent
CACHE_DIR = APP_DIR / ".rag_cache"
UPLOAD_DIR = CACHE_DIR / "uploads"
CHROMA_DIR = CACHE_DIR / "chroma"
CHAT_HISTORY_PATH = CACHE_DIR / "chat_history.json"
COLLECTION_NAME = "multimodal_knowledge_base"

SUPPORTED_TYPES = [
    "pdf",
    "png",
    "jpg",
    "jpeg",
    "webp",
    "wav",
    "mp3",
    "m4a",
    "aac",
    "mp4",
    "mov",
    "mkv",
]


class GeminiEmbeddingFunction:
    def __init__(self, api_key: str, model_name: str):
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    @staticmethod
    def name() -> str:
        return "gemini_genai"

    def get_config(self) -> Dict[str, Any]:
        return {"model_name": self.model_name}

    @staticmethod
    def build_from_config(config: Dict[str, Any]):
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY or GEMINI_API_KEY is required for Gemini embeddings.")
        return GeminiEmbeddingFunction(
            api_key=api_key,
            model_name=config.get("model_name", "text-embedding-004"),
        )

    def __call__(self, input: List[str] | str) -> List[List[float]]:
        if isinstance(input, str):
            input = [input]
        response = self.client.models.embed_content(
            model=self.model_name,
            contents=input,
        )
        return [embedding.values for embedding in response.embeddings]



class LocalHashEmbeddingFunction:
    def __init__(self, dimensions: int = 384):
        self.dimensions = dimensions

    @staticmethod
    def name() -> str:
        return "local_hash_v3"

    def get_config(self) -> Dict[str, Any]:
        return {"dimensions": self.dimensions}

    @staticmethod
    def build_from_config(config: Dict[str, Any]):
        return LocalHashEmbeddingFunction(
            dimensions=int(config.get("dimensions", 384))
        )

    # For inserting documents
    def embed_documents(self, input: List[str] | str) -> List[List[float]]:
        if isinstance(input, str):
            input = [input]
        return [self._embed_text(text) for text in input]

    # For querying
    def embed_query(self, input: List[str] | str) -> List[List[float]]:
        if isinstance(input, str):
            input = [input]
        return [self._embed_text(text) for text in input]

    # Backward compatibility
    def __call__(self, input: List[str] | str) -> List[List[float]]:
        return self.embed_documents(input)

    def _embed_text(self, text: str) -> List[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())

        for token in tokens:
            digest = hashlib.blake2b(
                token.encode("utf-8"),
                digest_size=8
            ).digest()

            bucket = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign

        norm = math.sqrt(sum(value * value for value in vector))

        if norm == 0:
            return vector

        return [value / norm for value in vector]
    


def ensure_dirs() -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)


def active_collection_name() -> str:
    suffix = "gemini" if os.getenv("USE_GEMINI_EMBEDDINGS") == "1" else "local"
    if suffix == "local":
        return f"{COLLECTION_NAME}_local_hash_v3"
    return f"{COLLECTION_NAME}_{suffix}"


def active_chroma_dir() -> Path:
    return CHROMA_DIR / active_collection_name()


def _build_collection():
    import shutil, gc, time

    gemini_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if os.getenv("USE_GEMINI_EMBEDDINGS") == "1" and gemini_key:
        embedder = GeminiEmbeddingFunction(
            api_key=gemini_key,
            model_name=os.getenv("GEMINI_EMBEDDING_MODEL", "text-embedding-004"),
        )
    else:
        embedder = LocalHashEmbeddingFunction()

    last_error = None
    for attempt in range(3):
        try:
            ensure_dirs()
            active_chroma_dir().mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(active_chroma_dir()))
            return client.get_or_create_collection(
                name=active_collection_name(),
                embedding_function=embedder,
                metadata={"hnsw:space": "cosine"},
            )
        except ValueError as exc:
            last_error = exc
            shutil.rmtree(active_chroma_dir(), ignore_errors=True)
            gc.collect()
            time.sleep(0.5)
            active_chroma_dir().mkdir(parents=True, exist_ok=True)

    raise RuntimeError(f"Could not initialize ChromaDB after 3 attempts: {last_error}")

def get_collection():
    if "_chroma_collection" not in st.session_state:
        st.session_state._chroma_collection = _build_collection()
    return st.session_state._chroma_collection


def reset_collection_connection() -> None:
    st.session_state.pop("_chroma_collection", None)
    gc.collect()


def clear_cache() -> None:
    reset_collection_connection()
    st.cache_resource.clear()
    st.session_state.messages = []
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
    ensure_dirs()
    save_chat_history([])


def clear_knowledge_base() -> int:
    collection = get_collection()
    count = collection.count()
    if count == 0:
        return 0

    existing = collection.get(limit=count)
    ids = existing.get("ids", [])
    for start in range(0, len(ids), 500):
        collection.delete(ids=ids[start : start + 500])
    return len(ids)

@st.cache_resource
def get_whisper_model(model_size: str):
    return WhisperModel(model_size, device="cpu", compute_type="int8")


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 180) -> List[str]:
    text = " ".join(text.split())
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def save_upload(uploaded_file) -> Tuple[Path, str]:
    data = uploaded_file.getvalue()
    digest = file_hash(data)
    suffix = Path(uploaded_file.name).suffix.lower()
    target = UPLOAD_DIR / f"{digest}{suffix}"
    if not target.exists():
        target.write_bytes(data)
    return target, digest


def extract_pdf(path: Path) -> List[Dict[str, Any]]:
    docs = []
    with fitz.open(path) as pdf:
        for page_no, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            extraction_method = "pdf text"
            if not text:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                text = pytesseract.image_to_string(image).strip()
                extraction_method = "pdf page OCR"
            if text:
                docs.append(
                    {
                        "text": text,
                        "locator": f"page {page_no}",
                        "details": {"page": page_no, "extraction_method": extraction_method},
                    }
                )
    return docs


def extract_image(path: Path) -> List[Dict[str, Any]]:
    image = Image.open(path)
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size

    # Larger, high-contrast input usually gives Tesseract a better chance.
    ocr_image = ImageOps.grayscale(image)
    if max(width, height) < 1600:
        ocr_image = ocr_image.resize((width * 2, height * 2))

    text = pytesseract.image_to_string(ocr_image).strip()
    if not text:
        text = (
            f"Image file {path.name} was uploaded. OCR did not find readable text. "
            f"Image size is {width}x{height} pixels."
        )
    return [
        {
            "text": text,
            "locator": "image OCR",
            "details": {"width": width, "height": height},
        }
    ]


def transcribe_audio(path: Path, model_size: str) -> List[Dict[str, Any]]:
    model = get_whisper_model(model_size)
    segments, info = model.transcribe(str(path), beam_size=5)
    docs = []
    for index, segment in enumerate(segments, start=1):
        text = segment.text.strip()
        if text:
            docs.append(
                {
                    "text": text,
                    "locator": f"{segment.start:.1f}s-{segment.end:.1f}s",
                    "details": {
                        "segment": index,
                        "start_seconds": round(segment.start, 2),
                        "end_seconds": round(segment.end, 2),
                        "language": info.language,
                    },
                }
            )
    return docs


def extract_video_audio(path: Path) -> Path:
    audio_path = CACHE_DIR / f"{path.stem}.wav"
    if audio_path.exists():
        return audio_path

    with av.open(str(path)) as container:
        audio_stream = next((stream for stream in container.streams if stream.type == "audio"), None)
        if audio_stream is None:
            raise ValueError("No audio stream found in this video.")

        resampler = av.audio.resampler.AudioResampler(
            format="s16",
            layout="mono",
            rate=16000,
        )
        with wave.open(str(audio_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)

            for packet in container.demux(audio_stream):
                for frame in packet.decode():
                    resampled = resampler.resample(frame)
                    if not isinstance(resampled, list):
                        resampled = [resampled]
                    for audio_frame in resampled:
                        wav_file.writeframes(audio_frame.to_ndarray().tobytes())

    return audio_path


def extract_video_frames(path: Path) -> List[Dict[str, Any]]:
    docs = []
    try:
        with av.open(str(path)) as container:
            video_stream = next((stream for stream in container.streams if stream.type == "video"), None)
            if video_stream is None:
                return docs

            duration = 0.0
            if container.duration:
                duration = float(container.duration / av.time_base)
            timestamps = [0.0]
            if duration > 4:
                timestamps.append(duration / 2)
            if duration > 10:
                timestamps.append(max(duration - 2, 0.0))

        for index, timestamp in enumerate(timestamps, start=1):
            frame_path = CACHE_DIR / f"{path.stem}_frame_{index}.jpg"
            save_video_frame(path, timestamp, frame_path)
            image_docs = extract_image(frame_path)
            for doc in image_docs:
                doc["locator"] = f"video frame OCR at {timestamp:.1f}s"
                doc["details"]["frame_seconds"] = round(timestamp, 2)
                docs.append(doc)
    except Exception:
        return docs
    return docs


def save_video_frame(path: Path, timestamp: float, frame_path: Path) -> None:
    with av.open(str(path)) as container:
        video_stream = next((stream for stream in container.streams if stream.type == "video"), None)
        if video_stream is None:
            raise ValueError("No video stream found.")

        seek_target = int(timestamp / av.time_base)
        container.seek(seek_target, any_frame=False, backward=True, stream=video_stream)
        for frame in container.decode(video_stream):
            frame_time = float(frame.pts * frame.time_base) if frame.pts is not None else 0.0
            if frame_time + 0.25 >= timestamp:
                image = frame.to_image()
                image.save(frame_path)
                return

        container.seek(0)
        for frame in container.decode(video_stream):
            frame.to_image().save(frame_path)
            return
    raise ValueError("Could not decode a video frame.")


def modality_for(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".")
    if suffix == "pdf":
        return "pdf"
    if suffix in {"png", "jpg", "jpeg", "webp"}:
        return "image"
    if suffix in {"wav", "mp3", "m4a", "aac"}:
        return "audio"
    if suffix in {"mp4", "mov", "mkv"}:
        return "video"
    return "unknown"


def extract_content(path: Path, model_size: str) -> List[Dict[str, Any]]:
    modality = modality_for(path)
    if modality == "pdf":
        return extract_pdf(path)
    if modality == "image":
        return extract_image(path)
    if modality == "audio":
        return transcribe_audio(path, model_size)
    if modality == "video":
        docs = []
        audio_path = CACHE_DIR / f"{path.stem}.wav"
        try:
            audio_path = extract_video_audio(path)
            docs.extend(transcribe_audio(audio_path, model_size))
        except Exception as exc:
            docs.append(
                {
                    "text": f"Video file {path.name} was uploaded, but audio transcription failed: {exc}",
                    "locator": "video audio",
                    "details": {"transcription_error": str(exc)},
                }
            )
        docs.extend(extract_video_frames(path))
        for doc in docs:
            doc["details"]["derived_audio"] = audio_path.name
        if not docs:
            docs.append(
                {
                    "text": f"Video file {path.name} was uploaded, but no speech or readable frame text was found.",
                    "locator": "video",
                    "details": {"derived_audio": audio_path.name},
                }
            )
        return docs
    raise ValueError(f"Unsupported file type: {path.suffix}")


def already_indexed(collection, digest: str) -> bool:
    existing = collection.get(where={"file_hash": digest}, limit=1)
    return bool(existing.get("ids"))


def index_file(uploaded_file, model_size: str) -> Dict[str, Any]:
    collection = get_collection()
    path, digest = save_upload(uploaded_file)
    modality = modality_for(path)

    if already_indexed(collection, digest):
        return {
            "file": uploaded_file.name,
            "status": "cached",
            "chunks": 0,
            "modality": modality,
        }

    extracted = extract_content(path, model_size)
    ids, documents, metadatas = [], [], []

    for item_index, item in enumerate(extracted, start=1):
        for chunk_index, chunk in enumerate(chunk_text(item["text"]), start=1):
            chunk_id = f"{digest}-{item_index}-{chunk_index}"
            ids.append(chunk_id)
            documents.append(chunk)
            metadata = {
                "source_name": uploaded_file.name,
                "stored_file": path.name,
                "file_hash": digest,
                "modality": modality,
                "locator": item["locator"],
                "chunk": chunk_index,
                "indexed_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            }
            metadata.update(item.get("details", {}))
            metadatas.append(metadata)

    if documents:
        collection.add(ids=ids, documents=documents, metadatas=metadatas)

    return {
        "file": uploaded_file.name,
        "status": "indexed" if documents else "no text found",
        "chunks": len(documents),
        "modality": modality,
    }


def retrieve(query: str, top_k: int) -> Tuple[List[Dict[str, Any]], List[str]]:
    collection = get_collection()
    count = collection.count()
    flow = [
        "Received user question",
        f"Checked persistent vector store: {count} chunks available",
    ]
    if count == 0:
        flow.append("Stopped retrieval because the knowledge base is empty")
        return [], flow

    candidate_count = min(max(top_k * 5, top_k), count)
    flow.append(f"Embedded query and searched top {candidate_count} candidate chunks")
    results = collection.query(
        query_texts=[query],
        n_results=candidate_count,
    )
    candidates = []
    for index, doc in enumerate(results.get("documents", [[]])[0], start=1):
        metadata = results.get("metadatas", [[]])[0][index - 1]
        distance = results.get("distances", [[]])[0][index - 1]
        candidates.append(
            {
                "rank": index,
                "text": doc,
                "metadata": metadata,
                "distance": distance,
            }
        )

    evidence = []
    used_sources = set()

    for candidate in candidates:
        source = candidate["metadata"].get("source_name", "unknown")
        if source not in used_sources:
            evidence.append(candidate)
            used_sources.add(source)
        if len(evidence) >= top_k:
            break

    if len(evidence) < top_k:
        try:
            all_docs = collection.get(limit=count, include=["documents", "metadatas"])
            for doc_id, doc, metadata in zip(
                all_docs.get("ids", []),
                all_docs.get("documents", []),
                all_docs.get("metadatas", []),
            ):
                source = metadata.get("source_name", "unknown")
                if source in used_sources:
                    continue
                evidence.append(
                    {
                        "rank": len(evidence) + 1,
                        "text": doc,
                        "metadata": metadata,
                        "distance": 1.0,
                        "id": doc_id,
                    }
                )
                used_sources.add(source)
                if len(evidence) >= top_k:
                    break
        except Exception:
            pass

    for candidate in candidates:
        if len(evidence) >= top_k:
            break
        if candidate not in evidence:
            evidence.append(candidate)

    for rank, item in enumerate(evidence, start=1):
        item["rank"] = rank

    flow.append(f"Selected {len(evidence)} evidence chunks for grounded answer")
    if len(used_sources) > 1:
        flow.append(f"Balanced evidence across {len(used_sources)} source files")
    return evidence, flow


def build_prompt(question: str, evidence: List[Dict[str, Any]]) -> str:
    evidence_text = "\n\n".join(
        [
            (
                f"[{item['rank']}] Source: {item['metadata']['source_name']} | "
                f"{item['metadata']['modality']} | {item['metadata']['locator']}\n"
                f"{item['text']}"
            )
            for item in evidence
        ]
    )
    return f"""You are an agentic multimodal RAG assistant.
Answer only from the retrieved evidence. If the evidence is not enough, say what is missing.And if the question is irrelevant to the evidence, say that you cannot answer it or don't know.
Use short source citations like [1], [2] in the answer.

Question:
{question}

Retrieved evidence:
{evidence_text}
"""


def answer_with_gemini(question: str, evidence: List[Dict[str, Any]], model_name: str) -> str:
    if not evidence:
        return (
            "I could not find any indexed evidence yet. Upload a PDF, image, audio, or video file, "
            "click **Index uploaded files**, then ask your question again."
        )

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        return (
            "Gemini API key is not configured. Set GOOGLE_API_KEY or GEMINI_API_KEY, "
            "then ask again. Retrieval still works, so the evidence below is available."
        )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=build_prompt(question, evidence),
        )
        return response.text or "Gemini returned an empty response."
    except genai_errors.ClientError as exc:
        message = str(exc)
        if "API_KEY_INVALID" in message or "API key not valid" in message:
            return (
                "Gemini rejected the API key configured for this app. Create or copy a valid key "
                "from Google AI Studio, set it as `GOOGLE_API_KEY`, restart Streamlit, and try again."
            )
        if "not found" in message.lower() or "model" in message.lower():
            return (
                f"Gemini could not use model `{model_name}`. Try `gemini-3.1-flash-lite` or another "
                "model available for your API key."
            )
        return f"Gemini API error: {exc}"
    except Exception as exc:
        return f"Could not call Gemini: {exc}"


def source_label(item: Dict[str, Any]) -> str:
    meta = item["metadata"]
    return f"[{item['rank']}] {meta['source_name']} - {meta['modality']} - {meta['locator']}"


def reset_chat() -> None:
    st.session_state.messages = []
    save_chat_history([])


def load_chat_history() -> List[Dict[str, str]]:
    if not CHAT_HISTORY_PATH.exists():
        return []
    try:
        return json.loads(CHAT_HISTORY_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def save_chat_history(messages: List[Dict[str, str]]) -> None:
    ensure_dirs()
    CHAT_HISTORY_PATH.write_text(json.dumps(messages, indent=2), encoding="utf-8")


def main() -> None:
    st.set_page_config(page_title="Agentic Multimodal RAG", layout="centered")
    ensure_dirs()

    st.title("Multimodal RAG")
    # st.caption("Upload a file, index it, then ask questions about the content.")

    gemini_model = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.1-flash-lite")
    whisper_model = "base"
    top_k = 10
    collection = None
    indexed_count = 0
    try:
        collection = get_collection()
        indexed_count = collection.count()
    except Exception as e:
        st.error(f"Chroma init failed: {repr(e)}")

    status_col, chat_col, kb_col, cache_col = st.columns([3, 1, 1.4, 1])
    with status_col:
        st.info(f"Knowledge base: {indexed_count} indexed chunks")
    with chat_col:
        if st.button("Clear chat", use_container_width=True):
            reset_chat()
            st.rerun()
    with kb_col:
        if st.button("Clear knowledge", use_container_width=True):
            try:
                deleted_count = clear_knowledge_base()
                st.success(f"Knowledge base cleared. Removed {deleted_count} chunks.")
            except Exception as e:
                st.error(f"Could not clear knowledge base: {e}")
            st.rerun()
    with cache_col: #new cache col 
        if st.button("Clear cache", use_container_width=True):
            try:
                clear_cache()
                st.success("Cache cleared.")
            except Exception as e:
                st.error(f"Partial clear: {e}. Restart Streamlit and delete .rag_cache manually.")
            st.rerun()

    uploads = st.file_uploader(
        "Upload PDF, image, audio, or video files",
        type=SUPPORTED_TYPES,
        accept_multiple_files=True,
    )
    if uploads and st.button("Submit", type="primary", use_container_width=True):
        rows = []
        for uploaded_file in uploads:
            with st.spinner(f"Processing {uploaded_file.name}"):
                try:
                    rows.append(index_file(uploaded_file, whisper_model))
                except Exception as exc:
                    rows.append(
                        {
                            "file": uploaded_file.name,
                            "status": f"error: {exc}",
                            "chunks": 0,
                            "modality": "unknown",
                        }
                    )
        st.success("Files indexed. You can ask questions now.")
        with st.expander("Indexing details"):
            st.dataframe(rows, use_container_width=True)

    if "messages" not in st.session_state:
        st.session_state.messages = load_chat_history()

    st.divider()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask something about your uploaded files")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        save_chat_history(st.session_state.messages)
        with st.chat_message("user"):
            st.markdown(question)

        evidence, flow = retrieve(question, top_k)
        if evidence:
            flow.append("Asked Gemini to synthesize a cited answer")
        else:
            flow.append("Skipped Gemini because no source evidence was retrieved")
        answer = answer_with_gemini(question, evidence, gemini_model)
        flow.append("Returned answer with evidence and traceability")

        st.session_state.messages.append({"role": "assistant", "content": answer})
        save_chat_history(st.session_state.messages)
        with st.chat_message("assistant"):
            st.markdown(answer)

        with st.expander("Sources used"):
            if not evidence:
                st.info("No evidence found yet. Upload and index files first.")
            for item in evidence:
                st.markdown(f"**{source_label(item)}**")
                st.caption(f"Vector distance: {item['distance']:.4f}")
                st.write(item["text"])

    

if __name__ == "__main__":
    main()
