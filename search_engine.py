import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Dict
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from database import DatabaseManager
from pdf_processor import PDFProcessor

@dataclass
class SearchResult:
    score: float
    doc_id: int
    doc_title: str
    subject: str
    page_num: int
    content: str
    full_page_text: str

class SemanticSearchEngine:
    def __init__(
        self,
        db_manager: DatabaseManager,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        self.db = db_manager
        self.processor = PDFProcessor(chunk_size=900, overlap=200)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=self.device)

    def index_pdf(self, file_path: str, title: str, subject: str) -> int:
        total_pages, raw_pages, raw_chunks = self.processor.extract_pages_and_chunks(file_path)
        if not raw_chunks:
            return 0

        doc_id = self.db.add_document(title=title, subject=subject, pages_count=total_pages)
        pages_to_save = [(doc_id, p_num, p_text) for p_num, p_text in raw_pages]

        texts = [c_text for _, _, c_text in raw_chunks]
        embeddings = self.model.encode(texts, batch_size=32, show_progress_bar=False)

        chunks_to_save = []
        for (page_num, chunk_idx, chunk_text), emb in zip(raw_chunks, embeddings):
            emb_bytes = emb.astype(np.float32).tobytes()
            chunks_to_save.append((doc_id, page_num, chunk_idx, chunk_text, emb_bytes))

        self.db.add_pages_and_chunks(pages_to_save, chunks_to_save)
        return len(chunks_to_save)

    @staticmethod
    def _keyword_overlap_score(query: str, text: str) -> float:
        q_words = set(re.findall(r"\w{3,}", query.lower()))
        if not q_words:
            return 0.0
        t_words = set(re.findall(r"\w{3,}", text.lower()))
        return len(q_words & t_words) / len(q_words)

    def search(self, query: str, top_k: int = 3, subject_filter: Optional[str] = None) -> List[SearchResult]:
        rows = self.db.get_all_chunks(subject_filter=subject_filter)
        if not rows:
            return []

        q_emb = self.model.encode(query).astype(np.float32)
        q_norm = np.linalg.norm(q_emb)

        scored = []
        for doc_id, title, subject, page_num, content, emb_blob in rows:
            emb = np.frombuffer(emb_blob, dtype=np.float32)
            cos_sim = float(np.dot(q_emb, emb) / (q_norm * np.linalg.norm(emb) + 1e-9))
            kw_sim = self._keyword_overlap_score(query, content)
            hybrid_score = 0.8 * cos_sim + 0.2 * kw_sim
            scored.append((hybrid_score, doc_id, title, subject, page_num, content))

        scored.sort(key=lambda x: x[0], reverse=True)

        unique_results: List[SearchResult] = []
        seen_pages = set()
        for score, doc_id, title, subject, page_num, content in scored:
            if (doc_id, page_num) in seen_pages:
                continue
            seen_pages.add((doc_id, page_num))
            full_page = self.db.get_page_text(doc_id, page_num)
            unique_results.append(
                SearchResult(
                    score=score,
                    doc_id=doc_id,
                    doc_title=title,
                    subject=subject,
                    page_num=page_num,
                    content=content,
                    full_page_text=full_page,
                )
            )
            if len(unique_results) >= top_k:
                break

        top_score = unique_results[0].score if unique_results else 0.0
        self.db.log_search(query=query, top_score=top_score)
        return unique_results

    @staticmethod
    def search_web(query: str, max_results: int = 3) -> List[Dict[str, str]]:
        try:
            encoded_q = urllib.parse.quote(query)
            base_api = "https://" + "ru.wikipedia.org" + "/w/api.php"
            search_url = f"{base_api}?action=query&list=search&srsearch={encoded_q}&srlimit={max_results}&utf8=&format=json"
            req = urllib.request.Request(search_url, headers={"User-Agent": "DocuSenseEduProject/1.0 (https://github.com/kospr/docusense)"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            results = []
            for item in data.get("query", {}).get("search", []):
                title = item.get("title", "")
                slug = urllib.parse.quote(title.replace(" ", "_"))
                page_url = "https://" + "ru.wikipedia.org" + "/wiki/" + slug
                extract_url = f"{base_api}?action=query&prop=extracts&exintro=1&explaintext=1&titles={urllib.parse.quote(title)}&format=json"
                req_ext = urllib.request.Request(extract_url, headers={"User-Agent": "DocuSenseEduProject/1.0 (https://github.com/kospr/docusense)"})
                with urllib.request.urlopen(req_ext, timeout=8) as resp_ext:
                    ext_data = json.loads(resp_ext.read().decode("utf-8"))
                pages_dict = ext_data.get("query", {}).get("pages", {})
                full_extract = next(iter(pages_dict.values()), {}).get("extract", "")
                clean_snippet = re.sub(r"<[^>]+>", "", item.get("snippet", ""))
                results.append({
                    "title": f"{title} — Википедия",
                    "body": full_extract if full_extract else clean_snippet,
                    "href": page_url,
                })
            return results if results else [{"title": "Ничего не найдено", "body": "Попробуйте переформулировать запрос.", "href": ""}]
        except Exception as exc:
            return [{"title": "Ошибка запроса к Википедии", "body": str(exc), "href": ""}]
