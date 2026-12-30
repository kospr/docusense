import re
from typing import List, Tuple
from pypdf import PdfReader

class PDFProcessor:
    def __init__(self, chunk_size: int = 900, overlap: int = 200) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    @staticmethod
    def _clean_text(raw_text: str) -> str:
        text = re.sub(r"-\s+", "", raw_text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def extract_pages_and_chunks(
        self, file_path: str
    ) -> Tuple[int, List[Tuple[int, str]], List[Tuple[int, int, str]]]:
        reader = PdfReader(file_path)
        total_pages = len(reader.pages)
        pages_list: List[Tuple[int, str]] = []
        chunks_list: List[Tuple[int, int, str]] = []
        step = max(1, self.chunk_size - self.overlap)

        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = self._clean_text(raw_text)
            if len(cleaned) < 40:
                continue

            pages_list.append((page_num, cleaned))
            chunk_idx = 0
            for start in range(0, len(cleaned), step):
                end = min(len(cleaned), start + self.chunk_size)
                if end < len(cleaned):
                    period_pos = cleaned.rfind(". ", start + int(self.chunk_size * 0.6), end + 80)
                    if period_pos != -1:
                        end = period_pos + 1
                chunk = cleaned[start:end].strip()
                if len(chunk) >= 60:
                    chunks_list.append((page_num, chunk_idx, chunk))
                    chunk_idx += 1

        return total_pages, pages_list, chunks_list
