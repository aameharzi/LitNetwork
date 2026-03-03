"""Text ingestion and NER extraction for LitNetwork."""

import spacy
from pathlib import Path


class TextProcessor:
    """Reads literary texts and extracts PERSON entities via spaCy NER."""

    def __init__(self, model_name: str = "en_core_web_sm") -> None:
        try:
            self.nlp: spacy.language.Language = spacy.load(model_name)
        except OSError:
            raise OSError(
                f"spaCy model '{model_name}' not found. "
                f"Install it with: python -m spacy download {model_name}"
            )

    def read_text(self, filepath: str) -> str:
        """Reads a .txt file and returns its content.

        Raises FileNotFoundError or ValueError if the file is missing or empty.
        """
        path: Path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File not found: '{filepath}'")

        text: str = path.read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError(f"File is empty: '{filepath}'")

        return text

    def extract_entities(self, text: str) -> list[str]:
        """Returns all PERSON entities found in the text, in order of appearance."""
        doc: spacy.tokens.Doc = self.nlp(text)
        return [
            ent.text.strip()
            for ent in doc.ents
            if ent.label_ == "PERSON" and ent.text.strip()
        ]

    def get_sentences_with_entities(self, text: str) -> list[tuple[str, list[str]]]:
        """Splits text into sentences and returns unique PERSON entities per sentence."""
        doc: spacy.tokens.Doc = self.nlp(text)
        result: list[tuple[str, list[str]]] = []

        for sent in doc.sents:
            persons: list[str] = list(dict.fromkeys(
                ent.text.strip()
                for ent in sent.ents
                if ent.label_ == "PERSON" and ent.text.strip()
            ))
            result.append((sent.text.strip(), persons))

        return result