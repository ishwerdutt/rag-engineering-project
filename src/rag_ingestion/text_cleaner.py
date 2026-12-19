
import re


def normalize_text(text: str) -> str:
    """
    Perform conservative text normalization.

    Preserve paragraph boundaries and avoid
    modifying the actual meaning of the document.
    """

    if not text:
        return ""

    # Remove null characters.
    text = text.replace("\x00", "")

    # Normalize line endings.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Normalize horizontal whitespace.
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
