
from rag_ingestion.text_cleaner import normalize_text


def test_normalize_line_endings():
    text = "Hello\r\nWorld\rTest"

    result = normalize_text(text)

    assert result == "Hello\nWorld\nTest"


def test_remove_excessive_spaces():
    text = "Hello     World"

    result = normalize_text(text)

    assert result == "Hello World"


def test_remove_excessive_blank_lines():
    text = "Paragraph one\n\n\n\nParagraph two"

    result = normalize_text(text)

    assert result == "Paragraph one\n\nParagraph two"


def test_preserve_paragraph_boundaries():
    text = "Paragraph one\n\nParagraph two"

    result = normalize_text(text)

    assert result == text


def test_remove_null_characters():
    text = "Hello\x00World"

    result = normalize_text(text)

    assert result == "HelloWorld"


def test_empty_input():
    assert normalize_text("") == ""
