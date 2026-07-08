import pytest
from unittest.mock import MagicMock, patch
from document_processor import DocumentProcessor

def test_clean_text():
    processor = DocumentProcessor()
    raw_text = "This  is   a  test.\n\n\n\nNew paragraph. \t Extra spaces."
    cleaned = processor._clean_text(raw_text)
    
    # Verify double spaces are replaced by single space
    assert "This is a test." in cleaned
    assert "New paragraph." in cleaned
    assert "\t" not in cleaned
    # Verify double/multiple newlines are normalized to double newlines
    assert "\n\n\n" not in cleaned
    assert "\n\n" in cleaned

def test_chunk_text():
    # Set a small chunk size and overlap
    processor = DocumentProcessor(chunk_size=50, overlap=10)
    
    # Text with multiple sentences
    text = "First sentence here. Second sentence is longer. Third sentence."
    chunks = processor._chunk_text(text, "test_doc.txt")
    
    assert len(chunks) > 0
    for chunk in chunks:
        assert "document" in chunk
        assert chunk["document"] == "test_doc.txt"
        assert "text" in chunk
        assert "chunk_index" in chunk
    
    # Check index increments
    assert chunks[0]["chunk_index"] == 0
    if len(chunks) > 1:
        assert chunks[1]["chunk_index"] == 1

def test_process_txt():
    processor = DocumentProcessor()
    content = b"This is plain text content."
    chunks = processor.process("sample.txt", content)
    
    assert len(chunks) == 1
    assert chunks[0]["text"] == "This is plain text content."
    assert chunks[0]["document"] == "sample.txt"
    assert chunks[0]["chunk_index"] == 0

@patch("document_processor.DocumentProcessor._extract_pdf")
def test_process_pdf(mock_extract):
    mock_extract.return_value = "Extracted text from PDF."
    processor = DocumentProcessor()
    chunks = processor.process("sample.pdf", b"%PDF-1.4 mock content")
    
    mock_extract.assert_called_once_with(b"%PDF-1.4 mock content")
    assert len(chunks) == 1
    assert chunks[0]["text"] == "Extracted text from PDF."

@patch("document_processor.DocumentProcessor._extract_docx")
def test_process_docx(mock_extract):
    mock_extract.return_value = "Extracted text from Word."
    processor = DocumentProcessor()
    chunks = processor.process("sample.docx", b"DOCX mock content")
    
    mock_extract.assert_called_once_with(b"DOCX mock content")
    assert len(chunks) == 1
    assert chunks[0]["text"] == "Extracted text from Word."

def test_pdf_extraction_error():
    processor = DocumentProcessor()
    # Verify that the PDF error handler catches exceptions on bad binary input
    res = processor._extract_pdf(b"invalid pdf data")
    assert "[PDF extraction error:" in res

def test_docx_extraction_error():
    processor = DocumentProcessor()
    # Verify that the DOCX error handler catches exceptions on bad binary input
    res = processor._extract_docx(b"invalid docx data")
    assert "[DOCX extraction error:" in res
