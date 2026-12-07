import pytest

from indexer.extract import clean_text


@pytest.mark.parametrize(
    ("wrapped", "expected"),
    [
        ("the EEG-\nbased method", "the EEG-based method"),
        ("state-of-the-\nart methods", "state-of-the-art methods"),
        ("seman-\ntically related", "semantically related"),
        ("pages 62-\n71", "pages 62-71"),
        ("naï- \r\n  vely", "naïvely"),
        ("Motor-\nImagery", "Motor-Imagery"),
        ("paragraph-\n\nnext paragraph", "paragraph-\n\nnext paragraph"),
        ("-\nitem", "- item"),
    ],
)
def test_clean_text_handles_wrapped_hyphens(wrapped, expected):
    assert clean_text(wrapped) == expected
