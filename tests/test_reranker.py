import json
from unittest.mock import Mock

import numpy as np
import pytest

from evaluation.reranker import MODEL_ID, MODEL_REVISION, PassageReranker


@pytest.fixture
def loader(monkeypatch):
    loader = Mock()
    monkeypatch.setattr("sentence_transformers.CrossEncoder", loader)
    return loader


def test_pinned_offline_loader_and_raw_scores(loader, tmp_path, monkeypatch):
    from torch.nn import Identity

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reranker = PassageReranker("cpu", tmp_path)
    kwargs = loader.call_args.kwargs
    assert loader.call_args.args == (MODEL_ID,)
    assert kwargs["revision"] == MODEL_REVISION
    assert kwargs["local_files_only"] is True
    assert kwargs["trust_remote_code"] is False
    assert kwargs["cache_folder"] == str(tmp_path)
    assert kwargs["model_kwargs"]["use_safetensors"] is True
    assert isinstance(kwargs["activation_fn"], Identity)
    assert json.loads(json.dumps(reranker.identity))["revision"] == MODEL_REVISION

    model = loader.return_value
    model.predict.return_value = [-4.25, 2.5, 2.5]
    passages = ["unrelated", "match", "match"]
    scores = reranker.score("question", passages)
    np.testing.assert_array_equal(scores, [-4.25, 2.5, 2.5])
    assert scores.dtype == np.float32
    assert model.predict.call_args.args == ([("question", text) for text in passages],)
    assert reranker.score("question", []).size == 0
    model.predict.assert_called_once()


@pytest.mark.parametrize("output", [[np.nan], [1.0, 2.0], [[0.5]]])
def test_invalid_scores_cannot_be_ranked(loader, output):
    loader.return_value.predict.return_value = output
    with pytest.raises(ValueError, match="one finite logit"):
        PassageReranker("cpu").score("question", ["candidate"])
