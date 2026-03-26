"""Tests for ganllm.data.dataset."""

import os
import tempfile

import pytest

from ganllm.data.dataset import TextDataset, _passages_to_dataset, collate_texts, split_dataset


def _write_temp_file(lines):
    """Write lines to a temp file and return its path."""
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8")
    tmp.write("\n".join(lines))
    tmp.close()
    return tmp.name


class TestTextDataset:
    def test_loads_passages(self):
        path = _write_temp_file(
            ["This is a sufficiently long line for the dataset loader to keep it here."] * 10
        )
        try:
            ds = TextDataset([path], min_length=10)
            assert len(ds) == 10
        finally:
            os.unlink(path)

    def test_filters_short_lines(self):
        path = _write_temp_file(["short", "a" * 60, "b" * 60])
        try:
            ds = TextDataset([path], min_length=50)
            assert len(ds) == 2
        finally:
            os.unlink(path)

    def test_raises_when_no_valid_passages(self):
        path = _write_temp_file(["tiny", "also tiny"])
        try:
            with pytest.raises(ValueError, match="No valid passages"):
                TextDataset([path], min_length=100)
        finally:
            os.unlink(path)

    def test_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            TextDataset(["/nonexistent/path.txt"])

    def test_getitem(self):
        path = _write_temp_file(["A" * 60, "B" * 60])
        try:
            ds = TextDataset([path], min_length=50)
            assert ds[0] == "A" * 60
            assert ds[1] == "B" * 60
        finally:
            os.unlink(path)

    def test_max_passages(self):
        path = _write_temp_file(["x" * 60] * 20)
        try:
            ds = TextDataset([path], max_passages=5, min_length=10)
            assert len(ds) == 5
        finally:
            os.unlink(path)


class TestSplitDataset:
    def _make_dataset(self, n=100):
        passages = [f"Passage number {i} padded to be long enough " + "x" * 40 for i in range(n)]
        return _passages_to_dataset(passages)

    def test_split_sizes(self):
        ds = self._make_dataset(100)
        train, val = split_dataset(ds, train_fraction=0.8, seed=0)
        assert len(train) == 80
        assert len(val) == 20

    def test_no_overlap(self):
        ds = self._make_dataset(50)
        train, val = split_dataset(ds, train_fraction=0.9, seed=42)
        train_set = set(train.passages)
        val_set = set(val.passages)
        assert train_set.isdisjoint(val_set)

    def test_all_passages_covered(self):
        ds = self._make_dataset(50)
        train, val = split_dataset(ds, train_fraction=0.9, seed=42)
        assert len(train) + len(val) == 50


class TestCollateFn:
    def test_passthrough(self):
        batch = ["hello", "world"]
        assert collate_texts(batch) == batch
