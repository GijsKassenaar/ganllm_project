"""Tests for ganllm.training.replay_buffer."""

import pytest

from ganllm.training.replay_buffer import ReplayBuffer


class TestReplayBuffer:
    def _fill(self, buf, n=10):
        for i in range(n):
            buf.add(f"prompt_{i}", f"text_{i}", float(i))

    def test_initial_empty(self):
        buf = ReplayBuffer(capacity=100)
        assert len(buf) == 0
        assert buf.is_empty

    def test_add_single(self):
        buf = ReplayBuffer(capacity=100)
        buf.add("p", "t", 0.5)
        assert len(buf) == 1
        assert not buf.is_empty

    def test_add_batch(self):
        buf = ReplayBuffer(capacity=100)
        buf.add_batch(["p1", "p2"], ["t1", "t2"], [0.1, 0.9])
        assert len(buf) == 2

    def test_capacity_eviction(self):
        buf = ReplayBuffer(capacity=5)
        self._fill(buf, n=10)
        assert len(buf) == 5

    def test_sample_returns_correct_size(self):
        buf = ReplayBuffer(capacity=100)
        self._fill(buf, n=20)
        prompts, texts, rewards = buf.sample(8)
        assert len(prompts) == 8
        assert len(texts) == 8
        assert len(rewards) == 8

    def test_sample_empty_buffer(self):
        buf = ReplayBuffer(capacity=100)
        prompts, texts, rewards = buf.sample(10)
        assert prompts == []
        assert texts == []
        assert rewards == []

    def test_sample_fewer_than_requested(self):
        buf = ReplayBuffer(capacity=100)
        self._fill(buf, n=3)
        prompts, texts, rewards = buf.sample(10)
        # Returns at most what is available (with replacement allowed).
        assert len(prompts) == 3

    def test_sample_values_are_strings_and_floats(self):
        buf = ReplayBuffer(capacity=100)
        self._fill(buf, n=5)
        prompts, texts, rewards = buf.sample(5)
        for p in prompts:
            assert isinstance(p, str)
        for t in texts:
            assert isinstance(t, str)
        for r in rewards:
            assert isinstance(r, float)
