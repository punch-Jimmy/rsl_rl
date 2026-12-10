# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from collections.abc import Iterator


class LabeledCircularBuffer:
    """Circular buffer that keeps each sample paired with its label."""

    def __init__(self, max_len: int, batch_size: int, device: str) -> None:
        """Initialize the isolated PD training components."""
        if max_len < 1 or batch_size < 1:
            raise ValueError("Buffer capacity and batch size must be positive.")
        self.max_len = max_len
        self.batch_size = batch_size
        self.device = device
        self.pointer = -1
        self.pushes = 0
        self.data: torch.Tensor | None = None
        self.labels: torch.Tensor | None = None

    def append(self, data: torch.Tensor, labels: torch.Tensor) -> None:
        """Copy a batch of samples and labels into the same circular slots."""
        if data.shape[0] != self.batch_size or labels.shape[0] != self.batch_size:
            raise ValueError("Data and labels must have the configured batch size.")
        data = data.to(self.device)
        labels = labels.to(self.device)
        if self.data is None:
            self.data = torch.empty((self.max_len, *data.shape), dtype=data.dtype, device=self.device)
            self.labels = torch.empty((self.max_len, *labels.shape), dtype=labels.dtype, device=self.device)
        elif data.shape[1:] != self.data.shape[2:] or labels.shape[1:] != self.labels.shape[2:]:
            raise ValueError("Appended data and label shapes must remain constant.")
        self.pointer = (self.pointer + 1) % self.max_len
        self.data[self.pointer].copy_(data)
        self.labels[self.pointer].copy_(labels)
        if self.pushes == 0:
            self.data[:] = data
            self.labels[:] = labels
        self.pushes += 1

    @property
    def current_length(self) -> int:
        """Number of valid time slots."""
        return min(self.pushes, self.max_len)

    def sample(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample without replacement while preserving data-label alignment."""
        if self.data is None or self.labels is None or self.current_length == 0:
            raise RuntimeError("Cannot sample an empty buffer.")
        available = self.current_length * self.batch_size
        if not 1 <= count <= available:
            raise ValueError(f"Sample count must be in [1, {available}].")
        flat_indices = torch.randperm(available, device=self.device)[:count]
        time_indices = flat_indices // self.batch_size
        env_indices = flat_indices % self.batch_size
        slots = torch.remainder(self.pointer - time_indices, self.max_len)
        return self.data[slots, env_indices], self.labels[slots, env_indices]

    def mini_batch_generator(
        self, count: int, num_mini_batches: int, num_epochs: int
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Reuse one historical sample subset across shuffled learning epochs."""
        if count < 1 or num_mini_batches < 1 or num_epochs < 1:
            raise ValueError("Batch size, batch count and epoch count must be positive.")
        if count % num_mini_batches:
            raise ValueError("Sample count must be divisible by the number of mini-batches.")
        data, labels = self.sample(count)
        mini_batch_size = count // num_mini_batches
        for _ in range(num_epochs):
            order = torch.randperm(count, device=self.device)
            for index in order.split(mini_batch_size):
                yield data[index], labels[index]
