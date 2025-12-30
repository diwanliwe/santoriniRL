"""
Batched inference server for GPU-optimized neural network evaluation.

This module provides a server that:
1. Collects prediction requests from multiple threads/processes
2. Batches them together for efficient GPU inference
3. Returns results to the callers

This is critical for parallelizing MCTS across multiple game simulations.
"""

import threading
import time
import numpy as np
import torch
import torch.nn.functional as F
from queue import Queue, Empty
from collections import deque
from typing import Tuple, Optional, Callable
from dataclasses import dataclass


@dataclass
class InferenceStats:
    """Statistics for monitoring inference performance."""
    total_requests: int = 0
    total_batches: int = 0
    avg_batch_size: float = 0.0
    recent_batch_size: float = 0.0
    current_timeout_ms: float = 0.0

    def __str__(self) -> str:
        return (
            f"Batches={self.total_batches}, "
            f"AvgSize={self.avg_batch_size:.1f}, "
            f"RecentSize={self.recent_batch_size:.1f}, "
            f"Timeout={self.current_timeout_ms:.1f}ms"
        )


class BatchedInferenceServer:
    """
    GPU-optimized batched inference server.

    Collects inference requests from multiple threads and processes them
    in batches on the GPU. Uses adaptive timeout to balance latency and
    batch efficiency.

    Usage:
        server = BatchedInferenceServer(model, device)
        server.start()

        # From any thread:
        policy, value = server.predict(state_tensor)

        server.stop()
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        max_batch_size: int = 256,
        target_batch_size: int = 64,
        initial_timeout: float = 0.008,  # 8ms
        min_timeout: float = 0.002,      # 2ms
        max_timeout: float = 0.015       # 15ms
    ):
        """
        Initialize the inference server.

        Args:
            model: Neural network model
            device: Torch device (cuda, mps, cpu)
            max_batch_size: Maximum batch size per inference
            target_batch_size: Target batch size for adaptive timeout
            initial_timeout: Initial collection timeout in seconds
            min_timeout: Minimum timeout (for high load)
            max_timeout: Maximum timeout (for low load)
        """
        self.model = model
        self.device = device
        self.max_batch_size = max_batch_size
        self.target_batch_size = target_batch_size
        self.timeout = initial_timeout
        self.min_timeout = min_timeout
        self.max_timeout = max_timeout

        # Request queue: (request_id, state_tensor)
        self.queue: Queue = Queue()

        # Pending requests: request_id -> (event, result_box)
        self.pending: dict = {}
        self.pending_lock = threading.Lock()

        # Worker thread
        self.worker_thread: Optional[threading.Thread] = None
        self.running = False

        # Statistics
        self.total_requests = 0
        self.total_batches = 0
        self.recent_sizes: deque = deque(maxlen=50)

        # Check if we can use CUDA AMP
        self.use_cuda_amp = (device.type == "cuda")

    def start(self) -> None:
        """Start the inference server."""
        if self.running:
            return

        self.running = True
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

    def stop(self) -> None:
        """Stop the inference server."""
        self.running = False
        if self.worker_thread is not None and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)

    def predict(self, state: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Submit a prediction request and wait for result.

        This method is thread-safe and can be called from multiple threads.

        Args:
            state: Game state tensor of shape (5, 5, 9)

        Returns:
            Tuple of (policy_probs, value)
            - policy_probs: numpy array of shape (128,)
            - value: float in [-1, 1]
        """
        request_id = id(state)
        event = threading.Event()
        result_box: dict = {}

        with self.pending_lock:
            self.pending[request_id] = (event, result_box)

        self.queue.put((request_id, state))
        self.total_requests += 1

        # Wait for result
        event.wait()

        with self.pending_lock:
            del self.pending[request_id]

        return result_box['policy'], result_box['value']

    def _adapt_timeout(self, batch_size: int) -> None:
        """Adapt timeout based on recent batch sizes."""
        self.recent_sizes.append(batch_size)

        if len(self.recent_sizes) >= 10:
            avg = np.mean(self.recent_sizes)

            if avg < 0.7 * self.target_batch_size:
                # Low load: increase timeout to collect more
                self.timeout = min(self.timeout * 1.1, self.max_timeout)
            elif avg > 1.5 * self.target_batch_size:
                # High load: decrease timeout for lower latency
                self.timeout = max(self.timeout * 0.9, self.min_timeout)

    def _worker_loop(self) -> None:
        """Main worker loop that processes batched requests."""
        while self.running:
            try:
                # Collect requests
                request_ids = []
                states = []

                # Wait for first request
                try:
                    request_id, state = self.queue.get(timeout=self.timeout)
                    request_ids.append(request_id)
                    states.append(state)
                except Empty:
                    continue

                # Collect more requests up to timeout or max batch size
                start_time = time.time()
                while (len(request_ids) < self.max_batch_size and
                       time.time() - start_time < self.timeout):
                    try:
                        request_id, state = self.queue.get_nowait()
                        request_ids.append(request_id)
                        states.append(state)
                    except Empty:
                        break

                # Process batch
                if states:
                    self._process_batch(request_ids, states)
                    self.total_batches += 1
                    self._adapt_timeout(len(states))

            except Exception as e:
                print(f"Inference server error: {e}")

    def _process_batch(self, request_ids: list, states: list) -> None:
        """Process a batch of requests."""
        self.model.eval()

        # Stack states into batch
        batch = torch.from_numpy(np.array(states)).float()
        batch = batch.to(self.device, non_blocking=True)

        # Run inference
        with torch.inference_mode():
            if self.use_cuda_amp:
                with torch.amp.autocast("cuda"):
                    logits, values = self.model(batch)
            else:
                logits, values = self.model(batch)

            # Convert to probabilities
            probs = F.softmax(logits, dim=1).cpu().numpy()
            values = values.cpu().numpy().flatten()

        # Deliver results
        with self.pending_lock:
            for i, request_id in enumerate(request_ids):
                if request_id in self.pending:
                    event, result_box = self.pending[request_id]
                    result_box['policy'] = probs[i]
                    result_box['value'] = float(values[i])
                    event.set()

    def get_stats(self) -> InferenceStats:
        """Get current performance statistics."""
        avg_batch = (self.total_requests / self.total_batches
                     if self.total_batches > 0 else 0)
        recent_avg = np.mean(self.recent_sizes) if self.recent_sizes else 0

        return InferenceStats(
            total_requests=self.total_requests,
            total_batches=self.total_batches,
            avg_batch_size=avg_batch,
            recent_batch_size=recent_avg,
            current_timeout_ms=self.timeout * 1000
        )

    def reset_stats(self) -> None:
        """Reset statistics counters."""
        self.total_requests = 0
        self.total_batches = 0
        self.recent_sizes.clear()
