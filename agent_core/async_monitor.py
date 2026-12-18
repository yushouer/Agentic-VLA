from dataclasses import dataclass
from collections import deque
from threading import Condition, Thread
from time import monotonic
from typing import Callable, Optional


@dataclass(frozen=True)
class DiagnosisRequest:

    request_id: int
    episode_id: str

    observation_step: int
    anchor_step: int

    anchor_version: int
    policy_generation: int

    images: tuple

    submitted_at: float


@dataclass(frozen=True)
class DiagnosisResult:

    request: DiagnosisRequest

    prediction: Optional[dict]

    started_at: float
    finished_at: float

    error: Optional[str] = None

    @property
    def inference_sec(self):

        return self.finished_at - self.started_at

    @property
    def total_sec(self):

        return (
            self.finished_at
            - self.request.submitted_at
        )


class AsyncMonitor:

    def __init__(self, infer_fn: Callable):

        self.infer_fn = infer_fn

        self.cv = Condition()

        self.pending = None
        self.inflight = None

        self.results = deque()

        self.closed = False
        self.accepting = True

        self.request_count = 0
        self.executed_count = 0
        self.completed_count = 0
        self.replaced_count = 0
        self.cancelled_count = 0
        self.error_count = 0

        self.worker = Thread(
            target=self._run,
            daemon=True
        )

        self.worker.start()

    def submit(
        self,
        episode_id,
        observation_step,
        anchor_step,
        anchor_version,
        policy_generation,
        images
    ):

        assert anchor_step < observation_step

        with self.cv:

            if self.closed or not self.accepting:
                return None

            self.request_count += 1

            request = DiagnosisRequest(
                request_id=self.request_count,
                episode_id=str(episode_id),
                observation_step=int(observation_step),
                anchor_step=int(anchor_step),
                anchor_version=int(anchor_version),
                policy_generation=int(policy_generation),
                images=tuple(images),
                submitted_at=monotonic()
            )

            if self.pending is not None:

                self.replaced_count += 1

            # Latest-only queue.
            self.pending = request

            self.cv.notify_all()

            return request.request_id

    def _run(self):

        while True:

            with self.cv:

                while (
                    self.pending is None
                    and not self.closed
                ):

                    self.cv.wait()

                if self.closed:
                    return

                request = self.pending

                self.pending = None
                self.inflight = request

                self.executed_count += 1

            started = monotonic()

            prediction = None
            error = None

            try:

                prediction = self.infer_fn(request)

                if not isinstance(prediction, dict):

                    raise TypeError(
                        "Expected structured dict"
                    )

            except Exception as exc:

                error = repr(exc)

            finished = monotonic()

            result = DiagnosisResult(
                request=request,
                prediction=prediction,
                started_at=started,
                finished_at=finished,
                error=error
            )

            with self.cv:

                self.inflight = None

                self.completed_count += 1

                if error is not None:

                    self.error_count += 1

                self.results.append(result)

                self.cv.notify_all()

    def poll(self):

        # Non-blocking result collection.
        with self.cv:

            result = list(self.results)
            self.results.clear()

            return result

    def pause(self):

        with self.cv:

            self.accepting = False

            if self.pending is not None:

                self.pending = None
                self.cancelled_count += 1

            self.cv.notify_all()

    def resume(self):

        with self.cv:

            if not self.closed:

                self.accepting = True

    def stats(self):

        with self.cv:

            return {
                "submitted": self.request_count,
                "executed": self.executed_count,
                "completed": self.completed_count,
                "replaced": self.replaced_count,
                "cancelled": self.cancelled_count,
                "errors": self.error_count,
                "inflight": self.inflight is not None,
                "pending": self.pending is not None,
                "accepting": self.accepting
            }

    def close(self, timeout=10):

        with self.cv:

            self.closed = True
            self.accepting = False

            if self.pending is not None:

                self.pending = None
                self.cancelled_count += 1

            self.cv.notify_all()

        self.worker.join(timeout=timeout)

        return not self.worker.is_alive()
