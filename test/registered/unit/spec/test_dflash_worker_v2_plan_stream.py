import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _RecordingEvent:
    def __init__(self, calls):
        self.calls = calls

    def record(self, stream):
        self.calls.append(("record", stream))


class _RecordingStream:
    def __init__(self, name, calls):
        self.name = name
        self.calls = calls

    def wait_event(self, event):
        self.calls.append((f"{self.name}.wait_event", event))

    def wait_stream(self, stream):
        self.calls.append((f"{self.name}.wait_stream", stream))


class _RecordingContext:
    def __init__(self, calls):
        self.calls = calls

    def __enter__(self):
        self.calls.append(("plan_context.enter", None))

    def __exit__(self, exc_type, exc, tb):
        self.calls.append(("plan_context.exit", None))


class _RecordingVerifyInput:
    def __init__(self, calls, result):
        self.calls = calls
        self.result = result

    def prepare_for_verify(self, batch, target_worker):
        self.calls.append(("prepare_for_verify", (batch, target_worker)))
        return self.result


class TestDFlashWorkerV2PlanStream(CustomTestCase):
    def test_records_plan_ready_on_current_stream(self):
        calls = []
        current_stream = _RecordingStream("forward", calls)
        event = _RecordingEvent(calls)
        device_module = SimpleNamespace(
            Event=lambda: event,
            current_stream=lambda: current_stream,
        )
        worker = object.__new__(DFlashWorkerV2)
        worker.device = "cuda"
        worker.plan_stream = _RecordingStream("plan", calls)

        with patch(
            "sglang.srt.speculative.dflash_worker_v2.torch.get_device_module",
            return_value=device_module,
        ):
            result = worker._record_verify_plan_input_ready()

        self.assertIs(result, event)
        self.assertEqual(calls, [("record", current_stream)])

    def test_prepare_orders_plan_between_producer_event_and_forward_stream(self):
        calls = []
        forward_stream = _RecordingStream("forward", calls)
        plan_stream = _RecordingStream("plan", calls)
        plan_input_ready = object()
        device_module = SimpleNamespace(current_stream=lambda: forward_stream)
        target_worker = object()
        batch = object()
        expected = (object(), True)
        verify_input = _RecordingVerifyInput(calls, expected)

        worker = object.__new__(DFlashWorkerV2)
        worker.device = "cuda"
        worker.plan_stream = plan_stream
        worker.plan_stream_ctx = _RecordingContext(calls)
        worker._target_worker = target_worker

        with patch(
            "sglang.srt.speculative.dflash_worker_v2.torch.get_device_module",
            return_value=device_module,
        ):
            result = worker._prepare_target_verify(
                verify_input, batch, plan_input_ready
            )

        self.assertEqual(result, expected)
        self.assertEqual(
            calls,
            [
                ("plan.wait_event", plan_input_ready),
                ("plan_context.enter", None),
                ("prepare_for_verify", (batch, target_worker)),
                ("plan_context.exit", None),
                ("forward.wait_stream", plan_stream),
            ],
        )

    def test_prepare_without_plan_stream_preserves_synchronous_path(self):
        calls = []
        target_worker = object()
        batch = object()
        expected = (object(), False)
        verify_input = _RecordingVerifyInput(calls, expected)

        worker = object.__new__(DFlashWorkerV2)
        worker.plan_stream = None
        worker.plan_stream_ctx = contextlib.nullcontext()
        worker._target_worker = target_worker

        with patch(
            "sglang.srt.speculative.dflash_worker_v2.torch.get_device_module"
        ) as get_device_module:
            result = worker._prepare_target_verify(verify_input, batch, None)

        self.assertEqual(result, expected)
        self.assertEqual(calls, [("prepare_for_verify", (batch, target_worker))])
        get_device_module.assert_not_called()


if __name__ == "__main__":
    unittest.main()
