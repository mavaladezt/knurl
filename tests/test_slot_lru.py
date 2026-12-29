"""Concurrency and adapter pinning checks without model weights."""
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import httpx
import pytest

from cli.knurl_router import AdapterRegistry, AdapterSpec, BitSlotManager, LocalBackend


def test_lru_trace(tmp_path):
    manager = BitSlotManager()
    trace = []
    for bit in "ABCDAEB":
        with manager.acquire(tmp_path, bit) as slot:
            trace.append((slot.slot_id, slot.cache_hit, slot.evicted_bit))
    assert trace == [(0, False, None), (1, False, None), (2, False, None), (3, False, None),
                     (0, True, None), (1, False, "B"), (2, False, "C")]
    assert [s["bit_id"] for s in manager.snapshot()] == list("AEBD")


@pytest.mark.parametrize("count", [0, 5, True, 2.5])
def test_invalid_count(count):
    with pytest.raises(ValueError):
        BitSlotManager(count)


def test_parallel_same_bit_and_exhaustion(tmp_path):
    manager = BitSlotManager(4)
    ready = Barrier(5, timeout=5)
    done = Barrier(5, timeout=5)

    def worker():
        with manager.acquire(tmp_path, "rust") as slot:
            ready.wait()
            done.wait()
            return slot.slot_id

    with ThreadPoolExecutor(4) as pool:
        results = [pool.submit(worker) for _ in range(4)]
        ready.wait()
        assert all(s["in_flight"] for s in manager.snapshot())
        with pytest.raises(TimeoutError), manager.acquire(tmp_path, "py", timeout=0.01):
            pytest.fail("Evicted a busy slot")
        done.wait()
        assert {r.result() for r in results} == set(range(4))
    assert not any(s["in_flight"] for s in manager.snapshot())


def test_skip_busy_and_release_on_error(tmp_path):
    manager = BitSlotManager(2)
    with manager.acquire(tmp_path, "rust") as busy:
        with pytest.raises(RuntimeError), manager.acquire(tmp_path, "py"):
            raise RuntimeError
        with manager.acquire(tmp_path, "go") as other:
            assert other.slot_id != busy.slot_id and other.evicted_bit == "py"


def test_backend_isolation_and_retries(monkeypatch, tmp_path):
    monkeypatch.setattr("cli.knurl_router.configured_lock", lambda: (None, None))
    requests = []
    cache = {}

    def handler(request):
        assert str(request.url) == "http://127.0.0.1:8081/v1/chat/completions"
        payload = json.loads(request.content)
        requests.append(payload)
        slot = payload["id_slot"]
        marker = payload["messages"][0]["content"]
        if payload["cache_prompt"]:
            assert cache[slot] == marker
        cache[slot] = marker
        return httpx.Response(200, json={
            "choices": [{"message": {"content": marker}}],
            "timings": {"cache_n": 5 if payload["cache_prompt"] else 0, "prompt_ms": 2},
            "usage": {"total_tokens": 7},
        })

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(handler), **kw))
    registry = AdapterRegistry("7b", [AdapterSpec(bit, tmp_path / f"{bit}.gguf", "7b")
                                      for bit in ("py", "rust")])
    backend = LocalBackend(registry)
    manager = BitSlotManager(1)
    try:
        for root, bit, scale, marker in [
            (tmp_path, "py", 1, "a"), (tmp_path, "py", 1, "a"), (tmp_path, "rust", 1, "b"),
            (tmp_path, "rust", 0.5, "c"), (tmp_path.parent, "rust", 0.5, "d"),
        ]:
            with manager.acquire(root, bit, scale) as slot:
                messages = [dict(role="user", content=marker)]
                assert backend(slot, messages) == (marker, 7)
                assert slot.cached_tokens == (5 if slot.cache_hit else 0)
                assert requests[-1]["lora"] == [dict(id=registry.ids[bit], scale=scale)]
                assert requests[-1]["id_slot"] == 0
                assert backend(slot, messages) == (marker, 7)
                assert slot.cached_tokens == 5
        assert [p["cache_prompt"] for p in requests[::2]] == [False, True, False, False, False]
        with pytest.raises(ValueError):
            backend(slot, messages)
        with manager.acquire(tmp_path, "py"):
            pass  # check-only reassignment must invalidate previous owner
        with manager.acquire(tmp_path, "py") as slot:
            backend(slot, [dict(role="user", content="e")])
            assert not requests[-1]["cache_prompt"]
    finally:
        backend.close()
