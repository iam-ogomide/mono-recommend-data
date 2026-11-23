from __future__ import annotations

import threading
from uuid import uuid4


class InMemoryRunLock:
    def __init__(self) -> None:
        self._held: set[str] = set()
        self._guard = threading.Lock()

    def acquire(self, run_id: str, subscriber_id: str) -> bool:
        key = f"{run_id}:{subscriber_id}"
        with self._guard:
            if key in self._held:
                return False
            self._held.add(key)
            return True

    def release(self, run_id: str, subscriber_id: str) -> None:
        with self._guard:
            self._held.discard(f"{run_id}:{subscriber_id}")


class RedisRunLock:
    def __init__(self, redis_client, ttl_seconds: int = 900) -> None:
        self.redis = redis_client
        self.ttl_seconds = ttl_seconds
        self._owners: dict[tuple[str, str], str] = {}

    def acquire(self, run_id: str, subscriber_id: str) -> bool:
        key = f"orchestrator:lock:{run_id}:{subscriber_id}"
        owner = uuid4().hex
        if self.redis.set(key, owner, nx=True, ex=self.ttl_seconds):
            self._owners[(run_id, subscriber_id)] = owner
            return True
        return False

    def release(self, run_id: str, subscriber_id: str) -> None:
        key = f"orchestrator:lock:{run_id}:{subscriber_id}"
        owner = self._owners.pop((run_id, subscriber_id), None)
        if owner is None:
            return
        script = """
        if redis.call('get', KEYS[1]) == ARGV[1] then
            return redis.call('del', KEYS[1])
        end
        return 0
        """
        self.redis.eval(script, 1, key, owner)
