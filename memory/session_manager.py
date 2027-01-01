from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Literal, Optional

Role = Literal["user", "assistant", "system"]


@dataclass
class ChatMessage:
    """Single conversation turn stored in session memory."""

    role: Role
    content: str
    timestamp: float = field(default_factory=time.time)


class SessionMemoryManager:
    """
    Tenant-isolated, TTL-aware in-memory chat session manager.

    Note: Single-process/dev ke liye best hai. Multi-worker production mein
    isi key-isolation contract (tenant_id + session_id) ko Redis/DB mein move karein.
    """

    def __init__(
        self,
        max_messages_per_session: int = 20,
        ttl_seconds: int = 3600,
    ) -> None:
        if max_messages_per_session <= 0 or ttl_seconds <= 0:
            raise ValueError("max_messages_per_session and ttl_seconds must be positive.")

        self.max_messages_per_session = max_messages_per_session
        self.ttl_seconds = ttl_seconds
        self._sessions: Dict[str, tuple[float, Deque[ChatMessage]]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _scoped_key(tenant_id: str, session_id: str) -> str:
        clean_tenant = tenant_id.strip()
        clean_session = session_id.strip()
        if not clean_tenant or not clean_session:
            raise ValueError("tenant_id and session_id are required.")
        return f"{clean_tenant}:{clean_session}"

    def _evict_expired_locked(self, now: float) -> None:
        expired_keys = [
            key
            for key, (last_seen, _) in self._sessions.items()
            if (now - last_seen) > self.ttl_seconds
        ]
        for key in expired_keys:
            del self._sessions[key]

    def append_message(
        self,
        tenant_id: str,
        session_id: str,
        role: Role,
        content: str,
    ) -> None:
        """Appends a sanitized message to the scoped session and refreshes TTL."""
        cleaned_content = content.strip()
        if not cleaned_content:
            raise ValueError("Message content cannot be empty.")

        key = self._scoped_key(tenant_id, session_id)
        now = time.monotonic()

        with self._lock:
            self._evict_expired_locked(now)
            existing = self._sessions.get(key)
            if existing is None:
                bucket: Deque[ChatMessage] = deque(maxlen=self.max_messages_per_session)
            else:
                _, bucket = existing
                if bucket.maxlen != self.max_messages_per_session:
                    bucket = deque(bucket, maxlen=self.max_messages_per_session)

            bucket.append(ChatMessage(role=role, content=cleaned_content))
            self._sessions[key] = (now, bucket)

    def get_history(
        self,
        tenant_id: str,
        session_id: str,
        limit: Optional[int] = None,
    ) -> List[ChatMessage]:
        """Returns recent messages for a tenant-scoped session without mutating it."""
        key = self._scoped_key(tenant_id, session_id)
        now = time.monotonic()

        with self._lock:
            self._evict_expired_locked(now)
            entry = self._sessions.get(key)
            if entry is None:
                return []

            _, bucket = entry
            messages = list(bucket)
            if limit is not None and limit >= 0:
                return messages[-limit:]
            return messages

    def clear_session(self, tenant_id: str, session_id: str) -> None:
        """Deletes a user's conversation history (useful for privacy/logout/reset)."""
        key = self._scoped_key(tenant_id, session_id)
        with self._lock:
            self._sessions.pop(key, None)