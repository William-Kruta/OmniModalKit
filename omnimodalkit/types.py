"""Shared public types for omnimodalkit."""

from __future__ import annotations


class OmniModalKitError(RuntimeError):
    """Base error raised by omnimodalkit."""


class ProviderError(OmniModalKitError):
    """Raised when a provider request fails or returns an invalid payload."""
