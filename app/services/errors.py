"""Errors the services raise. The API layer maps each to an HTTP status."""


class ServiceError(Exception):
    pass


class NoSessionError(ServiceError):
    """No session is running and none was named."""


class AmbiguousSessionError(ServiceError):
    """Several sessions are running and none was named."""


class SessionNotRunningError(ServiceError):
    """The named session was stopped, timed out, or never existed."""


class TooManySessionsError(ServiceError):
    """MAX_SESSIONS sessions are already running."""


class InvalidRequestError(ServiceError):
    """The request cannot be served as given."""
