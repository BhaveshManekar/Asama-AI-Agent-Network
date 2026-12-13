"""Errors the routes know how to show to a person or an API client."""


class AppError(Exception):
    def __init__(self, message, status=400, fields=None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.fields = fields or {}


class ModelError(AppError):
    """A local model is missing or failed. This is not a user typo."""

    def __init__(self, message):
        super().__init__(message, status=503)
