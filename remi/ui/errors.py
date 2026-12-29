"""Validation errors of the parameter model."""

from __future__ import annotations

from typing import Any

from remi.ui.sentence import Sentence, sentence_fields


class SchemaError(ValueError):
    """A layout tree that cannot be exported or bound (duplicate names, bad
    conditions, ...): a programming error of the script that declared it."""


class ParamError(ValueError):
    """One rejected value. ``owner`` and ``param`` are filled in by the layout
    that validated it. ``message`` is a catalog key, or a :class:`Sentence`
    when it names the value (its template and params go along for the UI)."""

    def __init__(self, message: str, *, param: str | None = None, owner: str | None = None):
        super().__init__(message)
        self.message = message
        self.param = param
        self.owner = owner

    def to_json(self) -> dict:
        return {"owner": self.owner, "param": self.param, "message": str(self.message), **sentence_fields(self.message)}

    def __str__(self) -> str:
        where = ".".join(part for part in (self.owner, self.param) if part)
        return f"{where}: {self.message}" if where else self.message


class ValidationError(ValueError):
    """Every rejected value of a request, as ``{"errors": [...]}``."""

    def __init__(self, errors: list[ParamError]):
        self.errors = list(errors)
        super().__init__("; ".join(str(error) for error in self.errors) or "invalid values")

    def to_json(self) -> dict:
        return {"errors": [error.to_json() for error in self.errors]}

    @classmethod
    def merge(cls, errors: list[ValidationError | ParamError]) -> ValidationError:
        flat: list[ParamError] = []
        for error in errors:
            flat.extend(error.errors if isinstance(error, ValidationError) else [error])
        return cls(flat)


class DomainError(Exception):
    """An operation error carrying an HTTP ``status`` code handled uniformly by
    the server. When ``message`` is a :class:`Sentence`, the JSON error body
    includes its ``template`` and ``params`` next to the English ``detail``."""

    status = 422

    def __init__(self, message: Any, status: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        if status is not None:
            self.status = status


class Refused(DomainError):
    """A request the server refuses for a reason the UI says in its language
    (``status``: 409 when it cannot be done now or to that item, 422 when what
    was sent cannot be used). ``message`` is a :class:`Sentence`: the error
    body carries its template and values next to the English ``detail``. A
    value of a request the server rejects is a :class:`ParamError` instead,
    which names its field."""

    status = 409

    def __init__(self, message: Sentence, status: int | None = None) -> None:
        super().__init__(message, status)


class UnusableModel(ValueError):
    """A model file the backend recognises but cannot run here (the base of
    ``backend.loader.UnsupportedModelError``): an SVDQuant FP4 file on a GPU
    before RTX 50, a layout no loader runs. It is the user's choice of file,
    not a server fault: any route it escapes from (``/sdapi/v1/txt2img`` that
    loads the selected model) answers 422 with its message, as
    ``POST /api/v2/models/reload`` does, and a job records it as its error.
    When ``message`` is a :class:`Sentence`, the HTTP 422 body also carries
    its ``template`` and ``params`` next to the English ``detail``."""

    def __init__(self, message: str | Sentence = "") -> None:
        super().__init__(message)
        self.message: str | Sentence = message
