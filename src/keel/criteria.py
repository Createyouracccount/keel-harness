"""Registration-time criteria validation (invariant I-9, deeper point).

The failure mode: a grading spec references a field that the submission schema
can never contain (e.g. the spec grades field_x, but field_x is not in the
submission model). The result is a criterion that fails forever -> infinite
retry. The fix is to catch this at WIRING time, not runtime: statically check
that every field an evaluation/extraction spec depends on actually exists in the
submission schema.

This is a standalone, opt-in checker. The library has two relevant concepts:
a forced-tool `output_model` (the criteria/extraction spec) and a producing
`Tool.input_model` (what the agent can actually produce). We check the former's
declared field dependencies against the latter's schema.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from pydantic import BaseModel


@dataclass
class CriteriaValidationError(Exception):
    """Raised at registration when a criterion references unsatisfiable fields."""

    missing: list[str] = field(default_factory=list)
    message: str = ""

    def __str__(self) -> str:
        return self.message


def _schema_field_names(model: type[BaseModel]) -> set[str]:
    # WHY top-level properties only: criteria reference submission fields by
    # name; nested-path support can be added if a spec needs it, but keeping it
    # shallow avoids false "missing" flags on legitimately nested schemas.
    return set(model.model_json_schema().get("properties", {}).keys())


def validate_spec_against_schema(
    spec_model: type[BaseModel],
    submission_model: type[BaseModel],
    *,
    required_fields: Iterable[str] | None = None,
    raise_on_error: bool = True,
) -> list[str]:
    """Check that the criteria spec only depends on fields the submission can
    provide. Returns the list of missing (unsatisfiable) field names.

    `required_fields` lets a consumer declare exactly which submission fields a
    spec reads. If omitted, we infer the dependency set from the spec model's
    own field names — the common case where the spec mirrors the fields it
    grades. A mismatch means a criterion can never be satisfied.
    """
    submission_fields = _schema_field_names(submission_model)
    # WHY explicit `required_fields` wins: a spec often grades fields named
    # differently from its output model, so the consumer can state them; the
    # inferred fallback covers the simple "spec field == submission field" case.
    depends_on = (
        set(required_fields)
        if required_fields is not None
        else _schema_field_names(spec_model)
    )
    missing = sorted(depends_on - submission_fields)
    if missing and raise_on_error:
        raise CriteriaValidationError(
            missing=missing,
            message=(
                f"Criteria reference field(s) absent from the submission schema "
                f"{sorted(submission_fields)}: {missing}. "
                f"This criterion can never be satisfied and would retry forever. "
                f"Fix the criteria or add the field to the submission schema."
            ),
        )
    return missing
