"""Validate tool arguments against the JSON Schema subset the tools use.

Supported keywords: `type` (object, string, integer, number, boolean, array),
`properties`, `required`, `additionalProperties: false`, `enum`, `minLength`,
`maxLength`, `minimum`, `maximum`, and `items`. Annotations such as
`description` and `default` are ignored. A schema that uses any other keyword
is refused when a tool is defined, so a schema can never claim a constraint
that is not checked.
"""

from typing import Any

CHECKED = {
    "type", "properties", "required", "additionalProperties", "enum",
    "minLength", "maxLength", "minimum", "maximum", "items",
}
ANNOTATIONS = {"description", "default", "title", "examples"}


class SchemaError(Exception):
    pass


def check_schema(schema: dict[str, Any], path: str = "$") -> None:
    """Refuse a schema that uses a keyword this module does not check."""
    unknown = set(schema) - CHECKED - ANNOTATIONS
    if unknown:
        raise SchemaError(f"{path}: unsupported keywords {sorted(unknown)}")
    if schema.get("additionalProperties", False) is not False:
        raise SchemaError(f"{path}: additionalProperties must be false or absent")
    for name, child in schema.get("properties", {}).items():
        check_schema(child, f"{path}.{name}")
    if "items" in schema:
        check_schema(schema["items"], f"{path}[]")


def _type_matches(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        # JSON Schema: a number with a zero fractional part, so 3.0 counts.
        return not isinstance(value, bool) and (
            isinstance(value, int) or (isinstance(value, float) and value.is_integer())
        )
    if expected == "number":
        return not isinstance(value, bool) and isinstance(value, int | float)
    raise SchemaError(f"unsupported type {expected!r}")


def errors(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Every way `value` breaks `schema`, as `path: problem` lines; empty when valid."""
    expected = schema.get("type")
    if expected is not None and not _type_matches(value, expected):
        return [f"{path}: expected {expected}, got {type(value).__name__} {_short(value)}"]
    found: list[str] = []
    if "enum" in schema and value not in schema["enum"]:
        found.append(f"{path}: {_short(value)} is not one of {schema['enum']}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            found.append(f"{path}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            found.append(f"{path}: longer than {schema['maxLength']} characters")
    if isinstance(value, int | float) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            found.append(f"{path}: {value} is less than {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            found.append(f"{path}: {value} is greater than {schema['maximum']}")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                found.append(f"{path}: missing required property {name!r}")
        for name, child in value.items():
            if name in properties:
                found.extend(errors(child, properties[name], f"{path}.{name}"))
            elif schema.get("additionalProperties") is False:
                found.append(f"{path}: unexpected property {name!r}; allowed: {sorted(properties)}")
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            found.extend(errors(item, schema["items"], f"{path}[{index}]"))
    return found


def _short(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."
