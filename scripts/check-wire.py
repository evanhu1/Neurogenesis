import re
import sys
from pathlib import Path

from sources import nodes, parser

RUST = (
    "sim-server/src/main.rs",
    "sim-server/src/protocol.rs",
    "kernel/src/bodies.rs",
    "kernel/src/geometry.rs",
    "universe/src/parts/mod.rs",
    "universe/src/parts/network.rs",
    "universe/src/lib.rs",
    "views/src/selection.rs",
    "views/src/dashboards.rs",
    "views/src/scorecard.rs",
    "views/src/genes.rs",
    "views/src/instincts.rs",
    "views/src/species.rs",
    "views/src/ecology.rs",
    "views/src/output.rs",
    "metrics/src/intervals.rs",
)
CLIENT = Path("web-client/src/types.ts")
ROOTS = {
    "NewWorldRequest",
    "StepRequest",
    "RunToRequest",
    "WorldResponse",
    "StreamFrame",
    "StreamControl",
    "ScorecardView",
    "EcoView",
    "GenerationsView",
    "GenomeView",
    "SpeciesView",
}
ALIASES = {
    "ApiError": "ApiErrorData",
    "WorldSnapshotView": "WorldSnapshot",
    "TickDeltaView": "ApiTickDelta",
    "Vec3": "Position",
    "Stats": "StatsSummary",
    "Trajectory": "EcoTrajectory",
    "IntervalMetrics": "ScorecardInterval",
}


OPAQUE = {"Genome"}
LOWERCASE = '#[serde(rename_all = "lowercase")]'
SKIP_NONE = '#[serde(skip_serializing_if = "Option::is_none")]'


def name(node):
    return node.child_by_field_name("name").text.decode()


def attributes(node):
    items = []
    prev = node.prev_named_sibling
    while prev and prev.type == "attribute_item":
        items.append(prev.text.decode())
        prev = prev.prev_named_sibling
    return " ".join(items)


def compact(value):
    return re.sub(r"\s+", "", value).replace('"', "'").replace(";}", "}")


def members(node, kind):
    if node.type == kind:
        for child in node.named_children:
            yield from members(child, kind)
    else:
        yield node


def client_shape(node):
    if node.type == "union_type":
        return {compact(v.text.decode()) for v in members(node, "union_type")}
    result = set()
    for part in members(node, "intersection_type"):
        if part.type == "object_type":
            result.update(compact(v.text.decode()) for v in part.named_children)
        else:
            result.add("&" + compact(part.text.decode()))
    return result


def rust_shape(item, resolve, tuple_fields, rust, aliases):
    def value(text):
        if re.fullmatch(r"[uif]\d+|usize", text):
            return "number"
        if text in {"String", "&'static str"}:
            return "string"
        if text == "bool":
            return "boolean"
        if mapping := re.fullmatch(r"BTreeMap<(?:&'static str|String), (.+)>", text):
            return "Record<string," + value(mapping[1]) + ">"
        if text.startswith("Vec<"):
            return value(text[4:-1]) + "[]"
        if text.startswith("Option<"):
            return value(text[7:-1]) + "|null"
        if sized := re.fullmatch(r"\[(.+); (\w+)::ALL\.len\(\)]", text):
            body = rust[sized[2]].child_by_field_name("body")
            length = sum(child.type == "enum_variant" for child in body.named_children)
            return "[" + ",".join([value(sized[1])] * length) + "]"
        if array := re.fullmatch(r"\[(.+); (\d+)]", text):
            return "[" + ",".join([value(array[1])] * int(array[2])) + "]"
        text = re.sub(r"^\w+::", "", text)
        if text in OPAQUE:
            return text
        if text in aliases and text not in rust:
            return value(aliases[text])
        return resolve(text)

    def fields(body):
        for field in body.named_children:
            if field.type != "field_declaration":
                continue
            attrs = attributes(field)
            raw = field.child_by_field_name("type").text.decode()
            if "serde(flatten)" in attrs:
                if raw.startswith("Option<"):
                    yield "&Partial<" + value(raw[7:-1]) + ">"
                else:
                    yield "&" + value(raw)
                continue
            optional = SKIP_NONE in attrs
            if name(item).endswith("Request"):
                optional |= "serde(default)" in attrs or raw.startswith("Option<")
            if optional and raw.startswith("Option<"):
                raw = raw[7:-1]
            yield name(field) + ("?" if optional else "") + ":" + value(raw)

    body = item.child_by_field_name("body")
    if body.type == "field_declaration_list":
        return set(fields(body))
    if body.type == "ordered_field_declaration_list":
        return [
            label + ":" + value(t.text.decode())
            for label, t in zip(tuple_fields, body.named_children, strict=True)
        ]

    attrs = dict(re.findall(r'(tag|content) = "([^"]+)"', attributes(item)))
    variants = set()
    for variant in body.named_children:
        if variant.type != "enum_variant":
            continue
        label = repr(
            name(variant).lower() if LOWERCASE in attributes(item) else name(variant)
        )
        if "tag" not in attrs:
            variants.add(label)
            continue
        props = [attrs["tag"] + ":" + label]
        payload = variant.child_by_field_name("body")
        if payload and payload.type == "ordered_field_declaration_list":
            props.append(
                attrs["content"] + ":" + value(payload.named_children[0].text.decode())
            )
        elif payload:
            extra = list(fields(payload))
            if "content" in attrs:
                props.append(attrs["content"] + ":{" + ";".join(extra) + "}")
            else:
                props.extend(extra)
        variants.add("{" + ";".join(props) + "}")
    return variants


def strings(node):
    return [
        part.text[1:-1].decode()
        for part in nodes(node)
        if part.type in {"string_literal", "string"}
    ]


def check_queries(rust, constants, client_root, errors):
    fields = rust.get("Field")
    if not fields or 'serialize_all = "snake_case"' not in attributes(fields):
        errors.append("expected a snake_case view Field enum")
        return
    names = [
        re.sub(r"(?<!^)([A-Z])", r"_\1", name(item)).lower()
        for item in fields.child_by_field_name("body").named_children
        if item.type == "enum_variant"
    ]
    columns = []
    for key in ("SAMPLE_COLUMNS", "RATES", "INTERVAL_POPULATION"):
        columns.extend(constants.get(key, []))
    defaults = ",".join(constants.get("DEFAULT_SERIES", [])).split(",")
    expected = {
        "FIND_FIELDS": names,
        "SERIES_COLUMNS": columns,
        "DEFAULT_SERIES": defaults,
    }
    actual = {
        name(item): strings(item.child_by_field_name("value"))
        for item in nodes(client_root)
        if item.type == "variable_declarator" and name(item) in expected
    }
    for key, labels in expected.items():
        if labels != actual.get(key):
            errors.append(f"{key} must match the query vocabulary {labels}")


def main():
    rust = {}
    aliases = {}
    constants = {}
    vitals = []
    ids = set()
    max_founders = None
    for path in RUST:
        root = parser("rust").parse(Path(path).read_bytes()).root_node
        for item in root.named_children:
            if (
                item.type == "impl_item"
                and item.child_by_field_name("type").text == b"Vitals"
            ):
                vitals = [
                    member.child_by_field_name("field").text.decode()
                    for member in nodes(item)
                    if member.type == "field_expression"
                    and member.parent.type == "arguments"
                ]
            if item.text.startswith(b"id_newtype!"):
                macro = item.named_children[0]
                ids.add(macro.named_children[1].named_children[0].text.decode())
            if item.type == "type_item":
                aliases[name(item)] = item.child_by_field_name("type").text.decode()
            if item.type == "const_item":
                value = item.child_by_field_name("value")
                constants[name(item)] = strings(value)
                if name(item) == "MAX_FOUNDERS":
                    max_founders = value.text
            if item.type == "struct_item" and re.search(
                rb"\(pub u\d+\);$", item.text
            ):
                ids.add(name(item))
            elif item.type in {"struct_item", "enum_item"}:
                rust[name(item)] = item
    root = parser("typescript").parse(CLIENT.read_bytes()).root_node
    client = {
        name(node): node.child_by_field_name("value")
        for node in nodes(root)
        if node.type == "type_alias_declaration"
    }
    pending = ROOTS.copy()
    visited = set()
    errors = []
    check_queries(rust, constants, root, errors)

    founders = Path("web-client/src/features/sim/founders.ts")
    if not max_founders or not any(
        item.type == "variable_declarator"
        and name(item) == "MAX_FOUNDERS"
        and item.child_by_field_name("value").text == max_founders
        for item in nodes(parser("typescript").parse(founders.read_bytes()).root_node)
    ):
        errors.append("MAX_FOUNDERS must match the server protocol")

    for key in OPAQUE:
        if key not in client or client[key].text != b"unknown":
            errors.append(f"{key} must be an opaque value")
    for key in ids:
        if key not in client or client[key].text != b"number":
            errors.append(f"{key} must be a numeric ID")
    for key, axes in [("Position", "xyz"), ("Orientation", "xyzw")]:
        if key not in client or [
            compact(field.text.decode()) for field in client[key].named_children
        ] != [axis + ":number" for axis in axes]:
            errors.append(f"{key} must be an ordered {axes} tuple")

    def resolve(key):
        if key not in ids and key not in {"Orientation", "Vec3"} and key not in visited:
            pending.add(key)
        return ALIASES.get(key, "Api" + key if "Api" + key in client else key)

    while pending:
        key = pending.pop()
        visited.add(key)
        alias = resolve(key)
        if key not in rust or alias not in client:
            errors.append(f"missing declaration for {key} / {alias}")
            continue
        node = client[alias]
        item = rust[key]
        attrs = (attributes(item) + item.text.decode()).replace(SKIP_NONE, "")
        if item.type == "enum_item" and LOWERCASE in attributes(item):
            attrs = attrs.replace(LOWERCASE, "", 1)
        if re.search(r"serde\([^)]*(?:rename|skip|with|untagged|transparent)", attrs):
            errors.append(f"{key} uses an unsupported serialization attribute")
            continue
        expected = rust_shape(item, resolve, vitals, rust, aliases)
        if isinstance(expected, list):
            actual = [compact(v.text.decode()) for v in node.named_children]
            if expected != actual:
                errors.append(f"{alias} tuple expected {expected}, received {actual}")
        else:
            actual = client_shape(node)
            if expected != actual:
                errors.append(
                    f"{alias} missing {sorted(expected - actual)}, extra {sorted(actual - expected)}"
                )
    for error in sorted(errors):
        print(f"{CLIENT}: {error}", file=sys.stderr)
    if not errors:
        print(
            f"Checked {len(visited)} Rust and TypeScript wire declarations and query vocabulary"
        )
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
