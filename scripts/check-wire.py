import re
import sys
from pathlib import Path

from sources import nodes, parser

RUST = (
    "sim-server/src/main.rs",
    "sim-server/src/protocol.rs",
    "types/src/lib.rs",
    "types/src/space.rs",
    "config/src/config.rs",
)
CLIENT = Path("web-client/src/types.ts")
ROOTS = {
    "NewWorldRequest",
    "StepRequest",
    "RunToRequest",
    "WorldResponse",
    "StreamFrame",
    "StreamControl",
}
ALIASES = {
    "ApiError": "ApiErrorData",
    "WorldSnapshotView": "ApiWorldSnapshot",
    "TickDeltaView": "ApiTickDelta",
    "Vec3": "Position",
}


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


def rust_shape(item, resolve, tuple_fields):
    def value(text):
        if re.fullmatch(r"[uif]\d+|usize", text):
            return "number"
        if text in {"String", "bool"}:
            return "string" if text == "String" else "boolean"
        if text.startswith("Vec<"):
            return value(text[4:-1]) + "[]"
        if text.startswith("Option<"):
            return value(text[7:-1]) + "|null"
        if array := re.fullmatch(r"\[(.+); (\d+)]", text):
            return "[" + ",".join([value(array[1])] * int(array[2])) + "]"
        return resolve(text.removeprefix("types::"))

    def fields(body):
        for field in body.named_children:
            if field.type != "field_declaration":
                continue
            attrs = attributes(field)
            raw = field.child_by_field_name("type").text.decode()
            if "serde(flatten)" in attrs:
                yield "&" + value(raw)
                continue
            optional = False
            if name(item).endswith("Request"):
                optional |= "serde(default)" in attrs or raw.startswith("Option<")
                if raw.startswith("Option<"):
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
        label = repr(name(variant))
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


def main():
    rust = {}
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
                ]
            if item.text.startswith(b"id_newtype!"):
                macro = item.named_children[0]
                ids.add(macro.named_children[1].named_children[0].text.decode())
            if item.type == "const_item" and name(item) == "MAX_FOUNDERS":
                max_founders = item.child_by_field_name("value").text
            if item.type in {"struct_item", "enum_item"}:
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

    founders = Path("web-client/src/features/sim/founders.ts")
    if not max_founders or not any(
        item.type == "variable_declarator"
        and name(item) == "MAX_FOUNDERS"
        and item.child_by_field_name("value").text == max_founders
        for item in nodes(parser("typescript").parse(founders.read_bytes()).root_node)
    ):
        errors.append("MAX_FOUNDERS must match the server protocol")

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
        attrs = attributes(item) + item.text.decode()
        if re.search(r"serde\([^)]*(?:rename|skip|with|untagged|transparent)", attrs):
            errors.append(f"{key} uses an unsupported serialization attribute")
            continue
        expected = rust_shape(item, resolve, vitals)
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
        print(f"Checked {len(visited)} Rust and TypeScript wire declarations")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
