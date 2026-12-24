import re
import sys
from pathlib import Path

from sources import nodes, parser

RUST = (
    "sim-server/src/main.rs",
    "sim-server/src/protocol.rs",
    "kernel/src/bodies.rs",
    "kernel/src/geometry.rs",
    "universe/src/parts.rs",
    "universe/src/genome.rs",
    "views/src/selection.rs",
    "views/src/dashboards.rs",
    "views/src/scorecard.rs",
    "views/src/genes.rs",
    "views/src/instincts.rs",
    "views/src/diet.rs",
    "views/src/species.rs",
    "views/src/ecology.rs",
    "views/src/output.rs",
    "metrics/src/intervals.rs",
)
CLIENT = Path("web-client/src/types.ts")
ROOTS = {
    "NewWorldRequest",
    "StepRequest",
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
    "Vec2": "Way",
    "Vec3": "Position",
    "Diet": "Meals",
    "Stats": "StatsSummary",
    "Trajectory": "EcoTrajectory",
    "IntervalMetrics": "ScorecardInterval",
}
TUPLES = {"Way": "right up", "Position": "x y z", "Orientation": "x y z w"}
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


def variants(item):
    body = item.child_by_field_name("body")
    return [name(v) for v in body.named_children if v.type == "enum_variant"]


def listed(length, rust):
    if every := re.fullmatch(r"(\w+)::VARIANTS\.len\(\)", length):
        return variants(rust[every[1]])
    if up_to := re.fullmatch(r"(\w+)::(\w+) as usize \+ 1", length):
        labels = variants(rust[up_to[1]])
        return labels[: labels.index(up_to[2]) + 1]
    return None


def client_lists(root):
    lists = {}
    for item in nodes(root):
        if item.type != "variable_declarator":
            continue
        labels = []
        for part in nodes(item.child_by_field_name("value")):
            if part.type == "string":
                labels.append(part.text[1:-1].decode())
            elif part.type == "spread_element":
                labels.extend(lists[part.named_children[0].text.decode()])
        lists[name(item)] = labels
    return lists


def client_shape(node, lists):
    if member := re.fullmatch(r"\(typeof(\w+)\)\[number]", compact(node.text.decode())):
        return {repr(label) for label in lists[member[1]]}
    if node.type == "union_type":
        return {compact(v.text.decode()) for v in members(node, "union_type")}
    result = set()
    for part in members(node, "intersection_type"):
        if part.type == "object_type":
            result.update(compact(v.text.decode()) for v in part.named_children)
        else:
            result.add("&" + compact(part.text.decode()))
    return result


def rust_shape(item, resolve, sized, tuple_fields, rust, aliases):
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
        if array := re.fullmatch(r"\[(.+); (\d+)]", text):
            return "[" + ",".join([value(array[1])] * int(array[2])) + "]"
        if array := re.fullmatch(r"\[(.+); (\w+)]", text):
            return f"Each<typeof{sized(array[2])},{value(array[1])}>"
        text = re.sub(r"^\w+::", "", text)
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
    shapes = set()
    for variant in body.named_children:
        if variant.type != "enum_variant":
            continue
        label = repr(name(variant))
        if "tag" not in attrs:
            shapes.add(label)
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
        shapes.add("{" + ";".join(props) + "}")
    return shapes


def find_fields(item):
    if 'serialize_all = "snake_case"' not in attributes(item):
        return None
    return [re.sub(r"(?<!^)([A-Z])", r"_\1", field).lower() for field in variants(item)]


def main():
    rust = {}
    aliases = {}
    lengths = {}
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
                lengths[name(item)] = value.text.decode()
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
    lists = client_lists(root)
    expected_lists = {"FIND_FIELDS": find_fields(rust["Field"])}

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
    for key, axes in TUPLES.items():
        if key not in client or [
            compact(field.text.decode()) for field in client[key].named_children
        ] != [axis + ":number" for axis in axes.split()]:
            errors.append(f"{key} must be an ordered {axes} tuple")
    if compact(client["Each"].text.decode()) != "{[IndexinkeyofList]:Value}":
        errors.append("Each must hold one value for each label of a list")

    def resolve(key):
        alias = ALIASES.get(key, "Api" + key if "Api" + key in client else key)
        if key not in ids and alias not in TUPLES and key not in visited:
            pending.add(key)
        return alias

    def sized(key):
        expected_lists[key] = listed(lengths[key], rust)
        return key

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
        if re.search(r"serde\([^)]*(?:rename|skip|with|untagged|transparent)", attrs):
            errors.append(f"{key} uses an unsupported serialization attribute")
            continue
        expected = rust_shape(item, resolve, sized, vitals, rust, aliases)
        if isinstance(expected, list):
            actual = [compact(v.text.decode()) for v in node.named_children]
            if expected != actual:
                errors.append(f"{alias} tuple expected {expected}, received {actual}")
        else:
            actual = client_shape(node, lists)
            if expected != actual:
                errors.append(
                    f"{alias} missing {sorted(expected - actual)}, extra {sorted(actual - expected)}"
                )
    for key, labels in expected_lists.items():
        if not labels or labels != lists.get(key):
            errors.append(f"{key} must list {labels}, received {lists.get(key)}")
    for error in sorted(errors):
        print(f"{CLIENT}: {error}", file=sys.stderr)
    if not errors:
        print(
            f"Checked {len(visited)} Rust and TypeScript wire declarations and query vocabulary"
        )
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
