import subprocess
from functools import cache
from pathlib import Path

from tree_sitter_language_pack import get_parser

WEB_LANGUAGES = {
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
}


def project_files():
    paths = subprocess.check_output(["git", "ls-files", "-coz", "--exclude-standard"])
    for name in paths.decode().split("\0"):
        path = Path(name)
        if path.is_file() and not path.is_symlink():
            yield path


@cache
def parser(language):
    return get_parser(language)


def nodes(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.named_children))
