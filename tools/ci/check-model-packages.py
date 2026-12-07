#!/usr/bin/env python3
"""Check package boundaries in source includes, references and build files."""

import argparse
from bisect import bisect_right
import posixpath
import re
from pathlib import Path

SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx",
                   ".hip", ".cuh", ".inl", ".inc", ".ipp", ".tpp"}
SHARED_LAYERS = ("core", "families", "kernels", "cache", "cli")
CPP_TOKENS = re.compile(
    r'//[^\n]*|/\*.*?\*/|R"([^ ()\\\t\n]{0,16})\(.*?\)\1"'
    r'|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'',
    re.DOTALL,
)
CMAKE_TOKENS = re.compile(
    r'(#?)\[(=*)\[.*?\]\2\]|#[^\n]*|"(?:\\.|[^"\\])*"', re.DOTALL)
INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]([^>"\n]+)[>"]', re.M)
LINE_SPLICE = re.compile(r"\\\n")
IDENTIFIER = re.compile(r"\b[A-Za-z_]\w*\b")
MODEL_PATH = re.compile(r"(?<![\w/])(?:src/)?models/([\w-]+)(?=/|\b)")
LINK_LIBRARIES = re.compile(r"\b(?:target_link_libraries|gufo_model)\s*\(([^)]*)\)", re.S)
LIBRARY = re.compile(r"\badd_library\s*\(\s*([\w.-]+)")

DECLARATION_CALL = re.compile(r"\b(Override|Extend)Kernel\s*\(")
KERNEL_KEY = (
    r'\s*(?:[\w:]+\s*)?\{\s*([\w:]+|"[^"\r\n]+")\s*,\s*([\w:]+)\s*,'
    r'\s*"([^"\r\n]+)"\s*\}\s*,\s*')
KERNEL_DECLARATIONS = {
    "Override": re.compile(KERNEL_KEY + r'([^,{}]+)\s*,\s*"([^"\r\n]+)"\s*\)'),
    "Extend": re.compile(KERNEL_KEY + r'[^,{}]+\s*,\s*([^,{}]+)\s*,\s*"([^"\r\n]+)"\s*\)'),
}


def blank(value):
    return re.sub(r"[^\n]", " ", value)


def without_comments(source, cmake=False):
    tokens = CMAKE_TOKENS if cmake else CPP_TOKENS
    return tokens.sub(
        lambda token: blank(token[0]) if token[0].startswith(("#", "//", "/*"))
        else token[0], source)


def include_package(path, header):
    header = header.replace("\\", "/")
    for candidate in (header, f"src/{header}", f"{path.parent}/{header}"):
        parts = posixpath.normpath(candidate).split("/")
        if len(parts) >= 3 and parts[:2] == ["src", "models"]:
            return parts[2]
    return None


def check(root):
    model_dir = root / "src/models"
    packages = {path.name for path in model_dir.iterdir() if path.is_dir()}
    families = {path.name for path in (root / "src/families").iterdir()
                if path.is_dir()}
    # A family can share its namespace spelling with a package. Resolve the
    # first qualified name against the family headers before flagging it.
    family_symbols = {
        name: {
            token[0]
            for path in (root / "src/families" / name).rglob("*")
            if path.is_file() and path.suffix in {".h", ".hpp", ".inl"}
            for token in IDENTIFIER.finditer(CPP_TOKENS.sub(
                lambda match: blank(match[0]),
                path.read_text(encoding="utf-8", errors="replace")))
        }
        for name in packages & families
    }
    namespace_names = "|".join(map(re.escape, sorted(packages)))
    namespace = re.compile(
        rf"\b({namespace_names})(_factory)?\s*::\s*(\w+)|"
        rf"\b(?:using\s+)?namespace\s+(?:\w+::)*({namespace_names})(?:_factory)?\b"
    )
    owners = {}
    build_files = {}
    for path in model_dir.rglob("*"):
        if path.name == "CMakeLists.txt" or path.suffix == ".cmake":
            relative = path.relative_to(root)
            source = without_comments(path.read_text(), cmake=True)
            build_files[relative] = source
            for name in LIBRARY.findall(source):
                owners[name] = relative.parts[2]

    def report(path, source, offset, message, spliced=()):
        line = source.count("\n", 0, offset) + bisect_right(spliced, offset) + 1
        return f"{path.as_posix()}:{line}: {message}"

    for layer in (*SHARED_LAYERS, "models"):
        for path in sorted((root / "src" / layer).rglob("*")):
            if path.suffix not in SOURCE_SUFFIXES or not path.is_file():
                continue
            relative = path.relative_to(root)
            owner = relative.parts[2] if layer == "models" else None
            original = path.read_text(encoding="utf-8", errors="replace")
            spliced = [match.start() - i * 2
                       for i, match in enumerate(LINE_SPLICE.finditer(original))]
            source = without_comments(LINE_SPLICE.sub("", original))
            directives = CPP_TOKENS.sub(
                lambda token: blank(token[0]) if token[1] is not None else token[0],
                source,
            )
            for match in INCLUDE.finditer(directives):
                dependency = include_package(relative, match[1])
                if dependency and dependency != owner:
                    yield report(relative, source, match.start(), f"includes model package {dependency}", spliced)
            if owner is None:
                continue
            for match in MODEL_PATH.finditer(source):
                if match[1] != owner:
                    start = source.rfind("\n", 0, match.start()) + 1
                    if not INCLUDE.match(source, start):
                        yield report(relative, source, match.start(), f"references model package {match[1]}", spliced)
            code = CPP_TOKENS.sub(lambda token: blank(token[0]), source)
            for match in namespace.finditer(code):
                dependency = match[1] or match[4]
                shared_symbol = not match[2] and match[3] in family_symbols.get(dependency, ())
                if dependency and dependency != owner and not shared_symbol:
                    yield report(relative, source, match.start(),
                                 f"references model namespace {dependency}", spliced)

    for path, source in sorted(build_files.items()):
        for match in MODEL_PATH.finditer(source):
            if match[1] != path.parts[2]:
                yield report(path, source, match.start(), f"references model package {match[1]}")
        for match in LINK_LIBRARIES.finditer(source):
            for target in re.finditer(r"[\w.-]+", match[1]):
                name = target[0]
                if name in owners and owners[name] != path.parts[2]:
                    yield report(path, source, match.start(1) + target.start(),
                                 f"links model target {name}")

    path = Path("CMakeLists.txt")
    source = (root / path).read_text()
    names = packages | set(owners)
    spellings = "|".join(
        r"[-_ ]*".join(map(re.escape, re.split(r"[-_]", name)))
        for name in sorted(names)
    )
    if spellings:
        for match in re.finditer(rf"(?<![a-z0-9])(?:{spellings})(?![a-z0-9])", source, re.I):
            yield report(path, source, match.start(), f"names model package or target {match[0]}")
    for match in MODEL_PATH.finditer(without_comments(source, cmake=True)):
        yield report(path, source, match.start(), f"references model path {match[0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    errors = list(check(args.root))
    declarations = {"Override": [], "Extend": []}
    for path in sorted((args.root / "src/models").rglob("*")):
        if path.suffix not in SOURCE_SUFFIXES or not path.is_file():
            continue
        source = without_comments(path.read_text(encoding="utf-8", errors="replace"))
        code = CPP_TOKENS.sub(lambda token: blank(token[0]), source)
        for call in DECLARATION_CALL.finditer(code):
            kind = call[1]
            line = source.count("\n", 0, call.start()) + 1
            location = f"{path.relative_to(args.root)}:{line}"
            declaration = KERNEL_DECLARATIONS[kind].match(source, call.end())
            if not declaration or not declaration[5].strip():
                errors.append(f"{location}: {kind}Kernel requires a literal key and a one-line reason")
                continue
            operation, storage, shape, kernel, reason = declaration.groups()
            declarations[kind].append(
                f"{location}: {operation}, {storage}, {shape.strip()} -> "
                f"{kernel.strip()}: {reason}")
    for kind, label in (("Override", "override"), ("Extend", "extension")):
        for declaration in declarations[kind]:
            print(f"Kernel {label} {declaration}")
        if not declarations[kind]:
            print(f"Kernel {label}s: none")
    for error in errors:
        print(error)
    if not errors:
        print("PASS: model package boundaries")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
