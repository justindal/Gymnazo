#!/usr/bin/env python3
"""Compiles every Swift example in the README and the documentation guides.

Build the package with xcodebuild first, then run this from the repository root:

    xcodebuild build -scheme Gymnazo-Package -destination 'platform=macOS,arch=arm64' \\
        -derivedDataPath DerivedData -skipPackagePluginValidation
    python3 Tools/check_examples.py DerivedData

Each ```swift block is compiled on its own, as the body of a `@MainActor` function that can
throw and await. Imports, types, extensions and functions that start at the first column go
to file level. A block without imports gets Foundation, Gymnazo and MLX.

A block that uses names from the text around it needs those names in an HTML comment right
above it, which readers do not see:

    <!-- example
    var env = try await Gymnazo.make("CartPole")
    -->

`<!-- example: skip -->` leaves out a block that is not a program, such as a package manifest.
"""

import argparse
import concurrent.futures
import os
import pathlib
import re
import subprocess
import sys
import tempfile

DEFAULT_IMPORTS = ["import Foundation", "import Gymnazo", "import MLX"]
IMPORT = re.compile(r"import \w+\s*$")
ATTRIBUTE = re.compile(r"@\w+(\([^()]*\))?\s*$")
DECLARATION = re.compile(
    r"(@\w+(\([^()]*\))?\s+)*((public|private|fileprivate|final|indirect|nonisolated)\s+)*"
    r"(struct|class|enum|actor|protocol|extension|func)\s"
)


class Example:
    def __init__(self, path, line, code, context):
        self.path = path
        self.line = line
        self.code = code
        self.context = context

    def source(self):
        """Returns the Swift file to compile. Errors name the line in the Markdown file."""
        lines = self.context + self.code
        imports = [line for line in lines if IMPORT.match(line)]
        if not any(IMPORT.match(line) for line in self.code):
            imports = DEFAULT_IMPORTS + imports
        file_level, body = [], []
        for first, chunk in self.chunks(self.context, None):
            (file_level if first else body).extend(chunk)
        for first, chunk in self.chunks(self.code, self.line):
            (file_level if first else body).extend(chunk)
        source = imports + file_level
        if any(line.strip() and not line.startswith("#sourceLocation") for line in body):
            source += ["@MainActor func example() async throws {"] + body + ["}"]
        return "\n".join(source) + "\n"

    def chunks(self, lines, first_line):
        """Splits `lines` into (is a declaration, lines) pairs."""
        index = 0
        while index < len(lines):
            end = self.declaration_end(lines, index)
            is_declaration = end is not None
            if end is None:
                end = index + 1
                while end < len(lines) and self.declaration_end(lines, end) is None:
                    end += 1
            chunk = ["" if IMPORT.match(line) else line for line in lines[index:end]]
            if first_line is not None:
                location = f'#sourceLocation(file: "{self.path}", line: {first_line + index})'
                chunk = [location] + chunk + ["#sourceLocation()"]
            yield is_declaration, chunk
            index = end

    @staticmethod
    def declaration_end(lines, start):
        index = start
        while index < len(lines) and ATTRIBUTE.match(lines[index]):
            index += 1
        if index == len(lines) or not DECLARATION.match(lines[index]):
            return None
        while index < len(lines):
            line = lines[index]
            if line.startswith("}") or (index == start and line.rstrip().endswith("}")):
                return index + 1
            index += 1
        return None


def examples(path):
    lines = path.read_text(encoding="utf-8").split("\n")
    context, skip = [], False
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if line == "<!-- example: skip -->":
            skip = True
        elif line == "<!-- example":
            end = next(i for i in range(index, len(lines)) if lines[i].strip() == "-->")
            context = lines[index + 1 : end]
            index = end
        elif line == "```swift":
            indent = len(lines[index]) - len(lines[index].lstrip())
            end = next(i for i in range(index + 1, len(lines)) if lines[i].strip() == "```")
            if not skip:
                code = [text[indent:] for text in lines[index + 1 : end]]
                yield Example(path, index + 2, code, context)
            context, skip = [], False
            index = end
        elif line and (context or skip):
            sys.exit(f"{path}:{index + 1}: an example comment must be right above its block")
        index += 1


def compiler_arguments(derived_data):
    products = derived_data / "Build/Products/Debug"
    if not (products / "Gymnazo.swiftmodule").exists():
        sys.exit(f"Build the package first: {products} has no Gymnazo module.")
    checkouts = derived_data / "SourcePackages/checkouts"
    cmlx = checkouts / "mlx-swift/Source/Cmlx/include"
    module_maps = [
        derived_data / "Build/Intermediates.noindex/GeneratedModuleMaps/Box2D.modulemap",
        cmlx / "module.modulemap",
        checkouts / "swift-numerics/Sources/_NumericsShims/include/module.modulemap",
    ]
    arguments = ["xcrun", "swiftc", "-swift-version", "6", "-parse-as-library", "-emit-sil"]
    arguments += ["-wmo", "-suppress-warnings", "-o", "/dev/null"]
    arguments += ["-target", "arm64-apple-macosx15.0", "-I", str(products), "-Xcc", f"-I{cmlx}"]
    for module_map in module_maps:
        arguments += ["-Xcc", f"-fmodule-map-file={module_map}"]
    return arguments


def main():
    parser = argparse.ArgumentParser(description="Compile the documented Swift examples.")
    parser.add_argument("derived_data", type=pathlib.Path, help="xcodebuild's derived data folder")
    derived_data = parser.parse_args().derived_data.resolve()
    arguments = compiler_arguments(derived_data)
    paths = [pathlib.Path("README.md")]
    paths += sorted(pathlib.Path("Sources/Gymnazo/Gymnazo.docc").rglob("*.md"))
    found = [example for path in paths for example in examples(path)]

    with tempfile.TemporaryDirectory() as folder:

        def compile_example(item):
            number, example = item
            file = pathlib.Path(folder) / f"example{number}.swift"
            file.write_text(example.source(), encoding="utf-8")
            command = arguments + ["-module-name", file.stem, str(file)]
            return example, subprocess.run(command, capture_output=True, text=True)

        with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
            results = list(pool.map(compile_example, enumerate(found, start=1)))

    failures = [(example, result) for example, result in results if result.returncode != 0]
    for example, result in failures:
        print(f"{example.path}:{example.line}: this example does not compile")
        print(result.stderr)
    print(f"{len(found) - len(failures)} of {len(found)} examples compile.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
