"""Split Markdown files into one chunk per non-empty section.

Each chunk keeps the full section text, with the heading and source
filename stored as metadata.
"""

import sys
from pathlib import Path

MARKDOWN_DIR = Path(__file__).resolve().parents[1] / "data" / "corpus" / "markdown"


def read_sections(path):
    text = path.read_text(encoding="utf-8")
    sections = []
    heading, body = None, []
    for line in text.splitlines():
        if line.startswith("#"):
            if heading is not None:
                sections.append((heading, body))
            heading, body = line.lstrip("#").strip(), []
        elif heading is not None:
            body.append(line)
    if heading is not None:
        sections.append((heading, body))
    return sections


def make_chunks(path, sections):
    chunks = []
    for heading, body in sections:
        text = "\n".join(body).strip()
        if text:
            chunks.append({"text": text, "metadata": {"heading": heading, "source": path.name}})
    return chunks


def main():
    if len(sys.argv) > 2:
        sys.exit("usage: python -m main.read_md_sections [file.md]")
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) == 2:
        paths = [Path(sys.argv[1])]
    else:
        paths = sorted(MARKDOWN_DIR.glob("*.md"))
        if not paths:
            sys.exit(f"no .md files found in {MARKDOWN_DIR}")

    all_chunks = []
    total_sections = non_empty_sections = 0
    for path in paths:
        sections = read_sections(path)
        chunks = make_chunks(path, sections)
        raw = path.read_text(encoding="utf-8")

        non_empty = [s for s in sections if "\n".join(s[1]).strip()]
        # Every non-empty section must have become exactly one chunk,
        # and every chunk's text must appear verbatim in the source file.
        assert len(chunks) == len(non_empty), f"{path.name}: section/chunk count mismatch"
        for chunk, (heading, _) in zip(chunks, non_empty):
            assert chunk["metadata"]["heading"] == heading, f"{path.name}: heading mismatch"
            assert chunk["text"] in raw, f"{path.name}: chunk text not found in source"

        total_sections += len(sections)
        non_empty_sections += len(non_empty)
        all_chunks.extend(chunks)

    print(f"Files:              {len(paths)}")
    print(f"Sections:           {total_sections}")
    print(f"Non-empty sections: {non_empty_sections}")
    print(f"Empty (skipped):    {total_sections - non_empty_sections}")
    print(f"Chunks:             {len(all_chunks)}")
    print("Check: no non-empty section dropped "
          f"({len(all_chunks)} chunks == {non_empty_sections} non-empty sections)")

    if all_chunks:
        chunk = all_chunks[1] if len(all_chunks) > 1 else all_chunks[0]
        print()
        print("Example chunk:")
        print(f"  metadata: {chunk['metadata']}")
        print("  text:")
        for line in chunk["text"].splitlines():
            print(f"    {line}")


if __name__ == "__main__":
    main()
