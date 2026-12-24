"""Search independent research methods using only the Python standard library."""

import argparse
import json
from pathlib import Path


def search(root, terms, candidates=False):
    """Match all terms across an entry's name, README, proposal and reuse notes."""
    terms = [term.casefold() for term in terms]
    for readme in sorted((root / "methods").glob("*/README.md")):
        entry = readme.parent
        if entry.is_symlink() or readme.is_symlink() or not readme.is_file():
            continue
        proposal = entry / "UPSTREAM.md"
        candidate = proposal.is_file() and not proposal.is_symlink()
        if candidates and not candidate:
            continue

        body = readme.read_text(encoding="utf-8", errors="replace")
        title = next(
            (s[2:] for s in body.splitlines() if s.startswith("# ")), entry.name
        )
        sources = {readme: entry.name + "\n" + body}
        if terms:
            uses = entry / "uses"
            notes = [] if uses.is_symlink() else sorted(uses.glob("*"))
            for path in [proposal, *notes]:
                if (
                    path.suffix in {".md", ".yaml", ".yml", ".json"}
                    and path.is_file()
                    and not path.is_symlink()
                ):
                    sources[path] = path.read_text(encoding="utf-8", errors="replace")

        matches = set()
        for term in terms:
            found = [
                p.relative_to(entry).as_posix()
                for p, text in sources.items()
                if term in text.casefold()
            ]
            if not found:
                break
            matches.update(found)
        else:
            yield {
                "path": entry.relative_to(root).as_posix(),
                "title": title,
                "candidate": candidate,
                "matches": sorted(matches),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "terms", nargs="*", help="case-insensitive substrings, all required"
    )
    parser.add_argument(
        "--candidates", action="store_true", help="only entries with UPSTREAM.md"
    )
    parser.add_argument("--json", action="store_true", help="emit a JSON array")
    args = parser.parse_args()
    entries = search(Path(__file__).resolve().parent, args.terms, args.candidates)
    if args.json:
        print(json.dumps(list(entries), ensure_ascii=False, indent=2))
    else:
        for item in entries:
            print(item["path"], item["title"], ", ".join(item["matches"]), sep="\t")


if __name__ == "__main__":
    main()
