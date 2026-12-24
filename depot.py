"""Search independent research methods using only the Python standard library."""

import argparse
import json
from pathlib import Path


def search(root, terms, candidates=False, missing_mceg=False):
    """Match terms across an entry and its evidence without loading its code."""
    terms = [term.casefold() for term in terms]
    contracts = root / "mceg" / "contracts"
    for readme in sorted((root / "methods").glob("*/README.md")):
        entry = readme.parent
        if entry.is_symlink() or readme.is_symlink() or not readme.is_file():
            continue
        proposal = entry / "UPSTREAM.md"
        candidate = proposal.is_file() and not proposal.is_symlink()
        if candidates and not candidate:
            continue
        record = contracts / (entry.name + ".yaml")
        mceg = None
        if (
            not contracts.parent.is_symlink()
            and not contracts.is_symlink()
            and not record.is_symlink()
            and record.is_file()
        ):
            mceg = record.relative_to(root).as_posix()
        if missing_mceg and mceg:
            continue

        body = readme.read_text(encoding="utf-8", errors="replace")
        title = next(
            (s[2:] for s in body.splitlines() if s.startswith("# ")), entry.name
        )
        sources = {readme.name: entry.name + "\n" + body}
        if terms:
            if mceg:
                sources[mceg] = record.read_text(encoding="utf-8", errors="replace")
            uses = entry / "uses"
            notes = [] if uses.is_symlink() else sorted(uses.glob("*"))
            for path in [proposal, *notes]:
                if (
                    path.suffix in {".md", ".yaml", ".yml", ".json"}
                    and path.is_file()
                    and not path.is_symlink()
                ):
                    sources[path.relative_to(entry).as_posix()] = path.read_text(
                        encoding="utf-8", errors="replace"
                    )

        matches = set()
        for term in terms:
            found = [p for p, text in sources.items() if term in text.casefold()]
            if not found:
                break
            matches.update(found)
        else:
            yield {
                "path": entry.relative_to(root).as_posix(),
                "title": title,
                "candidate": candidate,
                "mceg": mceg,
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
    parser.add_argument(
        "--missing-mceg", action="store_true", help="entries without a method contract"
    )
    parser.add_argument("--json", action="store_true", help="emit a JSON array")
    args = parser.parse_args()
    entries = search(
        Path(__file__).resolve().parent, args.terms, args.candidates, args.missing_mceg
    )
    if args.json:
        print(json.dumps(list(entries), ensure_ascii=False, indent=2))
    else:
        for item in entries:
            print(
                item["path"],
                item["title"],
                ", ".join(item["matches"]) if args.terms else item["mceg"] or "-",
                sep="\t",
            )


if __name__ == "__main__":
    main()
