"""Print a random entry from a words-collector CSV."""

import argparse
import csv
import random
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="从词库 CSV 中随机显示一个词条")
    parser.add_argument("csv_file", nargs="?", type=Path, default=Path("words.csv"))
    args = parser.parse_args()
    try:
        with args.csv_file.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if "word" not in (reader.fieldnames or []):
                parser.error(f"{args.csv_file} 缺少 word 列")
            words = [row["word"].strip() for row in reader if (row["word"] or "").strip()]
    except (OSError, UnicodeError, csv.Error) as exc:
        parser.exit(1, f"{args.csv_file}: {exc}\n")
    if not words:
        parser.exit(1, f"{args.csv_file} 没有词条\n")
    print(random.choice(words))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
