"""Generate seeded parcel-station maps: . aisle, x rack, g counter, # wall."""

import argparse
from pathlib import Path
from random import Random


def generate_layout(difficulty: str, seed: int) -> str:
    """Return a rectangular ASCII map, including its trailing newline."""
    if difficulty not in ("easy", "hard"):
        raise ValueError(f"Unknown station difficulty: {difficulty!r}")
    rng = Random(seed)
    width = 28

    if difficulty == "easy":
        floor = [(0, 0)] + [(1, 27)] * 20 + [(0, 0)]
        bank_rows = (2, 6, 10, 14)
        bank_starts = (2, 10, 19)
        bank_min_length = 5
        counter_y = 20
    else:
        throat = rng.randint(11, 16)
        # Clipped corners and a smaller counter room beyond a single doorway.
        floor = ([(5, 23), (2, 26)] + [(1, 27)] * 13 + [(2, 26), (4, 24),
                 (throat, throat + 1)] + [(8, 22)] * 4 + [(10, 20)])
        bank_rows = (2, 5, 8, 11)
        bank_starts = (2, 11, 19)
        bank_min_length = 6
        counter_y = 22

    rows = [list("#" * left + "." * (right - left) + "#" * (width - right))
            for left, right in floor]
    # Two-deep banks: each rack still borders a carrying aisle on one side.
    for y in bank_rows:
        for x in bank_starts:
            length = bank_min_length + rng.randrange(2)
            for row in rows[y:y + 2]:
                row[x:x + length] = "x" * length

    counter_x = rng.randint(11, 14)
    rows[counter_y][counter_x:counter_x + 4] = "gggg"
    return "\n".join("".join(row) for row in rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--difficulty", required=True, choices=("easy", "hard"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new .txt file (never overwritten)")
    args = parser.parse_args()
    layout = generate_layout(args.difficulty, args.seed)
    try:
        with args.output.open("x", encoding="ascii", newline="\n") as output:
            output.write(layout)
    except OSError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
