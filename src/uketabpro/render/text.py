"""Plain-text tab (monospace), readable anywhere."""

from __future__ import annotations

from typing import List, Optional, Tuple

from ..model import Score
from .common import printed_layout, section_at

CELL = 3  # characters per 16th slot


def _count_cell(s: int) -> str:
    if s % 4 == 0:
        return str(s // 4 + 1)
    return "&" if s % 4 == 2 else "."


def to_text(score: Score, bars_per_line: int = 4) -> str:
    inst = score.instrument
    slots = score.slots_per_bar
    labels = [lab for lab, _ in inst.strings][::-1]  # top line = string 1
    lines: List[str] = [score.title, inst.name + (f" - arrangement: {score.arrangement}" if score.arrangement else ""),
                        f"Key: {score.key}   Tempo: {round(score.tempo)} BPM   Time: {score.beats_per_bar}/4"
                        + ("   Swing (8ths long-short)" if score.swing else ""), "",
                        "Legend: numbers = frets, x = chuck (muted strum), k = knock (tap on the body), ~ = tremolo,",
                        "        > = accent, d/u = strum down/up, h = hammer-on, p = pull-off, / = slide,",
                        "        r = roll the chord (low to high), 12* = harmonic at fret 12,",
                        "        |: ... :|xN = play N times. Each column group is one 16th note.", ""]
    lines += score.notes + ([""] if score.notes else [])

    # (bar index, opens repeat, closes repeat with N plays or None)
    blocks: List[Tuple[int, bool, Optional[int]]] = []
    opening = False
    for kind, val in printed_layout(score):
        if kind == "repeat_start":
            opening = True
        elif kind == "repeat_end":
            i, op, _ = blocks[-1]
            blocks[-1] = (i, op, val)
        else:
            blocks.append((val, opening, None))
            opening = False

    for start in range(0, len(blocks), bars_per_line):
        chunk = blocks[start:start + bars_per_line]
        chord_line = mark_line = count_line = text_line = " " * 3
        rows = [f"{lab:<2}|" for lab in labels]
        for bi, opens, closes in chunk:
            bar = score.bars[bi]
            sec = section_at(score, bi)
            if sec:
                lines.append(f"[{sec.name}]" + (f"  {sec.note}" if sec.note else ""))
            cells = [["-" * CELL for _ in range(slots)] for _ in labels]
            top = [" " * CELL for _ in range(slots)]
            for e in bar.events:
                if e.perc == "chuck":
                    for row in range(len(labels)):
                        cells[row][e.slot] = "x".ljust(CELL, "-")
                elif e.perc == "knock":
                    cells[len(labels) - 1][e.slot] = "k".ljust(CELL, "-")
                for n in e.notes:
                    if n.string is None:
                        continue
                    row = len(labels) - 1 - n.string
                    mark = {"h": "h", "p": "p", "sl": "/"}.get(e.tech or "", "") \
                        if n.pitch == max(x.pitch for x in e.notes) else ""
                    txt = mark + str(n.fret) + ("*" if n.harmonic else "~" if e.tremolo else "")
                    cells[row][e.slot] = txt.ljust(CELL, "-")[:CELL]
                flag = (">" if e.accent else "") + ("r" if e.roll else "") + {"down": "d", "up": "u"}.get(e.strum or "", "")
                if flag:
                    top[e.slot] = flag.ljust(CELL)[:CELL]
            text_line += (" " * len(":" if opens else "")) + bar.text[:slots * CELL].ljust(slots * CELL) + " "
            ch = [" " * CELL for _ in range(slots)]
            for s, lab in bar.chords:
                ch[s] = lab.ljust(CELL)
            pad = ":" if opens else ""
            for r in range(len(labels)):
                rows[r] += pad + "".join(cells[r]) + ("|" if closes is None else ":|")
            sp = " " * len(pad)
            chord_line += sp + "".join(ch)[:slots * CELL].ljust(slots * CELL) + " "
            mark_line += sp + "".join(top) + " "
            count_line += sp + "".join(_count_cell(s).ljust(CELL) for s in range(slots)) + " "
            if closes:
                tag = f"x{closes}"
                rows[0] += tag
                for r in range(1, len(rows)):
                    rows[r] += " " * len(tag)
                chord_line += " " * len(tag)
                text_line += " " * len(tag)
                mark_line += " " * len(tag)
                count_line += " " * len(tag)
        if text_line.strip():
            lines.append(text_line.rstrip())
        lines.append(chord_line.rstrip())
        if mark_line.strip():
            lines.append(mark_line.rstrip())
        lines += rows
        lines.append(count_line.rstrip())
        lines.append("")
    return "\n".join(lines) + "\n"
