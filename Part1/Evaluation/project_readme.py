"""Build one GitHub README from section sources and frozen result CSVs.

Edit the introduction above the root's generated-section marker, and edit each
section in its own README. Table bodies are derived from Result CSVs. No model,
dataset preprocessing, plotting or network operation is performed here.
"""
from pathlib import Path
import argparse
import re
from urllib.parse import urlsplit

from Part1.Evaluation.common import SCENE_ORDER, SCENE_LABELS, number, read_csv

PROJECT = Path(__file__).resolve().parents[2]
SECTIONS = ("Data", "Part1", "Part2", "Part3")
LINK = re.compile(r"(!?\[[^\]\n]*\]\()([^\s)]+)(\))")


def markdown_table(headers, rows, groups, directions):
    """Match the paper tables: arrows, per-scene best values and explicit deltas."""
    bold = set()
    for group in dict.fromkeys(groups):
        if group is None:
            continue
        indices = [i for i, value in enumerate(groups) if value == group]
        for column, higher in directions.items():
            values = [(i, float(rows[i][column])) for i in indices
                      if rows[i][column] != "—"]
            if values:
                best = (max if higher else min)(value for _, value in values)
                bold.update((i, column) for i, value in values if value == best)
    result = ["| " + " | ".join(headers) + " |",
              "| " + " | ".join("---" for _ in headers) + " |"]
    for i, row in enumerate(rows):
        cells = [f"**{value}**" if (i, j) in bold else str(value)
                 for j, value in enumerate(row)]
        result.append("| " + " | ".join(cells) + " |")
    return "\n".join(result)


def one(data, **fields):
    matches = [row for row in data if all(row.get(k) == v for k, v in fields.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one frozen result: {fields}")
    return matches[0]


def part1_table(stage='3000', scenes=SCENE_ORDER):
    data = read_csv(PROJECT / "Part1/Result/main_results.csv")
    metrics = (("psnr", 3), ("ssim", 4), ("lpips", 4), ("nate_percent", 4),
               ("rotation_error_deg", 3), ("initialization_seconds", 2), ("total_seconds", 2))
    labels = {"colmap": "COLMAP", "vggt": "VGGT", "omega": "VGGT-Omega", "da3": "DA3"}
    rows, groups = [], []
    for scene in scenes:
        for method, label in labels.items():
            r = one(data, dataset=scene, method=method, stage=stage, split="test", seed="42")
            rows.append([SCENE_LABELS.get(scene,scene.removeprefix('mip360-').title()), label, *[number(r.get(k), d) for k, d in metrics]])
            groups.append(scene)
    return markdown_table(
        ["Scene", "Initializer", "PSNR (dB) ↑", "SSIM ↑", "LPIPS ↓", "nATE (%) ↓",
         "Rotation (°) ↓", "Init. (s) ↓", "Total (s) ↓"],
        rows, groups, {2: True, 3: True, 4: False, 5: False, 6: False, 7: False, 8: False})


def part2_table(mode):
    from Part2.Evaluation.main_table import METRICS
    data = read_csv(PROJECT / "Part2/Result/main_results.csv")
    rows, groups = [], []
    precision = {k: 4 if k in ("ssim", "lpips", "ate_rmse") else 3 for k in METRICS}
    for scene in SCENE_ORDER:
        if not all(any(r['dataset']==scene and r['view_mode']==mode and r['preset']==p and r['split']=='test'
                       for r in data) for p in ('baseline','tuned')):
            continue
        pair = {}
        for preset in ("baseline", "tuned"):
            pair[preset] = one(data, dataset=scene, view_mode=mode, preset=preset,
                               split="test", seed="42")
            rows.append([SCENE_LABELS[scene], preset.title(),
                         *[number(pair[preset][k], precision[k]) for k in METRICS]])
            groups.append(scene)
        rows.append([SCENE_LABELS[scene], "Δ Tuned − Baseline", *[
            number(float(pair["tuned"][k]) - float(pair["baseline"][k]), precision[k], signed=True)
            for k in METRICS]])
        groups.append(None)
    return markdown_table(
        ["Scene", "Parameters", "PSNR (dB) ↑", "SSIM ↑", "LPIPS ↓", "ATE ↓",
         "Init. (s) ↓", "Total (s) ↓"], rows, groups,
        {2: True, 3: True, 4: False, 5: False, 6: False, 7: False})


def part3_table():
    from Part3.Evaluation.main_table import METHODS, METRICS
    data = read_csv(PROJECT / "Part3/Result/main_results.csv")
    rows, groups = [], []
    for scene in SCENE_ORDER:
        for method, stage, label in METHODS:
            r = one(data, dataset=scene, method=method, stage=stage, split="test", seed="42")
            values = [number(r[k], 4 if k in ("ssim", "lpips", "ate_rmse") else
                             3 if k == "psnr" else 2) for k in METRICS]
            rows.append([SCENE_LABELS[scene], label, *values])
            groups.append(scene)
    return markdown_table(
        ["Scene", "Method", "PSNR (dB) ↑", "SSIM ↑", "LPIPS ↓", "ATE ↓", "Time (s)*"],
        rows, groups, {2: True, 3: True, 4: False, 5: False})


def ablation_table():
    from Part3.Evaluation.ablation_table import ARMS
    data = read_csv(PROJECT / "Part3/Result/main_results.csv")
    rows, groups = [], []
    for scene in SCENE_ORDER:
        full = one(data, dataset=scene, method="ours", stage="R2", split="test", seed="42")
        for arm, label in ARMS:
            r = one(data, dataset=scene, method=arm, stage="R2", split="test", seed="42")
            switches = ["✓" if r[k].lower() == "true" else "—" for k in ("had", "dropout", "artifixer")]
            values = [number(r[k], 3 if k == "psnr" else 4) for k in ("psnr", "ssim", "lpips")]
            delta = number(float(r["psnr"]) - float(full["psnr"]), 3, signed=True)
            rows.append([SCENE_LABELS[scene], label, *switches, *values, delta])
            groups.append(scene)
    return markdown_table(
        ["Scene", "Method", "HAD", "Dropout", "ArtiFixer", "PSNR (dB) ↑", "SSIM ↑",
         "LPIPS ↓", "Δ PSNR vs All ↑"], rows, groups, {5: True, 6: True, 7: False})


def replace_block(text, name, content):
    start, end = f"<!-- BEGIN {name} -->", f"<!-- END {name} -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"Missing or duplicated generated block: {name}")
    before, tail = text.split(start)
    _, after = tail.split(end)
    return before + start + "\n\n" + content.rstrip() + "\n\n" + end + after


def rebase(text, directory):
    """Rebase our inline Markdown links and headings, leaving fenced code intact."""
    def target(match):
        value = match[2]
        parts = urlsplit(value)
        if parts.scheme or parts.netloc or value.startswith(("#", "/")):
            return match[0]
        resolved = (PROJECT / directory / parts.path).resolve()
        relative = resolved.relative_to(PROJECT).as_posix()
        if not parts.fragment and relative in {f"{s}/README.md" for s in SECTIONS}:
            url = "#" + relative.split("/")[0].lower()
        else:
            url = relative + ("?" + parts.query if parts.query else "")
            url += "#" + parts.fragment if parts.fragment else ""
        return match[1] + url + match[3]
    result, fence = [], None
    for line in text.splitlines():
        token = re.match(r"^\s*(`{3,}|~{3,})", line)
        if token:
            if fence is None:
                fence = token[1][0]
            elif token[1][0] == fence:
                fence = None
            result.append(line)
            continue
        if fence is None:
            if re.match(r"^#{1,5} ", line):
                line = "#" + line
            line = LINK.sub(target, line)
        result.append(line)
    return "\n".join(result).strip()


def build(*, check=False):
    sources = {s: (PROJECT / s / "README.md").read_text() for s in SECTIONS}
    sources["Part1"] = replace_block(sources["Part1"], "TABLE PART1", part1_table())
    for mode in ("full", "sparse"):
        sources["Part2"] = replace_block(sources["Part2"], f"TABLE PART2 {mode.upper()}", part2_table(mode))
    sources["Part3"] = replace_block(sources["Part3"], "TABLE PART3 MAIN", part3_table())
    sources["Part3"] = replace_block(sources["Part3"], "TABLE PART3 ABLATION", ablation_table())
    body = "\n\n---\n\n".join(f'<a id="{s.lower()}"></a>\n\n{rebase(sources[s], s)}' for s in SECTIONS)
    path = PROJECT / "README.md"
    root = replace_block(path.read_text(), "GENERATED SECTIONS", body)
    expected = {PROJECT / s / "README.md": text for s, text in sources.items()}
    expected[path] = root
    changed = [p for p, text in expected.items() if p.read_text() != text]
    if check and changed:
        raise ValueError("Regenerate README content: " + ", ".join(str(p.relative_to(PROJECT)) for p in changed))
    if not check:
        for p in changed:
            temporary = p.with_suffix(".md.partial")
            temporary.write_text(expected[p])
            temporary.replace(p)
    return len(changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify freshness without writing files.")
    args = parser.parse_args()
    try:
        count = build(check=args.check)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print("README sources, tables and combined view are current." if args.check else
          f"Updated {count} README files; no experiments started.")


if __name__ == "__main__":
    main()
