"""Heuristic failure-mode tagging and per-image BLEU-4 comparison for both models."""

import json
from collections import Counter
from pathlib import Path

from pycocoevalcap.bleu.bleu import Bleu

ROOT = Path(__file__).resolve().parents[2]
CAPTIONS_PATH = ROOT / "reports" / "generated_captions.json"
JSON_OUT_PATH = ROOT / "reports" / "error_analysis.json"
MD_OUT_PATH = ROOT / "reports" / "error_analysis.md"

MIN_WORDS = 4
REPEAT_THRESHOLD = 3


def flag_caption(caption: str) -> list:
    flags = []
    words = caption.split()

    word_counts = Counter(words)
    bigrams = list(zip(words, words[1:]))
    bigram_counts = Counter(bigrams)
    if any(c >= REPEAT_THRESHOLD for c in word_counts.values()) or any(
        c >= REPEAT_THRESHOLD for c in bigram_counts.values()
    ):
        flags.append("degenerate_repetition")

    if len(words) < MIN_WORDS:
        flags.append("too_short")

    if "<unk>" in words:
        flags.append("contains_unk")

    return flags


def per_image_bleu4(reference: list, hypothesis: str, image_id: str) -> float:
    gts = {image_id: reference}
    res = {image_id: [hypothesis]}
    bleu_scorer = Bleu(4)
    scores, _ = bleu_scorer.compute_score(gts, res)
    return scores[3]  # BLEU-4


def main() -> None:
    with open(CAPTIONS_PATH) as f:
        data = json.load(f)

    print(f"Total test images: {len(data)}")

    per_image = {}
    flag_counts = {"baseline": Counter(), "attention": Counter()}

    for filename, entry in data.items():
        references = entry["references"]
        baseline_caption = entry["baseline"]
        attention_caption = entry["attention"]

        baseline_flags = flag_caption(baseline_caption)
        attention_flags = flag_caption(attention_caption)
        for flag in baseline_flags:
            flag_counts["baseline"][flag] += 1
        for flag in attention_flags:
            flag_counts["attention"][flag] += 1

        baseline_bleu4 = per_image_bleu4(references, baseline_caption, filename)
        attention_bleu4 = per_image_bleu4(references, attention_caption, filename)

        per_image[filename] = {
            "baseline_caption": baseline_caption,
            "attention_caption": attention_caption,
            "references": references,
            "baseline_flags": baseline_flags,
            "attention_flags": attention_flags,
            "baseline_bleu4": baseline_bleu4,
            "attention_bleu4": attention_bleu4,
            "bleu4_diff": attention_bleu4 - baseline_bleu4,
        }

    total = len(data)
    categories = ["degenerate_repetition", "too_short", "contains_unk"]

    print("\n=== Failure category summary ===")
    header = f"{'Category':<22} {'Baseline':>16} {'Attention':>16}"
    print(header)
    print("-" * len(header))
    for cat in categories:
        b_count = flag_counts["baseline"][cat]
        a_count = flag_counts["attention"][cat]
        b_str = f"{b_count} ({b_count / total:.1%})"
        a_str = f"{a_count} ({a_count / total:.1%})"
        print(f"{cat:<22} {b_str:>16} {a_str:>16}")

    sorted_by_diff = sorted(per_image.items(), key=lambda kv: kv[1]["bleu4_diff"], reverse=True)
    top_improvements = sorted_by_diff[:5]
    regressions = [item for item in sorted_by_diff if item[1]["bleu4_diff"] < 0]
    top_regressions = sorted(regressions, key=lambda kv: kv[1]["bleu4_diff"])[:5]

    def print_examples(title, examples):
        print(f"\n=== {title} ===")
        for filename, info in examples:
            print(f"\n{filename} (BLEU-4 diff: {info['bleu4_diff']:+.4f})")
            print(f"  Baseline  (BLEU-4={info['baseline_bleu4']:.4f}): {info['baseline_caption']}")
            print(f"  Attention (BLEU-4={info['attention_bleu4']:.4f}): {info['attention_caption']}")
            print("  References:")
            for ref in info["references"]:
                print(f"    - {ref}")

    print_examples("Top 5 improvements (attention over baseline)", top_improvements)
    if top_regressions:
        print_examples("Top regressions (attention worse than baseline)", top_regressions)
    else:
        print("\n=== No regressions found: attention BLEU-4 >= baseline BLEU-4 on every test image ===")

    results = {
        "failure_category_counts": {
            "baseline": dict(flag_counts["baseline"]),
            "attention": dict(flag_counts["attention"]),
        },
        "total_images": total,
        "per_image": per_image,
    }
    with open(JSON_OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full error analysis to {JSON_OUT_PATH}")

    md_lines = ["# Error Analysis\n", "## Failure category summary\n"]
    md_lines.append("| Category | Baseline | Attention |")
    md_lines.append("|---|---|---|")
    for cat in categories:
        b_count = flag_counts["baseline"][cat]
        a_count = flag_counts["attention"][cat]
        md_lines.append(
            f"| {cat} | {b_count} ({b_count / total:.1%}) | {a_count} ({a_count / total:.1%}) |"
        )

    md_lines.append("\n## Top 5 improvements (attention over baseline)\n")
    for filename, info in top_improvements:
        md_lines.append(f"### {filename} (BLEU-4 diff: {info['bleu4_diff']:+.4f})")
        md_lines.append(f"- Baseline (BLEU-4={info['baseline_bleu4']:.4f}): {info['baseline_caption']}")
        md_lines.append(f"- Attention (BLEU-4={info['attention_bleu4']:.4f}): {info['attention_caption']}")
        md_lines.append("- References:")
        for ref in info["references"]:
            md_lines.append(f"  - {ref}")
        md_lines.append("")

    md_lines.append("## Top regressions (attention worse than baseline)\n")
    if top_regressions:
        for filename, info in top_regressions:
            md_lines.append(f"### {filename} (BLEU-4 diff: {info['bleu4_diff']:+.4f})")
            md_lines.append(f"- Baseline (BLEU-4={info['baseline_bleu4']:.4f}): {info['baseline_caption']}")
            md_lines.append(f"- Attention (BLEU-4={info['attention_bleu4']:.4f}): {info['attention_caption']}")
            md_lines.append("- References:")
            for ref in info["references"]:
                md_lines.append(f"  - {ref}")
            md_lines.append("")
    else:
        md_lines.append("No regressions found: attention BLEU-4 >= baseline BLEU-4 on every test image.\n")

    with open(MD_OUT_PATH, "w") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Saved human-readable summary to {MD_OUT_PATH}")


if __name__ == "__main__":
    main()
