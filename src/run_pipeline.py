import argparse
import csv
import os
import statistics
import cv2
import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor
import numpy as np

from evaluate import compute_metrics, reconstruct_prediction_mask
from feature_extractor import compute_dual_signal_features
from load_data import load_tgif2_sample
from optimizers import run_binary_genetic_algorithm, run_binary_pso
from region_proposals import extract_superpixel_candidates
from subset_builder import build_representative_subset, discover_pairs

# =====================================================================
# SINGLE CONTROL PANEL — Change these values to scale your entire project
# =====================================================================
DEFAULT_TARGET_SAMPLES = 500
DATA_IMAGES_DIR = "data/tgif2_dataset/images"
DATA_MASKS_DIR = "data/tgif2_dataset/masks"
HF_DATASET_NAME = "IDLabMedia/tgif-dataset"
LAMBDAS = [0.5, 1.0, 1.5, 2.0]
OPTIMIZERS = ["bga", "bpso"]
IMAGE_SIZE = 256
RANDOM_SEED = 42
LOG_CSV_PATH = "outputs/experiment_log.csv"
REPORT_DOCX_PATH = "Metaheuristic_Image_Forensics_Project_Report.docx"
# =====================================================================


def ensure_dataset_size(
    target_samples: int,
    images_dir: str = DATA_IMAGES_DIR,
    masks_dir: str = DATA_MASKS_DIR,
    dataset_name: str = HF_DATASET_NAME,
    image_size: int = IMAGE_SIZE,
    max_per_source_group: int = 3,
):
    """
    Ensures `target_samples` real TGIF2 image-mask pairs exist in `images_dir` and `masks_dir`.
    If fewer pairs exist on disk, streams only the missing pairs from Hugging Face.
    """
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    existing_pairs = discover_pairs(images_dir, masks_dir)
    current_count = len(existing_pairs)

    if current_count >= target_samples:
        print(f"[Dataset] Ready: {current_count} pairs found on disk (target={target_samples}).")
        return

    needed = target_samples - current_count
    print(f"[Dataset] Found {current_count} pairs; streaming {needed} more real TGIF2 pairs...")

    from datasets import load_dataset

    stream = load_dataset(dataset_name, split="train", streaming=True)
    existing_stems = {os.path.splitext(os.path.basename(p[0]))[0] for p in existing_pairs}
    group_counts: dict[str, int] = {}
    added = 0

    for idx, row in enumerate(stream):
        if added >= needed:
            break

        pil_img = row.get("image") or row.get("edited_image") or row.get("tampered_image")
        pil_mask = row.get("mask") or row.get("gt_mask") or row.get("ground_truth_mask")
        if pil_img is None or pil_mask is None:
            continue

        raw_name = row.get("filename") or row.get("image_name") or row.get("id") or f"tgif2_{idx:06d}"
        stem = os.path.splitext(os.path.basename(str(raw_name)))[0]
        coco_id = str(row.get("coco_id") or row.get("source_id") or stem.split("_")[0])
        safe_stem = f"{coco_id}_{stem}" if not stem.startswith(coco_id) else stem

        if safe_stem in existing_stems or group_counts.get(coco_id, 0) >= max_per_source_group:
            continue

        img_rgb = np.array(pil_img.convert("RGB"))
        mask_gray = np.array(pil_mask.convert("L"))

        img_resized = cv2.resize(img_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
        mask_resized = cv2.resize(mask_gray, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
        _, mask_bin = cv2.threshold(mask_resized, 127, 255, cv2.THRESH_BINARY)

        if not np.any(mask_bin > 0):
            continue

        img_out = os.path.join(images_dir, f"{safe_stem}.png")
        mask_out = os.path.join(masks_dir, f"{safe_stem}_mask.png")
        cv2.imwrite(img_out, cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR))
        cv2.imwrite(mask_out, mask_bin)

        existing_stems.add(safe_stem)
        group_counts[coco_id] = group_counts.get(coco_id, 0) + 1
        added += 1

        if added % 50 == 0 or added == needed:
            print(f"[Dataset] Progress: {current_count + added}/{target_samples} pairs ready.")


def load_completed_keys(csv_path: str = LOG_CSV_PATH) -> set[tuple[str, str, str, str]]:
    """
    Tracks completed (Optimizer, Stage, Sample, Lambda) runs so sweeps can resume safely.
    """
    completed = set()
    if not os.path.exists(csv_path):
        return completed
    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (
                row.get("Optimizer", "").strip().upper(),
                row.get("Stage", "").strip(),
                row.get("Sample", "").strip(),
                str(row.get("Lambda", "")).strip(),
            )
            if all(key):
                completed.add(key)
    return completed


def run_experiments(subset_rows: list[dict], stage_name: str, optimizers: list[str], lambdas: list[float]):
    """
    Runs BGA and BPSO across all selected samples and lambda values, logging resume-safely.
    """
    os.makedirs(os.path.dirname(LOG_CSV_PATH), exist_ok=True)
    completed = load_completed_keys(LOG_CSV_PATH)
    file_exists = os.path.exists(LOG_CSV_PATH)

    with open(LOG_CSV_PATH, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Optimizer", "Stage", "Split", "Sample", "Lambda", "IoU", "F1", "Precision", "Recall"])

        for opt_name in optimizers:
            opt_upper = opt_name.upper()
            for l_val in lambdas:
                for row in subset_rows:
                    sample_name = os.path.basename(row["image_path"])
                    run_key = (opt_upper, stage_name, sample_name, str(l_val))
                    if run_key in completed:
                        continue

                    image, gt_mask = load_tgif2_sample(row["image_path"], row["mask_path"])
                    if image is None:
                        continue

                    segments, region_ids = extract_superpixel_candidates(image, n_segments=50, compactness=10)
                    f_scores, s_scores = compute_dual_signal_features(image, segments, region_ids)
                    valid_ids = [rid for rid in region_ids if rid in f_scores]

                    if opt_name.lower() == "bga":
                        best_ind = run_binary_genetic_algorithm(
                            f_scores, s_scores, segments,
                            n_regions=len(valid_ids), n_gens=30, pop_size=80,
                            lambda_reg=l_val, random_seed=RANDOM_SEED, region_ids=valid_ids,
                        )
                    else:
                        best_ind = run_binary_pso(
                            f_scores, s_scores, segments,
                            n_regions=len(valid_ids), n_gens=30, pop_size=80,
                            lambda_reg=l_val, random_seed=RANDOM_SEED, region_ids=valid_ids,
                        )

                    pred_mask = reconstruct_prediction_mask(segments, best_ind, valid_ids)
                    iou, f1, prec, rec = compute_metrics(pred_mask, gt_mask)

                    writer.writerow([
                        opt_upper, stage_name, row.get("split", "all"), sample_name,
                        l_val, f"{iou:.4f}", f"{f1:.4f}", f"{prec:.4f}", f"{rec:.4f}",
                    ])
                    f.flush()
                    completed.add(run_key)


def generate_updated_report(stage_name: str, subset_summary: dict, report_path: str = REPORT_DOCX_PATH):
    """
    Reads `outputs/experiment_log.csv` for `stage_name` and writes a clean, up-to-date Word report.
    """
    grouped: dict[tuple[str, str], list[dict]] = {}
    with open(LOG_CSV_PATH, mode="r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("Stage") != stage_name:
                continue
            key = (row["Optimizer"], str(row["Lambda"]))
            grouped.setdefault(key, []).append({
                "iou": float(row["IoU"]),
                "f1": float(row["F1"]),
                "prec": float(row["Precision"]),
                "rec": float(row["Recall"]),
            })

    doc = docx.Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)

    title = doc.add_paragraph()
    r_title = title.add_run("Meta-Heuristic Region Selection for Image Forensics on TGIF2")
    r_title.bold = True
    r_title.font.size = Pt(18)
    r_title.font.color.rgb = RGBColor(15, 45, 82)

    sub = doc.add_paragraph(
        f"Automated Project Report  |  Dataset Scale: {subset_summary['selected_subset_size']} Samples ({stage_name})\n"
        "Course: Meta-Heuristic Methods  |  Instructor: Dr. Öğr. Üyesi Şeyma Yücel Altay  |  Author: Mohammad Javid Miakhil"
    )
    sub.runs[0].font.size = Pt(10)

    h1 = doc.add_paragraph()
    r_h1 = h1.add_run("1. Dataset Curation & Leak-Free Verification")
    r_h1.bold = True
    r_h1.font.size = Pt(13)
    doc.add_paragraph(
        f"Selected {subset_summary['selected_subset_size']} stratified TGIF2 image-mask pairs across "
        f"{subset_summary['unique_source_groups']} unique source groups. "
        f"Cross-split group leakage detected: {subset_summary['cross_split_group_leakage']}. "
        f"Split counts: {subset_summary['split_counts']}."
    )

    h2 = doc.add_paragraph()
    r_h2 = h2.add_run("2. Experimental Results (Mean ± Std Dev)")
    r_h2.bold = True
    r_h2.font.size = Pt(13)

    headers = ["Optimizer", "Lambda", "Samples (N)", "IoU (Mean ± SD)", "F1 (Mean ± SD)", "Precision", "Recall"]
    sorted_keys = sorted(grouped.keys(), key=lambda x: (x[0], float(x[1])))
    table = doc.add_table(rows=1 + len(sorted_keys), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    for c_idx, h_text in enumerate(headers):
        run = table.rows[0].cells[c_idx].paragraphs[0].add_run(h_text)
        run.bold = True
        run.font.size = Pt(9.5)

    def fmt_ms(vals: list[float]) -> str:
        mean_v = statistics.mean(vals)
        sd_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return f"{mean_v:.4f} ± {sd_v:.4f}"

    for r_idx, (opt, lam) in enumerate(sorted_keys, start=1):
        items = grouped[(opt, lam)]
        row_vals = [
            opt,
            lam,
            str(len(items)),
            fmt_ms([x["iou"] for x in items]),
            fmt_ms([x["f1"] for x in items]),
            fmt_ms([x["prec"] for x in items]),
            fmt_ms([x["rec"] for x in items]),
        ]
        for c_idx, val in enumerate(row_vals):
            run = table.rows[r_idx].cells[c_idx].paragraphs[0].add_run(val)
            run.font.size = Pt(9.5)

    doc.save(report_path)
    print(f"[Report] Automatically updated '{report_path}' with {subset_summary['selected_subset_size']}-sample results.")


def run_standard_pipeline(target_samples: int = DEFAULT_TARGET_SAMPLES):
    stage_name = f"scale_{target_samples}"

    # 1. Ensure dataset on disk has `target_samples` real TGIF2 pairs
    ensure_dataset_size(target_samples=target_samples)

    # 2. Build stratified, leak-free subset
    subset_rows, summary = build_representative_subset(
        images_dir=DATA_IMAGES_DIR,
        masks_dir=DATA_MASKS_DIR,
        stage=stage_name,
        max_samples=target_samples,
        seed=RANDOM_SEED,
        ensure_diverse_local=False,
    )

    # 3. Run BGA & BPSO experiments (resume-safe)
    run_experiments(subset_rows, stage_name=stage_name, optimizers=OPTIMIZERS, lambdas=LAMBDAS)

    # 4. Update Word report automatically
    generate_updated_report(stage_name=stage_name, subset_summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="One-Command Scalable Metaheuristic Image Forensics Pipeline")
    parser.add_argument(
        "--target-samples",
        type=int,
        default=DEFAULT_TARGET_SAMPLES,
        help="Total number of real TGIF2 image-mask pairs to prepare, evaluate, and report.",
    )
    args = parser.parse_args()
    run_standard_pipeline(target_samples=args.target_samples)