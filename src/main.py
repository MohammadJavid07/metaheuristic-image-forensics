import argparse
import csv
import os
import matplotlib.pyplot as plt
from load_data import load_tgif2_sample
from region_proposals import extract_superpixel_candidates
from feature_extractor import compute_dual_signal_features
from optimizers import run_binary_genetic_algorithm, run_binary_pso
from evaluate import reconstruct_prediction_mask, compute_metrics
from subset_builder import build_representative_subset

LOG_CSV_PATH = "outputs/experiment_log.csv"


def load_completed_keys(csv_path: str = LOG_CSV_PATH) -> set[tuple[str, str, str, str, str]]:
    """
    Reads previously logged runs so interrupted or repeated sweeps can resume safely
    without writing duplicate rows for the same (Optimizer, Stage, Split, Sample, Lambda).
    """
    completed: set[tuple[str, str, str, str, str]] = set()
    if not os.path.exists(csv_path):
        return completed

    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (
                row.get("Optimizer", "").strip().upper(),
                row.get("Stage", "").strip(),
                row.get("Split", "").strip(),
                row.get("Sample", "").strip(),
                str(row.get("Lambda", "")).strip(),
            )
            if all(key):
                completed.add(key)
    return completed


def append_experiment_row(row_data: list, csv_path: str = LOG_CSV_PATH):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.exists(csv_path)
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(
                ["Optimizer", "Stage", "Split", "Sample", "Lambda", "IoU", "F1", "Precision", "Recall"]
            )
        writer.writerow(row_data)


def run_single_sample(
    image_path: str,
    mask_path: str,
    lambda_val: float = 1.5,
    stage: str = "pilot",
    split_name: str = "all",
    optimizer_name: str = "bga",
    save_vis: bool = False,
    skip_if_logged: bool = True,
    completed_keys: set[tuple[str, str, str, str, str]] | None = None,
):
    opt_key = optimizer_name.lower()
    sample_name = os.path.basename(image_path)
    run_key = (opt_key.upper(), stage, split_name, sample_name, str(lambda_val))

    if skip_if_logged and completed_keys is not None and run_key in completed_keys:
        print(f"[Skip] Already logged: {run_key}")
        return None

    print("=" * 50)
    print(
        f"Starting Metaheuristic Pipeline [optimizer={opt_key.upper()}, "
        f"stage={stage}, split={split_name}, lambda={lambda_val}]"
    )
    print("=" * 50)

    # 1. Load Data
    image, gt_mask = load_tgif2_sample(image_path, mask_path)
    if image is None:
        return None

    # 2. Extract Candidate Regions (SLIC)
    segments, region_ids = extract_superpixel_candidates(image, n_segments=50, compactness=10)

    # 3. Dual-Signal Feature Extraction
    f_scores, s_scores = compute_dual_signal_features(image, segments, region_ids)

    # 4. Metaheuristic Optimization (identical budget & seed=42)
    valid_region_ids = [rid for rid in region_ids if rid in f_scores]

    if opt_key == "bga":
        best_ind = run_binary_genetic_algorithm(
            f_scores,
            s_scores,
            segments,
            n_regions=len(valid_region_ids),
            n_gens=30,
            pop_size=80,
            lambda_reg=lambda_val,
            random_seed=42,
            region_ids=valid_region_ids,
        )
    elif opt_key == "bpso":
        best_ind = run_binary_pso(
            f_scores,
            s_scores,
            segments,
            n_regions=len(valid_region_ids),
            n_gens=30,
            pop_size=80,
            lambda_reg=lambda_val,
            random_seed=42,
            region_ids=valid_region_ids,
        )
    else:
        raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Choose 'bga' or 'bpso'.")

    # 5. Evaluation
    pred_mask = reconstruct_prediction_mask(segments, best_ind, valid_region_ids)
    iou, f1, prec, rec = compute_metrics(pred_mask, gt_mask)

    print("\n[Final Pipeline Results]")
    print(f"  - Optimizer: {opt_key.upper()}")
    print(f"  - Sample:    {sample_name}")
    print(f"  - IoU Score: {iou:.4f}")
    print(f"  - F1-Score:  {f1:.4f}")
    print(f"  - Precision: {prec:.4f}")
    print(f"  - Recall:    {rec:.4f}")

    # 6. Log Metrics to CSV (resume-safe)
    append_experiment_row([
        opt_key.upper(),
        stage,
        split_name,
        sample_name,
        lambda_val,
        f"{iou:.4f}",
        f"{f1:.4f}",
        f"{prec:.4f}",
        f"{rec:.4f}",
    ])
    if completed_keys is not None:
        completed_keys.add(run_key)
    print(f"[Success] Logged results to {LOG_CSV_PATH}")

    # 7. Visualization (kept off by default during large sweeps)
    if save_vis:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(image)
        axes[0].set_title("Tampered Input Image")
        axes[0].axis("off")

        axes[1].imshow(gt_mask, cmap="gray")
        axes[1].set_title("Ground-Truth Mask")
        axes[1].axis("off")

        axes[2].imshow(pred_mask, cmap="gray")
        axes[2].set_title(f"{opt_key.upper()} Prediction (IoU: {iou:.2f})")
        axes[2].axis("off")

        plt.tight_layout()
        sample_stem = os.path.splitext(sample_name)[0]
        out_path = f"outputs/prediction_{opt_key}_{stage}_{sample_stem}_lambda_{lambda_val}.png"
        plt.savefig(out_path, dpi=300)
        plt.close(fig)
        print(f"[Success] Saved visualization to {out_path}\n")

    return {"iou": iou, "f1": f1, "precision": prec, "recall": rec}


def run_subset_sweep(
    stage: str = "pilot",
    max_samples: int | None = None,
    lambdas: list[float] | None = None,
    optimizer: str = "both",
    save_vis: bool = False,
):
    if lambdas is None:
        lambdas = [0.5, 1.0, 1.5, 2.0]

    subset_rows, _ = build_representative_subset(
        stage=stage,
        max_samples=max_samples,
        seed=42,
        ensure_diverse_local=True,
    )

    completed_keys = load_completed_keys(LOG_CSV_PATH)
    optimizers_to_run = ["bga", "bpso"] if optimizer.lower() == "both" else [optimizer.lower()]

    for opt_name in optimizers_to_run:
        for l_val in lambdas:
            metrics_list = []
            for row in subset_rows:
                res = run_single_sample(
                    image_path=row["image_path"],
                    mask_path=row["mask_path"],
                    lambda_val=l_val,
                    stage=stage,
                    split_name=row.get("split", "all"),
                    optimizer_name=opt_name,
                    save_vis=save_vis,
                    skip_if_logged=True,
                    completed_keys=completed_keys,
                )
                if res is not None:
                    metrics_list.append(res)

            if metrics_list:
                avg_iou = sum(m["iou"] for m in metrics_list) / len(metrics_list)
                avg_f1 = sum(m["f1"] for m in metrics_list) / len(metrics_list)
                avg_prec = sum(m["precision"] for m in metrics_list) / len(metrics_list)
                avg_rec = sum(m["recall"] for m in metrics_list) / len(metrics_list)
                print(
                    f"[Summary | opt={opt_name.upper()} | stage={stage} | lambda={l_val}] "
                    f"Mean IoU={avg_iou:.4f}, F1={avg_f1:.4f}, Prec={avg_prec:.4f}, Rec={avg_rec:.4f}"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Metaheuristic Image Forensics Pipeline")
    parser.add_argument("--stage", choices=["pilot", "expanded", "scale500"], default="pilot")
    parser.add_argument("--optimizer", choices=["bga", "bpso", "both"], default="both")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--save-vis", action="store_true")
    args = parser.parse_args()

    run_subset_sweep(
        stage=args.stage,
        max_samples=args.max_samples,
        lambdas=[0.5, 1.0, 1.5, 2.0],
        optimizer=args.optimizer,
        save_vis=args.save_vis,
    )