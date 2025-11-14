import os, json, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.preprocessing import label_binarize

import torch
import yaml

from utils import ensure_dir, set_global_seed, print_banner
from data_loader import load_bonn_dataset, make_case_splits_bonn, assemble_Xy_for_case, CASES
from model import summarize_model
from features import extract_feature_map, ChannelWisePCA
from train_eval import build_classifiers, train_cnn_for_fold, plot_training_curve
from metrics import compute_metrics


def main(cfg):
    set_global_seed(cfg["training"]["seed"])

    results_dir = cfg["output"]["results_dir"]
    ensure_dir(results_dir)
    ensure_dir(os.path.join(results_dir, "roc_plots"))
    ensure_dir(os.path.join(results_dir, "conf_mats"))
    ensure_dir(os.path.join(results_dir, "training_logs"))
    ensure_dir(os.path.join(results_dir, "training_curves"))
    ensure_dir(os.path.join(results_dir, "model_summary"))

    # Model summary table
    df = summarize_model()
    df.to_csv(
        os.path.join(results_dir, "model_summary", "Table3_model_summary.csv"),
        index=False,
    )

    print_banner("Loading Bonn dataset")
    data_by_set = load_bonn_dataset(cfg["data"]["bonn_root"])

    device = cfg["training"]["device"]
    if not torch.cuda.is_available() and device.startswith("cuda"):
        device = "cpu"
    print_banner(f"Using device: {device}")

    all_rows = []
    classifiers = build_classifiers()


    case_loss_means = {}  # case_id -> np.array of mean loss per epoch
    case_acc_means = {}   # case_id -> np.array of mean accuracy per epoch

    for case_id in range(1, 13):
        print_banner(f"CASE {case_id}: {CASES[case_id]}")
        groups = make_case_splits_bonn(case_id)
        X, y, class_names = assemble_Xy_for_case(data_by_set, groups)
        n_classes = len(class_names)

        skf = StratifiedKFold(
            n_splits=cfg["cv"]["n_splits"],
            shuffle=cfg["cv"]["shuffle"],
            random_state=cfg["cv"]["random_state"],
        )

        rows_case = []

        # pooled predictions for ROC
        pooled = {
            name: {"y_true": [], "y_score": []}
            for name in classifiers.keys()
        }

        loss_traces_case = []
        acc_traces_case = []

        for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X, y), start=1):
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_te, y_te = X[te_idx], y[te_idx]

            log_file = None
            if cfg["output"]["save_training_logs"]:
                log_file = os.path.join(
                    results_dir, "training_logs", f"Case{case_id}_fold{fold_idx}.log"
                )
                if os.path.exists(log_file):
                    os.remove(log_file)

            # ---- Train CNN for this fold ----
            model, losses, accs = train_cnn_for_fold(
                X_tr,
                y_tr,
                n_classes=n_classes,
                device=device,
                epochs=cfg["training"]["epochs"],
                batch_size=cfg["training"]["batch_size"],
                lr=cfg["training"]["learning_rate"],
                weight_decay=cfg["training"]["l2_weight_decay"],
                dropout=cfg["training"]["dropout"],
                verbose_every=cfg["training"]["verbose_every"],
                log_file=log_file,
            )

            loss_traces_case.append(losses)
            acc_traces_case.append(accs)

            if cfg["output"]["save_training_curves"]:
                out_png = os.path.join(
                    results_dir,
                    "training_curves",
                    f"Case{case_id}_fold{fold_idx}.png",
                )
                plot_training_curve(losses, out_png)

            # ---- Deep feature extraction ----
            fmap_tr = extract_feature_map(
                model, X_tr, device=device, batch_size=64
            )  # (N,23,128)
            fmap_te = extract_feature_map(model, X_te, device=device, batch_size=64)

            cwpca = ChannelWisePCA(
                n_components=cfg["features"]["pca_components_per_channel"]
            )
            cwpca.fit(fmap_tr)
            deep_tr = cwpca.transform(fmap_tr)
            deep_te = cwpca.transform(fmap_te)

            # ---- Shallow classifiers ----
            for clf_name, clf in classifiers.items():
                clf.fit(deep_tr, y_tr)
                y_hat = clf.predict(deep_te)
                metrics = compute_metrics(y_te, y_hat, class_names)
                row = {"Case": case_id, "Name": str(class_names), "Classifier": clf_name}
                row.update(metrics)
                rows_case.append(row)

                if cfg["output"]["save_roc_plots"] and hasattr(clf, "predict_proba"):
                    probs = clf.predict_proba(deep_te)  # (N, n_classes)
                    pooled[clf_name]["y_true"].append(y_te)
                    pooled[clf_name]["y_score"].append(probs)

                # Confusion matrix
                if cfg["output"]["save_confusion_matrices"]:
                    cm = confusion_matrix(
                        y_te, y_hat, labels=list(range(len(class_names)))
                    )
                    fig_path = os.path.join(
                        results_dir,
                        "conf_mats",
                        f"Case{case_id}_{clf_name}_fold{fold_idx}.png",
                    )
                    plt.figure()
                    plt.imshow(cm, interpolation="nearest")
                    plt.title(f"Case {case_id} {clf_name} Fold {fold_idx}")
                    plt.xlabel("Predicted")
                    plt.ylabel("True")
                    plt.tight_layout()
                    plt.savefig(fig_path, dpi=150)
                    plt.close()

        # fold results
        df_case = pd.DataFrame(rows_case)
        agg_rows = []
        for clf_name in df_case["Classifier"].unique():
            d = df_case[df_case["Classifier"] == clf_name]
            stats_mean = {
                f"{k}_mean": d[k].mean()
                for k in ["ACC", "SEN", "SPF", "PPV", "NPV", "F1", "MCC"]
            }
            stats_std = {
                f"{k}_std": d[k].std()
                for k in ["ACC", "SEN", "SPF", "PPV", "NPV", "F1", "MCC"]
            }
            agg_rows.append(
                {
                    "Case": case_id,
                    "Name": str(class_names),
                    "Classifier": clf_name,
                    **stats_mean,
                    **stats_std,
                }
            )
        df_agg = pd.DataFrame(agg_rows)
        df_agg.to_csv(
            os.path.join(results_dir, f"Case{case_id}_results.csv"), index=False
        )
        all_rows.append(df_agg)

        # ROC curves
        if cfg["output"]["save_roc_plots"]:
            plt.figure()
            plotted_any = False

            for clf_name, pool in pooled.items():
                if len(pool["y_true"]) == 0:
                    continue

                y_true_all = np.concatenate(pool["y_true"], axis=0)
                y_score_all = np.vstack(pool["y_score"])  # (N_total, n_classes)

                if len(np.unique(y_true_all)) < 2:

                    continue

                if n_classes == 2:
                    y_score_pos = y_score_all[:, 1]
                    fpr, tpr, _ = roc_curve(y_true_all, y_score_pos)
                    AUC = auc(fpr, tpr)
                    label = f"{clf_name} (AUC={AUC:.3f})"
                else:
                    classes_range = np.arange(n_classes)
                    y_bin = label_binarize(y_true_all, classes=classes_range)
                    fpr, tpr, _ = roc_curve(y_bin.ravel(), y_score_all.ravel())
                    AUC = auc(fpr, tpr)
                    label = f"{clf_name} (micro-AUC={AUC:.3f})"

                plt.plot(fpr, tpr, label=label)
                plotted_any = True

            if plotted_any:
                plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
                plt.xlabel("False Positive Rate")
                plt.ylabel("True Positive Rate")
                plt.title(f"ROC — Case {case_id} (all classifiers)")
                plt.legend(loc="lower right", fontsize=8)
                out_png = os.path.join(
                    results_dir, "roc_plots", f"Case{case_id}_ALL_CLASSIFIERS.png"
                )
                plt.tight_layout()
                plt.savefig(out_png, dpi=150)
                plt.close()

        if len(loss_traces_case) > 0:
            min_len_loss = min(len(l) for l in loss_traces_case)
            loss_arr = np.stack(
                [np.array(l[:min_len_loss], dtype=np.float32) for l in loss_traces_case],
                axis=0,
            )  # (n_folds, n_epochs)
            mean_loss = loss_arr.mean(axis=0)
            case_loss_means[case_id] = mean_loss

        if len(acc_traces_case) > 0:
            min_len_acc = min(len(a) for a in acc_traces_case)
            acc_arr = np.stack(
                [np.array(a[:min_len_acc], dtype=np.float32) for a in acc_traces_case],
                axis=0,
            )  # (n_folds, n_epochs)
            mean_acc = acc_arr.mean(axis=0)
            case_acc_means[case_id] = mean_acc

    df_all = pd.concat(all_rows, ignore_index=True)
    df_all.to_csv(os.path.join(results_dir, "ALL_CASES_results.csv"), index=False)
    with open(
        os.path.join(results_dir, "ALL_CASES_results.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(json.loads(df_all.to_json(orient="records")), f, indent=2)

    try:
        if len(case_acc_means) > 0:
            plt.figure()
            for case_id in sorted(case_acc_means.keys()):
                mean_acc = case_acc_means[case_id]
                epochs_axis = np.arange(1, len(mean_acc) + 1)
                plt.plot(epochs_axis, mean_acc, label=f"Case {case_id}")
            plt.xlabel("Epoch")
            plt.ylabel("Training accuracy (%), mean over folds")
            plt.title("Training Accuracy vs Epoch — All Cases")
            plt.grid(True, linestyle=":")
            plt.legend(ncol=2, fontsize=8)
            acc_plot_path = os.path.join(
                results_dir, "training_curves", "accuracy_all_cases.png"
            )
            plt.tight_layout()
            plt.savefig(acc_plot_path, dpi=150)
            plt.close()
    except Exception as e:
        print(f"[WARN] Failed to create accuracy plot: {e}")

    try:
        if len(case_loss_means) > 0:
            plt.figure()
            for case_id in sorted(case_loss_means.keys()):
                mean_loss = case_loss_means[case_id]
                epochs_axis = np.arange(1, len(mean_loss) + 1)
                plt.plot(epochs_axis, mean_loss, label=f"Case {case_id}")
            plt.xlabel("Epoch")
            plt.ylabel("Training loss (mean over folds)")
            plt.title("Training Loss vs Epoch — All Cases")
            plt.grid(True, linestyle=":")
            plt.legend(ncol=2, fontsize=8)
            loss_plot_path = os.path.join(
                results_dir, "training_curves", "loss_all_cases.png"
            )
            plt.tight_layout()
            plt.savefig(loss_plot_path, dpi=150)
            plt.close()
    except Exception as e:
        print(f"[WARN] Failed to create global loss plot: {e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=str,
        default="/content/bonn_structured_project/config.yaml",
    )
    ap.add_argument("--fast-dev", action="store_true")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.fast_dev:
        cfg["training"]["epochs"] = 5
        cfg["cv"]["n_splits"] = 3

    main(cfg)
