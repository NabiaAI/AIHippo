import numpy as np
import sys
import os
import re
import warnings
from pathlib import Path
import pandas as pd
from sklearn.metrics import multilabel_confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append('.')
sys.path.append('..')
from infer_yolo import YOLOMultiLabelClassifier, load_cached
from create_data_yolo import get_final_spectrogram_shape
sys.path.append('macls')
import quantification as quant
import utils_eval as eval

model_path = "final_model/weights"
device = 'cpu'#'mps'
save_examples = True
bb_threshold = 0.001
thresholds = None # None = use saved thresholds

import yaml
# Load YAML file
with open('data.yaml', 'r') as file:
    datayaml = yaml.safe_load(file)
# Access the class names
which = datayaml['names']
Imagesize_Freq, Imagesize_Time = get_final_spectrogram_shape(
    datayaml['segment_duration'],
    n_fft=datayaml['nfft'],
    hop_length=datayaml['hoplength'],
    frequency_limit_Hz=datayaml['frequencylimit_Hz'],
    sample_rate_hz=datayaml['sample_rate'],
)



def _infer_raven_base_from_list(list_path):
    if EVENT_RAVEN_BASE.exists():
        return EVENT_RAVEN_BASE
    return None


def _recording_ids_from_list(list_path):
    recording_ids = set()
    with open(list_path, 'r') as list_file:
        for line in list_file:
            line = line.strip()
            if not line:
                continue
            segment_path = line.split('\t', 1)[0]
            recording_ids.add(_recording_id_from_segment_file(segment_path))
    return recording_ids


def _get_raven_recording_ids(raven_base, list_path=None):
    recording_ids = set()
    for table_path in raven_base.glob("*.Table.1.selections.txt"):
        recording_id = table_path.name[:-len(".Table.1.selections.txt")]
        if recording_id:
            recording_ids.add(recording_id)
    if list_path is not None:
        recording_ids.intersection_update(_recording_ids_from_list(list_path))
    return sorted(recording_ids)


def _recording_id_from_segment_file(segment_path):
    stem = Path(segment_path).stem
    return re.sub(r'_segment_\d+$', '', stem)


def _load_raven_events(table_path, file_id, allowed_labels):
    if not table_path.exists():
        return []
    try:
        df = pd.read_csv(table_path, sep='\t')
    except Exception:
        return []
    required_cols = ['Begin Time (s)', 'End Time (s)', 'category']
    if not all(col in df.columns for col in required_cols):
        return []

    events = []
    for _, row in df.iterrows():
        label = str(row['category']).strip()
        if label not in allowed_labels:
            continue
        try:
            onset = float(row['Begin Time (s)'])
            offset = float(row['End Time (s)'])
        except Exception:
            continue
        if offset <= onset:
            continue
        events.append({
            'file': file_id,
            'event_label': label,
            'event_onset': onset,
            'event_offset': offset,
        })
    return events


def _get_first_existing_column(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _prediction_matches_gt(pred_row, gt_row, t_collar, percentage_of_length):
    pred_label = str(pred_row.get('category', '')).strip()
    gt_label = str(gt_row.get('category', '')).strip()
    if pred_label != gt_label:
        return False

    try:
        pred_on = float(pred_row['Begin Time (s)'])
        pred_off = float(pred_row['End Time (s)'])
        gt_on = float(gt_row['Begin Time (s)'])
        gt_off = float(gt_row['End Time (s)'])
    except Exception:
        return False

    gt_dur = max(0.0, gt_off - gt_on)
    onset_ok = abs(pred_on - gt_on) <= t_collar
    offset_tol = max(t_collar, percentage_of_length * gt_dur)
    offset_ok = abs(pred_off - gt_off) <= offset_tol
    return onset_ok and offset_ok


def _prediction_temporal_match(pred_row, gt_row, t_collar, percentage_of_length):
    try:
        pred_on = float(pred_row['Begin Time (s)'])
        pred_off = float(pred_row['End Time (s)'])
        gt_on = float(gt_row['Begin Time (s)'])
        gt_off = float(gt_row['End Time (s)'])
    except Exception:
        return False

    gt_dur = max(0.0, gt_off - gt_on)
    onset_ok = abs(pred_on - gt_on) <= t_collar
    offset_tol = max(t_collar, percentage_of_length * gt_dur)
    offset_ok = abs(pred_off - gt_off) <= offset_tol
    return onset_ok and offset_ok


def _pair_events_for_confusion(pred_df, gt_df, t_collar, percentage_of_length):
    matches = []
    used_gt = set()

    for pred_idx, pred_row in pred_df.iterrows():
        best_gt_idx = None
        best_score = None
        for gt_idx, gt_row in gt_df.iterrows():
            if gt_idx in used_gt:
                continue
            if not _prediction_temporal_match(pred_row, gt_row, t_collar, percentage_of_length):
                continue
            try:
                pred_on = float(pred_row['Begin Time (s)'])
                pred_off = float(pred_row['End Time (s)'])
                gt_on = float(gt_row['Begin Time (s)'])
                gt_off = float(gt_row['End Time (s)'])
            except Exception:
                continue
            score = abs(pred_on - gt_on) + abs(pred_off - gt_off)
            if best_score is None or score < best_score:
                best_score = score
                best_gt_idx = gt_idx

        if best_gt_idx is not None:
            used_gt.add(best_gt_idx)
            matches.append((pred_idx, best_gt_idx))

    return matches, used_gt


def plot_event_confusion_matrix_from_raven(list_path, output_dir, class_labels):
    raven_base = _infer_raven_base_from_list(list_path)
    if raven_base is None or not raven_base.exists():
        print("Skipping event confusion matrix: Raven folder not found.")
        return

    recording_ids = _get_raven_recording_ids(raven_base, list_path)

    row_labels = list(class_labels) + ['Inserted calls']
    col_labels = list(class_labels) + ['Missed']
    row_index = {label: idx for idx, label in enumerate(row_labels)}
    col_index = {label: idx for idx, label in enumerate(col_labels)}
    cm = np.zeros((len(row_labels), len(col_labels)), dtype=int)

    paired_files = 0
    missing_pairs = 0

    for recording_id in recording_ids:
        gt_table = raven_base / f"{recording_id}.Table.1.selections.txt"
        pred_table = raven_base / f"{recording_id}.Table.1.selections.predicted.txt"
        if not gt_table.exists() or not pred_table.exists():
            missing_pairs += 1
            continue

        try:
            gt_df = pd.read_csv(gt_table, sep='\t')
            pred_df = pd.read_csv(pred_table, sep='\t')
        except Exception:
            continue

        required_cols = {'Begin Time (s)', 'End Time (s)', 'category'}
        if not required_cols.issubset(gt_df.columns) or not required_cols.issubset(pred_df.columns):
            continue

        gt_df = gt_df[gt_df['category'].astype(str).isin(class_labels)].reset_index(drop=True)
        pred_df = pred_df[pred_df['category'].astype(str).isin(class_labels)].reset_index(drop=True)

        if len(gt_df) == 0 and len(pred_df) == 0:
            continue

        paired_files += 1
        matches, used_gt = _pair_events_for_confusion(
            pred_df,
            gt_df,
            EVENT_T_COLLAR,
            EVENT_PERCENTAGE_OF_LENGTH,
        )

        matched_pred = set()
        for pred_idx, gt_idx in matches:
            matched_pred.add(pred_idx)
            gt_label = str(gt_df.loc[gt_idx, 'category']).strip()
            pred_label = str(pred_df.loc[pred_idx, 'category']).strip()
            if gt_label in row_index and pred_label in col_index:
                cm[row_index[gt_label], col_index[pred_label]] += 1

        for gt_idx, gt_row in gt_df.iterrows():
            if gt_idx in used_gt:
                continue
            gt_label = str(gt_row['category']).strip()
            if gt_label in row_index:
                cm[row_index[gt_label], col_index['Missed']] += 1

        for pred_idx, pred_row in pred_df.iterrows():
            if pred_idx in matched_pred:
                continue
            pred_label = str(pred_row['category']).strip()
            if pred_label in col_index:
                cm[row_index['Inserted calls'], col_index[pred_label]] += 1

    if paired_files == 0:
        print("Skipping event confusion matrix: no paired GT/predicted Raven files.")
        return

    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=col_labels,
        yticklabels=row_labels,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel('Predicted class / Missed')
    ax.set_ylabel('Ground-truth class / Inserted calls')
    ax.set_title('Event-level confusion matrix (counts)')
    plt.tight_layout()
    out_counts = os.path.join(output_dir, 'event_confusion_matrix_counts.png')
    plt.savefig(out_counts, dpi=200, bbox_inches='tight')
    plt.close(fig)

    cm_norm = cm.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        cm_norm = np.divide(cm_norm, row_sums, where=row_sums > 0)
    cm_norm[row_sums.squeeze() == 0, :] = 0.0

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=col_labels,
        yticklabels=row_labels,
        cbar=True,
        vmin=0.0,
        vmax=1.0,
        ax=ax,
    )
    ax.set_xlabel('Predicted class / Missed')
    ax.set_ylabel('Ground-truth class / Inserted calls')
    ax.set_title('Event-level confusion matrix (row-normalized)')
    plt.tight_layout()
    out_norm = os.path.join(output_dir, 'event_confusion_matrix_normalized.png')
    plt.savefig(out_norm, dpi=200, bbox_inches='tight')
    plt.close(fig)

    print(f"Event confusion matrix files evaluated: {paired_files} (missing pairs: {missing_pairs})")
    print(f"Saved event confusion matrix (counts): {out_counts}")
    print(f"Saved event confusion matrix (normalized): {out_norm}")


def plot_event_confusion_matrix_with_other_gt_from_raven(list_path, output_dir, class_labels):
    """Event-level confusion matrix that includes non-target GT categories as extra rows.

    Prediction columns remain focused on target classes (`class_labels`) plus `Missed`.
    This highlights when other GT categories are mistaken as target classes.
    """
    raven_base = _infer_raven_base_from_list(list_path)
    if raven_base is None or not raven_base.exists():
        print("Skipping extended event confusion matrix: Raven folder not found.")
        return

    recording_ids = _get_raven_recording_ids(raven_base, list_path)

    other_gt_labels = set()
    paired_files = 0
    missing_pairs = 0

    for recording_id in recording_ids:
        gt_table = raven_base / f"{recording_id}.Table.1.selections.txt"
        pred_table = raven_base / f"{recording_id}.Table.1.selections.predicted.txt"
        if not gt_table.exists() or not pred_table.exists():
            missing_pairs += 1
            continue

        try:
            gt_df = pd.read_csv(gt_table, sep='\t')
            pred_df = pd.read_csv(pred_table, sep='\t')
        except Exception:
            continue

        required_cols = {'Begin Time (s)', 'End Time (s)', 'category'}
        if not required_cols.issubset(gt_df.columns) or not required_cols.issubset(pred_df.columns):
            continue

        gt_labels_in_file = {
            str(label).strip()
            for label in gt_df['category'].dropna()
            if str(label).strip()
        }
        other_gt_labels.update(label for label in gt_labels_in_file if label not in class_labels)
        paired_files += 1

    if paired_files == 0:
        print("Skipping extended event confusion matrix: no paired GT/predicted Raven files.")
        return

    row_labels = list(class_labels) + sorted(other_gt_labels) + ['Inserted calls']
    col_labels = list(class_labels) + ['Missed']
    row_index = {label: idx for idx, label in enumerate(row_labels)}
    col_index = {label: idx for idx, label in enumerate(col_labels)}
    cm = np.zeros((len(row_labels), len(col_labels)), dtype=int)

    for recording_id in recording_ids:
        gt_table = raven_base / f"{recording_id}.Table.1.selections.txt"
        pred_table = raven_base / f"{recording_id}.Table.1.selections.predicted.txt"
        if not gt_table.exists() or not pred_table.exists():
            continue

        try:
            gt_df = pd.read_csv(gt_table, sep='\t')
            pred_df = pd.read_csv(pred_table, sep='\t')
        except Exception:
            continue

        required_cols = {'Begin Time (s)', 'End Time (s)', 'category'}
        if not required_cols.issubset(gt_df.columns) or not required_cols.issubset(pred_df.columns):
            continue

        gt_df['category'] = gt_df['category'].astype(str).str.strip()
        pred_df['category'] = pred_df['category'].astype(str).str.strip()
        pred_df = pred_df[pred_df['category'].isin(class_labels)].reset_index(drop=True)

        gt_df = gt_df[gt_df['category'].isin(row_index)].reset_index(drop=True)

        if len(gt_df) == 0 and len(pred_df) == 0:
            continue

        matches, used_gt = _pair_events_for_confusion(
            pred_df,
            gt_df,
            EVENT_T_COLLAR,
            EVENT_PERCENTAGE_OF_LENGTH,
        )

        matched_pred = set()
        for pred_idx, gt_idx in matches:
            matched_pred.add(pred_idx)
            gt_label = str(gt_df.loc[gt_idx, 'category']).strip()
            pred_label = str(pred_df.loc[pred_idx, 'category']).strip()
            if gt_label in row_index and pred_label in col_index:
                cm[row_index[gt_label], col_index[pred_label]] += 1

        for gt_idx, gt_row in gt_df.iterrows():
            if gt_idx in used_gt:
                continue
            gt_label = str(gt_row['category']).strip()
            if gt_label in row_index:
                cm[row_index[gt_label], col_index['Missed']] += 1

        for pred_idx, pred_row in pred_df.iterrows():
            if pred_idx in matched_pred:
                continue
            pred_label = str(pred_row['category']).strip()
            if pred_label in col_index:
                cm[row_index['Inserted calls'], col_index[pred_label]] += 1

    os.makedirs(output_dir, exist_ok=True)
    fig_h = max(5, int(0.35 * len(row_labels)) + 2)
    fig_w = max(7, int(0.45 * len(col_labels)) + 4)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=col_labels,
        yticklabels=row_labels,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel('Predicted class / Missed')
    ax.set_ylabel('Ground-truth class (including other GT) / Inserted calls')
    ax.set_title('Event-level confusion matrix with other GT categories (counts)')
    plt.tight_layout()
    out_counts = os.path.join(output_dir, 'event_confusion_matrix_with_other_gt_counts.png')
    plt.savefig(out_counts, dpi=200, bbox_inches='tight')
    plt.close(fig)

    cm_norm = cm.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        cm_norm = np.divide(cm_norm, row_sums, where=row_sums > 0)
    cm_norm[row_sums.squeeze() == 0, :] = 0.0

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=col_labels,
        yticklabels=row_labels,
        cbar=True,
        vmin=0.0,
        vmax=1.0,
        ax=ax,
    )
    ax.set_xlabel('Predicted class / Missed')
    ax.set_ylabel('Ground-truth class (including other GT) / Inserted calls')
    ax.set_title('Event-level confusion matrix with other GT categories (row-normalized)')
    plt.tight_layout()
    out_norm = os.path.join(output_dir, 'event_confusion_matrix_with_other_gt_normalized.png')
    plt.savefig(out_norm, dpi=200, bbox_inches='tight')
    plt.close(fig)

    print(
        f"Extended event confusion matrix files evaluated: {paired_files} "
        f"(missing pairs: {missing_pairs}, other GT categories: {len(other_gt_labels)})"
    )
    print(f"Saved extended event confusion matrix (counts): {out_counts}")
    print(f"Saved extended event confusion matrix (normalized): {out_norm}")


def export_fn_by_wav_csv(list_path, preds, labels, class_labels, output_dir):
    """For each class, list the source WAV files that have at least one FN segment,
    with counts of FN (missed) and TP (correctly detected) segments per WAV."""
    segment_paths = []
    with open(list_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            segment_paths.append(line.split('\t')[0])

    if len(segment_paths) != len(preds):
        print(f"Warning: list length ({len(segment_paths)}) != predictions length ({len(preds)}); skipping FN-by-WAV CSV.")
        return

    os.makedirs(output_dir, exist_ok=True)

    for class_idx, class_name in enumerate(class_labels):
        true_col = labels[:, class_idx]
        pred_col = preds[:, class_idx]

        wav_stats = {}
        for seg_path, true_val, pred_val in zip(segment_paths, true_col, pred_col):
            wav_id = _recording_id_from_segment_file(seg_path)
            if wav_id not in wav_stats:
                wav_stats[wav_id] = {'fn': 0, 'tp': 0, 'fp': 0}
            if true_val == 1 and pred_val == 0:
                wav_stats[wav_id]['fn'] += 1
            elif true_val == 1 and pred_val == 1:
                wav_stats[wav_id]['tp'] += 1
            elif true_val == 0 and pred_val == 1:
                wav_stats[wav_id]['fp'] += 1

        rows = [
            {
                'wav_file': wav_id,
                'fn_segments': stats['fn'],
                'tp_segments': stats['tp'],
                'fp_segments': stats['fp'],
                'total_positive_segments': stats['fn'] + stats['tp'],
            }
            for wav_id, stats in wav_stats.items()
            if stats['fn'] > 0
        ]

        if not rows:
            print(f"No FN segments found for class '{class_name}'.")
            continue

        df = pd.DataFrame(rows).sort_values('fn_segments', ascending=False).reset_index(drop=True)
        out_csv = os.path.join(output_dir, f'segment_fn_by_wav_{class_name}.csv')
        df.to_csv(out_csv, index=False)
        print(f"[{class_name}] FN segments in {len(df)} WAV files. Saved: {out_csv}")


def export_recording_event_summary_csv(list_path, output_dir, class_labels):
    raven_base = _infer_raven_base_from_list(list_path)
    if raven_base is None or not raven_base.exists():
        print("Skipping recording event summary CSV: Raven folder not found.")
        return

    recording_ids = _get_raven_recording_ids(raven_base, list_path)

    rows = []
    missing_pairs = 0
    invalid_pairs = 0

    for recording_id in recording_ids:
        gt_table = raven_base / f"{recording_id}.Table.1.selections.txt"
        pred_table = raven_base / f"{recording_id}.Table.1.selections.predicted.txt"

        row = {
            'recording_id': recording_id,
            'has_gt_table': int(gt_table.exists()),
            'has_pred_table': int(pred_table.exists()),
            'total_gt_calls': 0,
            'total_pred_calls': 0,
            'correctly_predicted_calls': 0,
            'inserted_calls': 0,
        }
        for label in class_labels:
            row[f'correct_{label}'] = 0
            row[f'inserted_{label}'] = 0

        if not gt_table.exists() or not pred_table.exists():
            missing_pairs += 1
            rows.append(row)
            continue

        try:
            gt_df = pd.read_csv(gt_table, sep='\t')
            pred_df = pd.read_csv(pred_table, sep='\t')
        except Exception:
            invalid_pairs += 1
            rows.append(row)
            continue

        required_cols = {'Begin Time (s)', 'End Time (s)', 'category'}
        if not required_cols.issubset(gt_df.columns) or not required_cols.issubset(pred_df.columns):
            invalid_pairs += 1
            rows.append(row)
            continue

        gt_df = gt_df[gt_df['category'].astype(str).isin(class_labels)].reset_index(drop=True)
        pred_df = pred_df[pred_df['category'].astype(str).isin(class_labels)].reset_index(drop=True)

        row['total_gt_calls'] = int(len(gt_df))
        row['total_pred_calls'] = int(len(pred_df))

        matches, _ = _pair_events_for_confusion(
            pred_df,
            gt_df,
            EVENT_T_COLLAR,
            EVENT_PERCENTAGE_OF_LENGTH,
        )

        matched_pred = set()
        for pred_idx, gt_idx in matches:
            matched_pred.add(pred_idx)
            gt_label = str(gt_df.loc[gt_idx, 'category']).strip()
            pred_label = str(pred_df.loc[pred_idx, 'category']).strip()
            if gt_label == pred_label and gt_label in class_labels:
                row['correctly_predicted_calls'] += 1
                row[f'correct_{gt_label}'] += 1

        for pred_idx, pred_row in pred_df.iterrows():
            if pred_idx in matched_pred:
                continue
            pred_label = str(pred_row['category']).strip()
            if pred_label in class_labels:
                row['inserted_calls'] += 1
                row[f'inserted_{pred_label}'] += 1

        rows.append(row)

    if not rows:
        print("Skipping recording event summary CSV: no recordings found in validation Raven folder.")
        return

    df_rows = pd.DataFrame(rows)
    cols = [
        'recording_id',
        'has_gt_table',
        'has_pred_table',
        'total_gt_calls',
        'total_pred_calls',
        'correctly_predicted_calls',
        'inserted_calls',
    ]
    for label in class_labels:
        cols.append(f'correct_{label}')
    for label in class_labels:
        cols.append(f'inserted_{label}')
    df_rows = df_rows[cols]

    os.makedirs(output_dir, exist_ok=True)
    out_csv = os.path.join(output_dir, 'event_recording_summary.csv')
    df_rows.to_csv(out_csv, index=False)

    print(f"Saved recording event summary CSV: {out_csv}")
    print(
        "Summary totals -> "
        f"correctly_predicted_calls={int(df_rows['correctly_predicted_calls'].sum())}, "
        f"inserted_calls={int(df_rows['inserted_calls'].sum())}, "
        f"missing_pairs={missing_pairs}, invalid_pairs={invalid_pairs}"
    )


def plot_tp_fn_snr_power_from_raven(list_path, output_dir, class_labels):
    raven_base = _infer_raven_base_from_list(list_path)
    if raven_base is None or not raven_base.exists():
        print("Skipping TP/FN SNR-power boxplots: Raven folder not found.")
        return

    recording_ids = _get_raven_recording_ids(raven_base, list_path)

    snr_candidates = ['SNR NIST Quick (dB)', 'SNR (dB)', 'SNR']
    power_candidates = ['Inband Power (dB FS)', 'Power (dB FS)', 'Power']

    rows = []
    paired_files = 0
    for recording_id in recording_ids:
        gt_table = raven_base / f"{recording_id}.Table.1.selections.txt"
        pred_table = raven_base / f"{recording_id}.Table.1.selections.predicted.txt"
        if not gt_table.exists() or not pred_table.exists():
            continue

        try:
            gt_df = pd.read_csv(gt_table, sep='\t')
            pred_df = pd.read_csv(pred_table, sep='\t')
        except Exception:
            continue

        required_cols = {'Begin Time (s)', 'End Time (s)', 'category'}
        if not required_cols.issubset(gt_df.columns) or not required_cols.issubset(pred_df.columns):
            continue

        gt_df = gt_df[gt_df['category'].astype(str).isin(class_labels)].reset_index(drop=True)
        pred_df = pred_df[pred_df['category'].astype(str).isin(class_labels)].reset_index(drop=True)

        if len(gt_df) == 0 and len(pred_df) == 0:
            continue

        paired_files += 1
        gt_used = set()
        snr_col_pred = _get_first_existing_column(pred_df, snr_candidates)
        power_col_pred = _get_first_existing_column(pred_df, power_candidates)
        snr_col_gt = _get_first_existing_column(gt_df, snr_candidates)
        power_col_gt = _get_first_existing_column(gt_df, power_candidates)

        for _, pred_row in pred_df.iterrows():
            match_idx = None
            for gi, gt_row in gt_df.iterrows():
                if gi in gt_used:
                    continue
                if _prediction_matches_gt(pred_row, gt_row, EVENT_T_COLLAR, EVENT_PERCENTAGE_OF_LENGTH):
                    match_idx = gi
                    break

            label = 'TP' if match_idx is not None else 'FP'
            if match_idx is not None:
                gt_used.add(match_idx)

            snr_val = np.nan
            power_val = np.nan

            if snr_col_pred is not None:
                snr_val = pd.to_numeric(pred_row.get(snr_col_pred), errors='coerce')
            if power_col_pred is not None:
                power_val = pd.to_numeric(pred_row.get(power_col_pred), errors='coerce')

            if label == 'TP' and match_idx is not None:
                gt_row = gt_df.loc[match_idx]
                if np.isnan(snr_val) and snr_col_gt is not None:
                    snr_val = pd.to_numeric(gt_row.get(snr_col_gt), errors='coerce')
                if np.isnan(power_val) and power_col_gt is not None:
                    power_val = pd.to_numeric(gt_row.get(power_col_gt), errors='coerce')

            rows.append({'type': label, 'SNR': snr_val, 'Power': power_val})

        for gi, gt_row in gt_df.iterrows():
            if gi in gt_used:
                continue
            fn_snr = np.nan
            fn_power = np.nan
            if snr_col_gt is not None:
                fn_snr = pd.to_numeric(gt_row.get(snr_col_gt), errors='coerce')
            if power_col_gt is not None:
                fn_power = pd.to_numeric(gt_row.get(power_col_gt), errors='coerce')
            rows.append({'type': 'FN', 'SNR': fn_snr, 'Power': fn_power})

    if paired_files == 0:
        print("Skipping TP/FN SNR-power boxplots: no paired GT/predicted Raven files.")
        return

    df_plot = pd.DataFrame(rows)
    if df_plot.empty:
        print("Skipping TP/FN SNR-power boxplots: no TP/FN rows available.")
        return

    os.makedirs(output_dir, exist_ok=True)

    snr_df = df_plot.dropna(subset=['SNR'])
    power_df = df_plot.dropna(subset=['Power'])

    if snr_df.empty and power_df.empty:
        print("Skipping TP/FN SNR-power boxplots: SNR/Power columns not found in usable form.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    if not snr_df.empty:
        sns.boxplot(data=snr_df, x='type', y='SNR', order=['TP', 'FN'], ax=axes[0])
        axes[0].set_title('SNR by TP/FN')
        axes[0].set_xlabel('Event type')
        axes[0].set_ylabel('SNR (dB)')
    else:
        axes[0].text(0.5, 0.5, 'No SNR data', ha='center', va='center')
        axes[0].set_title('SNR by TP/FN')
        axes[0].set_xticks([])
        axes[0].set_yticks([])

    if not power_df.empty:
        sns.boxplot(data=power_df, x='type', y='Power', order=['TP', 'FN'], ax=axes[1])
        axes[1].set_title('Power by TP/FN')
        axes[1].set_xlabel('Event type')
        axes[1].set_ylabel('Inband Power (dB FS)')
    else:
        axes[1].text(0.5, 0.5, 'No Power data', ha='center', va='center')
        axes[1].set_title('Power by TP/FN')
        axes[1].set_xticks([])
        axes[1].set_yticks([])

    plt.tight_layout()
    out_path = os.path.join(output_dir, 'event_tp_fn_snr_power_boxplot.png')
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)

    print(f"Saved TP/FN SNR-power boxplot: {out_path}")
    print(
        f"Data points used -> SNR: TP={int((snr_df['type']=='TP').sum())}, FN={int((snr_df['type']=='FN').sum())}; "
        f"Power: TP={int((power_df['type']=='TP').sum())}, FN={int((power_df['type']=='FN').sum())}"
    )


def _fmt_metric(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "NA"
    if np.isnan(value) or np.isinf(value):
        return "NA"
    return f"{value:.4f}"


def _safe_get(dictionary, keys, default=np.nan):
    current = dictionary
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def print_segment_metric_details(preds, labels, class_labels):
    print("Segment metric definitions:")
    print("  - TP: predicted=1 and true=1")
    print("  - FP: predicted=1 and true=0")
    print("  - FN: predicted=0 and true=1")
    print("  - TN: predicted=0 and true=0")
    print("  - Precision = TP / (TP + FP)")
    print("  - Recall    = TP / (TP + FN)")
    print("  - F1        = 2 * Precision * Recall / (Precision + Recall)")
    print("  - Accuracy  = (TP + TN) / (TP + FP + FN + TN)")

    cm = multilabel_confusion_matrix(labels, preds)
    print("\nSegment class-wise counts and metrics:")
    print(f"{'Class':<8} {'TP':>6} {'FP':>6} {'FN':>6} {'TN':>6} {'Prec':>8} {'Rec':>8} {'F1':>8} {'Acc':>8}")
    print("-" * 80)

    total_tp = total_fp = total_fn = total_tn = 0
    for class_name, matrix in zip(class_labels, cm, strict=True):
        tn, fp, fn, tp = matrix.ravel()
        total_tp += int(tp)
        total_fp += int(fp)
        total_fn += int(fn)
        total_tn += int(tn)

        precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        f1 = 2 * precision * recall / (precision + recall) if not np.isnan(precision) and not np.isnan(recall) and (precision + recall) > 0 else np.nan
        accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else np.nan

        print(
            f"{class_name:<8} {int(tp):>6} {int(fp):>6} {int(fn):>6} {int(tn):>6} "
            f"{_fmt_metric(precision):>8} {_fmt_metric(recall):>8} {_fmt_metric(f1):>8} {_fmt_metric(accuracy):>8}"
        )

    total = total_tp + total_fp + total_fn + total_tn
    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else np.nan
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else np.nan
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if not np.isnan(micro_precision) and not np.isnan(micro_recall) and (micro_precision + micro_recall) > 0 else np.nan
    micro_accuracy = (total_tp + total_tn) / total if total > 0 else np.nan

    print("-" * 80)
    print(
        f"{'OVERALL':<8} {total_tp:>6} {total_fp:>6} {total_fn:>6} {total_tn:>6} "
        f"{_fmt_metric(micro_precision):>8} {_fmt_metric(micro_recall):>8} {_fmt_metric(micro_f1):>8} {_fmt_metric(micro_accuracy):>8}"
    )


def evaluate_event_metrics_from_raven(list_path, class_labels):
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="pkg_resources is deprecated as an API.*",
                category=UserWarning,
            )
            from sed_eval.sound_event import EventBasedMetrics
    except Exception as exc:
        print(f"Could not import sed_eval ({exc}). Skipping event-based metrics.")
        print("Tip: install missing dependency with: python -m pip install setuptools")
        return

    raven_base = _infer_raven_base_from_list(list_path)
    if raven_base is None or not raven_base.exists():
        print("Validation Raven folder not found; skipping event-based metrics.")
        return

    recording_ids = _get_raven_recording_ids(raven_base, list_path)

    metric = EventBasedMetrics(
        event_label_list=class_labels,
        t_collar=EVENT_T_COLLAR,
        percentage_of_length=EVENT_PERCENTAGE_OF_LENGTH,
    )

    evaluated = 0
    missing_pairs = 0
    for recording_id in recording_ids:
        gt_table = raven_base / f"{recording_id}.Table.1.selections.txt"
        pred_table = raven_base / f"{recording_id}.Table.1.selections.predicted.txt"
        if not gt_table.exists() or not pred_table.exists():
            missing_pairs += 1
            continue

        ref_events = _load_raven_events(gt_table, recording_id, set(class_labels))
        est_events = _load_raven_events(pred_table, recording_id, set(class_labels))
        metric.evaluate(reference_event_list=ref_events, estimated_event_list=est_events)
        evaluated += 1

    if evaluated == 0:
        print("No paired GT/predicted Raven tables found; event-based metrics skipped.")
        return

    print(f"Event files evaluated: {evaluated} (missing pairs: {missing_pairs})")
    print("Matching criterion for TP (sed_eval EventBasedMetrics):")
    print(f"  - Same class label")
    print(f"  - Onset match: |t_onset_pred - t_onset_gt| <= {EVENT_T_COLLAR:.3f} s")
    print(
        f"  - Offset match: |t_offset_pred - t_offset_gt| <= max({EVENT_T_COLLAR:.3f} s, "
        f"{EVENT_PERCENTAGE_OF_LENGTH:.3f} * event_duration_gt)"
    )
    print("Event metric formulas:")
    print("  - Precision = TP / (TP + FP)")
    print("  - Recall    = TP / (TP + FN)")
    print("  - F1        = 2 * Precision * Recall / (Precision + Recall)")
    print("  - ErrorRate = (S + D + I) / Nref")
    print("  - SubRate   = S / Nref, DelRate = D / Nref, InsRate = I / Nref")
    overall = metric.results_overall_metrics()
    class_wise = metric.results_class_wise_metrics()

    overall_precision = _safe_get(overall, ['f_measure', 'precision'])
    overall_recall = _safe_get(overall, ['f_measure', 'recall'])
    overall_f1 = _safe_get(overall, ['f_measure', 'f_measure'])
    overall_er = _safe_get(overall, ['error_rate', 'error_rate'])
    overall_sub = _safe_get(overall, ['error_rate', 'substitution_rate'])
    overall_del = _safe_get(overall, ['error_rate', 'deletion_rate'])
    overall_ins = _safe_get(overall, ['error_rate', 'insertion_rate'])

    print("Event overall summary:")
    print(
        f"  F1: {_fmt_metric(overall_f1)} | "
        f"Precision: {_fmt_metric(overall_precision)} | "
        f"Recall: {_fmt_metric(overall_recall)}"
    )
    print(
        f"  Error Rate: {_fmt_metric(overall_er)} "
        f"(Sub: {_fmt_metric(overall_sub)}, Del: {_fmt_metric(overall_del)}, Ins: {_fmt_metric(overall_ins)})"
    )

    print("\nEvent class-wise summary:")
    print(f"{'Class':<8} {'Nref':>6} {'Nsys':>6} {'F1':>8} {'Prec':>8} {'Rec':>8} {'ER':>8}")
    print("-" * 60)

    def _fmt_count(value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return "NA"
        if np.isnan(value) or np.isinf(value):
            return "NA"
        if float(value).is_integer():
            return f"{int(value):d}"
        return _fmt_metric(value)

    for class_name in class_labels:
        class_data = class_wise.get(class_name, {})
        nref = _safe_get(class_data, ['count', 'Nref'])
        nsys = _safe_get(class_data, ['count', 'Nsys'])
        f1 = _safe_get(class_data, ['f_measure', 'f_measure'])
        precision = _safe_get(class_data, ['f_measure', 'precision'])
        recall = _safe_get(class_data, ['f_measure', 'recall'])
        error_rate = _safe_get(class_data, ['error_rate', 'error_rate'])

        nref_print = _fmt_count(nref)
        nsys_print = _fmt_count(nsys)
        print(
            f"{class_name:<8} {nref_print:>6} {nsys_print:>6} "
            f"{_fmt_metric(f1):>8} {_fmt_metric(precision):>8} {_fmt_metric(recall):>8} {_fmt_metric(error_rate):>8}"
        )


def run_on_list(test_list, output_path):
    #print(output_path)
    os.makedirs(output_path, exist_ok=True)  # ✅ Ensures the directory exists
    model = YOLOMultiLabelClassifier(model_path, bounding_box_threshold=bb_threshold, thresholds=thresholds, device=device, ImagesizeFreq=Imagesize_Freq, ImagesizeTime=Imagesize_Time)
    spectrograms, labels = load_cached(test_list) 
    preds, probs, boxes = model.predict(spectrograms, save=save_examples, return_boxes=True)
    
    idx = np.arange(len(preds)).reshape((-1, 1))
    np.savetxt('runs/labels.txt', np.hstack((idx, labels)), fmt='%d')
    np.savetxt('runs/preds.txt', np.hstack((idx, preds)), fmt='%d')
    np.savetxt('runs/probs.txt', np.hstack((idx, probs)), fmt='%f')

    print("\n" + "=" * 80)
    print("SEGMENT-LEVEL METRICS")
    print("=" * 80)

    roc_path = os.path.normpath(os.path.join(output_path, "yolo_roc.png"))
    eval.plot_roc_curves(labels, probs, which, roc_path)
    #eval.plot_roc_curves(labels, probs, which, os.path.join(output_path, "yolo_roc.pdf"))
    eval.evaluate_results(preds, labels, which, "yolo", output_path)
    print_segment_metric_details(preds, labels, which)
    eval.print_combined_multilabel_confusion_matrix(os.path.join(output_path, "yolo_multi-label_cm.png"), labels, preds, list(range(len(which))), which, title=None)

    print("\n" + "=" * 80)
    print("SEGMENT FALSE NEGATIVES BY WAV FILE")
    print("=" * 80)
    export_fn_by_wav_csv(test_list, preds, labels, which, output_path)

    which_ratios = []
    if labels.shape[1] >= 2:
        which_ratios.append([0, 1])
    if labels.shape[1] >= 3:
        which_ratios.append([1, 2])

    quant.eval_ratio_error(probs, preds, labels, probs, preds, labels, which_ratios)

    print("\n" + "=" * 80)
    print("EVENT-LEVEL METRICS (RAVEN TABLES + sed_eval)")
    print("=" * 80)
    evaluate_event_metrics_from_raven(test_list, which)

    print("\n" + "=" * 80)
    print("EVENT-LEVEL CONFUSION MATRIX")
    print("=" * 80)
    plot_event_confusion_matrix_from_raven(test_list, output_path, which)

    print("\n" + "=" * 80)
    print("EVENT-LEVEL CONFUSION MATRIX (INCLUDING OTHER GT CATEGORIES)")
    print("=" * 80)
    plot_event_confusion_matrix_with_other_gt_from_raven(test_list, output_path, which)

    print("\n" + "=" * 80)
    print("EVENT PER-RECORDING CSV SUMMARY")
    print("=" * 80)
    export_recording_event_summary_csv(test_list, output_path, which)

    print("\n" + "=" * 80)
    print("EVENT TP/FN FEATURE BOXPLOTS (SNR & POWER)")
    print("=" * 80)
    plot_tp_fn_snr_power_from_raven(test_list, output_path, which)


def estimate_optimal_thresholds_from_raven(probs, labels, test_list, class_labels, output_path):
    """
    Estimate optimal thresholds by comparing event-based vs segment-based F1 scores.
    
    For each class, sweeps through classification thresholds and computes:
    - Segment-based F1 (from binary classification at each threshold)
    - Event-based F1 (from Raven GT/predicted tables filtered by confidence threshold)
    
    Outputs a comparison CSV and plots showing the trade-off.
    """
    try:
        from sed_eval.sound_event import EventBasedMetrics
    except Exception as exc:
        print(f"Could not import sed_eval ({exc}). Skipping threshold estimation.")
        return
    
    raven_base = _infer_raven_base_from_list(test_list)
    if raven_base is None or not raven_base.exists():
        print("Validation Raven folder not found; skipping threshold estimation.")
        return
    
    recording_ids = _get_raven_recording_ids(raven_base, test_list)
    if not recording_ids:
        print("No Raven recording IDs found; skipping threshold estimation.")
        return
    
    os.makedirs(output_path, exist_ok=True)
    
    # Thresholds to sweep over
    threshold_sweep = np.arange(0.0, 1.01, 0.05)
    
    for class_idx, class_name in enumerate(class_labels):
        print(f"\n{'='*80}")
        print(f"Threshold estimation for class '{class_name}'")
        print(f"{'='*80}")
        
        class_probs = probs[:, class_idx]
        class_labels_gt = labels[:, class_idx]
        
        results_rows = []
        
        for thresh in threshold_sweep:
            # Segment-based metrics
            class_preds = (class_probs > thresh).astype(int)
            
            tn = np.sum((class_preds == 0) & (class_labels_gt == 0))
            fp = np.sum((class_preds == 1) & (class_labels_gt == 0))
            fn = np.sum((class_preds == 0) & (class_labels_gt == 1))
            tp = np.sum((class_preds == 1) & (class_labels_gt == 1))
            
            seg_precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
            seg_recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
            seg_f1 = 2 * seg_precision * seg_recall / (seg_precision + seg_recall) if not np.isnan(seg_precision) and not np.isnan(seg_recall) and (seg_precision + seg_recall) > 0 else np.nan
            
            # Event-based metrics: filter Raven predicted tables by confidence threshold
            event_metric = EventBasedMetrics(
                event_label_list=[class_name],
                t_collar=EVENT_T_COLLAR,
                percentage_of_length=EVENT_PERCENTAGE_OF_LENGTH,
            )
            
            event_files_evaluated = 0
            for recording_id in recording_ids:
                gt_table = raven_base / f"{recording_id}.Table.1.selections.txt"
                pred_table = raven_base / f"{recording_id}.Table.1.selections.predicted.txt"
                if not gt_table.exists() or not pred_table.exists():
                    continue
                
                try:
                    gt_df = pd.read_csv(gt_table, sep='\t')
                    pred_df = pd.read_csv(pred_table, sep='\t')
                except Exception:
                    continue
                
                required_cols = {'Begin Time (s)', 'End Time (s)', 'category'}
                if not required_cols.issubset(gt_df.columns) or not required_cols.issubset(pred_df.columns):
                    continue
                
                gt_df = gt_df[gt_df['category'].astype(str).str.strip() == class_name].reset_index(drop=True)
                pred_df = pred_df[pred_df['category'].astype(str).str.strip() == class_name].reset_index(drop=True)

                confidence_col = None
                for candidate in ('confidence', 'Confidence'):
                    if candidate in pred_df.columns:
                        confidence_col = candidate
                        break
                if confidence_col is not None:
                    pred_df = pred_df[pd.to_numeric(pred_df[confidence_col], errors='coerce') >= float(thresh)].reset_index(drop=True)

                ref_events = []
                for _, row in gt_df.iterrows():
                    try:
                        onset = float(row['Begin Time (s)'])
                        offset = float(row['End Time (s)'])
                    except Exception:
                        continue
                    if offset <= onset:
                        continue
                    ref_events.append({
                        'file': recording_id,
                        'event_label': class_name,
                        'event_onset': onset,
                        'event_offset': offset,
                    })

                est_events = []
                for _, row in pred_df.iterrows():
                    try:
                        onset = float(row['Begin Time (s)'])
                        offset = float(row['End Time (s)'])
                    except Exception:
                        continue
                    if offset <= onset:
                        continue
                    est_events.append({
                        'file': recording_id,
                        'event_label': class_name,
                        'event_onset': onset,
                        'event_offset': offset,
                    })

                event_metric.evaluate(reference_event_list=ref_events, estimated_event_list=est_events)
                event_files_evaluated += 1
            
            # Extract event-based F1
            if event_files_evaluated > 0:
                overall = event_metric.results_overall_metrics()
                event_f1 = _safe_get(overall, ['f_measure', 'f_measure'], np.nan)
                event_precision = _safe_get(overall, ['f_measure', 'precision'], np.nan)
                event_recall = _safe_get(overall, ['f_measure', 'recall'], np.nan)
            else:
                event_f1 = event_precision = event_recall = np.nan
            
            results_rows.append({
                'threshold': thresh,
                'seg_tp': int(tp),
                'seg_fp': int(fp),
                'seg_fn': int(fn),
                'seg_tn': int(tn),
                'seg_precision': seg_precision,
                'seg_recall': seg_recall,
                'seg_f1': seg_f1,
                'event_precision': event_precision,
                'event_recall': event_recall,
                'event_f1': event_f1,
            })
        
        # Save results to CSV
        df_results = pd.DataFrame(results_rows)
        csv_path = os.path.join(output_path, f'threshold_estimation_{class_name}.csv')
        df_results.to_csv(csv_path, index=False)
        print(f"Saved threshold sweep results: {csv_path}")
        
        # Find optimal thresholds
        best_seg_idx = df_results['seg_f1'].idxmax()
        best_event_idx = df_results['event_f1'].idxmax()
        
        best_seg_thresh = df_results.loc[best_seg_idx, 'threshold']
        best_seg_f1 = df_results.loc[best_seg_idx, 'seg_f1']
        
        best_event_thresh = df_results.loc[best_event_idx, 'threshold']
        best_event_f1 = df_results.loc[best_event_idx, 'event_f1']
        
        print(f"Optimal threshold (segment-based F1):  {best_seg_thresh:.2f} → F1={_fmt_metric(best_seg_f1)}")
        print(f"Optimal threshold (event-based F1):    {best_event_thresh:.2f} → F1={_fmt_metric(best_event_f1)}")
        
        # Plot comparison
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        ax1.plot(df_results['threshold'], df_results['seg_f1'], 'o-', label='Segment F1', linewidth=2, markersize=4)
        ax1.axvline(best_seg_thresh, color='blue', linestyle='--', alpha=0.7, label=f'Best: {best_seg_thresh:.2f}')
        ax1.set_xlabel('Classification threshold')
        ax1.set_ylabel('F1 score')
        ax1.set_title(f'{class_name}: Segment-based F1 vs threshold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        ax2.plot(df_results['threshold'], df_results['event_f1'], 's-', label='Event F1', linewidth=2, markersize=4, color='orange')
        ax2.axvline(best_event_thresh, color='orange', linestyle='--', alpha=0.7, label=f'Best: {best_event_thresh:.2f}')
        ax2.set_xlabel('Classification threshold')
        ax2.set_ylabel('F1 score')
        ax2.set_title(f'{class_name}: Event-based F1 vs threshold')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        plt.tight_layout()
        plot_path = os.path.join(output_path, f'threshold_estimation_{class_name}.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved threshold comparison plot: {plot_path}")


EVENT_RAVEN_BASE = Path(r"labeled_data/validation/audio_11")
EVENT_T_COLLAR = 0.2  # seconds
EVENT_PERCENTAGE_OF_LENGTH = 0.2
if __name__ == '__main__':
    print("Evaluating YOLO model on audio_11 external validation data")
    test_list = "data/validation_11/list.txt"
    output_path = "data/output_11/evaluate_yolo"
    if os.path.exists(test_list):
        run_on_list(test_list, output_path)
    else:
        print(f"Skipping external validation: list file not found at {test_list}")
        print("Create it first (same format as data/train/list_valid.txt) to enable external evaluation.")
    
    print("\n" + "=" * 80)
    print("THRESHOLD ESTIMATION: EVENT-BASED vs SEGMENT-BASED F1")
    print("=" * 80)
    try:
        if os.path.exists(test_list):
            model = YOLOMultiLabelClassifier(model_path, bounding_box_threshold=bb_threshold, thresholds=thresholds, device=device, ImagesizeFreq=Imagesize_Freq, ImagesizeTime=Imagesize_Time)
            spectrograms, labels_ext = load_cached(test_list)
            preds_ext, probs_ext, _ = model.predict(spectrograms, save=False, return_boxes=True)
            estimate_optimal_thresholds_from_raven(probs_ext, labels_ext, test_list, which, output_path)
        else:
            print("Skipping threshold estimation: external validation list not found.")
    except Exception as e:
        print(f"Error during threshold estimation: {e}")
        import traceback
        traceback.print_exc()
