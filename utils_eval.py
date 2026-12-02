import numpy as np
import sys
import os
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
from itertools import product

from sklearn.metrics import multilabel_confusion_matrix, roc_curve, auc, confusion_matrix

np.random.seed(0)

import yaml
# Load YAML file
with open('data.yaml', 'r') as file:
    datayaml = yaml.safe_load(file)
# Access the class names
which = datayaml['names']
n_classes = len(which)
colors = cm.get_cmap('tab10', n_classes).colors  # or 'tab20' for more

def plot_validation_output(dates, sums1, sums2, true_counts, save_path):
    plt.rcdefaults()
    plt.figure(figsize=(12,4))
    plt.rcParams.update({'font.size': 14})
    true_counts = true_counts - 0.5 # to make the plot more readable
    for sums, line_sytle, marker, label in zip([sums1, sums2], [':', '--'], ['v', 'o'], ['ObjDet', 'SegClas']):
        if sums is None:
            continue

        for num, (label, color) in enumerate(zip(which, colors)):
            for d, yone, ytwo in zip(dates, sums[:, num], true_counts[:, num]):
                plt.plot([d, d], [yone, ytwo], marker="", color=color, linestyle=line_sytle, linewidth=1)

        # for num, color in zip([0, 1, 2, 3, 4, 5, 6], ['orange', 'green', 'red', 'pink', 'black', 'yellow', 'blue']):
        #     for d, yone, ytwo in zip(dates, sums[:,num], true_counts[:,num]):
        #         plt.plot([d, d], [yone, ytwo], marker="", color=color, linestyle=line_sytle, linewidth=1)
        for num, (label_name, color) in enumerate(zip(which, colors)):
            plt.scatter(
            dates,
            sums[:, num],
            label=f'{label_name} {label}',  # if `label` is defined earlier in your code
            marker=marker,
            facecolors='none',
            edgecolors=color
        )

        # plt.scatter(dates, sums[:,0], label=f'o {label}', marker=marker, facecolors='none', edgecolors='orange')
        # plt.scatter(dates, sums[:,1], label=f'u {label}', marker=marker, facecolors='none', edgecolors='green')
        # plt.scatter(dates, sums[:,2], label=f'b {label}', marker=marker, facecolors='none', edgecolors='red')
        # plt.scatter(dates, sums[:,3], label=f'd {label}', marker=marker, facecolors='none', edgecolors='pink')
        # plt.scatter(dates, sums[:,4], label=f'e {label}', marker=marker, facecolors='none', edgecolors='black')
        # plt.scatter(dates, sums[:,5], label=f'n {label}', marker=marker, facecolors='none', edgecolors='yellow')
        # plt.scatter(dates, sums[:,6], label=f'x {label}', marker=marker, facecolors='none', edgecolors='blue')

    for num, (label_name, color) in enumerate(zip(which, colors)):
        plt.scatter(
            dates,
            true_counts[:, num],
            label=f'{label_name} gt',  # "gt" = ground truth
            marker='*',
            facecolors='none',
            edgecolors=color
            )
    # plt.scatter(dates, true_counts[:,0], label='o gt', marker="*",  facecolors='none', edgecolors='orange')
    # plt.scatter(dates, true_counts[:,1], label='u gt', marker="*", facecolors='none', edgecolors='green')
    # plt.scatter(dates, true_counts[:,2], label='b gt', marker="*", facecolors='none', edgecolors='red')
    # plt.scatter(dates, true_counts[:,3], label='d gt', marker="*", facecolors='none', edgecolors='pink')
    # plt.scatter(dates, true_counts[:,4], label='e gt', marker="*", facecolors='none', edgecolors='black')
    # plt.scatter(dates, true_counts[:,5], label='n gt', marker="*", facecolors='none', edgecolors='yellow')
    # plt.scatter(dates, true_counts[:,6], label='x gt', marker="*", facecolors='none', edgecolors='blue')
    # Final plot settings
    plt.xticks(np.arange(len(dates)), dates, rotation=90)
    plt.grid(axis='x', alpha=0.2)
    plt.legend(fontsize='small')
    plt.ylabel('Count')
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close()

def plot_roc_curves(y_true, y_probs, labels, path):
    plt.rcdefaults()
    plt.figure(figsize=(6.4/2, 4.8/2))
    print(y_true.shape)
    print(y_probs.shape)

    for i, (label, color) in enumerate(zip(labels, colors, strict=True)):
        # Compute ROC curve and ROC area
        fpr, tpr, _ = roc_curve(y_true[:, i], y_probs[:, i])
        roc_auc = auc(fpr, tpr)

        # Plot ROC curve
        plt.plot(fpr[:-1], tpr[:-1], label=f'{label} (AUC={roc_auc:.2f})', color=color)

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.plot([0, 1], [0, 1], color='navy', linestyle='--', linewidth=0.5)
    plt.legend(loc="lower right", fontsize='small')
    plt.savefig(path, bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close()

def evaluate_results(all_preds, all_targets, class_labels, model_info, save_matrix_path, plot=True):
    plt.rcdefaults()
    # accuacy
    accuracy = (all_preds == all_targets).mean()
    print(f'Accuracy: {accuracy:.5f}')
    #subset accuracy
    subset_accuracy = (all_preds == all_targets).all(axis=1).mean()
    print(f'Subset Accuracy: {subset_accuracy:.5f}')
    # confusion matrix
    cm = multilabel_confusion_matrix(all_targets, all_preds)
    if plot: os.makedirs(save_matrix_path, exist_ok=True)
    for i, matrix in enumerate(cm):
        tn, fp, fn, tp = matrix.ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        output_string = f'Precision: {precision:.5f}, Recall: {recall:.5f}, F1:{f1:.5f}, Accuracy: {accuracy:.5f}'
        print(f'Label: {class_labels[i]} - {output_string}')

        if not plot: 
            continue
        plt.figure(figsize=(10, 8))
        sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues', vmin=0, vmax=3500, cbar=False)
        plt.xlabel('Predicted')
        plt.ylabel('True')
        # plt.title(f'Confusion Matrix for Label {class_labels[i]} - {output_string}\n{model_info}')
        try:
            plt.savefig(os.path.join(save_matrix_path, f'{model_info}_cm_label_{class_labels[i]}.pdf'), bbox_inches='tight', pad_inches=0, transparent=True)
        except Exception as e:
            print(f'Error: Save confusion martrix{e}')
        plt.close()

def print_combined_multilabel_confusion_matrix(path, y_true, y_pred, labels_idx, labels, title=None):
    y_true = y_true[:, labels_idx]
    y_pred = y_pred[:, labels_idx]

    label_combinations = list(product([0, 1], repeat=y_true.shape[-1]))
    label_combinations = [''.join([str(digit) for digit in label]) for label in label_combinations]
    combined_cm = np.zeros((len(label_combinations), len(label_combinations)), dtype=int)
    
    for yt, yp in zip(y_true, y_pred):
        yt = ''.join([str(int(label)) for label in yt])
        yp = ''.join([str(int(label)) for label in yp])
        yt_idx = label_combinations.index(yt)
        yp_idx = label_combinations.index(yp)
        combined_cm[yt_idx, yp_idx] += 1

    for i in range(len(label_combinations)):
        new_label = []
        for digit_idx, digit in enumerate(label_combinations[i]):
            if digit == '1':
                new_label.append(labels[digit_idx])
        if len(new_label) == 0:
            new_label = ['no-fish']
        label_combinations[i] = ','.join(new_label)

    # calculate percentage of TP per row 
    true_percentages = []
    for i in range(len(combined_cm)):
        tp = combined_cm[i, i]
        total = combined_cm[i].sum()
        true_percentages.append(f"{tp/total*100:.1f}")
    print('True positive percentages:')
    [print(p) for p in true_percentages]
    print()

    plt.rcdefaults()
    plt.rcParams.update({'font.size': 14})
    plt.figure(figsize=(7.5, 6))
    ax = sns.heatmap(combined_cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=label_combinations, yticklabels=label_combinations, vmax=2800, vmin=0, cbar=False)
    ax.tick_params(axis='both', which='major', labelsize=14)
    plt.xlabel('Predicted', fontsize=20)
    plt.ylabel('True', fontsize=20)
    if title is not None:
        plt.title(title)
    try:
        plt.savefig(path, bbox_inches='tight', pad_inches=0, transparent=True)
    except Exception as e:
        print(f'Save confusion martrix{e}')
    plt.close()



# Custom function built by Thomas Weiss
# Works as multilabel confusion matrix but only shows single-label combinations (including no-label)
# RESULTS NOT INTENDED FOR PUBLICATION, only for private evaluation purposes
def print_single_label_confusion_matrix(path, y_true, y_pred, labels_idx, labels, title=None):
    y_true = y_true[:, labels_idx]
    y_pred = y_pred[:, labels_idx]

    # Generate ALL possible combinations initially
    all_combinations = list(product([0, 1], repeat=y_true.shape[-1]))
    all_combinations_str = [''.join([str(digit) for digit in label]) for label in all_combinations]
    
    # FILTER: Only keep combinations with 0 or 1 active labels
    single_label_combinations = []
    for combo_str in all_combinations_str:
        ones_count = combo_str.count('1')
        if ones_count <= 1:  # 0 or 1 label active
            single_label_combinations.append(combo_str)
    
    # REVERSE ORDER: background last, classes first
    single_label_combinations = single_label_combinations[::-1]
    
    # Map string combinations to indices
    combo_to_idx = {combo: i for i, combo in enumerate(single_label_combinations)}
    n_combos = len(single_label_combinations)
    combined_cm = np.zeros((n_combos, n_combos), dtype=int)
    
    # Fill confusion matrix only for valid combinations
    for yt, yp in zip(y_true, y_pred):
        yt_str = ''.join([str(int(label)) for label in yt])
        yp_str = ''.join([str(int(label)) for label in yp])
        
        if yt_str in combo_to_idx and yp_str in combo_to_idx:
            yt_idx = combo_to_idx[yt_str]
            yp_idx = combo_to_idx[yp_str]
            combined_cm[yt_idx, yp_idx] += 1

    # Create readable labels (also reversed)
    display_labels = []
    for combo_str in single_label_combinations:
        new_label = []
        for digit_idx, digit in enumerate(combo_str):
            if digit == '1':
                new_label.append(labels[digit_idx])
        if len(new_label) == 0:
            new_label = ['background']
        display_labels.append(','.join(new_label))

    # Calculate TP percentages
    true_percentages = []
    for i in range(n_combos):
        tp = combined_cm[i, i]
        total = combined_cm[i].sum()
        true_percentages.append(f"{tp/total*100:.1f}" if total > 0 else "0.0")
    print('True positive percentages:')
    [print(p) for p in true_percentages]
    print()

    # Plot
    plt.rcdefaults()
    plt.rcParams.update({'font.size': 14})
    plt.figure(figsize=(7.5, 6))
    ax = sns.heatmap(combined_cm, annot=True, fmt='d', cmap='Blues', 
                     xticklabels=display_labels, yticklabels=display_labels, 
                     vmax=2800, vmin=0, cbar=False)
    ax.tick_params(axis='both', which='major', labelsize=14)
    plt.xlabel('Predicted', fontsize=20)
    plt.ylabel('True', fontsize=20)
    if title is not None:
        plt.title(title)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    
    try:
        plt.savefig(path, bbox_inches='tight', pad_inches=0, transparent=True)
    except Exception as e:
        print(f'Save confusion matrix{e}')
    plt.close()