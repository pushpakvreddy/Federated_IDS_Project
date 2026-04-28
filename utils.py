import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    confusion_matrix, roc_curve, auc, classification_report
)
from sklearn.preprocessing import label_binarize
import config

def calculate_advanced_metrics(y_true, y_pred, classes):
    """Calculate FPR, FNR, Detection Rate, Precision, F1 Score."""
    cm = confusion_matrix(y_true, y_pred)
    
    # Identify index of 'Normal' class
    try:
        normal_idx = list(classes).index('Normal')
    except ValueError:
        normal_idx = 0 

    # Binary conversion for FPR/FNR (Normal vs All Attacks)
    y_true_bin = np.array([0 if y == normal_idx else 1 for y in y_true])
    y_pred_bin = np.array([0 if y == normal_idx else 1 for y in y_pred])
    
    bin_cm = confusion_matrix(y_true_bin, y_pred_bin)
    tn, fp, fn, tp = bin_cm.ravel()
    
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    detection_rate = tp / (tp + fn) if (tp + fn) > 0 else 0 
    
    precision = precision_score(y_true_bin, y_pred_bin) # Use binary for attack detection precision
    f1 = f1_score(y_true_bin, y_pred_bin)
    accuracy = accuracy_score(y_true, y_pred) # Overall multi-class accuracy
    
    metrics = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": detection_rate,
        "F1 Score": f1,
        "FPR": fpr,
        "FNR": fnr,
        "Detection Rate": detection_rate
    }
    
    return metrics

def evaluate_model(model, test_loader, classes, save_prefix=""):
    model.eval()
    y_true = []
    y_pred = []
    y_score = []
    
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data)
            probs = torch.softmax(output, dim=1)
            pred = output.argmax(dim=1, keepdim=True)
            y_true.extend(target.numpy())
            y_pred.extend(pred.flatten().numpy())
            y_score.extend(probs.numpy())
            
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_score = np.array(y_score)
    
    metrics = calculate_advanced_metrics(y_true, y_pred, classes)
    
    # Plots
    if not os.path.exists(config.RESULTS_DIR):
        os.makedirs(config.RESULTS_DIR)
        
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, classes, save_prefix)
    
    # ROC Curve
    plot_roc_curve(y_true, y_score, classes, save_prefix)
    
    return metrics

def plot_confusion_matrix(cm, classes, save_prefix=""):
    plt.figure(figsize=(12, 10))
    sns.set(style="white")
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes, 
                annot_kws={"size": 14, "weight": "bold"})
    plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=14, fontweight='bold')
    plt.title('Multi-class Intrusion Detection Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    filename = 'confusion_matrix.png' if not save_prefix else f'{save_prefix}confusion_matrix.png'
    plt.savefig(os.path.join(config.RESULTS_DIR, filename), dpi=300)
    plt.close()

def plot_roc_curve(y_true, y_score, classes, save_prefix=""):
    n_classes = len(classes)
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    plt.figure(figsize=(12, 10))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for i, color in zip(range(n_classes), colors):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=3, label=f'{classes[i]} (AUC = {roc_auc:0.2f})')
        
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=14, fontweight='bold')
    plt.ylabel('True Positive Rate (TPR)', fontsize=14, fontweight='bold')
    plt.title('Multi-class ROC Curve Analysis', fontsize=16, fontweight='bold', pad=20)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    filename = 'roc_curve.png' if not save_prefix else f'{save_prefix}roc_curve.png'
    plt.savefig(os.path.join(config.RESULTS_DIR, filename), dpi=300)
    plt.close()

def plot_training_history(history):
    rounds = [h[0] for h in history]
    accuracies = [h[1] for h in history]
    losses = [h[2] for h in history]
    
    # Accuracy vs Rounds
    plt.figure(figsize=(12, 7))
    plt.plot(rounds, accuracies, marker='o', color='#3498db', linewidth=3, markersize=10, 
             label='Global Test Accuracy', markerfacecolor='white', markeredgewidth=2)
    plt.xlabel('Communication Round', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy Score', fontsize=14, fontweight='bold')
    plt.title('Model Convergence: Accuracy vs Communication Rounds', fontsize=16, fontweight='bold', pad=20)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'accuracy_rounds.png'), dpi=300)
    plt.close()
    
    # Loss vs Rounds
    plt.figure(figsize=(12, 7))
    plt.plot(rounds, losses, marker='s', color='#e74c3c', linewidth=3, markersize=10, 
             label='Global Test Loss', markerfacecolor='white', markeredgewidth=2)
    plt.xlabel('Communication Round', fontsize=14, fontweight='bold')
    plt.ylabel('Cross-Entropy Loss', fontsize=14, fontweight='bold')
    plt.title('Training Stability: Loss vs Communication Rounds', fontsize=16, fontweight='bold', pad=20)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'loss_rounds.png'), dpi=300)
    plt.close()

def plot_client_accuracy(client_accuracies):
    clients = [f"Client {i+1}" for i in range(len(client_accuracies))]
    
    plt.figure(figsize=(12, 7))
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f1c40f', '#9b59b6']
    bars = plt.bar(clients, client_accuracies, color=colors, edgecolor='black', alpha=0.8)
    plt.xlabel('Participating Clients', fontsize=14, fontweight='bold')
    plt.ylabel('Local Test Accuracy (%)', fontsize=14, fontweight='bold')
    plt.title('Non-IID Analysis: Per-Client Performance Variation', fontsize=16, fontweight='bold', pad=20)
    plt.ylim(0, 1.1)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.2%}', ha='center', va='bottom', fontsize=12, fontweight='bold')
                
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'client_accuracy.png'), dpi=300)
    plt.close()

def save_ablation_results(results_df):
    results_df.to_csv(os.path.join(config.RESULTS_DIR, 'ablation_table.csv'), index=False)
    print(f"\n[SUCCESS] Ablation study results saved to '{os.path.join(config.RESULTS_DIR, 'ablation_table.csv')}'")
