"""
Phase 5.3, 5.4 & 1.4 — PyTorch Training Script with Complete Metrics & CUDA Support (train_bc.py)
Normalizes features (Z-score standardization), trains Dual-Head PyTorch model on CUDA/GPU,
and prints comprehensive metrics for Policy (Top-1 Acc, Top-3 Acc, Cross-Entropy)
and Value Head (MSE, MAE, Outcome Sign Accuracy, R2).
"""

import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from src.bc_model import BCDualModel
from generate_dataset import generate_self_play_dataset


def calculate_metrics(policy_logits: torch.Tensor, target_act: torch.Tensor,
                      value_pred: torch.Tensor, target_val: torch.Tensor):
    """Calculates comprehensive Policy and Value metrics."""
    with torch.no_grad():
        # Policy Top-1 Accuracy
        pred_act = torch.argmax(policy_logits, dim=1)
        top1_correct = (pred_act == target_act).sum().item()
        
        # Policy Top-3 Accuracy
        max_k = min(3, policy_logits.size(1))
        _, top3_indices = torch.topk(policy_logits, k=max_k, dim=1)
        top3_correct = sum(target_act[i].item() in top3_indices[i] for i in range(len(target_act)))

        # Value MAE
        value_mae = torch.abs(value_pred - target_val).mean().item()

        # Value Outcome Sign Accuracy (Directional Accuracy)
        pred_sign = torch.sign(value_pred)
        target_sign = torch.sign(target_val)
        dir_correct = (pred_sign == target_sign).sum().item()

    return top1_correct, top3_correct, value_mae, dir_correct


def train_behavioral_cloning(
    dataset_path: str = "dataset_bc.npz",
    model_output_path: str = "bc_model.pt",
    scaler_output_path: str = "scaler.json",
    epochs: int = 250,
    batch_size: int = 128,
    lr: float = 1e-3,
    lambda_val: float = 0.5,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(dataset_path):
        print(f"[INFO] Dataset {dataset_path} not found. Generating expanded dataset first...")
        generate_self_play_dataset(num_games=1200, output_file=dataset_path)

    print(f"\n=======================================================")
    print(f"   BEHAVIORAL CLONING TRAINING (DEVICE: {str(device).upper()})   ")
    print(f"=======================================================")
    if torch.cuda.is_available():
        print(f" [GPU] CUDA Device Name: {torch.cuda.get_device_name(0)}")

    print(f"Loading dataset: {dataset_path}")
    data = np.load(dataset_path)
    X = data["X"]
    Y_act = data["Y_act"]
    Y_val = data["Y_val"]

    num_samples, input_dim = X.shape
    print(f"Dataset summary: {num_samples} state-action pairs | Feature Dim: {input_dim}")

    # Phase 1.4 — Z-score Standardization: z = (x - mean) / (std + 1e-8)
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std == 0] = 1.0  # Prevent division by zero

    X_norm = (X - mean) / std

    # Save normalization parameters
    scaler_data = {"mean": mean.tolist(), "std": std.tolist()}
    with open(scaler_output_path, "w", encoding="utf-8") as f:
        json.dump(scaler_data, f, indent=2)
    print(f"[OK] Z-score scaler parameters saved to {scaler_output_path}")

    # Prepare PyTorch Tensors & DataLoader
    tensor_x = torch.tensor(X_norm, dtype=torch.float32)
    tensor_y_act = torch.tensor(Y_act, dtype=torch.long)
    tensor_y_val = torch.tensor(Y_val, dtype=torch.float32).unsqueeze(1)

    dataset = TensorDataset(tensor_x, tensor_y_act, tensor_y_val)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = BCDualModel(input_dim=input_dim, hidden_dim=128, max_actions=10).to(device)
    
    criterion_ce = nn.CrossEntropyLoss()
    criterion_mse = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"\n--- Training Details ---")
    print(f"Device: {device} | Epochs: {epochs} | Batch Size: {batch_size} | Learning Rate: {lr} | Loss Lambda (Value): {lambda_val}")
    print(f"---------------------------------------------------------------------------------------------------------------------")
    print(f"| Epoch | Total Loss | Policy Loss | Top-1 Acc  | Top-3 Acc  | Value MSE  | Value MAE  | Value Sign Acc | Time (s) |")
    print(f"---------------------------------------------------------------------------------------------------------------------")

    start_training_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()

        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0

        total_top1 = 0
        total_top3 = 0
        total_mae = 0.0
        total_dir_correct = 0
        total_samples_epoch = 0

        for batch_x, batch_y_act, batch_y_val in dataloader:
            batch_x = batch_x.to(device)
            batch_y_act = batch_y_act.to(device)
            batch_y_val = batch_y_val.to(device)

            optimizer.zero_grad()

            policy_logits, value_pred = model(batch_x)

            loss_policy = criterion_ce(policy_logits, batch_y_act)
            loss_value = criterion_mse(value_pred, batch_y_val)

            # Combined Loss (Phase 5.4)
            loss = loss_policy + lambda_val * loss_value
            loss.backward()
            optimizer.step()

            bs = batch_x.size(0)
            total_samples_epoch += bs

            total_loss += loss.item() * bs
            total_policy_loss += loss_policy.item() * bs
            total_value_loss += loss_value.item() * bs

            # Metrics calculation
            top1_c, top3_c, val_mae, dir_c = calculate_metrics(policy_logits, batch_y_act, value_pred, batch_y_val)
            total_top1 += top1_c
            total_top3 += top3_c
            total_mae += val_mae * bs
            total_dir_correct += dir_c

        epoch_duration = time.time() - epoch_start
        avg_loss = total_loss / total_samples_epoch
        avg_pol_loss = total_policy_loss / total_samples_epoch
        avg_val_loss = total_value_loss / total_samples_epoch

        top1_acc = (total_top1 / total_samples_epoch) * 100.0
        top3_acc = (total_top3 / total_samples_epoch) * 100.0
        avg_mae = total_mae / total_samples_epoch
        dir_acc = (total_dir_correct / total_samples_epoch) * 100.0

        print(
            f"| {epoch:03d}/{epochs:03d} |   {avg_loss:8.4f} |    {avg_pol_loss:8.4f} |   {top1_acc:6.2f}%  |   {top3_acc:6.2f}%  |   {avg_val_loss:8.4f} |   {avg_mae:8.4f} |     {dir_acc:6.2f}%   |   {epoch_duration:5.2f}s |"
        )

    total_training_duration = time.time() - start_training_time
    print(f"---------------------------------------------------------------------------------------------------------------------")

    # Save PyTorch Model Weights
    torch.save(model.state_dict(), model_output_path)

    print(f"\n=======================================================")
    print(f"               FINAL TRAINING SUMMARY METRICS          ")
    print(f"=======================================================")
    print(f" [OK] Model weights saved: {model_output_path}")
    print(f" [OK] Scaler params saved: {scaler_output_path}")
    print(f" Device Used            : {device}")
    print(f" Total Training Duration: {total_training_duration:.2f} seconds ({num_samples / total_training_duration:.1f} samples/sec)")
    print(f" Final Combined Loss    : {avg_loss:.4f}")
    print(f" Policy Loss (CE)       : {avg_pol_loss:.4f}")
    print(f" Policy Top-1 Accuracy  : {top1_acc:.2f}%")
    print(f" Policy Top-3 Accuracy  : {top3_acc:.2f}%")
    print(f" Value Loss (MSE)       : {avg_val_loss:.4f}")
    print(f" Value MAE              : {avg_mae:.4f}")
    print(f" Value Outcome Dir Acc  : {dir_acc:.2f}%")
    print(f"=======================================================\n")

    return model_output_path


if __name__ == "__main__":
    train_behavioral_cloning()
