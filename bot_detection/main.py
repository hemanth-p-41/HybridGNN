import os
import argparse
import torch
import torch.optim as optim
from data_loader import load_twibot_data
from feature_engineering import engineer_antigravity_features
from model import SimpleGNN, HybridGNN
from trainer import train_model
from evaluator import evaluate
from explainability import explain_node

def main():
    parser = argparse.ArgumentParser(description="Social Bot Detection Pipeline")
    parser.add_argument('--data_dir', type=str, default='../Twibot-20', help='Path to TwiBot dataset')
    parser.add_argument('--model', type=str, choices=['gcn', 'hybrid'], default='hybrid', help='Model to train')
    parser.add_argument('--ablation', action='store_true', help='Disable antigravity features')
    args = parser.parse_args()

    # Load Data
    data, id_map = load_twibot_data(args.data_dir)
    print(f"Loaded Graph - Nodes: {data.x.shape[0]}, Edges: {data.edge_index.shape[1]}")

    # Feature Engineering
    if not args.ablation:
        data = engineer_antigravity_features(data, args.data_dir)
    else:
        print("Ablation mode: Running without AntiGravity Features.")

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n--- Using Device: {device} ---")
    data = data.to(device)

    # Model Setup
    in_channels = data.x.shape[1]
    hidden_channels = 256
    out_channels = 2

    if args.model == 'gcn':
        print("\n--- Initializing Baseline SimpleGCN ---")
        model = SimpleGNN(in_channels, hidden_channels, out_channels).to(device)
    else:
        print("\n--- Initializing Main HybridGNN (GCN+GAT) ---")
        model = HybridGNN(in_channels, hidden_channels, out_channels, heads=4).to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=5e-4)

    # Train
    print("\nStarting Training...")
    model = train_model(model, data, optimizer, epochs=150, patience=40)

    # Evaluate
    evaluate(model, data, threshold=0.6)

    # Test Explainer on 1st Bot in Test set
    bot_nodes = (data.y == 1) & data.test_mask
    if bot_nodes.sum() > 0:
        bot_idx = torch.where(bot_nodes)[0][0].item()
        explain_node(model, data, node_idx=bot_idx)

    # Save Model
    save_path = f"{args.model}_model.pt"
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    main()
