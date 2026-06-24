import torch
import torch.nn.functional as F

def train_model(model, data, optim, epochs=150, patience=40):
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    # Calculate weighted loss to handle class imbalance (more humans than bots usually)
    train_y = data.y[data.train_mask]
    num_human = (train_y == 0).sum().item()
    num_bot = (train_y == 1).sum().item()
    total = num_human + num_bot
    
    if num_bot > 0 and num_human > 0:
        weight_human = total / (2.0 * num_human)
        weight_bot = total / (2.0 * num_bot)
        weights = torch.tensor([weight_human, weight_bot], dtype=torch.float).to(data.y.device)
    else:
        weights = None

    for epoch in range(epochs):
        model.train()
        optim.zero_grad()
        out = model(data.x, data.edge_index)
        
        if weights is not None:
            loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask], weight=weights)
        else:
            loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
            
        loss.backward()
        optim.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_out = model(data.x, data.edge_index)
            if weights is not None:
                val_loss = F.cross_entropy(val_out[data.val_mask], data.y[data.val_mask], weight=weights)
            else:
                val_loss = F.cross_entropy(val_out[data.val_mask], data.y[data.val_mask])
            
            # Using threshold 0.6 for bot detection accuracy proxy in validation scoring
            probs = torch.softmax(val_out[data.val_mask], dim=1)[:, 1]
            pred = (probs >= 0.6).long()
            val_acc = (pred == data.y[data.val_mask]).sum().item() / data.val_mask.sum().item()

        if epoch % 10 == 0:
            print(f'Epoch: {epoch:03d}, Train Loss: {loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    model.load_state_dict(best_model_state)
    return model
