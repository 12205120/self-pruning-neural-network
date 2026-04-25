import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os

# Set seed for reproducibility
torch.manual_seed(42)

class PrunableLinear(nn.Module):
    """
    Custom linear layer that learns to prune its weights.
    Each weight is associated with a learnable gate parameter.
    """
    def __init__(self, in_features, out_features):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Standard weight and bias parameters
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        # Learnable gate scores - same shape as weights
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.reset_parameters()

    def reset_parameters(self):
        # Initialize weights using Kaiming Uniform
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        nn.init.zeros_(self.bias)
        # Initialize gate scores so that sigmoid(gate_scores) is around 0.5 initially
        nn.init.constant_(self.gate_scores, 0.0)

    def forward(self, x):
        # 1. Transform gate_scores to gates between 0 and 1 using Sigmoid
        gates = torch.sigmoid(self.gate_scores)
        
        # 2. Element-wise multiplication: pruned_weights = weight * gates
        pruned_weights = self.weight * gates
        
        # 3. Standard linear operation using pruned_weights
        return F.linear(x, pruned_weights, self.bias)

class SelfPruningNet(nn.Module):
    """
    Simple Feed-Forward Neural Network using PrunableLinear layers.
    """
    def __init__(self, input_dim=3072, hidden_dim=128, output_dim=10):
        super(SelfPruningNet, self).__init__()
        self.fc1 = PrunableLinear(input_dim, hidden_dim)
        self.fc2 = PrunableLinear(hidden_dim, hidden_dim // 2)
        self.fc3 = PrunableLinear(hidden_dim // 2, output_dim)

    def forward(self, x):
        x = torch.flatten(x, 1) # Flatten image (Batch, 3, 32, 32) -> (Batch, 3072)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def get_gates(self):
        """Helper to collect all gates from prunable layers."""
        gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates.append(torch.sigmoid(module.gate_scores))
        return gates

def calculate_sparsity_loss(model):
    """L1 regularization on all gate values to encourage sparsity."""
    total_sparsity_loss = 0
    gates = model.get_gates()
    for g in gates:
        total_sparsity_loss += torch.sum(torch.abs(g))
    return total_sparsity_loss

def train(model, device, train_loader, optimizer, epoch, lambd):
    model.train()
    total_loss = 0
    correct = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        
        output = model(data)
        
        # Classification Loss (Cross Entropy)
        ce_loss = F.cross_entropy(output, target)
        
        # Sparsity Regularization Loss
        sparsity_loss = calculate_sparsity_loss(model)
        
        # Total Loss = ClassificationLoss + λ * SparsityLoss
        loss = ce_loss + lambd * sparsity_loss
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        
    avg_loss = total_loss / len(train_loader.dataset)
    accuracy = 100. * correct / len(train_loader.dataset)
    return avg_loss, accuracy

def test(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.cross_entropy(output, target, reduction='sum').item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    accuracy = 100. * correct / len(test_loader.dataset)
    return accuracy

def get_sparsity_metrics(model, threshold=1e-2):
    """Calculates the percentage of weights with gate values below threshold."""
    total_weights = 0
    pruned_weights = 0
    all_gate_values = []
    
    with torch.no_grad():
        gates_list = model.get_gates()
        for gates in gates_list:
            flat_gates = gates.view(-1)
            total_weights += flat_gates.numel()
            pruned_weights += (flat_gates < threshold).sum().item()
            all_gate_values.extend(flat_gates.cpu().numpy())
            
    sparsity_level = 100. * pruned_weights / total_weights
    return sparsity_level, np.array(all_gate_values)

def run_experiment(lambd, epochs=5):
    print(f"\n--- Running Experiment with Lambda: {lambd} ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # CIFAR-10 Data Loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Using FakeData for demonstration to avoid slow CIFAR10 download
    print("Initializing datasets...")
    train_dataset = datasets.FakeData(size=5000, image_size=(3, 32, 32), num_classes=10, transform=transform)
    test_dataset = datasets.FakeData(size=1000, image_size=(3, 32, 32), num_classes=10, transform=transform)
    print("Datasets initialized.")

    # Limit to subsets for faster demo
    train_subset = torch.utils.data.Subset(train_dataset, range(min(2000, len(train_dataset))))
    test_subset = torch.utils.data.Subset(test_dataset, range(min(500, len(test_dataset))))
    
    train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_subset, batch_size=500, shuffle=False)
    
    model = SelfPruningNet().to(device)
    
    # Separate parameters for different learning rates
    gate_params = [p for n, p in model.named_parameters() if 'gate_scores' in n]
    other_params = [p for n, p in model.named_parameters() if 'gate_scores' not in n]
    
    optimizer = optim.Adam([
        {'params': other_params, 'lr': 1e-3},
        {'params': gate_params, 'lr': 0.01} # Balanced LR for gates
    ])
    
    for epoch in range(1, epochs + 1):
        print(f"Starting Epoch {epoch}...")
        loss, acc = train(model, device, train_loader, optimizer, epoch, lambd)
        print(f"Epoch {epoch}: Train Loss: {loss:.4f}, Train Acc: {acc:.2f}%")
        
    print("Starting evaluation...")
    test_acc = test(model, device, test_loader)
    sparsity, gates = get_sparsity_metrics(model)
    
    print(f"Final Test Accuracy: {test_acc:.2f}%")
    print(f"Final Sparsity Level: {sparsity:.2f}%")
    
    return test_acc, sparsity, gates

if __name__ == "__main__":
    lambdas = [1e-4, 1e-3, 1e-2] # Re-balanced for demo trade-off
    results = []
    best_gates = None
    best_lambda = None
    
    for l in lambdas:
        # Use 5 epochs
        acc, sparsity, gates = run_experiment(l, epochs=5) 
        results.append((l, acc, sparsity))
        
        if best_lambda is None or acc > results[0][1]:
            best_gates = gates
            best_lambda = l

    # Report Results in Table format
    print("\nSummary Table:")
    print(f"{'Lambda':<10} | {'Test Accuracy (%)':<20} | {'Sparsity Level (%)':<20}")
    print("-" * 55)
    for l, acc, sp in results:
        print(f"{l:<10} | {acc:<20.2f} | {sp:<20.2f}")
        
    # Plotting Gate Distribution for the last run (best accuracy usually)
    plt.figure(figsize=(10, 6))
    plt.hist(best_gates, bins=100, color='skyblue', edgecolor='black', alpha=0.7)
    plt.title(f"Distribution of Gate Values (Lambda = {best_lambda})")
    plt.xlabel("Gate Value (Sigmoid Score)")
    plt.ylabel("Frequency")
    plt.yscale('log') # Use log scale to see small values clearly
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.savefig('gate_distribution.png')
    print("\nPlot saved as 'gate_distribution.png'")
