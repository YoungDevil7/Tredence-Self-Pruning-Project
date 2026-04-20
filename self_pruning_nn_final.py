import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np

print("=== SELF-PRUNING NEURAL NETWORK - FINAL CLEAN VERSION ===")

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features) * 0.2 + 0.4)

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return torch.nn.functional.linear(x, pruned_weights, self.bias)

    def get_sparsity(self, threshold=0.05):
        with torch.no_grad():
            gates = torch.sigmoid(self.gate_scores)
            return (gates < threshold).float().mean().item() * 100

class SelfPruningNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def get_total_sparsity(self, threshold=0.05):
        total = 0.0
        count = 0
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                total += m.get_sparsity(threshold)
                count += 1
        return total / count if count > 0 else 0.0

def sparsity_loss(model, lambda_reg=0.01):
    total = 0.0
    for m in model.modules():
        if isinstance(m, PrunableLinear):
            gates = torch.sigmoid(m.gate_scores)
            total += gates.abs().sum()
    return lambda_reg * total

def train_model(lambda_reg=0.05, epochs=20):
    print(f"\nStarting training with λ = {lambda_reg}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)

    model = SelfPruningNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for inputs, labels in trainloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            cls_loss = criterion(outputs, labels)
            spr_loss = sparsity_loss(model, lambda_reg)
            total_loss = cls_loss + spr_loss
            total_loss.backward()
            optimizer.step()
            running_loss += total_loss.item()

        sparsity = model.get_total_sparsity()
        print(f"Epoch {epoch+1}/{epochs} | λ={lambda_reg} | Loss: {running_loss/len(trainloader):.4f} | Sparsity: {sparsity:.2f}%")

    return model

if __name__ == "__main__":
    print("Running experiments with different λ values...")
    lambdas = [0.01, 0.05, 0.1]
    for lam in lambdas:
        train_model(lambda_reg=lam, epochs=20)
    print("\n=== ALL EXPERIMENTS COMPLETED ===")
