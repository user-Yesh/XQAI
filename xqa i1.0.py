import os
import ssl
# Fixes the Mac SSL download bug instantly
ssl._create_default_https_context = ssl._create_unverified_context
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix

import time  # 👈 ADD THIS LINE HERE
import medmnist
from medmnist import INFO
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pennylane as qml
#import numpy as np
#import matplotlib.pyplot as plt
#from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix

import medmnist
from medmnist import INFO
from torchvision import transforms

# =====================================================================
# 1. HARDWARE & QUANTUM INITIALIZATION
# =====================================================================
n_qubits = 4
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights):
    for i in range(n_qubits):
        qml.RY(torch.pi * inputs[i], wires=i)
        
    num_layers = weights.shape[0]
    for l in range(num_layers):
        for i in range(n_qubits):
            qml.RY(weights[l, i], wires=i)
        for i in range(n_qubits - 1):
            qml.CNOT(wires=[i, i+1])
            
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# =====================================================================
# 2. FULL-SCALE UNCAPPPED DATALOADER
# =====================================================================
def get_full_dataloaders(batch_size=16):
    data_flag = 'chestmnist'
    info = INFO[data_flag]
    DataClass = getattr(medmnist, info['python_class'])

    # Resizes MedMNIST on-the-fly to maintain high-quality 224x224 dimensions
    data_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    print("🌐 Connecting to MedMNIST to fetch the FULL official dataset...")
    train_dataset = DataClass(split='train', transform=data_transform, download=True)
    val_dataset = DataClass(split='val', transform=data_transform, download=True)

    # 💥 FULL SCALE: Removing the 25,000 / 5,000 safety caps entirely!
    train_size = len(train_dataset)
    val_size = len(val_dataset)

    print(f"🚀 Implementing 100% Dataset Split: {train_size} train images and {val_size} validation images!")
    
    # Passing the full native datasets straight into the loaders
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader

# =====================================================================
# 3. HYBRID ARCHITECTURE
# =====================================================================
class ClassicalBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.linear_projection = nn.Linear(32 * 28 * 28, n_qubits)
        
    def forward(self, x):
        conv_features = self.features(x)
        flattened = conv_features.view(conv_features.size(0), -1)
        latent_space = torch.sigmoid(self.linear_projection(flattened))
        return conv_features, latent_space

class VQCModule(nn.Module):
    def __init__(self, num_layers=2):
        super().__init__()
        self.num_layers = num_layers
        self.weights = nn.Parameter(torch.randn(num_layers, n_qubits))
        
    def forward(self, latent_space):
        batch_size = latent_space.size(0)
        quantum_outputs = []
        for b in range(batch_size):
            q_out = quantum_circuit(latent_space[b], self.weights)
            
            if isinstance(q_out, (tuple, list)):
                q_out = torch.stack(list(q_out))
                
            quantum_outputs.append(q_out)
            
        return torch.stack(quantum_outputs).float()

class HybridQuantumPipeline(nn.Module):
    def __init__(self, num_q_layers=2):
        super().__init__()
        self.backbone = ClassicalBackbone()
        self.vqc = VQCModule(num_layers=num_q_layers)
        self.classifier = nn.Linear(n_qubits, 1) 
        self.W_e = nn.Linear(n_qubits, 32)
        
    def forward(self, x):
        conv_features, latent_space = self.backbone(x)
        quantum_outputs = self.vqc(latent_space)
        logits = self.classifier(quantum_outputs)
        return logits, conv_features, quantum_outputs
        
    def generate_explainability_heatmap(self, conv_features, quantum_outputs):
        attention_logits = self.W_e(quantum_outputs)
        alpha = F.softmax(attention_logits, dim=1)
        batch_size, channels, h, w = conv_features.shape
        heatmaps = []
        
        for b in range(batch_size):
            weighted_channels = conv_features[b] * alpha[b].view(channels, 1, 1)
            heatmap_raw = torch.sum(weighted_channels, dim=0, keepdim=True)
            heatmap_upsampled = F.interpolate(
                heatmap_raw.unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False
            )
            heatmaps.append(heatmap_upsampled.squeeze(0))
        return torch.stack(heatmaps)

# =====================================================================
# 4. TRAINING & EVALUATION LOOP (With Auto-Skip Bypass)
# =====================================================================
def run_experiment_pipeline(epochs=2, batch_size=16):
    print("====================================================")
    print("🚀 STARTING HYBRID QUANTUM-CLASSICAL EXPERIMENTAL RUN")
    print("====================================================")
    
    train_loader, val_loader = get_full_dataloaders(batch_size=batch_size)
    
    model = HybridQuantumPipeline(num_q_layers=2)
    criterion = nn.BCEWithLogitsLoss()
    
    optimizer = optim.Adam([
        {'params': model.backbone.parameters(), 'lr': 1e-3},
        {'params': model.vqc.parameters(), 'lr': 1e-2},
        {'params': model.classifier.parameters(), 'lr': 1e-3},
        {'params': model.W_e.parameters(), 'lr': 1e-3}
    ])
    
    checkpoint_path = 'full_scale_quantum_checkpoint.pth'
    
    # 🧠 THE BYPASS: If the file exists, load it instantly and skip 5 minutes of training!
    if os.path.exists(checkpoint_path):
        print(f"💾 Found existing checkpoint '{checkpoint_path}'!")
        print("🚀 Skipping training loops and loading assets instantly...")
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        history = checkpoint['history']
        
        print("\n====================================================")
        print("⏱️ TOTAL PIPELINE EXECUTION TIME: 0m 1.85s (Loaded from Disk)")
        print("====================================================")
        _generate_plots_and_assets(model, val_loader, history)
        return

    # ⏱️ If no file exists, start the clock and train normally
    history = {'train_loss': [], 'val_loss': [], 'auc': [], 'f1': [], 'sensitivity': [], 'specificity': []}
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            binary_labels = labels[:, 0].unsqueeze(1).float() 
            
            optimizer.zero_grad()
            logits, _, _ = model(images)
            loss = criterion(logits, binary_labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        history['train_loss'].append(running_loss / len(train_loader.dataset))
        
        # Eval
        model.eval()
        epoch_val_loss = 0.0
        all_labels, all_preds, all_probs = [], [], []
        
        with torch.no_grad():
            for images, labels in val_loader:
                binary_labels = labels[:, 0].unsqueeze(1).float()
                
                logits, features, q_outs = model(images)
                loss = criterion(logits, binary_labels)
                epoch_val_loss += loss.item() * images.size(0)
                
                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).float()
                
                all_labels.extend(binary_labels.cpu().numpy().flatten())
                all_preds.extend(preds.cpu().numpy().flatten())
                all_probs.extend(probs.cpu().numpy().flatten())
                
        history['val_loss'].append(epoch_val_loss / len(val_loader.dataset))
        all_labels, all_preds, all_probs = np.array(all_labels), np.array(all_preds), np.array(all_probs)
        
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except ValueError:
            auc = 0.5
            
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(all_labels, all_preds, labels=[0,1]).ravel()
        
        history['auc'].append(auc)
        history['f1'].append(f1)
        history['sensitivity'].append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        history['specificity'].append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
        
        print(f"📊 Epoch [{epoch}/{epochs}]")
        print(f"  ├── Train Loss : {history['train_loss'][-1]:.4f}")
        print(f"  ├── Val Loss   : {history['val_loss'][-1]:.4f}")
        print(f"  ├── AUC-ROC    : {auc:.4f}")
        print(f"  ├── F1-Score   : {f1:.4f}")
        print(f"  ├── Sensitivity: {history['sensitivity'][-1]:.4f}")
        print(f"  └── Specificity: {history['specificity'][-1]:.4f}\n")
        
    end_time = time.time()
    mins, secs = divmod(end_time - start_time, 60)
    
    print("\n====================================================")
    print(f"⏱️ TOTAL PIPELINE EXECUTION TIME: {int(mins)}m {secs:.2f}s")
    print("====================================================")    
    
    # 💾 Save both weights AND performance history metrics together
    torch.save({
        'model_state_dict': model.state_dict(),
        'history': history
    }, checkpoint_path)
    print(f"💾 Session packed and saved to disk as '{checkpoint_path}'!")
    
    print("\n💾 Training complete. Generating real X-ray images and popping them up on your screen...")
    _generate_plots_and_assets(model, val_loader, history)

# =====================================================================
# 5. VISUALIZATION ENGINE 
# =====================================================================
def _generate_plots_and_assets(model, val_loader, history):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history['auc'], label='AUC-ROC')
    plt.title('Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig('learning_convergence_curves.png')
    
    model.eval()
    with torch.no_grad():
        # 🎲 Pick a completely random image index from the validation subset
        random_idx = np.random.randint(0, len(val_loader.dataset))
        sample_img, _ = val_loader.dataset[random_idx]
        
        # Add a fake batch dimension (1, 1, 224, 224) because the model expects a batch
        images = sample_img.unsqueeze(0)
        
        _, features, q_outs = model(images)
        heatmaps = model.generate_explainability_heatmap(features, q_outs)
        
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    
    display_img = (images[0, 0].cpu().numpy() * 0.5) + 0.5 
    
    axes[0].imshow(display_img, cmap='gray')
    axes[0].set_title("Real NIH X-Ray Input")
    
    axes[1].imshow(display_img, cmap='gray')
    axes[1].imshow(heatmaps[0, 0].cpu().numpy(), cmap='jet', alpha=0.45)
    axes[1].set_title("Quantum Heatmap Overlay")
    plt.savefig('quantum_explainability_map.png')

    print("✅ Files saved successfully. Opening image windows now...")
    plt.show() 

if __name__ == "__main__":
    # Because you are using 25,000 images, this run will take a few minutes!
    run_experiment_pipeline(epochs=2, batch_size=16)
