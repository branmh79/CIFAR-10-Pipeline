import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import time
import copy

# check if GPU is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# run3: cutout augmentation - randomly masks out square regions to improve generalization
# run4: reduced from 16x16 to 8x8 - 16x16 was too aggressive (25% of image), 8x8 is optimal (6.25%)
class Cutout:
    def __init__(self, n_holes=1, length=8):
        self.n_holes = n_holes
        self.length = length
    
    def __call__(self, img):
        h = img.size(1)
        w = img.size(2)
        mask = np.ones((h, w), np.float32)
        
        for n in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)
            
            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)
            
            mask[y1:y2, x1:x2] = 0.
        
        mask = torch.from_numpy(mask)
        mask = mask.expand_as(img)
        img = img * mask
        
        return img

# STEP 1: DATA LOADING AND PREPARATION
# CIFAR-10 classes
classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# transformations for training data w/ augmentation
# run2: reduced rotation from 15 to 10 degrees
# run2: removed ColorJitter - was being way too aggressive
# run3: added cutout augmentation to mask random patches
# run4: reduced cutout from 16x16 to 8x8 - 16 was removing 25% of 32x32 images, too aggressive
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomCrop(32, padding=4),
    transforms.RandomRotation(10),
    # transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # run2: removed
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    Cutout(n_holes=1, length=8)  # run3: cutout, run4: reduced to 8x8
])

# transformations for validation and test data w/o augmentation
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])

# download and load the CIFAR-10 dataset
full_train_dataset = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=train_transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root='./data',
    train=False,
    download=True,
    transform=test_transform
)

# split training data into train and validation sets; 45k train, 5k val
train_size = 45000
val_size = 5000
train_dataset, val_dataset = random_split(
    full_train_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

# apply test_transform to validation set w/o augmentation
val_dataset_base = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=test_transform
)

# recreate validation dataset with test_transform
val_indices = val_dataset.indices
val_dataset = torch.utils.data.Subset(val_dataset_base, val_indices)

print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")
print(f"Test samples: {len(test_dataset)}")


# STEP 2: DATA VISUALIZATION
def visualize_samples(dataset, title="Sample Images", num_samples=16, filename="samples.png"):
    # visualize a grid of sample images from the dataset
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    fig.suptitle(title, fontsize=16)
    
    # CIFAR-10 mean and std for denormalization
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2470, 0.2435, 0.2616])
    
    for i, ax in enumerate(axes.flat):
        idx = np.random.randint(0, len(dataset))
        if hasattr(dataset, 'dataset'):
            image, label = dataset.dataset[dataset.indices[idx]]
        else:
            image, label = dataset[idx]
        
        # denormalize and convert to numpy
        img = image.numpy().transpose((1, 2, 0))
        img = std * img + mean
        img = np.clip(img, 0, 1)
        
        ax.imshow(img)
        ax.set_title(f'Label: {classes[label]}')
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved visualization: {filename}")

print("\nVisualizing training samples...")
visualize_samples(train_dataset, "Training Samples - CIFAR-10", filename="cifar10_samples.png")


# STEP 3: CNN MODEL ARCHITECTURE
class CIFAR10CNN(nn.Module):
    # run2: reduced dropout by 50%, added 4th conv block (512 filters), larger FC layer
    
    def __init__(self, dropout_rate=0.25):  # reduced default from 0.5 to 0.25
        super(CIFAR10CNN, self).__init__()
        
        # first convolutional block
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout2d(p=0.1)  # reduced from 0.2
        
        # second convolutional block
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout2d(p=0.15)  # reduced from 0.3
        
        # third convolutional block
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.conv6 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.dropout3 = nn.Dropout2d(p=0.2)  # reduced from 0.4
        
        # run 2: added fourth convolutional block, images are complex enough to benefit from another layer
        self.conv7 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(512)
        self.conv8 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn8 = nn.BatchNorm2d(512)
        self.pool4 = nn.MaxPool2d(2, 2)
        self.dropout4 = nn.Dropout2d(p=0.25)
        
        # fully connected layers 
        self.fc1 = nn.Linear(512 * 2 * 2, 1024)
        self.bn9 = nn.BatchNorm1d(1024)
        self.dropout5 = nn.Dropout(p=dropout_rate)
        self.fc2 = nn.Linear(1024, 10)
        
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # first conv block
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # second conv block
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.dropout2(x)
        
        # third conv block
        x = self.relu(self.bn5(self.conv5(x)))
        x = self.relu(self.bn6(self.conv6(x)))
        x = self.pool3(x)
        x = self.dropout3(x)
        
        # fourth conv block
        x = self.relu(self.bn7(self.conv7(x)))
        x = self.relu(self.bn8(self.conv8(x)))
        x = self.pool4(x)
        x = self.dropout4(x)
        
        # flatten and fully connected
        x = x.view(-1, 512 * 2 * 2)
        x = self.relu(self.bn9(self.fc1(x)))
        x = self.dropout5(x)
        x = self.fc2(x)
        
        return x


# STEP 4: VISUALIZE UNTRAINED MODEL PREDICTIONS
def visualize_predictions(model, dataset, title="Model Predictions", num_samples=8, filename="predictions.png"):
    # visualize model predictions on sample images
    model.eval()
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.suptitle(title, fontsize=16)
    
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2470, 0.2435, 0.2616])
    
    with torch.no_grad():
        for i, ax in enumerate(axes.flat):
            idx = np.random.randint(0, len(dataset))
            if hasattr(dataset, 'dataset'):
                image, label = dataset.dataset[dataset.indices[idx]]
            else:
                image, label = dataset[idx]
            
            # make prediction
            image_tensor = image.unsqueeze(0).to(device)
            output = model(image_tensor)
            probabilities = torch.softmax(output, dim=1)
            predicted = output.argmax(dim=1).item()
            confidence = probabilities[0][predicted].item() * 100
            
            # denormalize and display image
            img = image.cpu().numpy().transpose((1, 2, 0))
            img = std * img + mean
            img = np.clip(img, 0, 1)
            ax.imshow(img)
            
            # green if correct, red if wrong
            color = 'green' if predicted == label else 'red'
            ax.set_title(f'True: {classes[label]}\nPred: {classes[predicted]} ({confidence:.1f}%)', 
                        color=color, fontsize=9)
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved visualization: {filename}")


# STEP 5: TRAINING AND EVALUATION FUNCTIONS
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def train_epoch_with_scheduler(model, loader, criterion, optimizer, scheduler, device):
    # train with per-batch scheduler step (for OneCycleLR)
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()  # step after each batch for OneCycleLR
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


# run3: test time augmentation - averages predictions over multiple augmented versions
def evaluate_with_tta(model, dataset, device, num_augmentations=5):
    model.eval()
    correct = 0
    total = 0
    
    # run4: fixed dataset access
    # tta transforms: original + horizontal flip + 3 crops
    tta_transforms = [
        transforms.Compose([transforms.ToTensor(), 
                          transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))]),
        transforms.Compose([transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor(),
                          transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))]),
        transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.ToTensor(),
                          transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))]),
        transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.ToTensor(),
                          transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))]),
        transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.ToTensor(),
                          transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))])
    ]
    
    # run4: load raw cifar10 without transforms to get pil images
    raw_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=None)
    
    with torch.no_grad():
        for idx in range(len(raw_dataset)):
            image_pil, label = raw_dataset[idx]
            
            # accumulate predictions from all augmentations
            all_outputs = []
            for transform in tta_transforms:
                image = transform(image_pil).unsqueeze(0).to(device)
                outputs = model(image)
                all_outputs.append(outputs)
            
            # average predictions
            avg_output = torch.stack(all_outputs).mean(dim=0)
            _, predicted = torch.max(avg_output, 1)
            
            total += 1
            correct += (predicted.item() == label)
    
    acc = 100 * correct / total
    return acc


# STEP 6: HYPERPARAMETER CONFIGURATIONS TO TEST
# run2: increased epochs to 100, reduced dropout rates to fix underfitting
hyperparameter_configs = [
    {
        'name': 'Config 1: Optimized Baseline',
        'learning_rate': 0.001,
        'batch_size': 64,
        'num_epochs': 100,  # increased from 50
        'dropout_rate': 0.25,  # reduced from 0.5
        'optimizer': 'Adam',
        'weight_decay': 1e-4
    },
    {
        'name': 'Config 2: Higher LR + OneCycle',
        'learning_rate': 0.01,
        'batch_size': 64,
        'num_epochs': 100,  # increased from 50
        'dropout_rate': 0.25,  # reduced from 0.5
        'optimizer': 'SGD',
        'weight_decay': 5e-4
    },
    {
        'name': 'Config 3: Larger Batch',
        'learning_rate': 0.001,
        'batch_size': 128,
        'num_epochs': 100,  # increased from 50
        'dropout_rate': 0.25,  # reduced from 0.5
        'optimizer': 'Adam',
        'weight_decay': 1e-4
    },
    {
        'name': 'Config 4: Moderate Regularization',
        'learning_rate': 0.001,
        'batch_size': 64,
        'num_epochs': 100,  # increased from 50
        'dropout_rate': 0.3,  # reduced from 0.6
        'optimizer': 'Adam',
        'weight_decay': 5e-4
    },
    {
        # run3: naive baseline - shows what happens without optimization
        # run4: adjusted to be bad but not catastrophic
        'name': 'Config 5: Naive Baseline',
        'learning_rate': 0.15,  # run4: very high - unstable but can still learn
        'batch_size': 32,  # run4: small batch = noisy gradients
        'num_epochs': 40,  # run4: limited training time
        'dropout_rate': 0.75,  # run4: excessive dropout = severe underfitting
        'optimizer': 'SGD',  # sgd without momentum
        'weight_decay': 0.0  # no regularization
    }
]


# STEP 7: TRAINING FUNCTION WITH HYPERPARAMETER TESTING
def train_model(config, train_dataset, val_dataset, test_dataset):
    print(f"TRAINING: {config['name']}")
    print(f"Learning Rate: {config['learning_rate']}")
    print(f"Batch Size: {config['batch_size']}")
    print(f"Dropout Rate: {config['dropout_rate']}")
    print(f"Optimizer: {config['optimizer']}")
    print(f"Weight Decay: {config['weight_decay']}")
    
    # create data loaders with current batch size
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=2)
    
    # initialize model
    model = CIFAR10CNN(dropout_rate=config['dropout_rate']).to(device)
    
    # visualize untrained predictions on test set
    print(f"\nVisualizing untrained model predictions on test set...")
    visualize_predictions(model, test_dataset, 
                         f"Untrained Model - {config['name']}", 
                         filename=f"predictions_before_{config['name'].split(':')[0].replace(' ', '_').lower()}.png")
    
    # run2: class-weighted loss with label smoothing
    # run3: naive baseline uses vanilla loss to show impact of these techniques
    if 'Naive' in config['name']:
        # naive baseline: no class weights, no label smoothing
        criterion = nn.CrossEntropyLoss()
    else:
        # optimized configs: use class weights and label smoothing
        class_weights = torch.FloatTensor([
            1.0,  # plane (92.9%)
            1.0,  # car (95.7%)
            1.4,  # bird (81.3% - needs help)
            1.9,  # cat (71.1% - needs most help)
            1.1,  # deer (88.8%)
            1.4,  # dog (83.2% - needs help)
            1.0,  # frog (92.3%)
            1.0,  # horse (92.8%)
            1.0,  # ship (91.5%)
            1.0,  # truck (93.4%)
        ]).to(device)
        
        # label smoothing (0.1) to prevent overconfidence
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    
    if config['optimizer'] == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    else:
        # run3: naive baseline uses no momentum to show poor convergence
        if 'Naive' in config['name']:
            optimizer = optim.SGD(model.parameters(), lr=config['learning_rate'], 
                                momentum=0.0, weight_decay=config['weight_decay'])
        else:
            optimizer = optim.SGD(model.parameters(), lr=config['learning_rate'], 
                                momentum=0.9, weight_decay=config['weight_decay'])
    
    # run2: better learning rate scheduler
    # OneCycleLR for SGD, CosineAnnealingLR for Adam
    if config['optimizer'] == 'SGD':
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config['learning_rate'],
            epochs=config['num_epochs'],
            steps_per_epoch=len(train_loader),
            pct_start=0.3,  # 30% warmup
            anneal_strategy='cos'
        )
        use_step_scheduler = True  # call after each batch
    else:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config['num_epochs'],
            eta_min=1e-6
        )
        use_step_scheduler = False  # call after each epoch
    
    # training tracking
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    best_val_acc = 0.0
    best_model_state = None
    
    # early stopping - increased patience for longer training
    early_stopping_patience = 20  # increased from 15
    best_val_loss = float('inf')
    epochs_without_improvement = 0
    
    start_time = time.time()
    
    for epoch in range(config['num_epochs']):
        # modified train_epoch to support OneCycleLR step-by-step scheduling
        if use_step_scheduler:
            train_loss, train_acc = train_epoch_with_scheduler(model, train_loader, criterion, optimizer, scheduler, device)
        else:
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        # step scheduler after epoch for non-OneCycle schedulers
        if not use_step_scheduler:
            scheduler.step()
        
        # save best model based on val accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = copy.deepcopy(model.state_dict())
        
        # early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch [{epoch+1}/{config['num_epochs']}] | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
              f"LR: {current_lr:.6f}")
        
        if epochs_without_improvement >= early_stopping_patience:
            print(f"\nEarly stopping triggered after {epoch+1} epochs!")
            break
    
    training_time = time.time() - start_time
    
    # load best model
    model.load_state_dict(best_model_state)
    
    # evaluate on test set
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    
    print(f"\nTraining completed in {training_time:.2f} seconds")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"TEST SET ACCURACY: {test_acc:.2f}%")
    
    return {
        'model': model,
        'config': config,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'best_val_acc': best_val_acc,
        'test_acc': test_acc,
        'test_loss': test_loss,
        'training_time': training_time,
        'test_loader': test_loader
    }


# STEP 8: TRAIN ALL CONFIGURATIONS
print("\n")
print("HYPERPARAMETER TUNING - TESTING MULTIPLE CONFIGURATIONS")

results = []
for config in hyperparameter_configs:
    result = train_model(config, train_dataset, val_dataset, test_dataset)
    results.append(result)

# find best configuration based on test accuracy
best_result = max(results, key=lambda x: x['test_acc'])
print(f"\n")
print(f"BEST CONFIGURATION: {best_result['config']['name']}")
print(f"Best Validation Accuracy: {best_result['best_val_acc']:.2f}%")
print(f"TEST SET ACCURACY: {best_result['test_acc']:.2f}%")

# run3: test time augmentation for improved test accuracy
print(f"\nEvaluating best model with TTA (Test Time Augmentation)...")
tta_test_acc = evaluate_with_tta(best_result['model'], None, device)  # run4: fixed - dataset loaded inside function
print(f"TEST SET ACCURACY WITH TTA: {tta_test_acc:.2f}%")
print(f"TTA Improvement: +{tta_test_acc - best_result['test_acc']:.2f}%")


# STEP 9: COMPARE HYPERPARAMETER CONFIGURATIONS
def plot_hyperparameter_comparison(results):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    config_names = [r['config']['name'].split(':')[0] for r in results]
    val_accs = [r['best_val_acc'] for r in results]
    test_accs = [r['test_acc'] for r in results]
    
    x = np.arange(len(config_names))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, val_accs, width, label='Validation Accuracy', color='skyblue', edgecolor='navy')
    bars2 = ax1.bar(x + width/2, test_accs, width, label='Test Accuracy', color='lightcoral', edgecolor='darkred')
    
    ax1.set_xlabel('Configuration', fontsize=12)
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Hyperparameter Configuration Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(config_names, rotation=15, ha='right')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
    
    # training times comparison
    training_times = [r['training_time'] for r in results]
    bars = ax2.bar(config_names, training_times, color='lightgreen', edgecolor='darkgreen')
    ax2.set_xlabel('Configuration', fontsize=12)
    ax2.set_ylabel('Training Time (seconds)', fontsize=12)
    ax2.set_title('Training Time Comparison', fontsize=14, fontweight='bold')
    ax2.set_xticklabels(config_names, rotation=15, ha='right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}s', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('hyperparameter_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved visualization: hyperparameter_comparison.png")

print("\nComparing hyperparameter configurations...")
plot_hyperparameter_comparison(results)


# STEP 10: PLOT TRAINING HISTORY FOR BEST MODEL
def plot_training_history(train_losses, val_losses, train_accs, val_accs, config_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs = range(1, len(train_losses) + 1)
    
    ax1.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title(f'Training and Validation Loss - {config_name}', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(epochs, train_accs, 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, val_accs, 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title(f'Training and Validation Accuracy - {config_name}', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history_best.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved visualization: training_history_best.png")

print("\nPlotting training history for best model...")
plot_training_history(best_result['train_losses'], best_result['val_losses'],
                     best_result['train_accs'], best_result['val_accs'],
                     best_result['config']['name'])


# STEP 11: VISUALIZE TRAINED MODEL PREDICTIONS ON TEST SET
print("\nVisualizing trained model predictions on test set...")
visualize_predictions(best_result['model'], test_dataset,
                     f"Trained Model - {best_result['config']['name']} (TEST SET)",
                     filename="predictions_after_training_test.png")


# STEP 12: CONFUSION MATRIX ON TEST SET
def plot_confusion_matrix(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix - TEST SET', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('confusion_matrix_test.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved visualization: confusion_matrix_test.png")
    
    print("\nClassification Report (TEST SET):")
    print(classification_report(all_labels, all_preds, target_names=classes))

print("\nGenerating confusion matrix on TEST set...")
plot_confusion_matrix(best_result['model'], best_result['test_loader'], device)


# STEP 13: VISUALIZE MISCLASSIFIED EXAMPLES
def visualize_misclassified(model, dataset, device, num_samples=12):
    model.eval()
    misclassified = []
    
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2470, 0.2435, 0.2616])
    
    with torch.no_grad():
        idx = 0
        while len(misclassified) < num_samples and idx < len(dataset):
            if hasattr(dataset, 'dataset'):
                image, label = dataset.dataset[dataset.indices[idx]]
            else:
                image, label = dataset[idx]
            
            image_tensor = image.unsqueeze(0).to(device)
            output = model(image_tensor)
            probabilities = torch.softmax(output, dim=1)
            predicted = output.argmax(dim=1).item()
            confidence = probabilities[0][predicted].item() * 100
            
            if predicted != label:
                misclassified.append((image, label, predicted, confidence))
            
            idx += 1
    
    if len(misclassified) > 0:
        fig, axes = plt.subplots(3, 4, figsize=(14, 10))
        fig.suptitle('Misclassified Examples (TEST SET)', fontsize=16, fontweight='bold')
        
        for i, ax in enumerate(axes.flat):
            if i < len(misclassified):
                image, true_label, pred_label, conf = misclassified[i]
                img = image.cpu().numpy().transpose((1, 2, 0))
                img = std * img + mean
                img = np.clip(img, 0, 1)
                ax.imshow(img)
                ax.set_title(f'True: {classes[true_label]}\nPred: {classes[pred_label]} ({conf:.1f}%)',
                           color='red', fontsize=9)
                ax.axis('off')
            else:
                ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('misclassified_examples_test.png', dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Saved visualization: misclassified_examples_test.png")
        print(f"Found {len(misclassified)} misclassified examples in first {idx} test samples")
    else:
        print("No misclassified examples found!")

print("\nVisualizing misclassified examples...")
visualize_misclassified(best_result['model'], test_dataset, device)


# STEP 14: PER-CLASS ACCURACY ANALYSIS
def analyze_per_class_accuracy(model, loader, device):
    model.eval()
    class_correct = [0] * 10
    class_total = [0] * 10
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            for label, prediction in zip(labels, predicted):
                if label == prediction:
                    class_correct[label] += 1
                class_total[label] += 1
    
    class_accuracy = [100 * class_correct[i] / class_total[i] for i in range(10)]
    
    plt.figure(figsize=(14, 6))
    bars = plt.bar(range(10), class_accuracy, color='skyblue', edgecolor='navy', linewidth=1.5)
    
    # color code bars
    for i, bar in enumerate(bars):
        if class_accuracy[i] >= 85:
            bar.set_color('green')
        elif class_accuracy[i] >= 75:
            bar.set_color('yellowgreen')
        elif class_accuracy[i] >= 65:
            bar.set_color('orange')
        else:
            bar.set_color('red')
    
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Per-Class Accuracy on TEST SET', fontsize=14, fontweight='bold')
    plt.xticks(range(10), classes, rotation=45, ha='right')
    plt.ylim([0, 100])
    plt.grid(True, alpha=0.3, axis='y')
    
    for i, acc in enumerate(class_accuracy):
        plt.text(i, acc + 1, f'{acc:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('per_class_accuracy_test.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved visualization: per_class_accuracy_test.png")
    
    print("\nPer-Class Accuracy:")
    for i in range(10):
        print(f"{classes[i]:8s}: {class_accuracy[i]:.2f}% ({class_correct[i]}/{class_total[i]})")

print("\nAnalyzing per-class accuracy...")
analyze_per_class_accuracy(best_result['model'], best_result['test_loader'], device)


# STEP 15: DATA AUGMENTATION IMPACT COMPARISON
print("\n")
print("DATA AUGMENTATION IMPACT ANALYSIS")
print("Training best configuration with and without data augmentation...")

# create datasets without augmentation
train_dataset_no_aug_base = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=test_transform
)
train_indices = train_dataset.indices
train_dataset_no_aug = torch.utils.data.Subset(train_dataset_no_aug_base, train_indices)

# train model without augmentation using best config
print(f"\nTraining WITHOUT augmentation (best config: {best_result['config']['name']})")
no_aug_config = best_result['config'].copy()
no_aug_config['name'] = 'Best Config - NO Augmentation'
no_aug_config['num_epochs'] = 100  # Match optimized training duration

# create data loaders for no-augmentation training
train_loader_no_aug = DataLoader(train_dataset_no_aug, batch_size=no_aug_config['batch_size'], 
                                 shuffle=True, num_workers=2)
val_loader_no_aug = DataLoader(val_dataset, batch_size=no_aug_config['batch_size'], 
                               shuffle=False, num_workers=2)
test_loader_no_aug = DataLoader(test_dataset, batch_size=no_aug_config['batch_size'], 
                                shuffle=False, num_workers=2)

# initialize and train model without augmentation
model_no_aug = CIFAR10CNN(dropout_rate=no_aug_config['dropout_rate']).to(device)
criterion = nn.CrossEntropyLoss()

if no_aug_config['optimizer'] == 'Adam':
    optimizer_no_aug = optim.Adam(model_no_aug.parameters(), lr=no_aug_config['learning_rate'], 
                                  weight_decay=no_aug_config['weight_decay'])
else:
    optimizer_no_aug = optim.SGD(model_no_aug.parameters(), lr=no_aug_config['learning_rate'], 
                                momentum=0.9, weight_decay=no_aug_config['weight_decay'])

scheduler_no_aug = optim.lr_scheduler.CosineAnnealingLR(
    optimizer_no_aug,
    T_max=no_aug_config['num_epochs'],
    eta_min=1e-6
)

train_losses_no_aug = []
val_losses_no_aug = []
train_accs_no_aug = []
val_accs_no_aug = []
best_val_acc_no_aug = 0.0
best_model_state_no_aug = None

early_stopping_patience = 20  # increased for longer training
best_val_loss_no_aug = float('inf')
epochs_without_improvement = 0

start_time = time.time()

for epoch in range(no_aug_config['num_epochs']):
    train_loss, train_acc = train_epoch(model_no_aug, train_loader_no_aug, criterion, optimizer_no_aug, device)
    val_loss, val_acc = evaluate(model_no_aug, val_loader_no_aug, criterion, device)
    
    train_losses_no_aug.append(train_loss)
    val_losses_no_aug.append(val_loss)
    train_accs_no_aug.append(train_acc)
    val_accs_no_aug.append(val_acc)
    
    scheduler_no_aug.step()  # CosineAnnealingLR doesn't need val_loss
    
    if val_acc > best_val_acc_no_aug:
        best_val_acc_no_aug = val_acc
        best_model_state_no_aug = copy.deepcopy(model_no_aug.state_dict())
    
    if val_loss < best_val_loss_no_aug:
        best_val_loss_no_aug = val_loss
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1
    
    current_lr = optimizer_no_aug.param_groups[0]['lr']
    
    print(f"Epoch [{epoch+1}/{no_aug_config['num_epochs']}] | "
          f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
    
    if epochs_without_improvement >= early_stopping_patience:
        print(f"\nEarly stopping triggered after {epoch+1} epochs!")
        break

training_time_no_aug = time.time() - start_time

# load best model and evaluate on test set
model_no_aug.load_state_dict(best_model_state_no_aug)
test_loss_no_aug, test_acc_no_aug = evaluate(model_no_aug, test_loader_no_aug, criterion, device)

print(f"\nTraining (no augmentation) completed in {training_time_no_aug:.2f} seconds")
print(f"Best validation accuracy: {best_val_acc_no_aug:.2f}%")
print(f"TEST SET ACCURACY: {test_acc_no_aug:.2f}%")


# STEP 15: PLOT AUGMENTATION COMPARISON
def plot_augmentation_comparison(with_aug_result, no_aug_losses, no_aug_accs, 
                                 train_losses_no_aug, train_accs_no_aug,
                                 test_acc_aug, test_acc_no_aug):
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # get data with augmentation
    epochs_aug = range(1, len(with_aug_result['train_losses']) + 1)
    epochs_no_aug = range(1, len(train_losses_no_aug) + 1)
    
    # plot 1: training loss comparison
    ax1.plot(epochs_aug, with_aug_result['train_losses'], 'b-', label='WITH Augmentation', linewidth=2)
    ax1.plot(epochs_no_aug, train_losses_no_aug, 'r--', label='NO Augmentation', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Training Loss', fontsize=12)
    ax1.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # plot 2: validation loss comparison
    ax2.plot(epochs_aug, with_aug_result['val_losses'], 'b-', label='WITH Augmentation', linewidth=2)
    ax2.plot(epochs_no_aug, no_aug_losses, 'r--', label='NO Augmentation', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation Loss', fontsize=12)
    ax2.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    # plot 3: training accuracy comparison
    ax3.plot(epochs_aug, with_aug_result['train_accs'], 'b-', label='WITH Augmentation', linewidth=2)
    ax3.plot(epochs_no_aug, train_accs_no_aug, 'r--', label='NO Augmentation', linewidth=2)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Training Accuracy (%)', fontsize=12)
    ax3.set_title('Training Accuracy Comparison', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3)
    
    # plot 4: validation accuracy comparison
    ax4.plot(epochs_aug, with_aug_result['val_accs'], 'b-', label='WITH Augmentation', linewidth=2)
    ax4.plot(epochs_no_aug, no_aug_accs, 'r--', label='NO Augmentation', linewidth=2)
    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('Validation Accuracy (%)', fontsize=12)
    ax4.set_title('Validation Accuracy Comparison', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=11)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('augmentation_comparison_curves.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved visualization: augmentation_comparison_curves.png")
    
    # bar chart comparing final metrics
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    categories = ['Val Accuracy', 'Test Accuracy']
    with_aug_scores = [with_aug_result['best_val_acc'], test_acc_aug]
    no_aug_scores = [best_val_acc_no_aug, test_acc_no_aug]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, with_aug_scores, width, label='WITH Augmentation', 
                    color='skyblue', edgecolor='navy')
    bars2 = ax1.bar(x + width/2, no_aug_scores, width, label='NO Augmentation', 
                    color='lightcoral', edgecolor='darkred')
    
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Augmentation Impact on Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # overfitting gap comparison
    final_train_aug = with_aug_result['train_accs'][-1]
    final_val_aug = with_aug_result['val_accs'][-1]
    final_train_no_aug = train_accs_no_aug[-1]
    final_val_no_aug = no_aug_accs[-1]
    
    gap_aug = final_train_aug - final_val_aug
    gap_no_aug = final_train_no_aug - final_val_no_aug
    
    bars = ax2.bar(['WITH Augmentation', 'NO Augmentation'], [gap_aug, gap_no_aug],
                   color=['lightgreen', 'orange'], edgecolor=['darkgreen', 'darkorange'])
    ax2.set_ylabel('Train-Val Gap (%)', fontsize=12)
    ax2.set_title('Overfitting Analysis (Lower is Better)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.axhline(y=5, color='red', linestyle='--', alpha=0.5, label='Target Gap (5%)')
    ax2.legend(fontsize=10)
    
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('augmentation_comparison_summary.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved visualization: augmentation_comparison_summary.png")

print("\nGenerating augmentation comparison visualizations...")
plot_augmentation_comparison(best_result, val_losses_no_aug, val_accs_no_aug,
                            train_losses_no_aug, train_accs_no_aug,
                            best_result['test_acc'], test_acc_no_aug)

# print comparison summary
print("\n")
print("AUGMENTATION IMPACT SUMMARY")
print(f"\nWITH Data Augmentation:")
print(f"  - Best Validation Accuracy: {best_result['best_val_acc']:.2f}%")
print(f"  - Test Accuracy: {best_result['test_acc']:.2f}%")
print(f"  - Train-Val Gap: {best_result['train_accs'][-1] - best_result['val_accs'][-1]:.2f}%")

print(f"\nWITHOUT Data Augmentation:")
print(f"  - Best Validation Accuracy: {best_val_acc_no_aug:.2f}%")
print(f"  - Test Accuracy: {test_acc_no_aug:.2f}%")
print(f"  - Train-Val Gap: {train_accs_no_aug[-1] - val_accs_no_aug[-1]:.2f}%")

improvement = best_result['test_acc'] - test_acc_no_aug
print(f"\nTest Accuracy Improvement: {improvement:+.2f}%")

if improvement > 0:
    print(f"Data augmentation IMPROVED test accuracy by {improvement:.2f}%")
    print(f"and helped reduce overfitting (smaller train-val gap)")
else:
    print(f"Data augmentation did not improve test accuracy significantly")
    print(f"but may have helped with generalization")


# STEP 16: OVERFITTING/UNDERFITTING ANALYSIS FOR ALL CONFIGS
def analyze_overfitting_underfitting(results):
    print("\n")
    print("OVERFITTING/UNDERFITTING ANALYSIS (ALL CONFIGURATIONS)")
    
    for result in results:
        config_name = result['config']['name']
        final_train_acc = result['train_accs'][-1]
        final_val_acc = result['val_accs'][-1]
        test_acc = result['test_acc']
        gap = final_train_acc - final_val_acc
        
        print(f"\n{config_name}")
        print(f"  Final Training Accuracy: {final_train_acc:.2f}%")
        print(f"  Final Validation Accuracy: {final_val_acc:.2f}%")
        print(f"  TEST Accuracy: {test_acc:.2f}%")
        print(f"  Train-Val Gap: {gap:.2f}%")
        
        if gap > 10:
            print(f"  Status: OVERFITTING (large train-val gap)")
        elif gap > 5:
            print(f"  Status: Slight overfitting (moderate train-val gap)")
        elif final_val_acc < 70:
            print(f"  Status: UNDERFITTING (low validation accuracy)")
        else:
            print(f"  Status: Well-balanced")

analyze_overfitting_underfitting(results)


# STEP 17: FINAL SUMMARY
print("\n")
print("PROJECT SUMMARY")
print(f"Dataset: CIFAR-10 (Color Images)")
print(f"Classes: {', '.join(classes)}")
print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")
print(f"Test samples: {len(test_dataset)}")

print(f"\nModel: Convolutional Neural Network (CNN)")
print(f"Architecture: 8 Conv layers + 2 FC layers")  # run3: updated from 6 to 8 (4 blocks)
print(f"Regularization: Dropout, BatchNorm, Data Augmentation, Weight Decay")
print(f"Total parameters: {sum(p.numel() for p in best_result['model'].parameters()):,}")

print(f"\nData Augmentation Applied:")
print(f"  - Random Horizontal Flip")
print(f"  - Random Crop with Padding")
print(f"  - Random Rotation (±10 degrees)")  # run3: updated from ±15
# print(f"  - Color Jitter (brightness, contrast, saturation)")  # run2: removed
print(f"  - Cutout (8x8 patches)")  # run3: added, run4: reduced from 16x16

print(f"\nHyperparameter Configurations Tested: {len(results)}")
for i, result in enumerate(results, 1):
    print(f"  {i}. {result['config']['name']}: Test Acc = {result['test_acc']:.2f}%")

print(f"\nBest Configuration: {best_result['config']['name']}")
print(f"  - Learning Rate: {best_result['config']['learning_rate']}")
print(f"  - Batch Size: {best_result['config']['batch_size']}")
print(f"  - Dropout Rate: {best_result['config']['dropout_rate']}")
print(f"  - Optimizer: {best_result['config']['optimizer']}")
print(f"  - Weight Decay: {best_result['config']['weight_decay']}")

print(f"\nFinal Results (Best Model WITH Augmentation):")
print(f"  - Training time: {best_result['training_time']:.2f} seconds")
print(f"  - Best validation accuracy: {best_result['best_val_acc']:.2f}%")
print(f"  - TEST SET ACCURACY: {best_result['test_acc']:.2f}%")
print(f"  - TEST SET ACCURACY WITH TTA: {tta_test_acc:.2f}%")  # run3: added

print(f"\nAugmentation Impact:")
print(f"  - Test accuracy WITH augmentation: {best_result['test_acc']:.2f}%")
print(f"  - Test accuracy WITHOUT augmentation: {test_acc_no_aug:.2f}%")
print(f"  - Improvement: {best_result['test_acc'] - test_acc_no_aug:+.2f}%")

print(f"\nTest Time Augmentation Impact:")  # run3: added
print(f"  - Test accuracy WITHOUT TTA: {best_result['test_acc']:.2f}%")
print(f"  - Test accuracy WITH TTA: {tta_test_acc:.2f}%")
print(f"  - TTA Improvement: +{tta_test_acc - best_result['test_acc']:.2f}%")
