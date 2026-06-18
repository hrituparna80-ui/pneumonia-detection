import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets
from torchvision import transforms
from torchvision import models

# =====================================
# IMAGE TRANSFORMATIONS
# =====================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# =====================================
# LOAD DATASETS
# =====================================

train_dataset = datasets.ImageFolder(
    root="data/chest_xray/train",
    transform=transform
)

test_dataset = datasets.ImageFolder(
    root="data/chest_xray/test",
    transform=transform
)

print("Classes:", train_dataset.classes)
print("Training Images:", len(train_dataset))
print("Testing Images:", len(test_dataset))

# =====================================
# DATA LOADERS
# =====================================

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False
)

# =====================================
# MODEL
# =====================================

model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    2
)

# =====================================
# LOSS + OPTIMIZER
# =====================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# =====================================
# TRAINING
# =====================================

print("\nStarting Training...\n")

epochs = 1

for epoch in range(epochs):

    model.train()

    running_loss = 0

    for batch_idx, (images, labels) in enumerate(train_loader):

        # only first 50 batches for speed
        if batch_idx > 50:
            break

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        if batch_idx % 10 == 0:
            print(
                f"Epoch {epoch+1} | "
                f"Batch {batch_idx} | "
                f"Loss = {loss.item():.4f}"
            )

    print(
        f"\nEpoch {epoch+1} completed"
    )

# =====================================
# EVALUATION
# =====================================

print("\nEvaluating Model...\n")

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()

accuracy = 100 * correct / total

print(
    f"\nTest Accuracy = {accuracy:.2f}%"
)

# =====================================
# SAMPLE PREDICTIONS
# =====================================

classes = train_dataset.classes

images, labels = next(iter(test_loader))

outputs = model(images)

_, predicted = torch.max(outputs, 1)

print("\nSample Predictions:\n")

for i in range(5):

    print(
        f"Actual: {classes[labels[i]]} | "
        f"Predicted: {classes[predicted[i]]}"
    )

# =====================================
# SAVE MODEL
# =====================================

torch.save(
    model.state_dict(),
    "pneumonia_model.pth"
)

print("\nModel saved successfully!")