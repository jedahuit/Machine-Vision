#LENET-5

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset
import matplotlib.pyplot as plt
import torchvision
import numpy as np
import torch.optim as optim
import time


class LeNet5(nn.Module):
    def __init__(self, num_of_classes):
        super(LeNet5, self).__init__()

        self.conv1 = nn.Conv2d(3, 6, kernel_size=5, stride=1, padding=2)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)

        # Adapt feature dimensions to 5x5
        self.adaptive_pool = nn.AdaptiveAvgPool2d((5, 5))

        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_of_classes)

    def forward(self, x):
        x = F.relu(self.pool1(self.conv1(x)))
        x = F.relu(self.pool2(self.conv2(x)))

        x = self.adaptive_pool(x)

        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        return x

# Creating a model object/instance
model = LeNet5(num_of_classes=37)
print(model)

#========================================================================================================================================0

#cutout
class Cutout(object):
    def __init__(self, size=32, p=0.5):
        self.size = size
        self.p = p

    def __call__(self, image):
        if torch.rand(1).item() > self.p:
            return image

        _, height, width = image.shape

        y = torch.randint(0, height, (1,)).item()
        x = torch.randint(0, width, (1,)).item()

        y1 = max(0, y - self.size // 2)
        y2 = min(height, y + self.size // 2)
        x1 = max(0, x - self.size // 2)
        x2 = min(width, x + self.size // 2)

        image[:, y1:y2, x1:x2] = 0

        return image


transform_train = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomRotation(15),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    
    #datacutout
    Cutout(size=32, p=0.5),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

transform_test = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
'''  Standard code from https://pytorch.org/vision/stable/datasets.html'''
# Load Oxford-IIIT Pet dataset

trainval_train = datasets.OxfordIIITPet(
    root='./data',
    split='trainval',
    target_types='category',
    download=True,
    transform=transform_train
)

trainval_test = datasets.OxfordIIITPet(
    root='./data',
    split='trainval',
    target_types='category',
    download=True,
    transform=transform_test
)

test_dataset = datasets.OxfordIIITPet(
    root='./data',
    split='test',
    target_types='category',
    download=True,
    transform=transform_test
)

# Split into training and validation sets
train_size = int(0.8 * len(trainval_train))
val_size = len(trainval_train) - train_size

# Use the same random split in both programs
generator = torch.Generator().manual_seed(42)

indices = torch.randperm(
    len(trainval_train),
    generator=generator
).tolist()

train_indices = indices[:train_size]
val_indices = indices[train_size:]

train_dataset = Subset(trainval_train, train_indices)
val_dataset = Subset(trainval_test, val_indices)

# Create DataLoaders with a certain batch size
train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

#========================================================================================================================================0

# Function to unnormalize and show images
def imshow(img):
    img = img / 2 + 0.5  # Unnormalize
    npimg = img.numpy()
    # Important when it is a Color (RGB) Image
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()

# Get a batch of training data
dataiter = iter(train_loader)
''' next(dataiter): Fetches the next batch from the train_loader'''
images, labels = next(dataiter)  # Use the built-in next() function


# Show images
imshow(torchvision.utils.make_grid(images[:8]))  # Show the first 8 images
print('Labels:', labels[:8].numpy())  # Print the corresponding labels

#========================================================================================================================================0

''' Decide if calculations are performed by GPU or CPU '''
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Print which device is being used
print("Using device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)

# Move model to GPU (or CPU if CUDA is unavailable)
model = model.to(device)

# Cross Entropy Loss for multi-class classification
criterion = nn.CrossEntropyLoss().to(device)

# L2 Regularization using weight_decay
optimizer = optim.Adam(
    model.parameters(),
    lr=0.0005,
    weight_decay=0.0001
)
     
#========================================================================================================================================0

class EarlyStopping:
    """
    Initializes the early stopping mechanism.

    Args:
        patience (int): Number of epochs to wait for improvement.
        delta (float): Minimum change in validation loss to qualify as improvement.

    """
    def __init__(self, patience, delta):
        self.patience = patience
        self.delta = delta
        self.best_score = None  # Tracks the best loss (lower is better)
        self.early_stop = False  # Flag for early stopping
        self.counter = 0  # Counter for epochs without improvement
        self.best_loss = np.inf  # Best loss starts as infinity

    ''' special method that allows us to use the object as if it were a function. '''
    def __call__(self, val_loss, model):
        """
        Training should be stopped early based on validation loss.

        Args:
            val_loss (float): Current epoch's validation loss.
            model (torch.nn.Module): Model to save if validation loss improves.
        """
        score = -val_loss  # Loss is used as the score (lower is better, so we negate it)

        # If this is the first epoch or loss improved significantly
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score - self.delta:
            # No significant improvement (i..e, loss hasn't decreased enough)
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            # Improvement in loss
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0  # Reset the counter if loss improves

    def save_checkpoint(self, val_loss, model):
        """
        Save the model when validation loss improves.

        Args:
            val_loss (float): Current epoch's validation loss.
            model (torch.nn.Module): Model to save if validation loss improves.
        """
        if val_loss < self.best_loss:  # We save if loss decreased
            self.best_loss = val_loss
            checkpoint_name = "checkpoint.pth"
            torch.save(model.state_dict(), checkpoint_name)
            print(f'Model saved as {checkpoint_name}')

#========================================================================================================================================0

early_stopping = EarlyStopping(patience=10, delta=0.0001)


# Initialize lists to store training and validation metrics
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

# number of epochs
num_epochs = 300
start_time = time.time()
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, labels in train_loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        ''' torch.max(outputs, 1): The torch.max() function returns the maximum
        value of all elements in the tensor along a specified dimension.
         (_) is used for variables that we don't need to use   '''
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    train_loss = running_loss / len(train_loader)
    # append the list
    train_losses.append(train_loss)
    train_accuracy = 100 * correct / total
    # append the list
    train_accuracies.append(train_accuracy)

    # .eval indicates that the model is used for prediction.
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    val_loss /= len(val_loader)
    val_losses.append(val_loss)
    val_accuracy = 100 * correct / total
    val_accuracies.append(val_accuracy)
    print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.2f}%')

    early_stopping(val_loss, model)

    if early_stopping.early_stop:
      print("Early stopping")
      break

    elapsed_time = time.time() - start_time
    print(f"Time elapsed: {elapsed_time / 60:.2f} minutes")

#========================================================================================================================================0

total_time = time.time() - start_time

print("\n================================")
print(f"Total training time: {total_time / 60:.2f} minutes")
print(f"Total training time: {total_time / 3600:.2f} hours")
print("================================")


# Plot training and validation loss
plt.figure(figsize=(8,4))
plt.plot(range(1, len(val_losses)+1), train_losses, label='Training Loss')
plt.plot(range(1, len(val_losses)+1), val_losses, label='Validation Loss')
plt.grid()
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.show()

# Plot training and validation accuracy
plt.figure(figsize=(8,4))
plt.plot(range(1, len(val_losses)+1), train_accuracies, label='Training Accuracy')
plt.plot(range(1, len(val_losses)+1), val_accuracies, label='Validation Accuracy')
plt.grid()
plt.xlabel('Epochs')
plt.ylabel('Accuracy (%)')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.show()

#========================================================================================================================================0

# Testing load the model with best validation from checkpoint
model.load_state_dict(torch.load("checkpoint.pth",weights_only=True))
model.to(device)
model.eval()
test_loss = 0.0
correct = 0
total = 0
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        test_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
test_loss /= len(test_loader)
test_accuracy = 100 * correct / total

print(f'Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%')

#========================================================================================================================================0

# Get a batch of test data
dataiter = iter(test_loader)
images, labels = next(dataiter)

no_of_samples = images.size(0)

imshow(torchvision.utils.make_grid(images))

print('Ground Truth:    ',
      ' '.join(f'{labels[j].item()}' for j in range(no_of_samples)))

images = images.to(device)

model.eval()
with torch.no_grad():
    outputs = model(images)
    _, predicted = torch.max(outputs, 1)

print('Predicted:       ',
      ' '.join(f'{predicted[j].item()}' for j in range(no_of_samples)))

images = images.to(device)
outputs = model(images)
_, predicted = torch.max(outputs, 1)

print('Predicted Val:   ', ' '.join(f'{predicted[j].item()}' for j in range(no_of_samples)))


#========================================================================================================================================0
