# train.py
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import os
from sklearn.metrics import confusion_matrix
import seaborn as sns
from torch.utils.tensorboard import SummaryWriter

from config import *
from dataset import get_dataloaders
from model import VisionTransformer
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def plot_confusion_matrix(labels, preds):

    cm = confusion_matrix(labels, preds)

    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")

    os.makedirs("results", exist_ok=True)
    plt.savefig("results/confusion_matrix.png")
    plt.close()


# ---------------------------
# Plot Training Curves
# ---------------------------
def plot_training(history):

    os.makedirs("results", exist_ok=True)

    # Accuracy
    plt.figure()
    plt.plot(history["train_acc"])
    plt.plot(history["val_acc"])
    plt.legend(["Train", "Val"])
    plt.title("Accuracy")
    plt.savefig("results/accuracy_plot.png")
    plt.close()

    # Loss
    plt.figure()
    plt.plot(history["train_loss"])
    plt.plot(history["val_loss"])
    plt.legend(["Train", "Val"])
    plt.title("Loss")
    plt.savefig("results/loss_plot.png")
    plt.close()

def train():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader = get_dataloaders()

    model = VisionTransformer().to(device)

    print("Total Trainable Parameters:", count_parameters(model))

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    writer = SummaryWriter("runs/vit_mnist")

    best_val_acc = 0
    patience = 3
    patience_counter = 0

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    for epoch in range(epochs):

        model.train()
        train_loss = 0
        correct = 0
        total = 0

        print(f"\nEpoch {epoch+1}/{epochs}")

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            preds = outputs.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)
            train_loss += loss.item()

        train_loss /= len(train_loader)
        train_acc = 100. * correct / total

        val_loss, val_acc, preds, labels = evaluate(
            model, val_loader, criterion, device
        )

        print(f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Val", val_loss, epoch)
        writer.add_scalar("Accuracy/Train", train_acc, epoch)
        writer.add_scalar("Accuracy/Val", val_acc, epoch)

        # Save Best Model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0

            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), "checkpoints/best_model.pth")
            print("Best model saved!")

        else:
            patience_counter += 1

        # Early Stopping
        if patience_counter >= patience:
            print("Early stopping triggered.")
            break

    writer.close()

    # Final Confusion Matrix
    plot_confusion_matrix(labels, preds)

    # Plot training curves
    plot_training(history)

    print("Training Complete.")


if __name__ == "__main__":
    train()