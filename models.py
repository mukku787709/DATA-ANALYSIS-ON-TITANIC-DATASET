import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from data_loader import load_and_preprocess_data

def train_and_evaluate_models():
    """
    Train multiple machine learning models and evaluate their performance.
    """
    X_train, X_test, y_train, y_test, df = load_and_preprocess_data()

    models = {
        'Logistic Regression': LogisticRegression(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42),
        'SVM': SVC(random_state=42)
    }

    results = {}

    for name, model in models.items():
        # Train the model
        model.fit(X_train, y_train)

        # Make predictions
        y_pred = model.predict(X_test)

        # Evaluate
        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred)

        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'confusion_matrix': cm,
            'classification_report': report
        }

        print(f"\n{name} Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print("Confusion Matrix:")
        print(cm)
        print("Classification Report:")
        print(report)

        # Plot confusion matrix
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.savefig(f'confusion_matrix_{name.lower().replace(" ", "_")}.png')
        plt.show()

    # Add PyTorch Neural Network
    print("\nTraining PyTorch Neural Network...")

    class SimpleNN(nn.Module):
        def __init__(self, input_size):
            super(SimpleNN, self).__init__()
            self.fc1 = nn.Linear(input_size, 64)
            self.dropout1 = nn.Dropout(0.2)
            self.fc2 = nn.Linear(64, 32)
            self.dropout2 = nn.Dropout(0.2)
            self.fc3 = nn.Linear(32, 1)

        def forward(self, x):
            x = torch.relu(self.fc1(x))
            x = self.dropout1(x)
            x = torch.relu(self.fc2(x))
            x = self.dropout2(x)
            x = torch.sigmoid(self.fc3(x))
            return x

    # Convert data to tensors
    X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
    X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)

    # Create DataLoader
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # Initialize model, loss, and optimizer
    model = SimpleNN(X_train.shape[1])
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Train the model
    epochs = 50
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

    # Evaluate the model
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_tensor)
        nn_pred = (test_outputs > 0.5).int().flatten().numpy()
        nn_accuracy = accuracy_score(y_test, nn_pred)
        nn_cm = confusion_matrix(y_test, nn_pred)
        nn_report = classification_report(y_test, nn_pred)

    results['PyTorch Neural Network'] = {
        'model': model,
        'accuracy': nn_accuracy,
        'confusion_matrix': nn_cm,
        'classification_report': nn_report
    }

    print(f"\nPyTorch Neural Network Results:")
    print(f"Accuracy: {nn_accuracy:.4f}")
    print("Confusion Matrix:")
    print(nn_cm)
    print("Classification Report:")
    print(nn_report)

    # Plot confusion matrix for NN
    plt.figure(figsize=(6, 4))
    sns.heatmap(nn_cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix - PyTorch Neural Network')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('confusion_matrix_pytorch_neural_network.png')
    plt.show()

    return results

if __name__ == "__main__":
    results = train_and_evaluate_models()
