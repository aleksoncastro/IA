import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import requests
import zipfile
import io
import os
import mlflow
import mlflow.pytorch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

# Fix seed for reproducibility
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class EEG_MLP(nn.Module):
    def __init__(self, dropout_prob):
        super(EEG_MLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(16, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            
            nn.Linear(32, 4)
        )

    def forward(self, x):
        return self.layers(x)

def download_data():
    url = "https://archive.ics.uci.edu/static/public/1134/beed:+bangalore+eeg+epilepsy+dataset.zip"
    print(f"Downloading dataset from {url}...")
    response = requests.get(url)
    z = zipfile.ZipFile(io.BytesIO(response.content))
    
    # Looking for the CSV file inside the zip. 
    # Usually it's in a subdirectory or named something specific.
    # Searching for files ending in .csv
    csv_file = None
    for name in z.namelist():
        if name.endswith('.csv'):
            csv_file = name
            break
    
    if csv_file:
        df = pd.read_csv(z.open(csv_file))
        return df
    else:
        # Fallback if structure is different
        # Let's try to list first if it fails
        print("CSV not found directly, checking zip contents...")
        print(z.namelist())
        raise FileNotFoundError("Could not find CSV in zip file")

def run_pipeline(config):
    set_seed(config["seed"])
    
    with mlflow.start_run(run_name=config["run_name"]):
        mlflow.log_params(config)
        
        # 1. Load Data
        df = download_data()
        X = df.drop('y', axis=1).values
        y = df['y'].values
        
        # 2. Split (70/15/15)
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=config["seed"], stratify=y)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=config["seed"], stratify=y_temp)
        
        # 3. Scale
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
        
        # 4. To Tensors
        train_ds = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
        val_ds = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
        test_ds = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))
        
        train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=config["batch_size"])
        test_loader = DataLoader(test_ds, batch_size=config["batch_size"])
        
        # 5. Model
        model = EEG_MLP(config["dropout"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        # 6. Training Loop
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_path = f"models/best_model_{config['run_name']}.pth"
        os.makedirs("models", exist_ok=True)
        
        for epoch in range(config["epochs"]):
            # Train
            model.train()
            train_loss = 0
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            
            # Validation
            model.eval()
            val_loss = 0
            correct = 0
            total = 0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    total += batch_y.size(0)
                    correct += (predicted == batch_y).sum().item()
            
            avg_val_loss = val_loss / len(val_loader)
            val_acc = correct / total
            
            mlflow.log_metric("train_loss", avg_train_loss, step=epoch)
            mlflow.log_metric("val_loss", avg_val_loss, step=epoch)
            mlflow.log_metric("val_acc", val_acc, step=epoch)
            
            scheduler.step(avg_val_loss)
            
            # Early Stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                torch.save(model.state_dict(), best_model_path)
            else:
                patience_counter += 1
                if patience_counter >= config["patience"]:
                    print(f"Early stopping at epoch {epoch}")
                    break
        
        # 7. Loading best model for evaluation
        model.load_state_dict(torch.load(best_model_path))
        model.eval()
        
        # 8. Evaluation
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                _, predicted = torch.max(outputs.data, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(batch_y.cpu().numpy())
        
        test_acc = accuracy_score(all_labels, all_preds)
        f1_m = f1_score(all_labels, all_preds, average='macro')
        f1_w = f1_score(all_labels, all_preds, average='weighted')
        
        mlflow.log_metric("test_accuracy", test_acc)
        mlflow.log_metric("f1_macro", f1_m)
        mlflow.log_metric("f1_weighted", f1_w)
        
        # 9. Log Model
        mlflow.pytorch.log_model(model, "model")
        
        print(f"Run {config['run_name']} finished. Test Accuracy: {test_acc:.4f}")
