import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime
from EEGNet import EEGNet
from DeepConvNet import DeepConvNet
from BrainNet import BrainNetEmbedding

from Utils import splite_data_by_direction
import numpy as np
from sklearn.metrics import roc_curve
import os

def compute_multiclass_eer(y_true, y_score):
    num_class = y_score.shape[1]
    eers = []

    for i in range(num_class):
        y_true_binary = (y_true == i).astype(int)  # 当前类别为正，其余为负
        scores = y_score[:, i]
        fpr, tpr, thresholds = roc_curve(y_true_binary, scores)
        fnr = 1 - tpr
        eer_idx = np.nanargmin(np.abs(fnr - fpr))
        eers.append(fpr[eer_idx])

    return np.mean(eers)

def train(model, train_loader, optimizer, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for data, label in train_loader:
        data, label = data.to(device), label.to(device)
        optimizer.zero_grad()
        out = model(data)
        loss = F.cross_entropy(out, label)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = out.argmax(dim=1)
        correct += (pred == label).sum().item()
        total += label.size(0)

    return total_loss / len(train_loader), correct / total



def test(model, test_loader, device):
    model.eval()
    correct, total, length = 0, 0, len(test_loader.dataset)
    y_true, y_pred = torch.zeros(length, dtype=torch.long), torch.zeros(length, num_class)
    with torch.no_grad():
        start = 0
        for data, label in test_loader:
            data, label = data.to(device), label.to(device)
            out = model(data)
            pred_softmax = torch.nn.functional.softmax(out, dim=1)
            pred = pred_softmax.argmax(dim=1)

            end = start + data.size(0)
            y_true[start:end] = label
            y_pred[start:end] = pred_softmax.cpu()

            correct += (pred == label).sum().item()
            total += label.size(0)
            start = end
        acc = correct / total
        eer = compute_multiclass_eer(y_true.numpy(), y_pred.numpy())
    return acc, eer



if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_channel, T, num_class = 62, 500, 54
    batch_size = 64
    epochs = 200


    all_states = [0, 1, 2, 3]
    for leave_out_state in all_states:
        print(f"Leave out state: {leave_out_state}")

        train_states = [s for s in all_states if s != leave_out_state]
        test_states = [leave_out_state]

        train_data, train_label = splite_data_by_direction("E:/CMR/OPENBMI/2s/train.pt", train_states)
        test_data, test_label = splite_data_by_direction("E:/CMR/OPENBMI/2s/test.pt", test_states)
        print(train_data.shape,test_data.shape)

        train_loader = DataLoader(TensorDataset(train_data, train_label), batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(TensorDataset(test_data, test_label), batch_size=batch_size, shuffle=True)

        # model = EEGNet(T=T, num_class=num_class, num_channel=num_channel).to(device)
        # model = BrainNetEmbedding('elu', num_channel, num_class, T).to(device)
        model = BrainNetEmbedding(num_channel, num_class, T).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
        best_acc = 0.0

        model_name = model.__class__.__name__

        save_dir = os.path.join("./SavedModels", model_name)
        os.makedirs(save_dir, exist_ok=True)

        log_file = f"./Logs/{model_name}.txt"
        with open(log_file, "a") as f:
            f.write(f"Experiment Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Method: {model_name}\n")
            f.write(f"Leave: {leave_out_state}\n")
            f.write("Description: \n")
            f.write("-----------------------------------\n")

        # 训练
        for epoch in range(epochs):
            train_loss, train_acc = train(model, train_loader, optimizer, device)
            if(epoch % 5== 0):
                test_acc, eer = test(model, test_loader, device)
                if test_acc > best_acc:
                    best_acc = test_acc
                    if(best_acc>0.40):
                        now = datetime.now().strftime("%Y%m%d_%H%M%S")
                        file_name = f"best{best_acc:.4f}_eer{eer:.4f}_leave{leave_out_state}_{now}.pth"
                        file_path = os.path.join(save_dir, file_name)
                        torch.save(model.state_dict(), file_path)
                log_str = (f"Epoch {epoch + 1} | "f"Loss: {train_loss:.4f} | "f"Train Acc: {train_acc:.4f} | "f"Test Acc: {test_acc:.4f} | "f"Best Acc: {best_acc:.4f} | "f"EER: {eer:.4f})")

                # 控制台输出
                print(log_str)
                # 写入日志文件
                with open(log_file, "a") as f:
                    f.write(log_str + "\n")
