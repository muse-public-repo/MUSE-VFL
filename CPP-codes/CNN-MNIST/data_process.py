from torchvision import datasets, transforms
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

transform = transforms.Compose([transforms.ToTensor()])
train_set = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_set = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

def split_mnist(dataset):
    left_imgs = []
    right_imgs = []
    labels = []
    for img, label in dataset:
        left = img[:, :, :14]   # shape [1, 28, 14]
        right = img[:, :, 14:]  # shape [1, 28, 14]
        left_imgs.append(left)
        right_imgs.append(right)
        labels.append(label)
    return torch.stack(left_imgs), torch.stack(right_imgs), torch.tensor(labels)

x_left_train, x_right_train, y_train = split_mnist(train_set)
x_left_test, x_right_test, y_test = split_mnist(test_set)

train_mask = (y_train % 2 == 0) | (y_train % 2 == 1)  
test_mask = (y_test % 2 == 0) | (y_test % 2 == 1)
x_left_train = x_left_train[train_mask]
x_right_train = x_right_train[train_mask]
y_train = (y_train[train_mask] % 2 == 1).float()  # 1 if odd, 0 if even
x_left_test = x_left_test[test_mask]
x_right_test = x_right_test[test_mask]
y_test = (y_test[test_mask] % 2 == 1).float()  # 1 if odd, 0 if even

train_loader = DataLoader(TensorDataset(x_left_train, x_right_train, y_train), batch_size=64, shuffle=True)
test_loader = DataLoader(TensorDataset(x_left_test, x_right_test, y_test), batch_size=64)

def save_tensor_to_csv(tensor, filename):
    N = tensor.size(0)
    flat = tensor.view(N, -1).numpy()  
    np.savetxt(filename, flat, delimiter=',', fmt='%.6f')
def save_labels_to_csv(labels, filename):
    np.savetxt(filename, labels.numpy(), delimiter=',', fmt='%d')

save_tensor_to_csv(x_left_train, "x_left_train.csv")
save_tensor_to_csv(x_right_train, "x_right_train.csv")
save_labels_to_csv(y_train, "y_train.csv")
save_tensor_to_csv(x_left_test, "x_left_test.csv")
save_tensor_to_csv(x_right_test, "x_right_test.csv")
save_labels_to_csv(y_test, "y_test.csv")
