
# MUSE-VFL: Multi-party Unified System for Private and Communication Efficient Backpropagation in Vertical Federated Learning
This repository contains the code for the experiments presented in [Paper](https://eprint.iacr.org/2025/1451). Detailed explanations and results can be found therein.


The four subfolders for CPP-codes and HE-codes in this repository correspond to the four ML tasks over plaintext and ciphertext described in the experiments section of the paper: MNIST, Avazu, Credit, and BAF.

## 🚩Dependency

1. Install [EMP framwork](https://github.com/emp-toolkit/emp-sh2pc)

```bash
  wget https://raw.githubusercontent.com/emp-toolkit/emp-readme/master/scripts/install.py
  python install.py --deps --tool --ot --sh2pc
```

2. Install Intel Homomorphic Encryption (HE) Acceleration Library [HEXL](https://github.com/intel/hexl)

```bash
git clone git@github.com:IntelLabs/hexl.git
```

3. Install openssl Library 
```bash
# Ubutnu
sudo apt update
sudo apt install libssl-dev
```

4. Install Eigen
```bash
# Ubutnu
sudo apt update
sudo apt install libeigen3-dev
```

## 🚩Build & Run
Taking the ML task on the MNIST dataset as an example, the instructions below demonstrate how to build and run the code.
### 1️⃣ CPP codes
```bash
cd CPP-codes/CNN-MNIST
make clean
make
./main
```

### 2️⃣ MPC codes & HE codes

```bash
#build
cd HE-codes/CNN-MNIST
make clean && make
```

open terminal
```bash
# run
cd HE-codes/CNN-MNIST
./alice 1
```
open another terminal
```bash
# run
cd HE-codes/CNN-MNIST
./bob 2
```
## Datasets
Before running the code, please download the corresponding data, including the CSV files for training and testing, from the links provided below, and place them in the corresponding subfolders.
- [MNIST Dataset](https://drive.google.com/drive/folders/14SmtR-nINiMTVY7mhO3pXTu1Njtg1z2w?usp=drive_link) 
- [Avazu Dataset](https://drive.google.com/drive/folders/1DgObgU00Kh9l-j8XmxBkyA8-sRHKW1sl?usp=drive_link) 
- [BAF Dataset](https://drive.google.com/drive/folders/14KHAyLmm8znRNjUN83RdQ8lccWrQYGvn?usp=drive_link) 
- [Credit Dataset](https://drive.google.com/drive/folders/1zP7jdJx0rpUtVmVTB_4N5XUmf6HatkwY?usp=drive_link) 

# Citation
Please cite this paper as:
```
@misc{cryptoeprint:2025/1451,
      author = {Ivan Tjuawinata and Yann Fraboni and Ziyao Liu and Jun Zhao and Pu Duan and Kwok-Yan Lam},
      title = {{MUSE}-{VFL}: Multi-party Unified System for Private and Communication Efficient Backpropagation in Vertical Federated Learning},
      howpublished = {Cryptology {ePrint} Archive, Paper 2025/1451},
      year = {2025},
      url = {https://eprint.iacr.org/2025/1451}
}
```