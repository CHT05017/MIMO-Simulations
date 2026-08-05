"""
0723 信道估计--ML-based Linear Regression和传统LS（最小二乘）方法的对比
"""

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

random_number_generator = np.random.default_rng(seed=0)

def generate_dataset(
        num_samples,
        SNR_dB,
        random_number_generator=random_number_generator
):
    """
    Y = H @ XP + N

    H.shape = (batch, NR, NT)
    Y.shape = (batch, NR, NT)
    """
    batch = num_samples
    SNR_linear = 10 ** (SNR_dB / 10)

    H = random_number_generator.standard_normal(
        size=(batch, NR, NT)
    ) + random_number_generator.standard_normal(size=(batch, NR, NT))
    H = H / np.sqrt(2)

    noise = random_number_generator.standard_normal(
        size=(batch, NR, NT)
    ) + random_number_generator.standard_normal(size=(batch, NR, NT))
    noise = noise / np.sqrt(2 * SNR_linear)

    Y = np.einsum("nrt,tk->nrk", H, XP) + noise
    return Y, H

def _complex_to_real(z):
    """
    Input:
    z.shape = (batch, NR, NT)

    Output:
    x.shape = (batch, 2 * NR * NT) ; batch * [real, imag]
    """
    z = z.reshape(z.shape[0], -1) # (batch, NR * NT)
    tmp = np.concatenate((z.real, z.imag), axis=1).astype(np.float32)
    return tmp

def _real_to_complex(x, output_shape):
    n_complex = int(np.prod(output_shape))

    real = x[:, :n_complex]
    imag = x[:, n_complex:]

    return (real + 1j * imag).reshape(x.shape[0], *output_shape)    


class LinearRegression(nn.Module):
    def __init__(self, input_dim, output_dim, use_bias=False):
        super().__init__()
        self.layers = nn.Linear(input_dim, output_dim, bias=True)

    def forward(self, x):
        return self.layers(x)

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        hidden = 512
        self.up = nn.Linear(input_dim, hidden, bias=True)
        self.act = nn.ReLU()
        self.proj = nn.Linear(hidden, output_dim, bias=True)

    def forward(self, x):
        return self.proj(self.act(self.up(x)))

from tqdm import tqdm
class trainer():
    def __init__(self, Y_train, H_train, epoch):

        self.input_dim = Y_train.shape[1]
        self.output_dim = H_train.shape[1]

        self.model = LinearRegression(
            input_dim=self.input_dim,
            output_dim=self.output_dim
        ).to("cuda")

        self.model2 = MLP(
            input_dim=self.input_dim,
            output_dim=self.output_dim
        ).to("cuda")

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.005)
        self.optimizer2 = torch.optim.Adam(self.model2.parameters(), lr=0.005)

        self.loss = lambda predict, GT: torch.mean((predict - GT) ** 2)
        self.loss2 = lambda x, y: torch.mean((y - x) ** 2 )

        self.epochs = epoch
        self.model.train()
        self.model2.train()

    def train_model(self, Y_train, H_train):
        Y_tensor = torch.from_numpy(Y_train).to("cuda")
        H_tensor = torch.from_numpy(H_train).to("cuda")

        for epoch in tqdm(range(self.epochs)):
            H_hat = self.model(x=Y_tensor)
            H_hat_2 = self.model2(x=Y_tensor)

            H_gt = H_tensor

            loss = self.loss(predict=H_hat, GT=H_gt)
            loss2 = self.loss2(x=H_hat_2, y=H_gt)

            self.optimizer.zero_grad()
            self.optimizer2.zero_grad()

            loss.backward()
            loss2.backward()

            self.optimizer.step()
            self.optimizer2.step()

            #if epoch % 50 == 0:
            #    print(f"Loss: {loss.item():.6f}")

        return self.model, self.model2
    
def test(
    model,
    model2,
    Y_test,
    H_test
):
    def NMSE(H_GT, H_predict):
        error_power = np.sum(np.abs(H_GT - H_predict) ** 2)
        channel_power = np.sum(np.abs(H_GT) ** 2)
        return error_power / channel_power
    
    model.eval()
    model2.eval()
    Y_test_real = _complex_to_real(Y_test)

    with torch.no_grad():
        Y_test_real = torch.from_numpy(Y_test_real).to("cuda")

        H_predict_real = model(Y_test_real)
        H_predict_real_2 = model2(Y_test_real)

        H_predict_real = H_predict_real.cpu().numpy()
        H_predict_real_2 = H_predict_real_2.cpu().numpy()

    H_lr = _real_to_complex(x=H_predict_real, output_shape=(NR, NT))
    H_mlp = _real_to_complex(x=H_predict_real_2, output_shape=(NR, NT))
    H_ls = np.einsum("nrk, kt->nrt", Y_test, XP.conj().T)

    N_test = 5
    nmse_lr = 0
    nmse_ls = 0
    nmse_mlp = 0
    for _ in range(N_test):
        nmse_lr += NMSE(H_GT=H_test, H_predict=H_lr)
        nmse_ls += NMSE(H_GT=H_test, H_predict=H_ls)
        nmse_mlp += NMSE(H_GT=H_test, H_predict=H_mlp)

    #func = lambda x: x / N_test
    #for item in [nmse_lr, nmse_ls, nmse_mlp]:
    #    item = func(item)
    nmse_lr /= N_test
    nmse_ls /= N_test
    nmse_mlp /= N_test

    NMSE_LR.append(nmse_lr)
    NMSE_LS.append(nmse_ls)
    NMSE_MLP.append(nmse_mlp)

    


if __name__ == "__main__":
    global NT, NR, XP
    NT, NR = 2, 2
    NMSE_LR, NMSE_LS, NMSE_MLP = [], [], []
    XP = np.array([
        [1,  1],
        [1, -1]
    ], dtype=complex) / np.sqrt(2)    

    seed = 0
    device = "cuda"

    N_train = 2000000
    N_test = 10000

    SNR_dB = np.arange(-5, 31, 5)

    for SNR in SNR_dB:

        print(f"Training on SNR={SNR}dB.")

        Y_train, H_train = generate_dataset(
            num_samples=N_train,
            SNR_dB=SNR
        )
        Y_test, H_test = generate_dataset(
            num_samples=N_test,
            SNR_dB=SNR
        )

        Y_train_real = _complex_to_real(Y_train)
        H_train_real = _complex_to_real(H_train)
        Y_test_real = _complex_to_real(Y_test)
        H_test_real = _complex_to_real(H_test)

        print(f"Data ready for SNR={SNR}dB.")

        worker = trainer(Y_train=Y_train_real, H_train=H_train_real, epoch=300)
        print("Model and Trainer ready for SNR={SNR}dB.")

        trained_model, trained_model_2 = worker.train_model(Y_train=Y_train_real, H_train=H_train_real)
        print("model finished training for SNR={SNR}dB")

        test(model=trained_model, model2=trained_model_2, Y_test=Y_test, H_test=H_test)
        print(f"model finished testing for SNR={SNR}dB")

    plt.figure()

    plt.plot(SNR_dB, NMSE_LR, marker="o", label="LR")
    plt.plot(SNR_dB, NMSE_MLP, marker="o", label="MLP")
    #plt.plot(SNR_dB, NMSE_LS, marker="o", label="LS")
    plt.xlabel("SNR [dB]")
    plt.ylabel("NMSE")
    plt.legend()
    plt.grid()
    plt.show()

# python ML_Channel_Estima.py











    






