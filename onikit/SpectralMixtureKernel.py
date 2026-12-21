# -*- coding: utf-8 -*-
"""
Created on Fri Mar 24 13:32:11 2026

@author: Issa Onishi
"""

import torch, gpytorch

# ================================
# SM + MaternカーネルによるExact GPモデル
# ================================
class SM_Matern_GP(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, num_mixtures=2):
        super().__init__(train_x, train_y, likelihood)

        d = train_x.shape[1]

        self.mean_module = gpytorch.means.ConstantMean()

        sm_kernel = gpytorch.kernels.SpectralMixtureKernel(
            num_mixtures=num_mixtures,
            ard_num_dims=d
        )

        matern_kernel = gpytorch.kernels.MaternKernel(
            nu=1.5,
            ard_num_dims=d
        )

        self.covar_module = gpytorch.kernels.ScaleKernel(
            sm_kernel + matern_kernel
        )

        # ---- 任意: より良い初期化 ----
        # データからのSM初期化（重要）
        sm_kernel.initialize_from_data(train_x, train_y)

    def forward(self, x):
        mean = self.mean_module(x)
        covar = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, covar)


# ================================
# 学習関数
# ================================
def train_gpytorch_sm_matern(x_np, y_np, num_mixtures=2, training_iter=300):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_x = torch.tensor(x_np, dtype=torch.float32).to(device)
    train_y = torch.tensor(y_np, dtype=torch.float32).to(device)

    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(device)
    model = SM_Matern_GP(train_x, train_y, likelihood, num_mixtures).to(device)

    model.train()
    likelihood.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    loss_at_check = None  # early stopping判定用に20iterごとに記録するloss値

    for i in range(training_iter):
        optimizer.zero_grad()

        output = model(train_x)
        loss = -mll(output, train_y)

        loss.backward()
        optimizer.step()

        if i % 20 == 0:
            print(f"Iter {i} | Loss {loss.item():.4f}")

            # Early stopping: iter 100以降、直近20iterに対する相対改善を
            # チェックする。|delta| < 0.5% なら打ち切り。
            if i >= 100:
                current_loss = loss.item()
                if loss_at_check is not None:
                    rel_change = abs(current_loss - loss_at_check) / abs(loss_at_check)
                    if rel_change < 0.005:
                        print(f"[Early Stop] iter {i} | "
                              f"rel_change={rel_change:.4f} < 0.005")
                        break
                loss_at_check = current_loss
            else:
                # iter 100より前: 参照lossを更新するだけ
                loss_at_check = loss.item()

    return model, likelihood


# ================================
# 予測
# ================================
def predict_gpytorch(model, likelihood, x_np):
    model.eval()
    likelihood.eval()

    device = next(model.parameters()).device
    x = torch.tensor(x_np, dtype=torch.float32).to(device)

    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        preds = likelihood(model(x))

    return preds.mean.cpu().numpy(), preds.variance.cpu().numpy()