# -*- coding: utf-8 -*-
"""
Created on Tue Oct 13 17:28:01 2026

@author: Issa Onishi
"""

import copy
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NETWORK_PATTERNS = {
    1: (),
    2: (64,),
    3: (64, 32),
    4: (64, 32, 16),
}

LOGVAR_MIN, LOGVAR_MAX = -5.0, 5.0   # 参考コードと同じ z_log_var のクリップ範囲

# 隠れ層の活性化関数（activation 引数。既定 "relu" は以前の版と同じ）
ACTIVATIONS = {
    "relu":       nn.ReLU,
    "leaky_relu": lambda: nn.LeakyReLU(0.2),
    "elu":        nn.ELU,
    "tanh":       nn.Tanh,
    "silu":       nn.SiLU,
}


def _act(name):
    if name not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {list(ACTIVATIONS)}: {name}")
    return ACTIVATIONS[name]()


def _check_hidden(hidden):
    """隠れ層のユニット数のタプルにする（正の整数のみ）。"""
    hidden = tuple(int(h) for h in hidden)
    if any(h < 1 for h in hidden):
        raise ValueError(f"hidden のユニット数は 1 以上にしてください: {hidden}")
    return hidden


def max_latent_dim(network_pattern, input_dim, hidden=None):
    """latent_dim の上限（直前の Dense 層の次元数より小さい最大の整数）。
    hidden（隠れ層のユニット数のタプル）を渡したときは network_pattern を使わない。"""
    if hidden is None:
        if network_pattern not in NETWORK_PATTERNS:
            raise ValueError("network_pattern must be 1, 2, 3 or 4")
        hidden = NETWORK_PATTERNS[network_pattern]
    hidden = _check_hidden(hidden)
    prev = hidden[-1] if hidden else int(input_dim)
    return prev - 1


def _mlp(dims, activation="relu"):
    """dims = [d0, d1, ..., dk]: 各区間に Linear、最後以外に活性化関数（既定 ReLU）。"""
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(_act(activation))
    return nn.Sequential(*layers)


class _Encoder(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden, out_negative_slope=0.2, activation="relu"):
        super().__init__()
        dims = [input_dim] + list(hidden)
        layers = []
        for i in range(len(hidden)):
            layers += [nn.Linear(dims[i], dims[i + 1]), _act(activation)]
        self.body = nn.Sequential(*layers)   # hidden が空なら恒等写像
        last = hidden[-1] if hidden else input_dim
        self.z_mean = nn.Linear(last, latent_dim)
        self.z_log_var = nn.Linear(last, latent_dim)
        self.out_act = nn.LeakyReLU(out_negative_slope)   # 出力層の活性化（非線形）

    def forward(self, x):
        h = self.body(x)
        mu = self.out_act(self.z_mean(h))
        lv = torch.clamp(self.out_act(self.z_log_var(h)), LOGVAR_MIN, LOGVAR_MAX)
        return mu, lv


class _Decoder(nn.Module):
    def __init__(self, input_dim, latent_dim, decoder_hidden, out_negative_slope=0.2, activation="relu"):
        super().__init__()
        dims = [latent_dim] + list(decoder_hidden) + [input_dim]
        # 隠れ層は activation（既定 ReLU）、出力層は LeakyReLU（非線形）
        self.net = nn.Sequential(_mlp(dims, activation), nn.LeakyReLU(out_negative_slope))

    def forward(self, z):
        return self.net(z)

    def raw(self, z):
        """出力層の LeakyReLU を通す前の値（ダミー変数のロジットに使う）。"""
        return self.net[0](z)


class YVAE:
    """
    Y 回帰器付き VAE。

    Parameters
    ----------
    input_dim : int
    latent_dim : int
        潜在変数の次元数。max_latent_dim(network_pattern, input_dim) 以下。
    network_pattern : int
        1, 2, 3, 4（上記 [3]）。hidden を渡したときは使わない。
    hidden : tuple of int or None
        エンコーダの隠れ層のユニット数（入力側から順に。例: (64, 32, 16)。空のタプルなら隠れ層なし）。
        None なら network_pattern の NETWORK_PATTERNS を使う。
    decoder_hidden : tuple of int or None
        デコーダの隠れ層のユニット数（z 側から順に。例: (8, 64)。空のタプルなら隠れ層なし）。
        None ならエンコーダの逆順（対称なネットワーク）。
    alpha : float
        再構成誤差の重み（アニーリングしない。既定 1.0）。
    beta : float
        KL 項の重み（アニーリング後の値）。
    lambda_y : float or sequence of float
        y 損失の重み（アニーリング後の値）。y_dim >= 2 のときは y ごとの重みのリスト
        （長さ y_dim）も渡せる（float なら全ての y で同じ重み）。
        y 損失 = Σ_j lambda_y[j] × (y_j の二乗誤差の平均)。
    epochs : int
        最大エポック数（既定 200）。
    batch_size : int
    lr : float
        Adam の学習率（参考コードの既定値 1e-4）。
    lr_factor : float or sequence of float
        学習率の減衰率。減衰のたびに、学習率に lr_factor を掛ける（既定 0.5）。
        リスト（例: [0.5, 0.2]）を渡すと、減衰のたびに順に使い、最後まで使ったら最初に戻る
        （[0.5, 0.2] なら 1e-3 → 5e-4 → 1e-4 → 5e-5 → 1e-5 …。2026-11-01 追加）。
    lr_patience : int
        損失（早期停止の判定に使う値）が lr_patience エポック連続で改善しなかったら、
        学習率を減衰する。anneal_end エポック以降のみ。early stopping の patience より
        小さくしておくこと（そうしないと、減衰の前に学習が止まる）。
    lr_min : float
        学習率の下限。
    anneal_start, anneal_end : int
        beta・lambda_y を 0 から指定値まで線形に増やす区間（1 始まりのエポック）。
    patience : int
        早期停止の待ちエポック数。
    min_delta : float
        改善とみなす最小の損失の減少量。
    val_split : float
        早期停止判定用に取り分ける割合。0 なら取り分けず、学習データの損失で判定。
    random_state : int
        重みの初期化・データの並び替え・サンプリングの乱数の種。
        グローバルな乱数状態は変更しない。
    device : str
    out_negative_slope : float
        エンコーダ出力（z_mean・z_log_var）とデコーダ出力に付ける LeakyReLU の
        負側の傾き。
    y_dim : int
        回帰器が予測する y の数（既定 1 = 以前の版と同じ）。2 なら、同じ z から 2 つの y を
        線形回帰器（出力 2）で予測する。fit の y は (n, y_dim) の配列。
    activation : str
        エンコーダ・デコーダの隠れ層の活性化関数（"relu", "leaky_relu", "elu", "tanh", "silu"。
        既定 "relu" = 以前の版と同じ）。出力層の LeakyReLU は変えない。
    x_types : dict or None（Research7。2026-11-10 追加）
        X の列の種類（列の位置）。{"cont": [...], "softmax": [[...], ...], "sigmoid": [...]}（onikit/XTypes.py）。
        None（既定）なら全ての列を連続変数として扱う（以前の版と同じ）。
        cont    : デコーダの出力は以前と同じ（LeakyReLU）、再構成の損失は二乗誤差
        softmax : 「どれか 1 つだけが 1」のダミー変数のグループ。グループごとのソフトマックス、損失は交差エントロピー
        sigmoid : それ以外のダミー変数。シグモイド、損失は BCE
        ダミー変数の列は 0/1 のまま入力する（標準化しない）。
        再構成の損失 = 変数 1 個あたりの平均（連続 1 列 = 1、ソフトマックスの 1 グループ = 1、シグモイド 1 列 = 1）。
        decode / reconstruct は、ダミー変数の列に確率（ソフトマックス・シグモイドの値）を返す
        （0/1 にするときは decode_binary / reconstruct(binarize=True)）。
    """

    def __init__(self, input_dim, latent_dim=8, network_pattern=1, alpha=1.0, beta=1.0,
                 lambda_y=5.0, epochs=200, batch_size=16, lr=1e-4,
                 anneal_start=1, anneal_end=100, patience=20, min_delta=0.0,
                 val_split=0.1, random_state=42, device="cpu",
                 out_negative_slope=0.2, lr_factor=0.5, lr_patience=5, lr_min=1e-6,
                 hidden=None, decoder_hidden=None, y_dim=1, activation="relu", x_types=None):
        if hidden is None:
            if network_pattern not in NETWORK_PATTERNS:
                raise ValueError("network_pattern must be 1, 2, 3 or 4")
            hidden = NETWORK_PATTERNS[network_pattern]
        else:
            network_pattern = None
        hidden = _check_hidden(hidden)
        decoder_hidden = (tuple(reversed(hidden)) if decoder_hidden is None
                          else _check_hidden(decoder_hidden))
        upper = max_latent_dim(network_pattern, input_dim, hidden=hidden)
        if not (1 <= latent_dim <= upper):
            raise ValueError(
                f"latent_dim={latent_dim} は範囲外です。hidden={hidden}、"
                f"input_dim={input_dim} では 1 以上 {upper} 以下にしてください"
                f"（直前の Dense 層の次元数より小さい）。")
        if not (0.0 <= val_split < 1.0):
            raise ValueError("val_split must be in [0, 1)")

        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.network_pattern = None if network_pattern is None else int(network_pattern)
        self.hidden = hidden
        self.decoder_hidden = decoder_hidden
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.y_dim = int(y_dim)
        if self.y_dim < 1:
            raise ValueError("y_dim must be >= 1")
        lam = np.atleast_1d(np.asarray(lambda_y, dtype=float))
        if lam.size == 1:
            lam = np.repeat(lam, self.y_dim)
        if lam.size != self.y_dim:
            raise ValueError(f"lambda_y の長さ ({lam.size}) が y_dim ({self.y_dim}) と一致しません")
        self.lambda_ys = lam                                   # y ごとの重み
        self.lambda_y = float(lam[0]) if self.y_dim == 1 else [float(v) for v in lam]
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {list(ACTIVATIONS)}: {activation}")
        self.activation = activation
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.anneal_start = int(anneal_start)
        self.anneal_end = int(anneal_end)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.val_split = float(val_split)
        self.random_state = int(random_state)
        self.device = torch.device(device)
        self.out_negative_slope = float(out_negative_slope)
        factors = np.atleast_1d(np.asarray(lr_factor, dtype=float))
        if factors.size == 0:
            raise ValueError("lr_factor is empty")
        self.lr_factors = [float(v) for v in factors]
        self.lr_factor = self.lr_factors[0] if len(self.lr_factors) == 1 else list(self.lr_factors)
        self.lr_patience = int(lr_patience)
        self.lr_min = float(lr_min)
        if not all(0.0 < v < 1.0 for v in self.lr_factors):
            raise ValueError("lr_factor must be in (0, 1)")
        if self.lr_patience >= self.patience:
            warnings.warn("lr_patience >= patience のため、学習率が減衰する前に早期停止します。",
                          RuntimeWarning, stacklevel=2)

        # グローバルな乱数状態を変えずに、重みを random_state で初期化する
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.random_state)
            self.encoder = _Encoder(self.input_dim, self.latent_dim, hidden,
                                    self.out_negative_slope, activation).to(self.device)
            self.decoder = _Decoder(self.input_dim, self.latent_dim, decoder_hidden,
                                    self.out_negative_slope, activation).to(self.device)
            self.regressor = nn.Linear(self.latent_dim, self.y_dim).to(self.device)   # 線形回帰器
        self._lam_t = torch.as_tensor(self.lambda_ys, dtype=torch.float32).to(self.device)
        self._set_x_types(x_types)

        self.history_ = None
        self.best_epoch_ = None
        self.stopped_epoch_ = None
        self.n_train_ = None
        self.n_val_ = None
        self.is_fitted_ = False

    # ------------------------------------------------------------------
    def _set_x_types(self, x_types):
        """x_types（列の位置）を確かめて保存する。全ての列がちょうど 1 回ずつ現れること。"""
        if x_types is None:
            self.x_types = None
            return
        cont = [int(i) for i in x_types.get("cont", [])]
        soft = [[int(i) for i in g] for g in x_types.get("softmax", [])]
        sig = [int(i) for i in x_types.get("sigmoid", [])]
        allpos = cont + [i for g in soft for i in g] + sig
        if sorted(allpos) != list(range(self.input_dim)):
            raise ValueError("x_types の列の位置が 0..input_dim-1 をちょうど 1 回ずつ含んでいません")
        if any(len(g) < 2 for g in soft):
            raise ValueError("ソフトマックスのグループは 2 列以上にしてください")
        self.x_types = {"cont": cont, "softmax": soft, "sigmoid": sig}
        dev = self.device
        self._cont_t = torch.as_tensor(cont, dtype=torch.long).to(dev)
        self._soft_t = [torch.as_tensor(g, dtype=torch.long).to(dev) for g in soft]
        self._sig_t = torch.as_tensor(sig, dtype=torch.long).to(dev)
        self._n_vars = len(cont) + len(soft) + len(sig)     # 再構成の損失を平均する「変数」の数

    def _decode_full(self, z):
        """デコーダの出力（入力と同じ列の並び）。ダミー変数の列は確率。x_types=None なら以前と同じ。"""
        if self.x_types is None:
            return self.decoder(z)
        raw = self.decoder.raw(z)
        out = torch.empty_like(raw)
        if len(self.x_types["cont"]):
            out[:, self._cont_t] = F.leaky_relu(raw[:, self._cont_t], self.out_negative_slope)
        for g in self._soft_t:
            out[:, g] = torch.softmax(raw[:, g], dim=1)
        if len(self.x_types["sigmoid"]):
            out[:, self._sig_t] = torch.sigmoid(raw[:, self._sig_t])
        return out

    def _recon_loss(self, x, z):
        """再構成の損失。x_types=None なら全要素の二乗誤差の平均（以前の版と同じ）。
        x_types があれば、変数 1 個あたりの平均（連続: 二乗誤差、ソフトマックスのグループ: 交差エントロピー、シグモイド: BCE）。"""
        if self.x_types is None:
            return (x - self.decoder(z)).pow(2).mean()
        raw = self.decoder.raw(z)
        total = raw.new_zeros(())
        if len(self.x_types["cont"]):
            xc = F.leaky_relu(raw[:, self._cont_t], self.out_negative_slope)
            total = total + (x[:, self._cont_t] - xc).pow(2).mean(dim=0).sum()
        for g in self._soft_t:
            total = total - (x[:, g] * torch.log_softmax(raw[:, g], dim=1)).sum(dim=1).mean()
        if len(self.x_types["sigmoid"]):
            total = total + F.binary_cross_entropy_with_logits(
                raw[:, self._sig_t], x[:, self._sig_t], reduction="none").mean(dim=0).sum()
        return total / self._n_vars

    def _modules(self):
        return nn.ModuleList([self.encoder, self.decoder, self.regressor])

    def _anneal_factor(self, epoch):
        """epoch は 1 始まり。"""
        if self.anneal_end <= self.anneal_start:
            return 1.0
        f = (epoch - self.anneal_start) / (self.anneal_end - self.anneal_start)
        return float(min(1.0, max(0.0, f)))

    @staticmethod
    def _kl(mu, lv):
        kl_per_dim = -0.5 * (1.0 + lv - mu.pow(2) - lv.exp())
        return kl_per_dim.sum(dim=1).mean()

    def _losses(self, x, y, sample, generator=None):
        """3つの損失（recon, kl, y）を返す。sample=False のとき z = mu（サンプリングなし）。
        y は y ごとの二乗誤差の平均（長さ y_dim のテンソル。y_dim=1 では以前の版と同じ値）。"""
        mu, lv = self.encoder(x)
        if sample:
            eps = torch.randn(mu.shape, generator=generator, dtype=mu.dtype).to(mu.device)
            z = mu + torch.exp(0.5 * lv) * eps
        else:
            z = mu
        y_pred = self.regressor(mu)                      # 回帰器の入力は mu（n × y_dim）
        recon = self._recon_loss(x, z)
        kl = self._kl(mu, lv)
        y_loss = (y - y_pred).pow(2).mean(dim=0)         # y ごとの MSE
        return recon, kl, y_loss

    def _weighted_y(self, y_loss, factor=1.0):
        """Σ_j (lambda_y[j] × factor) × MSE_j。y_dim=1 では以前の版と同じ計算（lambda_y × factor を先に掛ける）。"""
        if self.y_dim == 1:
            return (self.lambda_y * factor) * y_loss[0]
        return ((self._lam_t * factor) * y_loss).sum()

    # ------------------------------------------------------------------
    def fit(self, x, y, verbose=0):
        x_np = np.asarray(x, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float32).reshape(len(x_np), -1)
        if y_np.shape[1] != self.y_dim:
            raise ValueError(f"y must have {self.y_dim} column(s), got {y_np.shape}")
        if x_np.ndim != 2 or x_np.shape[1] != self.input_dim:
            raise ValueError(f"x must be 2D with {self.input_dim} columns, got {x_np.shape}")
        if len(y_np) != len(x_np):
            raise ValueError("x and y have different numbers of rows")
        if not (np.isfinite(x_np).all() and np.isfinite(y_np).all()):
            raise ValueError("NaN or inf detected in x or y")

        n = len(x_np)
        gen = torch.Generator().manual_seed(self.random_state)

        # 早期停止判定用の取り分け（学習には使わない）
        if self.val_split > 0.0:
            n_val = int(round(n * self.val_split))
            n_val = max(2, n_val)
            if n_val >= n - 1:
                raise ValueError(f"サンプル数 {n} に対して val_split={self.val_split} が大きすぎます。")
            perm = torch.randperm(n, generator=gen).numpy()
            val_idx, tr_idx = perm[:n_val], perm[n_val:]
        else:
            tr_idx, val_idx = np.arange(n), None

        X_tr = torch.as_tensor(x_np[tr_idx]).to(self.device)
        Y_tr = torch.as_tensor(y_np[tr_idx]).to(self.device)
        if val_idx is not None:
            X_mon = torch.as_tensor(x_np[val_idx]).to(self.device)
            Y_mon = torch.as_tensor(y_np[val_idx]).to(self.device)
        else:
            X_mon, Y_mon = X_tr, Y_tr
        self.n_train_ = len(tr_idx)
        self.n_val_ = 0 if val_idx is None else len(val_idx)

        modules = self._modules()
        optimizer = torch.optim.Adam(modules.parameters(), lr=self.lr)
        n_tr = len(tr_idx)
        bs = min(self.batch_size, n_tr)

        history = {k: [] for k in ["epoch", "loss", "recon", "kl", "y", "factor", "monitor", "lr"]}
        best_loss, best_state, best_epoch, wait = np.inf, None, None, 0
        lr_wait = 0
        n_decay = 0
        current_lr = self.lr
        stopped_epoch = self.epochs

        for epoch in range(1, self.epochs + 1):
            f = self._anneal_factor(epoch)
            beta_t = self.beta * f

            modules.train()
            order = torch.randperm(n_tr, generator=gen)
            sums = np.zeros(4)
            for s in range(0, n_tr, bs):
                idx = order[s:s + bs]
                xb, yb = X_tr[idx], Y_tr[idx]
                recon, kl, y_loss = self._losses(xb, yb, sample=True, generator=gen)
                loss = self.alpha * recon + beta_t * kl + self._weighted_y(y_loss, f)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                w = len(idx)
                sums += w * np.array([loss.item(), recon.item(), kl.item(), y_loss.sum().item()])
            sums /= n_tr

            # 判定用の損失（指定値の alpha・beta・lambda_y、z = mu）
            modules.eval()
            with torch.no_grad():
                r, k, yl = self._losses(X_mon, Y_mon, sample=False)
                monitor = (self.alpha * r + self.beta * k + self._weighted_y(yl)).item()

            for key, val in zip(["epoch", "loss", "recon", "kl", "y", "factor", "monitor", "lr"],
                                [epoch, *sums, f, monitor, current_lr]):
                history[key].append(val)

            if verbose and (epoch == 1 or epoch % verbose == 0):
                print(f"Epoch {epoch:3d}/{self.epochs} | loss={sums[0]:.4f} recon={sums[1]:.4f} "
                      f"kl={sums[2]:.4f} y={sums[3]:.4f} | f={f:.2f} monitor={monitor:.4f} "
                      f"lr={current_lr:.2e}")

            # 早期停止・学習率の減衰は anneal_end 以降のみ
            if epoch >= self.anneal_end:
                if monitor < best_loss - self.min_delta:
                    best_loss, best_epoch, wait, lr_wait = monitor, epoch, 0, 0
                    best_state = copy.deepcopy(modules.state_dict())
                else:
                    wait += 1
                    lr_wait += 1
                    # 学習率の減衰（lr_patience エポック連続で改善しなければ lr_factor 倍。
                    # lr_factor がリストなら、減衰のたびに順に使う）
                    if lr_wait >= self.lr_patience and current_lr > self.lr_min:
                        factor = self.lr_factors[n_decay % len(self.lr_factors)]
                        current_lr = max(current_lr * factor, self.lr_min)
                        n_decay += 1
                        for g in optimizer.param_groups:
                            g["lr"] = current_lr
                        lr_wait = 0
                        if verbose:
                            print(f"  [LR reduced] epoch {epoch} -> {current_lr:.2e}")
                    if wait >= self.patience:
                        stopped_epoch = epoch
                        if verbose:
                            print(f"[Early stopping] epoch {epoch} (best epoch {best_epoch})")
                        break

        if best_state is not None:
            modules.load_state_dict(best_state)
        else:
            warnings.warn("epochs < anneal_end のため、早期停止の判定を行っていません"
                          "（最終エポックの重みを使います）。", RuntimeWarning, stacklevel=2)
        modules.eval()

        self.history_ = history
        self.best_epoch_ = best_epoch
        self.stopped_epoch_ = stopped_epoch
        self.is_fitted_ = True
        return self

    # ------------------------------------------------------------------
    def _check_x(self, x):
        if not self.is_fitted_:
            raise RuntimeError("fit() を先に呼んでください。")
        x_np = np.asarray(x, dtype=np.float32)
        if x_np.ndim != 2 or x_np.shape[1] != self.input_dim:
            raise ValueError(f"x must be 2D with {self.input_dim} columns, got {x_np.shape}")
        if not np.isfinite(x_np).all():
            raise ValueError("NaN or inf detected in x")
        return torch.as_tensor(x_np).to(self.device)

    def encode(self, x):
        """潜在変数の平均 mu（サンプリングなし）を返す。下流のモデルに渡す特徴量。"""
        xt = self._check_x(x)
        with torch.no_grad():
            mu, _ = self.encoder(xt)
        return mu.cpu().numpy().astype(float)

    transform = encode

    def encode_logvar(self, x):
        """潜在変数の log 分散を返す。"""
        xt = self._check_x(x)
        with torch.no_grad():
            _, lv = self.encoder(xt)
        return lv.cpu().numpy().astype(float)

    def decode(self, z):
        """z からの再構成（学習に使ったスケール）。x_types があれば、ダミー変数の列は確率。"""
        if not self.is_fitted_:
            raise RuntimeError("fit() を先に呼んでください。")
        zt = torch.as_tensor(np.asarray(z, dtype=np.float32)).to(self.device)
        with torch.no_grad():
            return self._decode_full(zt).cpu().numpy().astype(float)

    def decode_binary(self, z):
        """decode と同じだが、ダミー変数の列を 0/1 にする（ソフトマックスのグループは確率が最大の列を 1、
        シグモイドの列は 0.5 以上を 1）。x_types=None なら decode と同じ。"""
        out = self.decode(z)
        if self.x_types is None:
            return out
        for g in self.x_types["softmax"]:
            k = np.argmax(out[:, g], axis=1)
            out[:, g] = 0.0
            out[np.arange(len(out)), np.asarray(g)[k]] = 1.0
        if self.x_types["sigmoid"]:
            s = self.x_types["sigmoid"]
            out[:, s] = (out[:, s] >= 0.5).astype(float)
        return out

    def predict_y(self, x):
        """線形回帰器による y の予測（mu を入力）。学習に使ったスケールの y が返る
        （y_dim=1 なら長さ n、y_dim>=2 なら n × y_dim）。"""
        xt = self._check_x(x)
        with torch.no_grad():
            mu, _ = self.encoder(xt)
            out = self.regressor(mu).cpu().numpy().astype(float)
        return out[:, 0] if self.y_dim == 1 else out

    def reconstruct(self, x, binarize=False):
        """z = mu からの再構成。binarize=True ならダミー変数の列を 0/1 にする（decode_binary）。"""
        mu = self.encode(x)
        return self.decode_binary(mu) if binarize else self.decode(mu)

    def recon_mse(self, x):
        """再構成した X 全体の MSE（学習に使ったスケール。全ての要素の二乗誤差の平均）。
        ダミー変数の列は、出力の確率と 0/1 の差（Research7。2026-11-10 の決定）。"""
        x_np = np.asarray(x, dtype=float)
        return float(np.mean((x_np - self.reconstruct(x_np)) ** 2))

