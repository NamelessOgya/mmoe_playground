# Synthetic Dataset Generation

Two-Tower（User Tower / Item Tower）構成のマルチタスク学習モデル（MMoE〜HoME の 9 世代）を統一的に検証するための、合成学習データセットの作成仕様です。

## 設計方針

1. **タスク間相関と正例率の独立制御**
   - 潜在スコア空間でタスク間相関行列 $\Sigma$ を制御し、二値化ステップでタスクごとの正例率 $r_k$ を独立に校正します。
2. **全 9 モデルを同一データで検証可能にする**
   - 真の潜在ベクトルはデータ生成器の内部（隠れ真値）に閉じ込め、モデルには主に **離散 ID（`user_id`, `item_id`, `topic_id`）** を入力として渡します。
   - これにより、隠れ層（MMoE / SNR / YouTube / PLE / DSelect-k / AdaTT / HoME）だけでなく、**Embedding 層の勾配衝突を扱う STEM** や **Tag 埋め込みを使う MVKE** も同じ土俵で比較できます。

---

## モデルの入力と出力（観測データ）

| 種別 | カラム例 | 説明 |
| :--- | :--- | :--- |
| **User 特徴** | `user_id` | ユーザー ID（Embedding Table で学習） |
| **Item 特徴** | `item_id`, `topic_id` | アイテム ID とトピック／タグ ID（MVKE や入力依存ゲートの検証に利用） |
| **補助特徴（任意）** | `u_dense`, `i_dense` | 必要に応じた少数の連続特徴（潜在因子の一部をノイズ混入・直交回転して投影） |
| **タスクラベル** | `y_1, ..., y_T` | $T$ 個の二値ラベル（$y_k \in \{0, 1\}$） |

---

## データ生成手順

### Step 1: 隠れ潜在ベクトルの生成
ユーザー数 $N_U$、アイテム数 $N_I$、トピック数 $K$ を設定します。
- 各アイテム $i$ にトピック $c_i \in \{1, \dots, K\}$ を割り当てます。
- 各ユーザー $u$ と各アイテム $i$ に対し、タスク基底数 $T$ に対応する独立な隠れ潜在ベクトルを標準正規分布から生成します：
  $$\mathbf{u}_{u,k} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d), \qquad \mathbf{v}_{i,k} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d) \qquad (k = 1, \dots, T)$$

### Step 2: 基礎マッチ度スコアの計算と標準化
サンプリングしたペア $(u, i)$ ごとに、各基底 $k$ の基礎スコアを計算します。
単純な線形内積のみだとゲートが入力依存で役割分割する動機が弱くなるため、MMoE 原論文にならった非線形変換（$\sin$ 項）や、トピック $c_i$ 依存の重み付け $\phi_{c_i}$ を加えます：
$$\tilde{s}_k(u, i) = \frac{\mathbf{u}_{u,k}^\top \mathbf{v}_{i,k}}{\sqrt{d}} + \sum_{m=1}^{M} a_{c_i, m} \sin\!\left(\alpha_{c_i, m} \frac{\mathbf{u}_{u,k}^\top \mathbf{v}_{i,k}}{\sqrt{d}} + \beta_{c_i, m}\right)$$

その後、各 $k$ についてデータセット全体で平均 0・分散 1 に標準化し、互いに独立な基礎スコアベクトル $\mathbf{s}(u, i) = [s_1, \dots, s_T]^\top$ を得ます。

### Step 3: タスク間相関の付与（コレスキー分解）
目標とする $T \times T$ の対称正定値な相関行列 $\Sigma$（対角成分は 1、非対角成分 $\Sigma_{jk} = \rho_{jk} \in (-1, 1)$）を指定し、コレスキー分解 $\Sigma = L L^\top$ を行います。

基礎スコア $\mathbf{s}$ に下三角行列 $L$ を掛けて、相関を持つ潜在スコア $\mathbf{z} = [z_1, \dots, z_T]^\top$ を生成します：
$$\mathbf{z}(u, i) = L \, \mathbf{s}(u, i)$$

- 2 タスク（相関係数 $\rho$）の場合は以下に一致します：
  $$z_1 = s_1, \qquad z_2 = \rho \, s_1 + \sqrt{1 - \rho^2} \, s_2$$
- 3 タスク以上でも、$\Sigma$ を変えるだけで「強相関」「無相関」「負相関」「階層ブロック構造（例：粗カテゴリ 2 グループ × 各 2 タスク）」を自由に設計できます。

### Step 4: 正例率（Positive Rate）の制御と二値化
各タスク $k$ の目標正例率 $r_k \in (0, 1)$ に合わせて $z_k$ を二値化します。用途に応じて次のいずれかを選択します。

#### 方式 A：Logistic（確率的サンプリング・推奨）
信号強度（S/N 比）パラメータ $\gamma_k > 0$ を固定し、バイアス $b_k$ を加えてベルヌーイサンプリングします：
$$p_k(u, i) = \sigma\!\left(\gamma_k z_k(u, i) + b_k\right), \qquad y_k(u, i) \sim \text{Bernoulli}\!\left(p_k(u, i)\right)$$
ここで $\mathbb{E}[\sigma(\gamma_k z_k + b_k)]$ は $b_k$ に関して狭義単調増加であるため、**二分探索（20 反復程度）** により目標正例率 $r_k$ と一致する $b_k$ を高精度に求めます。BCE 損失との整合性が良く、確率校正の評価にも適しています。

#### 方式 B：Probit / 分位点カット（決定論的閾値）
独立ノイズ $\epsilon_k \sim \mathcal{N}(0, \sigma_\epsilon^2)$ を加え、上位 $r_k$ の分位点で二値化します：
$$y_k(u, i) = \mathbb{I}\!\left(z_k(u, i) + \epsilon_k > \tau_k\right), \qquad \tau_k = \text{quantile}\!\left(z_k + \epsilon_k,\; 1 - r_k\right)$$
実装が簡潔で、サンプルの経験正例率が厳密に $r_k$ と一致します。

### Step 5: オプション拡張
- **カスケード依存（CTR → CVR 型）**: $y_2$ を $y_1 = 1$ の条件下でのみ発生させたい場合、$y_2 \leftarrow y_1 \cdot \tilde{y}_2$ とする（この場合は $y_1=1$ 集合上で $\tilde{y}_2$ のバイアスを校正）。
- **ユーザー／アイテム別バイアス（Comparable サブセット再現用）**: タスクごとの個体バイアス $b_{u,k}^{\text{user}}, b_{i,k}^{\text{item}}$ を加えることで、「両タスクとも正例が多い ID 群（Comparable）」と「片方優位の ID 群」を意図的に作り出し、STEM 論文のサブセット分析を再現可能にする。

---

## 主な制御パラメータ

| パラメータ | 記号 | 役割 |
| :--- | :---: | :--- |
| ユーザー数 / アイテム数 / トピック数 | $N_U, N_I, K$ | Embedding Table のサイズとスパース度 |
| サンプルペア数 | $N$ | 学習・検証・テスト用の交互作用ペア数 |
| 隠れ潜在次元 | $d$ | 真の嗜好表現の複雑さ |
| タスク数 | $T$ | 同時予測するタスク数 |
| 潜在相関行列 | $\Sigma \in \mathbb{R}^{T \times T}$ | タスク間の正相関・無相関・負相関・階層構造の制御 |
| 目標正例率 | $r_1, \dots, r_T$ | 各タスクの Positive Rate（例：$0.20, 0.005$） |
| 信号強度（S/N 比） | $\gamma_1, \dots, \gamma_T$ | タスクの予測しやすさ（大きいほど高 AUC 上限） |
| 乱数シード | `seed` | 再現性確保 |

---

## 想定する実験シナリオ例

| シナリオ | パラメータ設定例 | 主に観察したい現象・対象モデル |
| :--- | :--- | :--- |
| **相関スイープ** | $T=2$, $\rho \in \{0.9, 0.5, 0.0, -0.5\}$, $r=[0.2, 0.2]$ | 相関低下時の負の転移・シーソー現象（MMoE, PLE, AdaTT） |
| **正例率の極端な偏り** | $T=2$, $\rho=0.3$, $r=[0.20, 0.005]$ | スパースタスクの Underfitting・Expert Collapse（YouTube, HoME） |
| **階層・多タスク構造** | $T=4$, $\Sigma$ を 2×2 ブロック行列（群内 0.8 / 群間 -0.2） | 階層マスク・タスク間直接転移（AdaTT, HoME, DSelect-k） |
| **Embedding 競合（Comparable）** | ID 入力中心、低相関 $\rho \le 0$、Comparable サブセット別集計 | 共有 Embedding 汚染の回避（STEM） |
| **トピック依存ルーティング** | $K=8$, トピックごとに非線形パラメータを変更 | 入力／Tag 依存のゲート役割分割の可視化（MMoE, MVKE, DSelect-k） |

---

## 設計上の注意点

1. **「潜在相関」と「二値化後のラベル相関」の違い**
   - 正例率 $r_1, r_2$ に大きな差があると、二値化後のピアソン相関係数（Phi 係数）は構造的に上限が小さくなります。本仕様では、正例率と直交して制御できる **潜在スコアの相関 $\Sigma$（テトラコリック相関）** を実験軸として扱います。
2. **STEM 検証時の Embedding 次元**
   - モデル側の共有 Embedding 次元が真の潜在次元に対して過剰に大きいと、1 本の共有 Embedding 内にタスク別空間を自力でパッキングできてしまい、Embedding 分離の差が出にくくなります。共有 Embedding の容量がタイトな条件と余裕のある条件の双方を確認すると挙動が明瞭になります。
3. **Train / Val / Test の分割**
   - ID Embedding を学習する設定のため、同一ペア $(u, i)$ のリークを防ぎつつ、原則として学習データに出現する `user_id` / `item_id` が評価データにも含まれる（Warm-start）ようにランダムまたは時系列擬似分割を行います。

---

## 実行方法

リポジトリルートから Docker 経由で実行します（生成ファイルの所有者をホストユーザーに合わせるため `--user "$(id -u):$(id -g)"` の付与を推奨）。

### 1. プリセットデータセットの生成

```bash
# 全プリセット（6 種類）を一括生成 → ./data/<preset_name>/
docker compose run --rm --user "$(id -u):$(id -g)" app \
  python -m dataset_generation.generate --all-presets --output-dir data

# 単一プリセットのみ生成（corr_high / corr_zero / corr_neg / imbalanced_pr / hierarchical_4task / stem_comparable）
docker compose run --rm --user "$(id -u):$(id -g)" app \
  python -m dataset_generation.generate --preset corr_neg --output-dir data

# サンプル数・ユーザー数・アイテム数・シードを上書きして生成
docker compose run --rm --user "$(id -u):$(id -g)" app \
  python -m dataset_generation.generate \
    --preset imbalanced_pr \
    --num-users 5000 \
    --num-items 2000 \
    --num-samples 200000 \
    --seed 123 \
    --output-dir data
```

### 2. YAML 設定ファイルによるカスタム生成

`DatasetConfig` の各項目を記述した YAML ファイルを用意し、`--config` で指定します。

```bash
docker compose run --rm --user "$(id -u):$(id -g)" app \
  python -m dataset_generation.generate --config path/to/config.yaml --output-dir data
```

### 3. 出力ファイル構成と読み込み方法

`./data/<dataset_name>/` 配下に以下が出力されます。

- `train.npz` / `val.npz` / `test.npz` — `user_id`, `item_id`, `topic_id`, `labels`（任意で `u_dense`, `i_dense`）
- `metadata.json` — 生成設定、校正バイアス／閾値、実測正例率、実測潜在相関／ラベル相関、Warm-start カバー率、Comparable 統計

```python
from dataset_generation import load_dataset

splits, metadata = load_dataset("data/corr_neg")
train_user_ids = splits["train"]["user_id"]
train_labels = splits["train"]["labels"]
```

### 4. テストの実行

単体テスト（`dataset_generation/test/test_unit.py`）と結合テスト（`dataset_generation/test/test_integration.py`）を実行します。

```bash
docker compose run --rm app \
  python -m unittest discover -s dataset_generation/test -v
```

