# MMoE Playground

MMoE (Multi-gate Mixture-of-Experts) を起点とした各世代のマルチタスク学習（MTL）モデルを実際に実装・検証するためのリポジトリです。

## 目的

タスクごとの **Positive Rate（正例率）** や **タスク間相関** を調整できるダミーデータを用いて、各世代のモデルで本当に以下の挙動が起きるかを実験的に確認します。

- Expert 間の役割分割（共有知識とタスク固有知識の分離）が実際に学習されるか
- タスク間相関が低い条件や正例率に偏りがある条件で、負の転移（シーソー現象）や Expert Collapse がどう変化するか
- 世代ごとのアーキテクチャ差分（ゲート正則化、共有/固有分離、スパース選択、Embedding 分離、階層化など）が挙動にどう効くか

## 環境構築（Docker）

RTX 5090（`sm_120` / CUDA 12.8）対応の PyTorch コンテナを使用します。

### 前提
- Docker / Docker Compose
- NVIDIA Container Toolkit（GPU パススルーが有効であること）

### ビルド・動作確認
```bash
# イメージのビルド
docker compose build

# GPU 動作確認
docker compose run --rm app python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 実行方法
```bash
# スクリプトを実行
docker compose run --rm app python <script.py>

# 対話シェルを起動
docker compose run --rm app bash
```

## データセット生成

Two-Tower 向けの合成マルチタスクデータセットを `./data` 配下に生成します。アルゴリズム仕様・プリセット詳細・カスタム YAML 実行方法は [dataset_generation/README.md](./dataset_generation/README.md) を参照してください。

```bash
# 全プリセット（6 種類）を ./data 配下に生成
docker compose run --rm --user "$(id -u):$(id -g)" app \
  python -m dataset_generation.generate --all-presets --output-dir data

# 単体・結合テストの実行
docker compose run --rm app \
  python -m unittest discover -s dataset_generation/test -v
```

## 対象モデル：MoE 系統の進化と差分の変遷

**MMoE (2018)** を起点に、MoE 系統の 9 論文は「どのレイヤーで何がボトルネックになっているか」を段階的に掘り下げながら、以下のように差分を積み上げて進化しています。

| 論文 (年) | 主な変更レイヤー | 先行手法（MMoE等）に対する問題意識 | 導入した工夫（MMoE / 先行手法からの差分） |
| :--- | :--- | :--- | :--- |
| **MMoE** (2018) | Expert / Gate（起点） | Shared-Bottom は下層を全タスクで完全共有するため、タスク間相関が低いと競合（負の転移）が発生する。 | 下層を複数 Expert に分割し、**タスク別 Softmax ゲート**で入力依存にソフトな共有・分離を自動学習。 |
| **SNR** (2019) | 多層ルーティング（層間接続） | MMoE は **1 層の Expert 分割に留まり**、多層にわたる柔軟な共有構造の表現や、推論時の不要経路削減ができない。 | 下層を**多層のサブネットワーク群**にモジュール化し、層間接続を二値潜在変数（Hard Concrete 緩和＋ $L_{0}$ 正則化）で確率的ルーティング。 |
| **YouTube Multitask** (2019) | Gate 正則化・配置位置 | MMoE を大規模本番へ投入すると、**特定 Expert にゲート重みが極端に偏る（崩壊）**問題が起きやすく、入力直下だと計算負荷も高い。 | 共有隠れ層の上段に MMoE を配置し、**Gate 出力へ 10% の Dropout（Expert Dropout）** を導入して特定 Expert への偏りを抑制。 |
| **PLE / CGC** (2020) | Expert 構成・多層化 | MMoE は全 Expert を全タスクで共有するため、勾配の強いタスクに引っ張られて片方の精度が落ちる **シーソー現象** が残る。 | Expert を **共有＋タスク固有に明示分離**（CGC：各タスクは自固有＋共有のみ参照）し、共有ゲート付きで多層化（PLE）して段階的に知識抽出・分離。 |
| **DSelect-k** (2021) | Gate（スパース選択） | Dense ゲートは計算・過学習面で不利だが、従来の Top-k スパースゲートは **不連続（微分不可能）** で学習・収束が不安定。 | バイナリエンコーディング＋滑らかなステップ関数（Smooth-step）により、**上位 $k$ 個の Expert を連続・微分可能にスパース選択**するゲートへ刷新。 |
| **MVKE** (2022) | Two-Tower 内蔵 MoE | Two-Tower の User Tower は単一固定ベクトルしか出せず、**「複数トピック嗜好」と「複数行動（CTR/CVR）」を高速推論のまま両立**できない。 | User Tower 内に **Virtual Kernel 付き共有/固有 Expert（VKE）** を内蔵し、Tag 埋め込み駆動の **タスク別ゲート（VKG）** でタワー間相互作用と行動別統合を実現。 |
| **AdaTT** (2023) | Expert 間接続・残差 | PLE はタスク間の知識転移が **必ず共有 Expert 経由に限定** されており、タスク同士の直接的な関係や複雑な多タスク転移を捉えにくい。 | タスク固有 Expert 同士を **All-Expert ゲートで直接・適応的に融合** し、さらに **自タスク固有 Expert からの残差結合** で自タスク情報の埋没を防止。 |
| **STEM** (2024) | Embedding 層・逆伝播制御 | MMoE / PLE で隠れ層を分離しても、**最下層の共有 Embedding で相反する嗜好が潰れ、負の転移が解消しきれない**（Comparable サブセット）。 | **Embedding テーブル自体を共有＋タスク固有に分離**。順伝播は全 Expert を参照（All Forward）しつつ、他タスク固有 Expert に **Stop-Gradient** を適用（Task-specific Backward）して固有 Embedding の汚染を防止。 |
| **HoME** (2024/2025) | Expert 正規化・階層構造・入力/残差ゲート | 超大規模ストリーム環境では MoE に **① Expert Collapse ② 共有 Expert の劣化 ③ スパースタスクの Underfitting** が同時多発する。 | ① **BatchNorm＋Swish** で出力スケール統一、② **Hierarchy Mask**（粗カテゴリ→細タスクの 2 段階階層＋別カテゴリ遮断）、③ **Feature-gate**（LoRA 近似による入力スケーリング：STEM 的課題意識）＋ **Self-gate**（動的残差ゲート：AdaTT 的課題意識）を統合。 |
