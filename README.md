# Japanese Stone Inscription Recognition with DTrOCR

**歴史的石碑刻字認識のための画像前処理と評価**

This graduation research adapts decoder-only OCR to Japanese stone inscriptions, including regular script (kaisho) and cursive historical script (kuzushiji). It investigates image preprocessing, synthetic training data, automatic column detection and decoder selection.

研究段階の実装です。石碑の全文を正確に翻刻できる完成システムではありません。実験結果は2026年12月14日までの提供資料に基づきます。

## 研究の目的 / Objective

石碑に刻まれた地域の歴史をデジタル化するため、写真から人手で文字領域を指定せずに文字を読み取る方法を検討します。石の模様、摩耗、影、小さな文字、くずし字が主な課題です。

## 処理の流れ / Pipeline

```mermaid
flowchart LR
 A[石碑写真] --> B[石碑領域の切り出しとCLAHE]
 B --> C[列候補の検出と読み取り単位の抽出]
 C --> D[刻線抽出・回転・帯画像化]
 D --> E[DTrOCR]
 E --> F[碑文の組み立て・評価]
 G[合成石碑・くずし字] --> E
```

列検出でも刻線処理を使用します。v7以降の認識入力は64×256、パッチは8×8です。

## 主な結果 / Key results

### 合成石碑（選別済み、1 − CER）

| Test | GPT-2 (lr 1e-4) | Qwen2.5-0.5B |
|---|---:|---:|
| 楷書 / Regular | 43.2% | 92.8% |
| くずし字 / Cursive | 26.2% | 69.1% |
| 混在 / Mixed | 30.1% | 76.6% |

同じ16,000ステップの比較。v7〜v10を継続学習したGPT-2モデルとは区別します。モデル規模・語彙・事前学習の影響は分離していません。

### 実石碑（縦書き32枚、正解4,569字）

| Model | LCS recall | LCS precision |
|---|---:|---:|
| GPT-2 v10 | 18.1% | 28.9% |
| Qwen2.5 | 20.3% | 13.8% |

検出v2・1字ずつ・全出力。Qwenは再現率が上がる一方で過剰出力が増えました。合成画像の1 − CERと実写真の再現率は直接比較できません。

## Repository guide

| Path | Contents |
|---|---|
| [docs/](docs/README.md) | 研究手法、研究の変遷、評価方法、再現手順 |
| [results/](results/README.md) | 実験結果と条件、CSV |
| [data/](data/README.md) | データセットの構成・入手・公開方針 |
| [src/](src/README.md) | 研究コード（段階的に収録） |
| [notebooks/](notebooks/README.md) | Kaggle実験ノートブックの実行順・収録状況 |

初めての方は [研究手法](docs/method.md) → [実験結果](results/README.md) → [再現手順](docs/reproduction.md) の順にご覧ください。

## Status and limitations

- 本リポジトリは研究成果の整理中です。掲載済みのコードと未掲載の実験資産は各フォルダで区別しています。
- 元写真、全文翻刻、学習済み重み、大規模合成データは未掲載です。
- 12月12日の検出改良はCPUによる予備検証であり、GPUによる正式OCR評価は提供資料では未確認です。
- ソフトウェア・データの再配布条件は確認中です。公開されていること自体は再利用許諾を意味しません。

## References

- Fujitake, M. DTrOCR: Decoder-only Transformer for Optical Character Recognition. WACV 2024.
- Kim, D., Bogach, N., Pyshkin, E. LLM for Japanese Text OCR: Automating Kuzushiji Recognition Using Decoder-Only OCR Architecture. Engineering Proceedings 143(1), 36, 2026.
- Clanuwat et al. Deep Learning for Classical Japanese Literature. arXiv:1812.01718, 2018.
