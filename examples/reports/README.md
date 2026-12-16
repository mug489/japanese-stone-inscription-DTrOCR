# Experimental results / 実験結果

実験の集計資料に基づく。数値の条件を明記し、異なる指標を混同しない。

![Decoder comparison](figures/decoder_comparison.svg)

| File | Contents |
|---|---|
| [decoder_compare_table.csv](decoder_compare_table.csv) | 同一16,000ステップでのデコーダ比較（元CSVを転記） |
| [real_scores_summary.csv](real_scores_summary.csv) | Qwen実石碑の全24条件の詳細集計（比率は0〜1、CERは1を超える場合あり） |
| [real_stele_overview.csv](real_stele_overview.csv) | 実写真32枚・4,569字の全出力比較（集計メモから作成） |
| [column_progress.csv](column_progress.csv) | 列認識の版別結果（集計メモから作成） |
| [A_calibration.json](A_calibration.json) | 案Aの合成文字2,396字の確信度評価（元JSONを転記） |
| [qwen_learning_curve_run2.csv](qwen_learning_curve_run2.csv) | Qwenの別継続実行（元CSVを転記。最終報告実行とは異なる） |
| [cpu_detection_dry_run.csv](cpu_detection_dry_run.csv) | CPU候補数比較（集計メモから作成） |
| [figures/](figures/README.md) | 集計データから再作図したグラフ |

## Findings

Qwen2.5は同じステップ数で全10テストを上回った。1ステップ4.65秒、GPT-2は0.92〜1.13秒。Qwenの別継続実行は楷書92.1%、くずし字68.5%だったが、最終報告値は92.8%、69.1%。独立した複数seedの統計的検証ではない。学習曲線のKkanjiは1,000枚、最終比較は5,000枚。

実石碑はQwenで出力が2,873字から6,714字に増え、再現率18.1%→20.3%、適合率28.9%→13.8%。確信度高の楷書・かたまりは再現率20.1%、適合率約71%。

## CPU予備評価

縮小版25枚、正解字数を上限とした候補数の目安。埋まり率0.6：到達1,891・余分672、0.3：1,982・744、0.3＋まとまりフィルタ：1,591・319。正しい位置を検出した字数ではなく、OCR精度の改善も未確認。これは候補数だけの予備検証であり、以下のOCR評価とは別である。

## 実写真の列検出方式比較（GPT-2 v10・Mac）

32枚、正解4,569字、1字ずつ・全出力。同じ重みで6方式を比較した。

| Detector | LCS matched characters | F1 |
|---|---:|---:|
| Multi-scale baseline | 831 | 22.33% |
| CPU17 | 801 | 21.44% |
| CPU21 | 746 | 19.97% |
| Projection | 85 | 3.53% |
| Projection + log | 114 | 4.67% |
| Projection + gap split | 83 | 3.46% |

[全24条件の集計CSV](real_photos_gpt2_six_detectors.csv)。合成画像の列検出F1の改善が実写真OCRの改善につながるとは限らない。MacでのGPT-2評価とKaggleでのQwen評価の入力が完全に一致するかは未確認。

## Qwen2.5の列フィルタと読み順補正（Kaggle）

32枚、正解4,569字、1字ずつ・全出力。再学習なし。

| Configuration | LCS matched | Output characters | Recall | Precision |
|---|---:|---:|---:|---:|
| Baseline | 928 | 6,714 | 20.31% | 13.82% |
| Lower fill threshold | 958 | 7,209 | 20.97% | 13.29% |
| + group filter | 906 | 4,291 | 19.83% | 21.11% |
| + reading order correction | 1,026 | 4,291 | 22.46% | 23.91% |

[全32条件の集計CSV](real_photos_qwen_detection_variants.csv)。最終報告書に含まれていなかった追加結果。出力字数が同じ状態で読み順を補正するとLCSが増えた。独立した反復実験ではない。

## 注意

元の全ログ・画像・写真別採点はこの初期掲載には含まれない。GPT-2 v10は継続学習済みモデルで、同一条件のGPT-2とは別。
