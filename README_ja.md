# SkiSense

[English](README.md) | **日本語**

スキー滑走映像から滑走者の姿勢を推定・可視化し、フォームを定量的に評価するコンピュータビジョンツールである。

![SkiSense preview](images/skier.gif)
![SkiSense preview](images/skier2.gif)

---

## 概要

SkiSense は映像中のスキーヤーを検出し、姿勢を推定して、主要な関節角度（膝・股関節・足首・肩の傾き）を基礎スキーの理想範囲と照合してスコア化する。自動採点ではなく、可視化と定量フィードバックのためのツールである。注釈付き動画・最高スコアのフレーム・関節ごとの数値が出力される。

開発の背景・設計判断・評価ロジック・苦労した点といった詳細は [`docs/project_details_ja.md`](docs/project_details_ja.md) にまとめている。

## 主な機能

- **人物検出** — YOLOv8x
- **骨格推定** — 既定は YOLO26-Pose（2D COCO-17）。`--pose-backend` で YOLO11-Pose または SAM 3D Body（MHR由来の推定3D座標）に切替可能。[姿勢推定バックエンド](#姿勢推定バックエンド)を参照
- **関節角度評価** — YOLO は膝・股関節を 2D、SAM 3D Body は膝・股関節・足首を 3D で評価。肩の水平傾きは 2D で評価
- **角付けの目安** — 情報パネルの `L Edge` / `R Edge`（縦動画では `Edge angle` の行に、画面上ですねが倒れている向きに傾けたすねの図と並べて表示）。左右それぞれのすねが画面の鉛直からどれだけ傾いているかを示し、板の角付け角の目安になる。スコアには含めない。カメラが水平であることを前提とし、上から見下ろす映像では大きめに出る。縦動画では体全体の内傾角、くの字（外向傾）、ターン数と画面上の向き、直近3秒の角付けの推移も表示する（[仕様](docs/spec/edge-angle.md)）
- **総合スコア** — 算出可能な項目を 0〜100 点で評価する。閾値は検証されていない目安のフィードバックであり、大会・検定・資格の客観的な採点ではない（[#19](https://github.com/kmch4n/SkiSense/issues/19)、[採点仕様](docs/spec/pose-scoring.md)）
- **複数人トラッキング** — Deep SORT でフレーム間の ID を保つ。描画と採点は選んだ滑走者だけを対象にし、その滑走者が映っていないフレームを別の人物の姿勢で埋めることはしない
- **自動ズーム** — 選択した滑走者を追い、その人物の枠全体を各辺5%の余白付きで画面に収める。等倍より小さくはしない
- **縦型動画・中央配置** — 720×1280の縦型出力と、選択した人物を中央に置くオプション
- **ベストショット抽出** — 最高スコアのフレームを自動保存
- **板の軌跡（任意）** — `--ski-trajectory` で左右の板ごとに滑らかな軌跡を描く。カメラが振れても軌跡は雪面に貼り付いたまま残る。`ski_trajectory.json` とカメラのショットごとのパノラマ画像も出力する（[仕様](docs/spec/ski-trajectory.md)）。画像上の追跡位置を可視化したもので、計測値ではない
- **ブレの少ない画角** — 切り出し範囲を時間方向に滑らかにし、胸を画面中央に保つ。黒い余白は出さず、必要ならズームインする。縦動画では標準で有効（`--no-stabilize` で無効）、元サイズの動画では `--stabilize` で有効になる

## クイックスタート

先に使用デバイス向けの PyTorch を導入する。以下は CUDA の例で、CPU・MPS の
導入手順は PyTorch の公式サイトを参照する。

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
# SAM 3D Body backend を使う場合のみ:
pip install -r requirements-sam3d.txt
# 加えて Meta のソース配置と Hugging Face 認証が必要。
# 詳細: docs/sam3d_setup.md
```

実行:

```bash
python run.py video.mp4                          # 動画を処理（既定 input/video.mp4）
python run.py --fast video.mp4                   # 全画面姿勢推定（longest では事前追跡あり）
                                                 # （sam3d では1人だけの動画向け）
python run.py --pose-backend sam3d video.mp4     # 3D エンジン（CUDA 必須）
python run.py --pose-backend yolo11 video.mp4    # 従来の 2D エンジン
python run.py video.mp4 --video-format portrait --center-person  # 縦型で人物を中央に配置
python run.py video.mp4 --video-format portrait --zoom-ratio 0.2   # 人物を小さめに映す
python run.py video.mp4 --ski-trajectory --video-format portrait --no-box
python run.py skier.jpg --image                  # 静止画を処理
```

出力は `output/YYYYMMDD_HHMMSS/`（`video_pose.mp4` / `best_shot.jpg` / 入力のコピー）。同名のディレクトリが既にある場合は `_2`、`_3` の順に接尾辞を付ける。入力のコピーは元の拡張子を保つ（例: `video.mov`）。`run.py` の終了コードは、成功が 0、失敗（入力が不正、出力の書き込み失敗、想定外のエラー）が 1、引数の誤りが 2、`q` や Ctrl+C での中断が 130 である。詳細は [docs/spec/output-and-failure-semantics.md](docs/spec/output-and-failure-semantics.md#32-run-outcome-exceptions-and-exit-codes) を参照。

`--video-format portrait` は720×1280の `video_pose_portrait.mp4` を出力する。縦型では要求された追加ズーム倍率を75%に抑え、人物の周囲に余裕を持たせる。人物を収めるための制限を適用する前の倍率は1以上に保つ。縦動画では計測値を左右のすりガラス風の列に分けて表示する。左は膝と股関節の曲がり、肩の傾き、くの字、右はターン数、角付け、内傾角、角付けの推移で、総合スコアは出さない。列は Instagram リールで端が切れない位置に置く。人物は2列の間の中央に収め、人物を追う通常の縦動画では黒い余白を出さない（[列の仕様](docs/spec/zoom-and-rendering.md#11-portrait-information-columns-pnl-01)）。`--center-person` を併用すると、選択した人物の画面内に見えている枠の中心を動画の中央に置く。画面端で足りない部分は黒い余白になる。人物を検出できないフレームでは中央配置を保証できない。どちらも動画専用のオプションで、出力MP4は音声なしの `mp4v` 形式である。スマートフォンでの再生可否は機種で確認が必要。[詳しい仕様](docs/spec/mobile-video-and-centering.md)を参照。

動画専用の表示オプション:

| オプション | 効果 |
| --- | --- |
| `--zoom-ratio R` | 人物の枠が出力画面に占める面積の割合。0.05〜0.95（既定は `SKISENSE_ZOOM_TARGET_AREA_RATIO` の 0.35） |
| `--zoom-max-scale S` | ズーム倍率の上限。1〜20（既定は `SKISENSE_ZOOM_MAX_SCALE` の 5） |
| `--stabilize` / `--no-stabilize` | 2パスで画角を滑らかにし、胸を中央に保つ。余白は出さない。縦動画では標準で有効（`--fast`・`--center-person` 併用時は無効） |
| `--no-box` / `--no-skeleton` / `--no-info-panel` | 人物の枠・骨格・情報パネルを描かない |
| `--ski-trajectory` | 2パスで板ごとの軌跡を描き、`ski_trajectory.json` と `ski_panorama_segNN.jpg` を出力する。`--fast` とは併用不可 |
| `--no-ski-trails` / `--no-ski-lines` / `--no-ski-panorama` | `--ski-trajectory` の一部（軌跡と点・板の線・パノラマ）を止める |

画角の安定化と `--ski-trajectory` は動画を2回読む（解析してから描画する）ので、縦動画は元サイズの動画より時間がかかる。`--ski-trajectory` は初回に `yolo26x-seg.pt` を取得し、対象人物が検出されたフレームごとにセグメンテーションを実行する。

同じ滑走者のフレームで複数の姿勢推定モデルを比較する場合は、
[姿勢推定モデルの比較](docs/pose_comparison.md)を参照。

```bash
python compare.py video.mp4 --frames 30,90
```

比較結果は `output/comparison_YYYYMMDD_HHMMSS/` に、モデルの出力を並べた
`index.html`、フレーム別の画像、`results.json` として保存される。通常処理で使う
backend の設定は変更しない。

> `sam3d` を使う場合は、`facebook/sam-3d-body-dinov3` のアクセス申請と
> `hf auth login` が初回に必要。既定の `yolo26` は公開重みを使い、CPU でも動作する。

## 姿勢推定バックエンド

通常実行では 3 種類の姿勢推定エンジンを選べる。既定の `yolo26` は 2D COCO-17、
`yolo11` は従来の 2D 出力、`sam3d` は 3D の体と足先を扱う。

実行ごとに切り替える場合はコマンドラインで指定する。

```bash
python run.py --pose-backend yolo26    # 2D エンジン（既定）
python run.py --pose-backend yolo11    # 従来の 2D エンジン
python run.py --pose-backend sam3d     # 3D エンジン（CUDA 必須）
```

恒久的な既定値は `.env` で設定する。

```bash
SKISENSE_POSE_BACKEND=yolo26   # 必要に応じて yolo11 または sam3d に変更
```

CLI フラグが `.env` より優先される。有効なエンジンは起動時バナーの `- Pose:` 行に
表示される。`.env` の選択肢は大文字・小文字を区別しない。`sam3` のような不明な値は
実行開始時に `Warning:` 行で通知される。`SKISENSE_POSE_BACKEND` の場合は、
`--pose-backend` を指定しない限りエラー（終了コード 1）で停止する。CLI フラグでは
同じ値は常にエラーになる。

- **SAM 3D Body** — 推定3D MHR関節座標と人体メッシュを生成し、足首角度も算出する。視点・遮蔽に伴う誤差が残る。CUDAとゲート公開重みが必要で、処理時間は機材・モデルに依存する。
- **YOLO26-Pose** — 既定の 2D COCO-17 エンジン。公開重みを使用し、CPU に対応する。
- **YOLO11-Pose** — 2D COCO-17。高速で CPU でも動くが、足先ランドマークがないため足首角度は `N/A`。

YOLO26 も足先ランドマークがないため、足首角度は `N/A` となる。2D と 3D の
スコアは**直接比較できない**。角度の測り方が異なり、YOLO は 5 項目、
`sam3d` は 7 項目の平均を取る。比較表・設定・使い分けの詳細は
[`docs/pose_backends_ja.md`](docs/pose_backends_ja.md) を参照。

## アーキテクチャ

通常動画モードは以下の3段階で構成する。高速モードは各フレームの検出・追跡を省略する場合があり、`longest`のときは別途事前走査する。

1. **検出・トラッキング** — YOLOv8xで人物を検出し、必要に応じてDeep SORTで追跡対象を選ぶ。既定の `longest` は、撮影対象と見なせる大きさの track のうち、検出と対応付いたフレームが最も多いものを追う。`largest` は今の track を保ち、見失ってから短い猶予を過ぎたときだけ、見えている中で最も大きい人物に切り替える
2. **骨格推定** — 選択された backend がキーポイントを返し（SAM 3D Body は 3D + 2D、YOLO11/YOLO26 は 2D）、`pose_analyzer` が関節角度を評価する。選んだ滑走者自身の姿勢が得られないフレームはスコアなしとし、別の人物の姿勢で代用しない（[仕様 §3.4](docs/spec/video-processing.md#34-target-to-pose-association)）
3. **描画** — ズーム有効時は、bbox面積に基づいて即時にcropを変更する。選んだ人物の枠全体が各辺5%の余白付きで収まるように拡大率を抑え、等倍より小さくはしない（設定上のスムージングは現行では未使用）。対象を見失っている間は直前のcropを最大29フレーム保ち、その後は画面全体に戻す。画像・bbox・骨格は同じ1つの座標変換で描画し、情報パネルを重畳する。ズームが変えるのはcropだけで、選ばれて描画される人物はズームの有無で変わらない（[Issue #15](https://github.com/kmch4n/SkiSense/issues/15)）。

主要モジュール: `config.py` / `backends/` / `pose_topology.py` / `pose_analyzer.py` / `target_selection.py` / `video_render.py` / `main.py` / `image_processor.py`。全モジュールの役割は[システム概要](docs/spec/system-overview.md#5-component-ownership)の表にある。

## Web UI の開発方針

今後は既存の Python 解析エンジンを活用し、ローカルで動作するブラウザベースの滑走分析ツールへの発展を目指す。外注する初版の範囲と受入条件は[Windows 向け初版の引き継ぎ文書](docs/spec/web/alpha-outsourcing-handoff.md)で定めた。初版に含まれない機能は[Web 版の製品仕様](docs/spec/web/product.md)に提案として残している。Web UI はまだ実装されておらず、現在使える操作方法は上記の CLI である。

## 仕様書と変更管理

[英語の正式仕様書](docs/spec/README.md) に、アーキテクチャ、CLI、動画・静止画、バックエンド、採点、ズーム、出力、例外系および[実装・検証対応表](docs/spec/verification-matrix.md)をまとめている。機能や仕様を変更する際は、コード変更より先に英語仕様書を更新し、受入条件を明確化する。[変更管理手順](docs/spec/change-protocol.md)および[AGENTS.md](AGENTS.md)を参照。仕様書では現行実装、合意済みの未実装仕様、提案中の仕様、検証済みの結果を区別している。滑走技術に関する採点精度を実証したものではない。

SAM 3D Body の導入には[セットアップガイド](docs/sam3d_setup.md)を参照。

## License

MIT License. 詳細は [LICENSE](LICENSE) を参照。
