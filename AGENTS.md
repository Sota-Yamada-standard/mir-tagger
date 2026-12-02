# MIR-Tagger 開発規則（AGENTS.md）

人・AI 共通の規則の正本。`.cursor/rules/*.mdc` と `CLAUDE.md` はここを参照するだけにしてある（二重管理しない）。

## 1. 概要・技術スタック

MIR（Music Information Retrieval）技術を使った音楽解析・自動タグ付けシステム。
ローカルの音楽ファイルを解析し、DJ 向けのタグを生成して rekordbox の Comment 欄に書き込む。

- **Python**: 3.12（arm64 ネイティブ。`.python-version` は 3.12.5）
- **音声解析**: Essentia（`essentia-tensorflow`）, librosa
- **機械学習**: PyTorch（MPS 加速）, PANNs, MusiCNN
- **音源分離**: Demucs（htdemucs）
- **メタデータ**: Mutagen（ID3 タグ）
- **ターゲット**: rekordbox 連携

```
mir-tagger/
├── src/
│   ├── core/           # 基盤クラス（audio_loader.py, base_analyzer.py = 基底クラス + Registry）
│   ├── analyzers/      # プラグイン形式アナライザー（自動登録）
│   ├── metadata/       # タグ書き込み（tag_writer.py）
│   ├── utils/          # anisong_db, rekordbox_parser, panns_loader など
│   ├── export/         # (予定) rekordbox XML 出力
│   ├── config.py       # 設定値の解決（環境変数 > 設定ファイル > 既定）
│   ├── post_process.py # 既存タグから派生タグ（[Club:Yes] 等）を生成
│   └── main.py         # CLI エントリポイント
├── batch_analyze.py    # 一括解析 CLI / batch_safe.sh = メモリ安全な一括処理
├── doc/                # ドキュメント（機能リファレンス.md は更新必須）
├── tests/              # pytest（合成音源のみ。tests/samples/ は gitignore）
└── venv/               # arm64 ネイティブ仮想環境（gitignore）
```

## 2. コーディング規約

### アナライザーの追加方法

新しいアナライザーは `src/analyzers/` に置くと自動登録される。

```python
from src.core.base_analyzer import BaseAnalyzer, AnalyzerRegistry

@AnalyzerRegistry.register
class MyAnalyzer(BaseAnalyzer):
    name = "my_analyzer"
    description = "説明"
    tag_prefix = "MyTag"

    def analyze(self, audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        # 解析ロジック
        return {'value': 'result'}

    def to_tag(self, result: Dict[str, Any]) -> str:
        return f"[{self.tag_prefix}:{result['value']}]"
```

### タグ形式

- 形式: `[TagName:Value]`
- 複数タグ連結: `[Dance:High][Energy:VeryHigh][Genre:pop]`
- rekordbox の Comment 欄に書き込む（`desc=""`）

### 型ヒント・言語

- 全ての関数に型ヒントを付ける（`Dict[str, Any]`, `List`, `Tuple`, `Optional` を適切に使う）
- コメント・ドキュメントは日本語、コード・変数名は英語

## 3. 設計パターン

### モデルのシングルトンキャッシュ

重いモデルは遅延ロード + クラス変数でキャッシュする。

```python
class MyAnalyzer(BaseAnalyzer):
    _model = None  # クラス変数

    def _get_model(self):
        if MyAnalyzer._model is None:
            MyAnalyzer._model = load_model()
        return MyAnalyzer._model
```

### PANNs による音声分類

| 検出対象 | 条件 |
|----------|------|
| セリフ | `Speech` > 0.3 かつ `Music` < 0.5 |
| アカペラ | `Singing` > 0.1 かつ `Music` < 0.5 かつ `Speech` < 0.3 |
| 音楽開始 | `Music` > 0.5 |

`panns_inference` は import 時に `~/panns_data` へ自動取得しようとするため、top-level で import しない。
`src/utils/panns_loader.py`（`panns_available()` / `load_audio_tagging()`）経由で遅延読込する。自動ダウンロードはしない。

### Demucs 音源分離

出力は 4 トラック: `vocals`（ボーカル）/ `drums`（ドラム）/ `bass`（ベース）/ `other`（ギター・シンセ等）。

```python
from demucs.pretrained import get_model
from demucs.apply import apply_model

model = get_model('htdemucs')
sources = apply_model(model, waveform, device=device)
# sources: [batch, 4, channels, samples]
```

- Demucs 使用時は 1 曲 10〜30 秒。MPS が使えるときは自動で使う。
- arm64 ネイティブ前提。x86 エミュレーションは非推奨。`venv_x86_backup/` は旧環境で使わない。

## 4. rekordbox 連携

- ID3 COMM タグの `desc` は空文字（`desc=""`）にする。
- 書込後は rekordbox で「タグを再読み込み」。
- **BPM は rekordbox 側に任せる（上書きしない）。**

```python
# tag_writer.py での書き込み
audio.add(COMM(
    encoding=3,  # UTF-8
    lang='eng',
    desc='',     # rekordbox が認識するよう空にする
    text=new_comment
))
```

## 5. 機能リファレンス要約

詳細は `doc/機能リファレンス.md`。

### タグ例

```
[Downbeat:1][Dance:High][Energy:VeryHigh][Genre:pop][Genre:anime][SpeechIntro:5s][MusicAt:5s][Key:Eb]
```

### アナライザー一覧

| 名前 | 主な出力タグ |
|------|-------------|
| DanceabilityAnalyzer | `[Dance:High/Medium/Low]` |
| EnergyAnalyzer | `[Energy:VeryHigh/High/Medium/Low]` |
| KeyAnalyzer | `[Key:Am]` `[Key:Eb]` など |
| GenreAnalyzer | `[Genre:pop]` など（複数可）+ `[Attr:vocal-female]` など |
| AnisongAnalyzer | `[Genre:anime]` `[Anime:作品名]` `[AnimeTheme:OP/ED/Insert]`（MAL DB 照合） |
| EraAnalyzer | `[Era:1980s/1990s/2000s/2010s/2020s]` `[Year:XXXX]`（メタデータから） |
| MoodAnalyzer | `[Mood:happy/sad/relaxed/aggressive]`（複数可） |
| BeatAnalyzer | `[Downbeat:1-4]` `[Meter:Irregular]` `[BPMChange:Yes]` |
| IntroAnalyzer | `[SpeechIntro:Xs]` `[MusicAt:Xs]` `[Intro:Acapella/Singing/Vocal/Drums/Inst/Full]` `[BeatAt:Xs]` |

### アニソン判定

- `[Genre:anime]` は MyAnimeList DB 照合で判定（高精度）。GenreAnalyzer のルールベース判定は廃止。
- キャッシュ構築が必要: `build_popular_anime_cache()`

### 動作確認用サンプル

合成音源、または `tests/samples/`（gitignore）に置いた自分のファイルで確認する。書込は必ず一時コピーに対して行う。

```bash
venv/bin/python test_analyze.py                  # tests/samples/ の最初のファイルを解析（書込なし）
venv/bin/python test_write_tags.py /path/to/music/track.mp3   # 一時コピーに書込
```

## 6. ドキュメント更新規則

次のときは `doc/機能リファレンス.md` を更新し、更新履歴テーブルにも追記する。

1. 新しいアナライザーを追加したとき
2. 新しいタグを追加したとき
3. パラメータや閾値を変更したとき
4. 検出ロジックを変更したとき

## 7. 秘密情報

API キー・パスワード等をコードや文書に直書きしない。`.env`（gitignore）・`~/.config/mir-tagger/`・キーチェーンから読む。

## 8. public repo と個人情報

この repo は GitHub public。個人の絶対パス・ユーザー名・氏名・個人の曲名・ライブラリ構成をコード・doc・コミットメッセージに入れない。
例は `~/...`、`/path/to/music/track.mp3`、合成音源で書く。

## 9. 安全

- **main/master への merge・push はrepo オーナーの確認を取る。**作業ブランチで commit し、確認後に進める。
- 実音楽ライブラリ（`~/Music` 等）に対して、開発試験で `-w` や `post_process -w` の書込をしない。試験は一時ディレクトリの合成音源で行う。
- 開発試験で MusicBrainz・Jikan(MAL)・モデルのダウンロードに通信しない（`MIR_TAGGER_OFFLINE=1` または `--offline`）。
- 書込は **既定でバックアップを取る**。`--no-backup` を明示したときだけ取らない（`batch_safe.sh` は `BACKUP=0`）。
  - 保存先は元ファイルのフォルダではなく `~/.mir-tagger/backups/<日付>/`（`MIR_TAGGER_BACKUP_DIR` / 設定 `backup_dir` / `--backup-dir` で変更）。
  - 同日フォルダの `manifest.tsv`（時刻・元 path・バックアップ path・元 sha256）で戻す。バックアップのコピーに失敗したら書込しない。
  - `batch_analyze.py` / `post_process` は書込前にバックアップ先の空き容量を確認し、足りなければ止まる。
- 書込条件は 3 CLI で揃えてある: `src.main`・`batch_analyze.py`・`src.post_process` はいずれも `-w` を付けたときだけ書き込む（付けなければ解析/表示のみ）。
- Git 履歴の書換え・force push をしない。

## 10. 環境構築・試験

```sh
cd <repo>
"$(pyenv root)/versions/3.12.5/bin/python" -m venv venv
venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
# 完全に同じ版を再現したいときは
venv/bin/python -m pip install -r requirements-lock.txt
```

- 設定値（環境変数 > `MIR_TAGGER_CONFIG` または `~/.config/mir-tagger/config.yaml` > 既定）:

  | 設定 | 環境変数 | 設定ファイルのキー | 既定 |
  |---|---|---|---|
  | essentia モデル dir | `MIR_TAGGER_ESSENTIA_MODELS_DIR` | `essentia_models_dir` | `~/essentia_models` |
  | バックアップ dir | `MIR_TAGGER_BACKUP_DIR` | `backup_dir` | `~/.mir-tagger/backups` |
  | オフライン | `MIR_TAGGER_OFFLINE`（`1/true/yes`） | `offline` | false |

- モデルは自動取得しない。essentia モデルは `~/essentia_models`（取得元 https://essentia.upf.edu/models）、PANNs は `~/panns_data/`（`Cnn14_mAP=0.431.pth`・`class_labels_indices.csv`）に手動配置する。無いモデルは該当解析をスキップして続行する。
- 書込なしの動作確認: `MIR_TAGGER_OFFLINE=1 venv/bin/python -m src.main -l`、`... -m src.main <音源> -a danceability energy key beat -f tags`
- 試験: `venv/bin/python -m pytest -q`（一時 HOME・一時ディレクトリの合成音源。外部通信は遮断され、破ると失敗する）
