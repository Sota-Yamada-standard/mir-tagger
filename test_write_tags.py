#!/usr/bin/env python3
"""
タグ書き込みテストスクリプト
サンプルファイルを解析してタグを書き込む
"""
import sys
from pathlib import Path

# プロジェクトルートをパスに追加
sys.path.insert(0, str(Path(__file__).parent))

import shutil
import tempfile

from src.main import analyze_file
from src.config import Config
from src.metadata.tag_writer import TagWriter


def pick_sample() -> Path:
    """第1引数のファイル、無ければ tests/samples/ の最初の対応ファイル"""
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).expanduser()
    samples = Path(__file__).parent / "tests" / "samples"
    for f in sorted(samples.glob("*")) if samples.exists() else []:
        if f.suffix.lower() in Config.SUPPORTED_FORMATS:
            return f
    return samples / "(no sample)"


def main():
    # サンプルファイル（使い方: python test_write_tags.py [音楽ファイル]）
    # 書込は必ず一時コピーに対して行い、元ファイルは変更しない
    original = pick_sample()
    sample_file = original
    
    print("=" * 60)
    print("MIR - タグ書き込みテスト")
    print("=" * 60)
    
    if not original.exists():
        print(f"\n❌ サンプルファイルが見つかりません: {original}")
        return
    
    tmp_dir = Path(tempfile.mkdtemp(prefix="mir-write-test-"))
    sample_file = tmp_dir / original.name
    shutil.copy2(original, sample_file)
    print(f"📋 一時コピーに書き込みます: {sample_file}")

    # タグライター初期化（既定でバックアップ有効）
    writer = TagWriter(backup=True)
    
    # 現在のタグを確認
    print(f"\n📄 ファイル: {sample_file.name}")
    print("\n【書き込み前のタグ】")
    current_tags = writer.read_tags(str(sample_file))
    for key, value in current_tags.items():
        print(f"  {key}: {value}")
    
    # 解析実行
    print("\n" + "-" * 60)
    print("🔍 解析中...")
    results = analyze_file(str(sample_file))
    
    print(f"\n📊 解析結果:")
    for name, data in results['analysis'].items():
        if 'error' not in data:
            print(f"  {name}: {data.get('value', data)}")
    
    print(f"\n🏷️  生成タグ: {results['tags']}")
    
    # タグを書き込み
    print("\n" + "-" * 60)
    print("✍️  タグを書き込み中...")
    
    write_result = writer.write_tags(
        file_path=str(sample_file),
        tags=results['tags'],
        field="comment",
        append=False  # 上書きモード
    )
    
    print(f"\n✅ 書き込み完了!")
    print(f"  フィールド: {write_result['field']}")
    print(f"  タグ: {write_result['tags_written']}")
    if write_result['backup_path']:
        print(f"  バックアップ: {write_result['backup_path']}")
    
    # 書き込み後のタグを確認
    print("\n【書き込み後のタグ】")
    updated_tags = writer.read_tags(str(sample_file))
    for key, value in updated_tags.items():
        print(f"  {key}: {value}")
    
    print("\n" + "=" * 60)
    print("💡 rekordboxでの確認手順:")
    print("  1. rekordboxを開く")
    print("  2. 対象トラックを右クリック")
    print("  3. 「情報を再読み込み」を選択")
    print("  4. Comment欄にタグが表示されることを確認")
    print("=" * 60)


if __name__ == '__main__':
    main()
