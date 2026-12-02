"""
PANNs (panns_inference) の遅延読込

panns_inference は import 時に ~/panns_data/class_labels_indices.csv が無いと
wget で取得しようとするため、top-level で import しない。
モデルが手動配置済みのときだけ import する。自動ダウンロードはしない。
"""
import importlib.util
import sys
from pathlib import Path
from typing import Optional

PANNS_DATA_DIR = Path("~/panns_data")
LABELS_FILE = "class_labels_indices.csv"
CHECKPOINT_FILE = "Cnn14_mAP=0.431.pth"
CHECKPOINT_MIN_BYTES = int(3e8)  # panns_inference が不完全扱いにする閾値

_notice_shown = False


def panns_available() -> bool:
    """panns_inference が入っていて、モデルが手動配置済みなら True"""
    if importlib.util.find_spec("panns_inference") is None:
        return False
    data_dir = PANNS_DATA_DIR.expanduser()
    labels = data_dir / LABELS_FILE
    checkpoint = data_dir / CHECKPOINT_FILE
    return (
        labels.is_file()
        and checkpoint.is_file()
        and checkpoint.stat().st_size >= CHECKPOINT_MIN_BYTES
    )


def load_audio_tagging(device: str = "cpu") -> Optional[object]:
    """AudioTagging を返す。使えなければ None（案内は1回だけ stderr に出す）"""
    global _notice_shown
    if not panns_available():
        if not _notice_shown:
            _notice_shown = True
            print(
                f"[mir-tagger] PANNs を使えません。panns-inference と "
                f"{PANNS_DATA_DIR}/{CHECKPOINT_FILE}・{LABELS_FILE} の手動配置が必要です"
                f"（自動ダウンロードはしません）。PANNs 無しで続行します。",
                file=sys.stderr,
            )
        return None
    from panns_inference import AudioTagging
    return AudioTagging(checkpoint_path=None, device=device)
