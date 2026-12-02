"""
MIRシステム設定
"""
import os
from pathlib import Path
from typing import Any, List, Optional
import yaml

# 設定の優先順位: 環境変数 > 設定ファイル > 既定値
ENV_MODELS_DIR = "MIR_TAGGER_ESSENTIA_MODELS_DIR"
ENV_BACKUP_DIR = "MIR_TAGGER_BACKUP_DIR"
ENV_OFFLINE = "MIR_TAGGER_OFFLINE"
ENV_CONFIG = "MIR_TAGGER_CONFIG"
DEFAULT_MODELS_DIR = "~/essentia_models"
DEFAULT_BACKUP_DIR = "~/.mir-tagger/backups"
DEFAULT_CONFIG_FILE = "~/.config/mir-tagger/config.yaml"
_TRUE_VALUES = ("1", "true", "yes", "on")


class Config:
    """システム設定クラス"""
    
    # デフォルト設定
    DEFAULT_SAMPLE_RATE = 44100
    
    # 対応ファイル形式
    SUPPORTED_FORMATS = ['.mp3', '.wav', '.flac', '.aiff', '.m4a', '.mp4', '.ogg']
    
    # タグ出力形式
    TAG_FORMAT = "[{prefix}:{value}]"
    TAG_SEPARATOR = ""  # タグ間の区切り文字
    
    # 有効なアナライザー（Noneの場合は全て有効）
    ENABLED_ANALYZERS: Optional[List[str]] = None
    
    # パス設定
    PROJECT_ROOT = Path(__file__).parent.parent
    SAMPLES_DIR = PROJECT_ROOT / "tests" / "samples"
    
    @classmethod
    def is_supported_format(cls, file_path: str) -> bool:
        """対応しているファイル形式かチェック"""
        return Path(file_path).suffix.lower() in cls.SUPPORTED_FORMATS
    
    @classmethod
    def load_from_yaml(cls, yaml_path: str) -> None:
        """YAMLファイルから設定を読み込む"""
        with open(yaml_path, 'r') as f:
            config_data = yaml.safe_load(f)
        
        if config_data:
            for key, value in config_data.items():
                if hasattr(cls, key.upper()):
                    setattr(cls, key.upper(), value)

    # ---- 設定値の解決（呼ばれる都度解決する。import 時に固定しない） ----

    @staticmethod
    def _config_file_values() -> dict:
        """設定ファイル（MIR_TAGGER_CONFIG > ~/.config/mir-tagger/config.yaml）を読む。無ければ空"""
        env_path = os.environ.get(ENV_CONFIG)
        path = Path(env_path).expanduser() if env_path else Path(DEFAULT_CONFIG_FILE).expanduser()
        if not path.is_file():
            return {}
        try:
            with open(path, 'r') as f:
                data = yaml.safe_load(f)
        except (OSError, yaml.YAMLError):
            return {}
        return data if isinstance(data, dict) else {}

    @classmethod
    def _resolve(cls, env_name: str, key: str, default: Any) -> Any:
        env_value = os.environ.get(env_name)
        if env_value:
            return env_value
        file_value = cls._config_file_values().get(key)
        if file_value not in (None, ""):
            return file_value
        return default

    @classmethod
    def essentia_models_dir(cls) -> Path:
        """essentia モデルのディレクトリ"""
        return Path(str(cls._resolve(ENV_MODELS_DIR, "essentia_models_dir", DEFAULT_MODELS_DIR))).expanduser()

    @classmethod
    def backup_dir(cls) -> Path:
        """書込前バックアップの保存先（元ファイルのフォルダとは別）"""
        return Path(str(cls._resolve(ENV_BACKUP_DIR, "backup_dir", DEFAULT_BACKUP_DIR))).expanduser()

    @classmethod
    def offline(cls) -> bool:
        """True のとき MusicBrainz・Jikan・モデル取得など外部通信をしない"""
        return str(cls._resolve(ENV_OFFLINE, "offline", False)).strip().lower() in _TRUE_VALUES
