"""
配置文件加载器
支持YAML格式，带验证和默认值处理
"""

import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional, Union
import torch
from datetime import datetime


class ConfigLoader:
    """
    统一配置加载器

    Features:
    - 支持YAML格式
    - 自动验证必需字段
    - 设备自动检测
    - 支持嵌套键访问
    - 配置备份到实验目录
    """

    def __init__(self, config_path: Union[str, Path]):
        """
        Args:
            config_path: 配置文件路径
        """
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"❌ Config file not found: {self.config_path}")

        self.config = self._load_config()
        self._set_defaults()
        self._validate_config()
        self._process_config()

        print(f"✅ Loaded config from: {self.config_path}")

    def _load_config(self) -> Dict[str, Any]:
        """加载YAML配置文件"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config

    def _set_defaults(self):
        """设置默认值"""
        defaults = {
            'experiment': {
                'random_seed': 42,
                'num_workers': 4,
                'mixed_precision': True
            },
            'data': {
                'shuffle_train': True,
                'use_existing_split': True
            },
            'training': {
                'validate_every': 1,
                'log_every': 10,
                'gradient_clipping': {
                    'enabled': True,
                    'max_norm': 1.0
                }
            },
            'output': {
                'save_models': True,
                'save_predictions': True,
                'save_visualizations': True,
                'generate_report': True
            }
        }

        # 递归合并默认值
        self._merge_defaults(self.config, defaults)

    def _merge_defaults(self, config: Dict, defaults: Dict):
        """递归合并默认值"""
        for key, value in defaults.items():
            if key not in config:
                config[key] = value
            elif isinstance(value, dict) and isinstance(config[key], dict):
                self._merge_defaults(config[key], value)

    def _validate_config(self):
        """验证配置完整性"""
        required_sections = ['experiment', 'data', 'models', 'training']

        for section in required_sections:
            if section not in self.config:
                raise ValueError(f"❌ Missing required config section: {section}")

        # 验证模型配置
        if 'train_models' not in self.config['models']:
            raise ValueError("❌ Missing 'train_models' in models section")

        train_models = self.config['models']['train_models']
        if not train_models:
            raise ValueError("❌ 'train_models' list is empty")

        for model_name in train_models:
            if model_name not in self.config['models']:
                raise ValueError(f"❌ Missing config for model: {model_name}")

        print("✅ Config validation passed")

    def _process_config(self):
        """处理配置（自动推断、类型转换等）"""
        # 自动检测设备
        device_config = self.config['experiment'].get('device', 'auto')
        if device_config == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.config['experiment']['device'] = device
            print(f"🔧 Auto-detected device: {device}")

        # 创建输出目录
        output_base = Path(self.config['experiment']['output_base'])
        output_base.mkdir(parents=True, exist_ok=True)

    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置值（支持嵌套键）

        Examples:
            config.get('experiment.name')
            config.get('models.EnhancedGAT.hidden_channels')
            config.get('training.early_stopping.patience')

        Args:
            key: 点分隔的键路径
            default: 默认值

        Returns:
            配置值或默认值
        """
        keys = key.split('.')
        value = self.config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def set(self, key: str, value: Any):
        """
        设置配置值

        Examples:
            config.set('data.batch_size', 64)
            config.set('training.learning_rate', 0.0001)
        """
        keys = key.split('.')
        d = self.config

        for k in keys[:-1]:
            if k not in d:
                d[k] = {}
            d = d[k]

        d[keys[-1]] = value

    def get_model_config(self, model_name: str) -> Dict[str, Any]:
        """获取指定模型的完整配置"""
        if model_name not in self.config['models']:
            raise ValueError(f"❌ Model config not found: {model_name}")

        model_config = self.config['models'][model_name].copy()

        # 合并训练配置
        training_config = self.config['training']
        model_config.update({
            'learning_rate': training_config['learning_rate'],
            'weight_decay': training_config.get('weight_decay', 1e-5),
            'epochs': training_config['epochs'],
            'patience': training_config['early_stopping']['patience'],
            'optimizer': training_config.get('optimizer', 'AdamW'),
            'scheduler': training_config.get('scheduler', 'CosineAnnealingWarmRestarts'),
            'scheduler_params': training_config.get('scheduler_params', {}),
            'gradient_clipping': training_config.get('gradient_clipping', {})
        })

        return model_config

    def save_config(self, save_path: Union[str, Path]):
        """保存配置到文件"""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)

        print(f"✅ Saved config to: {save_path}")

    def print_summary(self):
        """打印配置摘要"""
        print("\n" + "=" * 80)
        print("📋 CONFIGURATION SUMMARY")
        print("=" * 80)

        print(f"\n🔬 Experiment:")
        print(f"   Name:             {self.config['experiment']['name']}")
        print(f"   Description:      {self.config['experiment']['description']}")
        print(f"   Device:           {self.config['experiment']['device']}")
        print(f"   Mixed Precision:  {self.config['experiment']['mixed_precision']}")
        print(f"   Random Seed:      {self.config['experiment']['random_seed']}")

        print(f"\n📊 Data:")
        print(f"   Data Path:        {self.config['data']['data_path']}")
        print(f"   Batch Size:       {self.config['data']['batch_size']}")
        print(f"   Use Existing Split: {self.config['data']['use_existing_split']}")

        print(f"\n🔬 Molecular Features:")
        print(f"   Use Enhanced:     {self.config['features']['use_enhanced']}")
        print(f"   Node Features:    {self.config['features']['node_features']['dim']}D")
        print(f"   Edge Features:    {self.config['features']['edge_features']['dim']}D")

        print(f"\n🧠 Models to Train:")
        for model in self.config['models']['train_models']:
            model_config = self.config['models'][model]
            print(f"   - {model}:")
            print(f"       Hidden: {model_config['hidden_channels']}, "
                  f"Layers: {model_config['num_layers']}, "
                  f"Dropout: {model_config['dropout']}")

        print(f"\n🎯 Training:")
        print(f"   Epochs:           {self.config['training']['epochs']}")
        print(f"   Learning Rate:    {self.config['training']['learning_rate']}")
        print(f"   Optimizer:        {self.config['training']['optimizer']}")
        print(f"   Scheduler:        {self.config['training']['scheduler']}")
        print(f"   Early Stop:       Patience={self.config['training']['early_stopping']['patience']}")

        print(f"\n📈 Evaluation:")
        print(f"   Metrics:          {', '.join(self.config['evaluation']['metrics'])}")

        print("=" * 80 + "\n")

    def to_dict(self) -> Dict[str, Any]:
        """返回配置字典"""
        return self.config.copy()


def override_from_cli(config: ConfigLoader, **kwargs):
    """
    从命令行参数覆盖配置

    Example:
        config = ConfigLoader('config.yaml')
        override_from_cli(config, batch_size=64, learning_rate=0.0001)
    """
    override_map = {
        'batch_size': 'data.batch_size',
        'learning_rate': 'training.learning_rate',
        'epochs': 'training.epochs',
        'device': 'experiment.device',
        'hidden_channels': None,  # 需要特殊处理
    }

    for key, value in kwargs.items():
        if value is None:
            continue

        if key in override_map:
            config_key = override_map[key]
            if config_key:
                config.set(config_key, value)
                print(f"🔧 Overriding {config_key}: {value}")
        else:
            print(f"⚠️  Unknown override key: {key}")


if __name__ == "__main__":
    # 测试配置加载
    config = ConfigLoader("configs/stage2/quick_test.yaml")
    config.print_summary()