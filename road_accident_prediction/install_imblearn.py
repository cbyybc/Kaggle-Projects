#!/usr/bin/env python3
"""
快速安装imblearn包
"""
import subprocess
import sys

def install_imblearn():
    """安装imbalanced-learn包"""
    try:
        print("正在安装 imbalanced-learn...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "imbalanced-learn"])
        print("✓ 成功安装 imbalanced-learn")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ 安装失败: {e}")
        return False

if __name__ == "__main__":
    success = install_imblearn()
    if success:
        print("\n现在可以重新运行模型，SMOTE过采样功能将可用！")
    else:
        print("\n安装失败，请手动运行: pip install imbalanced-learn")
