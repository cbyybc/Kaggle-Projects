#!/usr/bin/env python3
"""
安装机器学习依赖包
"""
import subprocess
import sys

def install_package(package):
    """安装Python包"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✓ 成功安装 {package}")
    except subprocess.CalledProcessError:
        print(f"✗ 安装 {package} 失败")

def main():
    """主函数"""
    print("正在安装机器学习依赖包...")
    
    packages = [
        "xgboost",
        "lightgbm", 
        "scikit-learn",
        "pandas",
        "numpy",
        "imbalanced-learn"  # 用于SMOTE过采样
    ]
    
    for package in packages:
        install_package(package)
    
    print("\n所有依赖包安装完成！")

if __name__ == "__main__":
    main()
