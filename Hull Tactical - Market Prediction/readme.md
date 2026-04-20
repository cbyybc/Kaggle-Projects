# Hull Tactical — Market Prediction (starter pipeline)

## 准备
1. 安装依赖:
   pip install -r requirements.txt

2. 下载数据:
   使用 Kaggle API 或手动下载比赛数据放在 `data/raw/`
   - train.csv -> data/raw/train.csv
   - test.csv  -> data/raw/test.csv

   如果使用 Kaggle API:
     pip install kaggle
     export KAGGLE_CONFIG_DIR=~/.kaggle
     kaggle competitions download -c hull-tactical-market-prediction -p data/raw
     unzip data/raw/*.zip -d data/raw

3. 运行训练:
   python -m src.model --data-dir data/raw --models-dir models

   （可选参数见脚本顶部帮助）

4. 生成提交:
   python scripts/make_submission.py --data-dir data/raw --models-dir models --out submission.csv

## 注意
- 根据你数据的实际列名，可能需要在 `src/data.py` 中调整 `DATE_COL`、在 `src/features.py` 中调整用于特征的原始列。
- 本仓库为 baseline：LightGBM + 时序 CV (expanding window)，可在此基础上加复杂特征、ensemble、回测等。
