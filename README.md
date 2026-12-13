# 社交媒体界面与用户体验分类

用界面设计特征和用户信息预测用户体验评价。脚本将 `User_experience` 中的十种描述映射为 `good` 和 `bad` 两类，比较逻辑回归、SVM、随机森林、AdaBoost、XGBoost 和 TabNet，并对前五个模型进行网格搜索与软投票集成。

## 本地运行

在项目目录中创建 Python 虚拟环境并安装依赖。以下命令适用于 Windows PowerShell。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

将有权使用的 `data.csv` 放在脚本同一目录。首行为列名，第一列为体验评价，取值须与 `load_and_preprocess_data` 中的 `label_map` 匹配。其余列为特征，建议至少提供 10 列。仓库未附原始数据。

```powershell
.\.venv\Scripts\python.exe .\classification_model.py
```

## 运行结果

- 控制台显示类别分布、所选特征、分类报告、混淆矩阵和集成模型的评估结果。脚本设定随机种子为 42，测试集比例为 20%。
- `matrices/` 保存六个基础模型的混淆矩阵图。
- `model_outputs_and_metrics.xlsx` 包含调参前的预测、评价指标和训练集、测试集。该文件与原始数据均已加入 Git 忽略列表。
- 网格搜索使用三折交叉验证，按准确率选择参数并更新 `best_model_params.json`。`tabnet_best_params.json` 仅供参考，当前脚本直接在代码中指定 TabNet 参数。

运行会覆盖同名输出文件。依赖版本未锁定，不同环境下的结果可能有差异。

## 评估局限

当前脚本在划分训练集和测试集之前，已使用全量数据填补缺失值、标准化、按条件执行 SMOTE 并筛选特征。测试集信息可能影响训练，导致分数偏高。正式报告泛化性能前，应先留出独立测试集，在交叉验证的每个训练折内拟合预处理和特征选择步骤，仅对训练折过采样。
