# Machine Learning & Data Science Problem Sets (Weeks 1 – 9)
## Name: Parminder Singh
## student Id: 25351400

This repository contains Python scripts, Jupyter notebooks, datasets, and theoretical solutions covering foundational Python programming, data manipulation, exploratory data analysis, classical machine learning, feature engineering, deep learning with PyTorch, and computer vision (Weeks 1–9).

## Repository Structure

```text
├── Week_01_Python_Foundations/
│   └── week01_python_basics.ipynb
├── Week_02_NumPy_Pandas_Wrangling/
│   └── week02_numpy_pandas.ipynb
├── Week_03_EDA_Visualization/
│   └── week03_eda_visualization.ipynb
├── Week_04_ML_Fundamentals_Preprocessing/
│   └── week04_ml_preprocessing.ipynb
├── Week_05_Regression_Classification/
│   ├── metadata.csv
│   ├── meta-data.csv
│   ├── review data/
│   └── week05_regression_classification.ipynb
├── Week_06_Trees_Ensembles_SVMs/
│   └── week06_trees_ensembles.ipynb
├── Week_07_Feature_Engineering_Tuning/
│   ├── neolen-house-price-prediction/
│   └── week07_feature_engineering_tuning.ipynb
├── Week_08_PyTorch_Neural_Networks/
│   └── week08_pytorch_banknote_nn.ipynb
├── Week_09_Image_Processing_CNNs/
│   ├── shape/
│   │   ├── circle/
│   │   ├── saqure/
│   │   └── triangle/
│   └── week09_opencv_and_shape_cnn.ipynb
└── README.md
```

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install required dependencies:**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn torch torchvision opencv-python scikit-image pillow
   ```

---

## Weekly Curriculum & Solutions (Weeks 1 – 9)

### Week 1: Python Foundations & Scientific Computing Environment
* **Core Topics:** Python data structures (lists, dictionaries, tuples, sets), list comprehensions, functions, file I/O, and Jupyter Notebook / Git workflow setup.
* **Deliverables:** Exercises on algorithmic problem-solving, parsing structured text/CSV files, and writing modular Python functions.

### Week 2: Numerical Computing & Data Wrangling (NumPy & Pandas)
* **Core Topics:** Vectorized array operations, broadcasting, indexing/slicing in NumPy; DataFrame filtering, `groupby` aggregations, `merge`/`join` operations, and handling missing data in Pandas.
* **Deliverables:** Data cleaning pipelines transforming raw tabular datasets into analysis-ready DataFrames.

### Week 3: Exploratory Data Analysis (EDA) & Data Visualization
* **Core Topics:** Summary statistics (mean, median, variance, skewness), outlier detection, correlation analysis, and visual storytelling using `Matplotlib` and `Seaborn`.
* **Deliverables:** Histograms, box plots, scatter plots, pair plots, and correlation heatmaps uncovering feature distributions and target relationships.

### Week 4: Machine Learning Fundamentals & Preprocessing
* **Core Topics:** Supervised vs. unsupervised learning paradigms, train/validation/test splitting, data leakage prevention, feature scaling (`StandardScaler`, `MinMaxScaler`), and categorical encoding (`OneHotEncoder`, `OrdinalEncoder`).
* **Deliverables:** End-to-end `scikit-learn` preprocessing pipelines and baseline model benchmarking.

### Week 5: Ordinary Least Squares & Logistic Regression
* **Book Review Corpus Analysis:** Merged `metadata.csv` with individual review text files inside `review data/` via `cluster_id`. Vectorized text features (`CountVectorizer`) to predict continuous review publication dates via `LinearRegression` and presumed author gender (`m` vs. `f`) via `LogisticRegression`.
* **Diabetes Linear Regression:** Conducted correlation matrix EDA on `sklearn.datasets.load_diabetes`, trained single-feature (`bmi`) and multi-feature `LinearRegression` models, and plotted scatter points with fitted regression lines alongside MSE and $R^2$ scores.
* **Breast Cancer Logistic Regression:** Trained a `LogisticRegression` classifier and evaluated performance using accuracy, precision, recall, and F1-score.

### Week 6: Decision Trees, Ensemble Methods & SVMs
* **Core Topics:** Non-linear decision boundaries, Gini impurity vs. entropy splitting criteria, Random Forests (bagging), Gradient Boosting, and Support Vector Machines (kernel trick).
* **Deliverables:** Comparative evaluation of tree-based ensembles and kernelized classifiers on tabular classification benchmarks.

### Week 7: Feature Engineering, Model Evaluation & Hyperparameter Tuning
* **Feature Engineering:**
  * Engineered financial ratios for credit scoring (`credit_utilization_ratio`, `debt_to_income_ratio`, `net_monthly_savings`, `available_credit`) and demographic features from `date_of_birth` (`age`, `age_bracket`, `birth_month`).
  * Implemented $\sin/\cos$ cyclical encoding to preserve circular continuity for periodic features such as `hour_of_day`.
  * Applied Recursive Feature Elimination with Cross-Validation (`RFECV`) using `RandomForestClassifier` and `StratifiedKFold` on the Wine dataset.
* **House Price Prediction (`neolen-house-price-prediction`):**
  * Imputed missing values, applied $\log(1+x)$ transformations to correct target skewness, one-hot encoded categorical features, and evaluated both regression (`MAE`, `MSE`, `RMSE`) and binary classification (`Accuracy`, `Confusion Matrix`) with 5-fold cross-validation.
* **Hyperparameter Tuning:** Benchmarked `DecisionTreeClassifier` across `max_depth = [1, 2, 3, 5, 10, None]` on the Breast Cancer dataset and compared manual tuning against automated `GridSearchCV`.

### Week 8: Neural Networks with PyTorch
* **Regression NN:** Built a feedforward neural network (`nn.MSELoss`) on standardized Diabetes data and benchmarked training execution time.
* **Multi-Class Classification NN:** Trained a PyTorch neural network (`nn.CrossEntropyLoss`) on synthetic 3-cluster data (`make_blobs`).
* **Assignment — Banknote Authentication:** Constructed a binary classification neural network (`4 -> 16 -> 8 -> 1`) using `nn.BCEWithLogitsLoss()` and the Adam optimizer to classify genuine vs. forged banknotes, achieving ~99–100% test accuracy with loss curve and confusion matrix visualizations.

### Week 9: Computer Vision, U-Net & Convolutional Neural Networks
* **OpenCV Image Processing:** Implemented BGR-to-grayscale conversion, image resizing, Gaussian smoothing (`cv2.GaussianBlur`), Canny edge detection (`cv2.Canny`), and fixed/Otsu binary thresholding (`cv2.THRESH_OTSU`).
* **U-Net Architecture Analysis:** Examined encoder-decoder skip connections (`torch.cat`), convolutional parameter calculations (`80` single-conv / `664` double-conv parameters in `conv1_down`), pooling receptive fields, and Hausdorff boundary distance metrics.
* **Assignment — Geometric Shapes CNN:** Built a 3-block Convolutional Neural Network (`ShapeCNN`) using `torchvision.datasets.ImageFolder` on the `shape/` dataset (`circle`, `saqure`, `triangle`) with a 70/30 train-test split, tracking cross-entropy loss, test accuracy, and confusion matrices.
