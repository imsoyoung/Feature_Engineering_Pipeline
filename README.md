# Feature Engineering Pipeline

Big Data Analytics 실습 — **특성 공학(Feature Engineering) 파이프라인 설계 및 전처리·변수 선택 전략별 성능 비교** 

## 📁 파일 구성
- EDA부터 전처리 파이프라인, 변수 선택, 모델 학습·평가, 하이퍼파라미터 튜닝 및 SHAP 해석까지 구현한 전체 소스코드

## 🛠️ 주요 수행 내용
- **STEP 01. 데이터 준비**: 데이터 로드, 컬럼 유형 분류 및 기초 통계량 확인
- **STEP 02. EDA**: 결측치 비율·메커니즘 분석, 클래스 불균형 확인, Histogram / Boxplot / Countplot / Correlation Heatmap 시각화
- **STEP 03. 특성 공학 파이프라인 (`Pipeline` + `ColumnTransformer`)**
  - 도메인 파생 변수 6종 생성 (`FamilySize`, `IsAlone`, `FarePerPerson`, `HasCabin`, `Title`, `AgeGroup`) 및 다중공선성(VIF) 점검·제거
  - 결측치 처리(`Drop NA`, `Mean`, `Median`, `Most Frequent`), 인코딩(`One-Hot` vs `Ordinal`), 스케일링(`Standard`, `MinMax`, `Robust`) 비교 실험
- **STEP 04. 변수 선택 및 차원 축소**
  - Filter(`VarianceThreshold`, `Chi-Square`, `Mutual Information`), Tree(`Gini`, `Entropy`, `Permutation Importance`), Embedded(`L1/L2/ElasticNet`) 분석 및 `PCA` / `t-SNE` 시각화
  - 변수 선택 전/후 Validation 성능 및 과적합 격차(Overfit Gap) 비교
- **STEP 05. 모델 학습 및 성능 비교**
  - 4개 모델(`Logistic Regression`, `Random Forest`, `XGBoost`, `LightGBM`) × 4개 실험 조합(`Base`, `Exp-1`, `Exp-2`, `Exp-3`) 비교
  - 평가 지표: `Accuracy`, `Precision`, `Recall`, `F1-score`, `ROC-AUC`
- **추가) 성능평가**

## ⚙️ 실행 환경 및 주요 라이브러리
- Python 3 (Google Colab / Jupyter Notebook)
- `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`, `lightgbm`, `shap`
