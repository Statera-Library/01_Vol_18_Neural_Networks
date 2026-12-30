**Volume 18. Neural Networks**

# 13. Evaluation and Error Analysis

## 13.00 Evaluation Workflow for Neural Networks

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

신경망 평가 워크플로우(Evaluation Workflow for Neural Networks)는 학습된 모델이 학습 과정에서 접하지 않은 데이터(Unseen Data)에 대해 얼마나 효과적으로 동작하고, 응용 요구사항(Application Requirements)을 충족하며, 다양한 운영 조건에서 신뢰할 수 있는 동작을 유지하는지를 판단하기 위한 체계적인 과정이다. 학습(Training)이 매개변수 최적화(Parameter Optimization)를 통해 목적 함수(Objective Function)를 최소화하는 데 집중한다면, 평가(Evaluation)는 학습된 표현(Learned Representation)과 의사결정 메커니즘(Decision Mechanism)이 학습 데이터셋을 넘어 의미 있는 예측 능력을 제공하는지를 분석한다.

평가는 학습이 완료된 이후 수행되는 독립적인 활동이 아니라 신경망 개발(Neural Network Development)의 필수 구성 요소로 간주되어야 한다. 신경망 아키텍처(Neural Network Architecture), 활성화 함수(Activation Function), 초기화(Initialization), 정규화(Normalization), 최적화 알고리즘(Optimization Algorithm), 규제 전략(Regularization Strategy)에 관한 의사결정은 궁극적으로 측정 가능한 증거(Measurable Evidence)에 의해 뒷받침되어야 한다. 잘 설계된 평가 워크플로우는 이러한 기술적 의사결정을 예측 성능(Predictive Performance), 일반화(Generalization), 연산 효율성(Computational Efficiency), 운영 신뢰성(Operational Reliability)과 연결한다.

평가 과정은 학습 과제(Learning Task)를 정의하고 측정 가능한 성공 기준(Success Criteria)을 설정하는 것에서 시작한다. 분류(Classification), 회귀(Regression), 객체 탐지(Object Detection), 분할(Segmentation), 시퀀스 예측(Sequence Prediction)은 출력과 오류 특성이 서로 다르므로 각각 다른 평가 접근 방식이 필요하다. 성공 기준에는 허용 가능한 예측 오류(Prediction Error), 최소 성능 임계값(Performance Threshold), 연산 제약(Computational Constraint), 잘못된 예측으로 인해 발생하는 결과 등 실제 응용 환경의 요구사항이 반영되어야 한다.

데이터셋 분할(Dataset Partitioning)은 신뢰할 수 있는 신경망 평가의 기반을 제공한다. 학습 데이터셋(Training Dataset)은 모델 매개변수를 최적화하는 데 사용되며, 검증 데이터셋(Validation Dataset)은 하이퍼파라미터 조정(Hyperparameter Tuning)과 체크포인트 선택(Checkpoint Selection)을 지원하고, 테스트 데이터셋(Test Dataset)은 일반화 성능에 대한 독립적인 추정치를 제공한다. 이러한 데이터셋을 엄격하게 분리하면 정보 누출(Information Leakage)을 방지하고 지나치게 낙관적인 성능 결과를 보고할 위험을 줄일 수 있다.

데이터셋 분할 전략(Dataset Partitioning Strategy)은 대상 응용 분야의 통계적 특성(Statistical Characteristics)과 운영 구조(Operational Structure)를 반영해야 한다. 계층화 샘플링(Stratified Sampling)은 분류 과제에서 클래스 분포(Class Distribution)를 유지하는 데 도움이 되며, 그룹 기반 분할(Group-based Splitting)은 서로 연관된 샘플이 여러 데이터 분할 영역에 동시에 포함되는 것을 방지한다. 시간 의존적 응용 분야(Time-dependent Application)에서는 미래 관측값이 의도하지 않은 정보 누출을 통해 학습이나 모델 선택에 영향을 미치지 않도록 시간 순서 기반 분할(Chronological Splitting)을 적용해야 한다.

평가 데이터셋(Evaluation Dataset)은 학습 과정과 실제 배포 환경에서 사용되는 방식에 일관된 전처리 절차(Preprocessing Procedure)를 거쳐야 한다. 입력 차원(Input Dimension), 정규화 매개변수(Normalization Parameter), 특징 변환(Feature Transformation), 범주형 인코딩(Categorical Encoding), 결측값 처리(Missing-value Handling)는 학습된 신경망과 호환되어야 한다. 그러나 표준 평가 과정에서는 일반적으로 확률적 학습 데이터 증강(Stochastic Training Augmentation)을 비활성화해야 하며, 전처리에 사용되는 통계값(Preprocessing Statistics)은 반드시 학습 데이터셋에서만 산출해야 한다.

평가 절차를 실행하기 전에 신경망은 추론 동작(Inference Behavior)에 적합하도록 구성되어야 한다. 일반적인 평가 설정에서는 드롭아웃 계층(Dropout Layer)을 비활성화하고, 배치 정규화 계층(Batch Normalization Layer)은 저장된 이동 통계값(Running Statistics)을 사용해야 한다. 표준 추론(Standard Inference)에서는 일반적으로 기울기 계산(Gradient Computation)이 필요하지 않으므로 메모리와 연산 자원의 소비를 줄일 수 있으며, 적절한 평가 루프(Evaluation Loop)를 통해 학습된 모델 매개변수가 의도하지 않게 변경되는 것을 방지할 수 있다.

체크포인트 선택(Checkpoint Selection)은 평가 워크플로우의 또 다른 중요한 구성 요소이다. 학습 과정의 마지막 체크포인트(Final Training Checkpoint)가 반드시 가장 우수한 일반화 능력(Generalization Capability)을 가진 모델을 나타내는 것은 아니다. 검증 손실(Validation Loss), 과제별 평가 지표(Task-specific Metric), 사전에 정의된 선택 기준(Selection Criteria)을 기반으로 최종 테스트에 사용할 체크포인트를 결정해야 한다. 선택된 체크포인트는 해당 아키텍처 구성(Architecture Configuration), 전처리 설정(Preprocessing Configuration), 학습 이력(Training History)과 연계하여 관리되어야 한다.

평가 과정에서는 매개변수 갱신(Parameter Update)을 수행하지 않고 순전파(Forward Pass)를 통해 입력 샘플을 처리하여 예측 결과를 생성한다. 예측값(Prediction), 실제 정답(Ground-truth Target), 신뢰도 점수(Confidence Score), 샘플 식별자(Sample Identifier), 관련 메타데이터(Metadata)를 체계적으로 수집해야 한다. 샘플 수준의 결과(Sample-level Result)를 보존하면 전체 추론 과정을 반복적으로 실행하지 않고도 상세한 오류 분석(Error Analysis), 평가 지표 재계산(Metric Recalculation), 하위 그룹 비교(Subgroup Comparison), 예상하지 못한 모델 동작에 대한 조사를 수행할 수 있다.

분류 평가(Classification Evaluation)는 신경망이 입력 샘플을 올바른 범주(Category)에 할당하는 능력을 측정한다. 정확도(Accuracy)는 전반적인 예측 정확성을 나타내며, 정밀도(Precision), 재현율(Recall), F1 점수(F1-score)는 분류 성능의 보다 구체적인 특성을 보여준다. 매크로 평균(Macro Average), 마이크로 평균(Micro Average), 가중 평균(Weighted Average) 기반의 평가 지표는 클래스별 빈도가 크게 다르거나 소수 클래스(Minority Class)가 운영상 더 중요한 경우 상호 보완적인 성능 평가 관점을 제공한다.

회귀 평가(Regression Evaluation)는 예측된 수치와 실제 관측값 사이의 차이 크기와 분포에 중점을 둔다. 평균 절대 오차(Mean Absolute Error, MAE)는 평균적인 예측 편차를 직관적으로 해석할 수 있는 지표를 제공하며, 평균 제곱 오차(Mean Squared Error, MSE)와 평균 제곱근 오차(Root Mean Squared Error, RMSE)는 상대적으로 큰 오류에 더 높은 비중을 부여한다. 결정계수(Coefficient of Determination, R²)는 평균값 기반의 기준 모델(Mean-based Reference Model) 대비 성능을 나타내지만, 그 해석은 데이터셋과 목표값 분포(Target Distribution)에 따라 달라진다.

집계 평가 지표(Aggregate Evaluation Metric)만으로는 신경망의 동작을 완전히 설명할 수 없다. 혼동 행렬(Confusion Matrix)은 예측 클래스(Predicted Class)와 실제 클래스(Actual Class) 사이의 관계를 보여주며, 서로 빈번하게 혼동되는 범주를 식별할 수 있도록 한다. 오류 테이블(Error Table)은 잘못된 예측, 신뢰도 값, 입력 특성에 대한 샘플 수준의 정보를 제공한다. 이러한 도구를 함께 활용하면 개별적인 예측 실패(Prediction Failure)와 특정 클래스 또는 운영 조건에 영향을 미치는 체계적인 취약점(Systematic Weakness)을 구분할 수 있다.

오류 분석(Error Analysis)은 단순히 잘못된 예측의 개수를 계산하는 것이 아니라 잠재적인 원인을 조사해야 한다. 일반적인 오류 원인에는 불충분한 학습 샘플(Insufficient Training Sample), 부정확한 레이블(Inaccurate Label), 중첩되는 클래스 특성(Overlapping Class Characteristics), 불충분한 특징 표현(Feature Representation), 과도한 모델 복잡도(Model Complexity), 학습 데이터와 평가 데이터 사이의 분포 차이(Distribution Difference) 등이 포함된다. 실패 사례를 의미 있는 범주로 분류하면 엔지니어는 발생 빈도와 운영상 영향에 따라 개선 조치(Corrective Action)의 우선순위를 설정할 수 있다.

신뢰도 평가(Confidence Evaluation)는 신경망이 생성하는 확률값이 실제로 올바른 예측을 수행할 가능성을 얼마나 정확하게 나타내는지 분석한다. 모델은 높은 분류 정확도를 달성하면서도 잘못된 의사결정에 대해 과도한 신뢰도(Overconfidence)를 나타낼 수 있다. 확률 보정 기법(Calibration Technique), 신뢰성 분석(Reliability Analysis), 음의 로그 우도(Negative Log-Likelihood, NLL), 브라이어 점수(Brier Score), 기대 보정 오차(Expected Calibration Error, ECE)는 예측 신뢰도와 실제 정답률 사이의 관계를 평가하기 위한 상호 보완적인 방법을 제공한다.

불확실성 추정(Uncertainty Estimation)은 개별 의사결정의 신뢰성을 조사함으로써 평가 범위를 기존의 예측 정확도 중심 접근 방식보다 확장한다. 우연적 불확실성(Aleatoric Uncertainty)은 관측값 자체에 내재된 변동성을 반영하는 반면, 인식론적 불확실성(Epistemic Uncertainty)은 모델이 학습한 지식의 한계를 나타낸다. 몬테카를로 드롭아웃(Monte Carlo Dropout)과 심층 앙상블(Deep Ensemble) 등의 방법은 근사적인 불확실성 추정치를 제공하여 신뢰도 기반 의사결정(Confidence-aware Decision-making)과 잠재적으로 익숙하지 않은 입력의 식별을 지원한다.

강건성 평가(Robustness Evaluation)는 통제된 실험 조건을 벗어난 환경에서 발생할 수 있는 다양한 변화에 신경망이 어떻게 반응하는지를 판단한다. 입력 잡음(Input Noise), 특징 누락(Missing Feature), 조명 변화(Illumination Change), 센서 성능 저하(Sensor Degradation), 환경 변화(Environmental Variation), 분포 변화(Distribution Shift)는 예측 성능에 상당한 영향을 미칠 수 있다. 대표적인 운영 조건에서 모델을 평가하면 성능 한계(Performance Boundary)를 식별하고 이상적인 벤치마크 데이터셋(Benchmark Dataset)에만 의존하여 결론을 도출하는 것을 방지할 수 있다.

하위 그룹 평가(Subgroup Evaluation)는 다양한 데이터 범주와 환경에서 성능의 일관성(Performance Consistency)을 보다 상세하게 이해할 수 있도록 한다. 신경망은 전체적으로 만족스러운 정확도를 나타내면서도 희소 클래스(Rare Class), 특정 입력 범위(Input Range), 특정 운영 시나리오(Operational Scenario)에서는 낮은 성능을 보일 수 있다. 집계 결과와 함께 하위 그룹별 평가 지표(Subgroup Metric)를 보고하면 숨겨진 취약점, 데이터 포괄 범위의 한계(Data Coverage Limitation), 추가 조사가 필요한 잠재적 성능 격차(Performance Disparity)를 발견할 수 있다.

제거 실험(Ablation Study)은 개별 아키텍처 구성 요소와 학습 전략이 전체 신경망 성능에 어떻게 기여하는지를 조사한다. 정규화 계층(Normalization Layer), 잔차 연결(Residual Connection), 드롭아웃(Dropout), 특정 활성화 함수(Activation Function)와 같은 선택된 구성 요소를 통제된 실험 조건에서 제거하거나 대체한다. 그 결과로 얻어진 성능을 기준 구성(Reference Configuration)과 비교함으로써 증가된 아키텍처 복잡도(Architectural Complexity)가 측정 가능한 이점을 제공하는지를 판단할 수 있다.

신뢰할 수 있는 제거 실험을 수행하려면 데이터셋 분할(Dataset Partition), 학습 예산(Training Budget), 평가 지표(Evaluation Metric), 모델 선택 절차(Model Selection Procedure)를 포함한 실험 조건을 일관되게 유지해야 한다. 관측된 성능 차이가 조사 대상 구성 요소에 기인하는지를 판단할 수 있도록 가능한 한 변경 사항을 독립적으로 적용해야 한다. 서로 다른 난수 시드(Random Seed)를 사용한 반복 실험(Repeated Experiment)은 의미 있는 성능 개선과 초기화, 샘플링, 확률적 최적화(Stochastic Optimization)로 인해 발생하는 변동성을 구분하는 데 도움이 된다.

모델 비교(Model Comparison)는 단일 정확도 측정값에 의존하기보다는 예측 성능과 연산 요구사항(Computational Requirement)을 함께 고려해야 한다. 매개변수 개수(Parameter Count), 연산 복잡도(Computational Complexity), 추론 지연시간(Inference Latency), 처리량(Throughput), 메모리 소비량(Memory Consumption), 하드웨어 활용률(Hardware Utilization)은 실제 응용 환경에서의 적합성에 영향을 미친다. 소규모 신경망이 훨씬 크고 비용이 높은 아키텍처와 유사한 예측 성능을 유지한다면, 실제 운영 측면에서 더욱 효과적인 해결책이 될 수 있다.

상대적으로 작은 성능 차이를 보이는 신경망을 비교할 때는 통계적 신뢰성(Statistical Reliability)이 필수적이다. 단일 학습 실행(Single Training Run)에서 얻어진 결과는 무작위 초기화(Random Initialization), 데이터셋 샘플링(Dataset Sampling), 비결정적 연산(Non-deterministic Operation)의 영향을 받을 수 있다. 반복 실험을 통해 평균 성능(Mean Performance), 표준편차(Standard Deviation), 적절한 신뢰구간(Confidence Interval)을 보고하면 관측된 성능 개선이 일관되고 의미 있는지를 판단하기 위한 더욱 강력한 증거를 확보할 수 있다.

재현성(Reproducibility)을 확보하려면 평가 구성(Evaluation Configuration), 데이터셋 버전(Dataset Version), 모델 체크포인트(Model Checkpoint), 소프트웨어 의존성(Software Dependency), 하드웨어 사양(Hardware Specification), 평가 지표 계산 절차(Metric Calculation Procedure)를 체계적으로 문서화해야 한다. 실험 추적 시스템(Experiment Tracking System)은 이러한 요소를 개별 평가 실행(Evaluation Run)과 연계할 수 있다. 이러한 문서화는 독립적인 검증(Independent Verification)을 가능하게 하고, 회귀 테스트(Regression Testing)를 간소화하며, 서로 다른 연산 프레임워크를 사용하여 개발된 신경망 구현체 사이의 일관된 비교를 지원한다.

평가 결과는 궁극적으로 구조화된 모델 비교 보고서(Model Comparison Report)로 통합되어야 한다. 보고서에는 실험 목적(Experimental Objective), 데이터셋 특성(Dataset Characteristics), 모델 구성(Model Configuration), 평가 지표(Evaluation Metric), 연산 요구사항(Computational Requirement), 확률 보정 특성(Calibration Behavior), 관측된 실패 패턴(Failure Pattern)이 포함되어야 한다. 중요한 한계점(Limitation)과 해결되지 않은 문제(Unresolved Issue)를 명시적으로 문서화함으로써 모델 선택에 관한 의사결정이 투명하게 이루어지고 검증 가능한 실험적 증거(Experimental Evidence)에 의해 뒷받침되도록 해야 한다.

평가 워크플로우는 실험 결과와 후속 모델 개선을 연결하는 지속적인 피드백 메커니즘(Continuous Feedback Mechanism)을 구축해야 한다. 식별된 취약점은 표적 데이터 수집(Targeted Data Collection), 레이블 수정(Label Correction), 아키텍처 변경(Architectural Modification), 손실 함수 조정(Loss Function Adjustment), 규제 개선(Regularization Improvement)으로 이어질 수 있다. 각각의 변경 이후에는 일관된 기준을 적용한 통제된 재평가(Controlled Reevaluation)를 수행해야 하며, 독립적인 테스트 데이터셋은 반복적인 개발 중심 최적화(Development-driven Optimization)의 영향을 받지 않도록 보호해야 한다.

실제 배포(Deployment)를 위해서는 내보내기 및 최적화가 완료된 신경망이 허용 가능한 예측 동작을 유지하는지도 평가해야 한다. 모델 변환(Model Conversion), 수치 정밀도 감소(Reduced Numerical Precision), 양자화(Quantization), 하드웨어 특화 최적화(Hardware-specific Optimization)는 기존 학습 구현체(Training Implementation)와 다른 결과를 발생시킬 수 있다. 대표적인 운영 조건에서 기준 모델과 배포 모델의 출력값을 비교하면 연산 효율성 개선이 정확도(Accuracy), 신뢰성(Reliability), 수치적 안정성(Numerical Stability)의 허용할 수 없는 저하를 초래하지 않는지 확인할 수 있다.

궁극적으로 효과적인 평가 워크플로우는 신경망 개발을 최적화 중심 활동(Optimization-centered Activity)에서 증거 기반 엔지니어링 프로세스(Evidence-driven Engineering Process)로 전환한다. 분류 평가 지표(Classification Metric), 회귀 평가 지표(Regression Metric), 혼동 행렬(Confusion Matrix), 오류 테이블(Error Table), 확률 보정 분석(Calibration Analysis), 불확실성 추정(Uncertainty Estimation), 제거 실험(Ablation Study), 모델 비교 보고서(Model Comparison Report)는 모델의 능력을 이해하고 한계점을 식별하며 신경망의 전체 생애주기(Neural Network Lifecycle)에 걸쳐 체계적인 개선(Systematic Improvement)을 추진하기 위한 종합적인 기반을 구축한다.

## 13.01 Classification Metrics [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

분류 평가 지표(Classification Metrics)는 신경망(Neural Network)이 입력 샘플(Input Sample)을 적절한 범주(Category)에 할당하는 능력을 평가하기 위해 사용되는 정량적 측정 지표(Quantitative Measure)이다. 학습(Training)은 일반적으로 미분 가능한 손실 함수(Differentiable Loss Function)를 최소화하지만, 분류 평가 지표는 예측 성능(Predictive Performance)을 해석할 수 있는 측정값을 제공한다. 이러한 측정값은 학습된 신경망이 의미 있는 결정 경계(Decision Boundary)를 학습했는지, 이전에 접하지 않은 데이터(Unseen Data)에 대해 효과적으로 일반화(Generalization)할 수 있는지를 판단하는 데 도움이 된다.

분류 평가 지표의 선택은 학습 과제(Learning Task)의 구조와 대상 응용 분야(Application Domain)의 요구사항에 따라 달라진다. 이진 분류(Binary Classification)는 두 가지 가능한 범주를 대상으로 하며, 다중 클래스 분류(Multiclass Classification)는 각 샘플을 상호 배타적인 여러 범주 중 하나에 할당하고, 다중 레이블 분류(Multilabel Classification)는 하나의 샘플에 여러 범주가 동시에 연결되는 것을 허용한다. 각각의 분류 환경(Classification Setting)에는 적절한 평가 지표 정의(Metric Definition), 집계 전략(Aggregation Strategy), 해석 절차(Interpretation Procedure)가 필요하다.

이진 분류 평가 지표(Binary Classification Metric)는 기본적으로 네 가지 가능한 예측 결과(Prediction Outcome)로부터 도출된다. 참 양성(True Positive, TP)은 양성 샘플을 올바르게 분류한 경우이며, 참 음성(True Negative, TN)은 음성 샘플을 올바르게 분류한 경우이다. 거짓 양성(False Positive, FP)은 잘못된 양성 예측을 나타내며, 거짓 음성(False Negative, FN)은 잘못된 음성 예측을 나타낸다. 이러한 네 가지 결과는 널리 사용되는 다양한 분류 평가 지표의 수학적 기반(Mathematical Foundation)을 형성한다.

정확도(Accuracy)는 전체 평가 샘플 수에 대한 올바르게 분류된 샘플의 비율을 측정한다. 정확도는 참 양성(True Positive)과 참 음성(True Negative)의 합을 전체 예측 수(Total Number of Predictions)로 나누어 계산한다. 정확도는 전반적인 분류 성능(Classification Performance)을 직관적으로 나타내며, 클래스 분포(Class Distribution)가 비교적 균형을 이루고 서로 다른 유형의 분류 오류(Classification Error)가 유사한 결과를 초래하는 경우 특히 유용하다.

그러나 클래스 분포가 심각하게 불균형한 경우 정확도는 잘못된 결론(Misleading Conclusion)을 초래할 수 있다. 예를 들어, 음성 샘플(Negative Sample)이 전체 데이터셋의 99%를 차지하는 경우 모든 샘플을 음성으로 예측하는 신경망은 단 하나의 양성 샘플(Positive Sample)도 식별하지 못하면서 99%의 정확도를 달성한다. 따라서 정확도는 소수 클래스(Minority Class)와 운영상 중요한 사건(Operationally Important Event)을 인식하는 모델의 능력을 보여주는 추가적인 평가 지표와 함께 해석되어야 한다.

정밀도(Precision)는 양성으로 예측된 샘플 중 실제로 양성인 샘플의 비율을 측정한다. 정밀도는 참 양성의 개수를 참 양성과 거짓 양성의 합으로 나누어 계산한다. 높은 정밀도(High Precision)는 신경망의 전체 양성 예측 중 거짓 양성 예측(False Positive Prediction)이 상대적으로 적다는 것을 의미한다. 이 지표는 불필요한 경보(Unnecessary Alarm), 잘못된 개입(Incorrect Intervention), 잘못된 결함 탐지(False Defect Detection)가 상당한 운영 비용(Operational Cost)을 발생시키는 응용 분야에서 특히 중요하다.

재현율(Recall)은 실제 양성 샘플 중 신경망이 올바르게 식별한 샘플의 비율을 측정한다. 재현율은 참 양성의 개수를 참 양성과 거짓 음성의 합으로 나누어 계산한다. 재현율은 민감도(Sensitivity) 또는 참 양성률(True Positive Rate, TPR)이라고도 한다. 높은 재현율(High Recall)은 중요한 사건(Important Event), 결함 제품(Defective Product), 비정상 운영 조건(Abnormal Operating Condition)을 탐지하지 못했을 때 심각한 결과가 발생할 수 있는 응용 분야에서 필수적이다.

특이도(Specificity)는 실제 음성 샘플 중 음성으로 올바르게 분류된 샘플의 비율을 측정한다. 특이도는 참 음성의 개수를 참 음성과 거짓 양성의 합으로 나누어 계산한다. 특이도는 참 음성률(True Negative Rate, TNR)이라고도 하며, 재현율에 대한 상호 보완적인 평가 관점(Complementary Perspective)을 제공한다. 민감도(Sensitivity)와 특이도(Specificity)를 함께 평가하면 분류기(Classifier)가 양성 모집단(Positive Population)과 음성 모집단(Negative Population)을 구별하는 능력을 파악할 수 있다.

정밀도와 재현율은 분류 결정 임계값(Classification Decision Threshold)에 의해 제어되는 상충 관계(Trade-off)를 나타내는 경우가 많다. 임계값(Threshold)을 낮추면 일반적으로 양성 예측의 개수가 증가하여 재현율이 향상될 수 있지만 정밀도는 감소할 수 있다. 임계값을 높이면 일반적으로 반대의 효과가 발생한다. 따라서 확률 임계값(Probability Threshold) 0.5가 모든 상황에서 최적이라고 가정하기보다는 응용 요구사항(Application Requirement)에 따라 적절한 운영 임계값(Operating Threshold)을 선택해야 한다.

F1 점수(F1-score)는 정밀도와 재현율을 조화 평균(Harmonic Mean)을 통해 결합하여 두 지표의 균형을 강조하는 단일 측정값(Single Measurement)을 제공한다. F1 점수는 정밀도와 재현율의 곱에 2를 곱한 후 두 지표의 합으로 나누어 계산한다. 산술 평균(Arithmetic Mean)과 달리 조화 평균은 정밀도 또는 재현율 중 하나라도 낮은 경우 해당 결과에 큰 불이익을 부여한다. F1 점수는 양성 샘플이 상대적으로 희소한 분류기를 평가할 때 특히 유용하다.

F-베타 점수(F-beta Score)는 정밀도와 재현율의 상대적 중요도(Relative Importance)를 제어하는 가중 매개변수(Weighting Parameter)를 도입하여 F1 점수를 일반화한다. 베타(Beta) 값이 1보다 크면 재현율에 더 높은 중요도를 부여하며, 1보다 작으면 정밀도를 강조한다. 예를 들어, 양성 샘플의 탐지 누락 비용이 더 큰 경우 F2 점수(F2-score)가 적합하며, 거짓 양성 예측이 상당한 운영상 문제(Operational Difficulty)를 발생시키는 경우 F0.5 점수(F0.5-score)가 더 적합할 수 있다.

균형 정확도(Balanced Accuracy)는 개별 클래스의 인식 성능(Recognition Performance)에 동일한 중요도를 부여함으로써 클래스 불균형(Class Imbalance) 문제를 해결한다. 이진 분류에서는 민감도와 특이도의 산술 평균으로 계산한다. 다중 클래스 분류에서는 모든 클래스의 평균 재현율(Average Recall)에 해당한다. 이러한 접근 방식은 다수 클래스(Majority Class)가 평가 결과를 지배하는 것을 방지하고, 서로 다른 범주에 대한 성능을 더욱 대표성 있게 측정할 수 있도록 한다.

매튜스 상관계수(Matthews Correlation Coefficient, MCC)는 참 양성, 참 음성, 거짓 양성, 거짓 음성을 하나의 계산에 통합하여 이진 분류 품질(Binary Classification Quality)에 대한 종합적인 측정값을 제공한다. 그 값은 일반적으로 -1에서 +1 사이의 범위를 가지며, +1은 완벽한 분류(Perfect Classification)를 나타내고 -1은 완전한 불일치(Complete Disagreement)를 나타낸다. 0에 가까운 값은 예측값(Prediction)과 실제 레이블(Actual Label) 사이에 상관관계(Correlation)가 거의 없거나 전혀 없음을 의미한다.

다중 클래스 분류(Multiclass Classification)는 일대다 해석(One-versus-Rest Interpretation)을 통해 각 범주를 독립적으로 분석함으로써 이진 분류 평가 원칙(Binary Evaluation Principle)을 확장한다. 선택된 클래스에 속하는 샘플은 양성으로 처리하고, 나머지 모든 클래스에 속하는 샘플은 음성으로 처리한다. 이러한 접근 방식은 클래스별 정밀도(Class-specific Precision), 재현율(Recall), 특이도(Specificity), F1 점수(F1-score)를 계산할 수 있도록 하며, 전체 정확도에 가려져 있을 수 있는 성능 차이(Performance Difference)를 드러낸다.

매크로 평균(Macro Averaging)은 각 클래스에 대한 평가 지표를 독립적으로 계산한 후 모든 클래스에 대한 산술 평균을 계산한다. 클래스별 빈도(Class Frequency)와 관계없이 모든 클래스에 동일한 중요도를 부여하기 때문에 매크로 평균 평가 지표(Macro-averaged Metric)는 불균형 다중 클래스 분류(Imbalanced Multiclass Classification)에서 특히 유용하다. 전체 정확도는 높지만 매크로 평균 F1 점수(Macro-averaged F1-score)가 낮은 경우, 신경망이 상대적으로 희소한 범주에서 낮은 성능을 나타내고 있음을 의미할 수 있다.

마이크로 평균(Micro Averaging)은 해당 평가 지표를 계산하기 전에 모든 클래스의 분류 결과(Classification Outcome)를 집계한다. 이러한 전략은 더 많은 샘플을 포함하는 클래스에 상대적으로 큰 영향력을 부여한다. 표준 단일 레이블 다중 클래스 분류(Single-label Multiclass Classification)에서는 모든 클래스가 포함될 경우 마이크로 평균 정밀도(Micro-averaged Precision), 재현율, F1 점수가 전체 정확도와 동일하다. 마이크로 평균은 다중 레이블 분류에서도 전체 예측 성능(Global Prediction Performance)을 요약하기 위해 널리 사용된다.

가중 평균(Weighted Averaging)은 클래스별 평가 지표를 계산한 후 각 클래스에 실제로 속하는 샘플의 개수에 따라 가중치를 부여하여 결합한다. 매크로 평균과 달리 가중 평균은 관측된 클래스 분포(Observed Class Distribution)를 반영한다. 가중 평가 지표(Weighted Metric)는 전반적인 성능을 유용하게 나타내지만, 소수 클래스에 영향을 미치는 취약점을 가릴 수 있다. 따라서 매크로 평균(Macro Average), 마이크로 평균(Micro Average), 가중 평균(Weighted Average)의 결과를 함께 보고하면 더욱 종합적인 평가(Comprehensive Evaluation)를 수행할 수 있다.

상위 K개 정확도(Top-k Accuracy)는 신경망이 생성한 가장 높은 점수의 K개 예측 중 올바른 범주가 포함되어 있는지를 평가한다. 상위 1개 정확도(Top-1 Accuracy)는 가장 높은 점수를 가진 예측이 실제 정답 레이블(Ground-truth Label)과 일치해야 하며, 상위 5개 정확도(Top-5 Accuracy)는 가장 높은 점수를 가진 다섯 개의 범주 중 하나라도 정답과 일치하면 올바른 예측으로 인정한다. 이 지표는 시각적 또는 의미론적 특성(Visual or Semantic Characteristics)이 유사한 다수의 범주를 포함하는 대규모 다중 클래스 분류(Large-scale Multiclass Classification)에서 특히 유용하다.

수신자 조작 특성 곡선(Receiver Operating Characteristic Curve, ROC Curve)은 참 양성률(True Positive Rate, TPR)과 거짓 양성률(False Positive Rate, FPR)을 비교하여 다양한 결정 임계값에서의 이진 분류 성능을 평가한다. 거짓 양성률은 거짓 양성의 개수를 실제 음성 샘플의 전체 개수로 나누어 계산한다. 이러한 임계값 독립적 분석(Threshold-independent Analysis)은 다양한 운영 조건(Operating Condition)에 걸쳐 분류기의 판별 능력(Discrimination Capability)을 파악하는 데 도움이 된다.

수신자 조작 특성 곡선 아래 면적(Area Under the Receiver Operating Characteristic Curve)은 일반적으로 ROC-AUC라고 하며, 이진 분류기의 순위화 능력(Ranking Capability)을 요약한다. 값이 1이면 완벽한 판별(Perfect Discrimination)을 의미하며, 약 0.5의 값은 무작위 순위화(Random Ranking)에 해당한다. 그러나 ROC-AUC는 확률 보정(Probability Calibration)을 직접 측정하지 않으며 특정 결정 임계값에서 만족스러운 성능을 보장하지도 않는다. 따라서 상호 보완적인 평가 지표(Complementary Evaluation Metric)를 함께 사용해야 한다.

정밀도-재현율 곡선(Precision-Recall Curve, PR Curve)은 정밀도와 재현율 사이의 관계를 분석함으로써 임계값 기반 평가(Threshold-based Evaluation)를 수행하는 또 다른 방법을 제공한다. 이 곡선은 양성 샘플이 평가 데이터셋(Evaluation Dataset)에서 매우 작은 비율을 차지하는 경우 특히 유용한 정보를 제공한다. 수신자 조작 특성 곡선과 달리 정밀도-재현율 곡선은 양성 예측의 품질(Quality of Positive Prediction)과 실제 양성 샘플을 식별하는 신경망의 능력을 직접적으로 강조한다.

평균 정밀도(Average Precision, AP)는 서로 다른 재현율 수준에서의 정밀도 값을 결합하여 정밀도-재현율 관계(Precision-Recall Relationship)를 요약한다. 평균 정밀도는 클래스 불균형 환경에서 동작하는 분류기를 평가하는 데 일반적으로 사용된다. 무작위 순위화의 기준 평균 정밀도(Baseline Average Precision)는 양성 클래스의 출현 비율(Positive Class Prevalence)과 대략적으로 동일하다. 평균 정밀도와 사다리꼴 적분 방식의 정밀도-재현율 곡선 아래 면적(Trapezoidal Area Under the Precision-Recall Curve)은 서로 다른 계산 절차를 사용하므로 자동으로 동일한 측정값으로 간주해서는 안 된다.

다중 레이블 분류(Multilabel Classification)는 각각의 샘플이 여러 개의 유효한 범주를 동시에 포함할 수 있으므로 추가적인 평가 방법(Evaluation Method)이 필요하다. 해밍 손실(Hamming Loss)은 잘못 예측된 레이블 할당(Label Assignment)의 비율을 측정하며, 부분집합 정확도(Subset Accuracy)는 예측된 전체 레이블 집합(Predicted Label Set)이 실제 정답 레이블 집합(Ground-truth Label Set)과 정확하게 일치할 것을 요구한다. 샘플 평균 정밀도(Sample-averaged Precision), 재현율, F1 점수는 개별 샘플 수준에서 예측 품질(Prediction Quality)을 측정하는 상호 보완적인 지표를 제공한다.

분류 평가 지표는 개별 배치 수준 점수(Batch-level Score)를 단순히 평균하는 방식이 아니라 전체 평가 데이터셋에 걸쳐 일관되게 계산되어야 한다. 정밀도, 재현율, F1 점수와 같은 지표는 집계된 예측 결과(Aggregated Prediction Outcome)에 의존하며 일반적으로 비선형적(Nonlinear)이다. 또한 구현 과정(Implementation Process)에서는 특정 클래스에 실제 양성 샘플이 존재하지 않거나 양성 예측이 전혀 발생하지 않는 경우, 정의되지 않은 값(Undefined Value)을 어떻게 처리할 것인지 명확하게 정의해야 한다.

궁극적으로 효과적인 분류 평가(Classification Evaluation)를 수행하려면 단일 수치 점수(Numerical Score)에 의존하기보다는 상호 보완적인 평가 지표의 조합이 필요하다. 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), 특이도(Specificity), F1 점수(F1-score), 균형 정확도(Balanced Accuracy), ROC-AUC, 평균 정밀도(Average Precision)는 신경망 동작(Neural Network Behavior)의 서로 다른 측면을 설명한다. 클래스 분포(Class Distribution), 오류 비용(Error Cost), 결정 임계값(Decision Threshold), 응용 요구사항(Application Requirement)에 따라 적절한 평가 지표를 선택하는 것은 후속 오류 분석(Error Analysis)과 모델 비교(Model Comparison)를 위한 신뢰할 수 있는 기반을 구축한다.

## 13.02 Regression Metrics [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

회귀 평가 지표(Regression Metrics)는 신경망(Neural Network)이 연속적인 수치값(Continuous Numerical Value)을 예측하는 능력을 평가하기 위해 사용되는 정량적 측정값(Quantitative Measurement)이다. 예측된 범주가 올바른지를 주로 분석하는 분류 평가 지표(Classification Metric)와 달리, 회귀 평가 지표는 예측 오류(Prediction Error)의 크기, 방향, 분포를 분석한다. 이러한 측정값은 수치 예측 과제(Numerical Prediction Task)에서 예측 정확도(Predictive Accuracy), 일반화 능력(Generalization Capability), 실제 응용 적합성(Practical Suitability)에 관한 필수적인 정보를 제공한다.

신경망 회귀(Neural Network Regression)는 온도 추정(Temperature Estimation), 중량 예측(Weight Prediction), 금융 예측(Financial Forecasting), 에너지 소비량(Energy Consumption), 장비 성능 저하(Equipment Degradation), 물리 시스템 모델링(Physical System Modeling)과 관련된 문제에 널리 적용된다. 각각의 응용 분야는 허용 가능한 예측 편차(Prediction Deviation)와 큰 오류로 인해 발생하는 결과에 대해 서로 다른 요구사항을 가진다. 따라서 회귀 평가 지표는 목표 변수(Target Variable)의 특성과 대상 응용 분야의 운영 목적(Operational Objective)에 따라 선택되어야 한다.

회귀 평가(Regression Evaluation)의 기반이 되는 기본적인 수량은 잔차(Residual)이며, 이는 실제 관측된 목표값(Observed Target Value)과 해당 예측값(Predicted Value) 사이의 차이로 정의된다. 이러한 정의에 따르면 양의 잔차(Positive Residual)는 과소 추정(Underestimation)을 나타내며, 음의 잔차(Negative Residual)는 과대 추정(Overestimation)을 나타낸다. 잔차를 분석하면 예측 정확도, 체계적 편향(Systematic Bias), 설명되지 않은 변동성(Unexplained Variability), 신경망이 학습한 표현(Learned Representation)의 잠재적 취약점에 관한 정보를 얻을 수 있다.

평균 절대 오차(Mean Absolute Error, MAE)는 예측값과 관측값 사이의 절대적인 차이에 대한 평균을 측정한다. 양의 편차(Positive Deviation)와 음의 편차(Negative Deviation)가 모두 음이 아닌 수량(Nonnegative Quantity)으로 변환되기 때문에 집계 과정에서 예측 오류가 서로 상쇄되지 않는다. 평균 절대 오차는 목표 변수와 동일한 물리적 단위(Physical Unit)로 표현되므로 엔지니어(Engineer)와 분야별 전문가(Domain Specialist)가 예측 성능을 직접적으로 해석해야 하는 경우 특히 유용하다.

평균 절대 오차의 중요한 특성은 예측 편차가 한 단위 증가할 때마다 최종 측정값에 동일하게 기여한다는 것이다. 따라서 평균 절대 오차는 제곱 오차 기반 평가 지표(Squared-error Metric)보다 극단적인 예측 오류(Extreme Prediction Error)에 덜 민감하다. 그러나 이러한 특성은 간헐적으로 발생하지만 운영상 중요한 실패(Operationally Significant Failure)를 강조하는 능력을 감소시킬 수도 있다. 따라서 평균 절대 오차는 큰 오류에 불균형적으로 높은 불이익을 부여하는 것보다 일반적인 예측 편차가 더 중요한 경우에 적합하다.

평균 제곱 오차(Mean Squared Error, MSE)는 예측값과 관측값 사이의 차이를 제곱한 후 그 평균을 계산한다. 개별 잔차(Individual Residual)를 제곱하면 상대적으로 큰 예측 오류에 불균형적으로 높은 중요도가 부여된다. 이러한 특성으로 인해 평균 제곱 오차는 상당한 편차가 특히 바람직하지 않은 응용 분야에서 유용하다. 그러나 극단적인 관측값(Extreme Observation)에 민감하기 때문에 상대적으로 적은 수의 큰 오류가 전체 평가 결과(Evaluation Result)에 상당한 영향을 미칠 수 있다.

평균 제곱 오차는 미분 가능(Differentiable)하며 예측 오류의 크기가 증가함에 따라 기울기(Gradient)도 증가하므로 신경망 학습 과정에서 손실 함수(Loss Function)로도 빈번하게 사용된다. 그럼에도 불구하고 평가 지표로 사용할 때는 신중한 해석이 필요하다. 평균 제곱 오차는 목표 변수의 단위를 제곱한 단위(Squared Target Unit)로 표현되기 때문에 예측 과제의 원래 물리적 단위(Original Physical Unit)로 직접 표현되는 측정값보다 수치적 의미를 직관적으로 이해하기 어려울 수 있다.

평균 제곱근 오차(Root Mean Squared Error, RMSE)는 평균 제곱 오차의 제곱근(Square Root)을 계산하여 얻는다. 이러한 변환(Transformation)은 큰 예측 편차가 미치는 강한 영향력을 유지하면서 목표 변수의 원래 측정 단위(Original Measurement Unit)를 복원한다. 평균 제곱근 오차는 상당한 오류에 대한 민감도(Sensitivity)와 물리적으로 의미 있는 단위에서의 비교적 직관적인 해석을 결합하기 때문에 공학적 응용 분야(Engineering Application)와 과학적 응용 분야(Scientific Application)에서 널리 사용된다.

평균 절대 오차와 평균 제곱근 오차를 비교하면 예측 오류 분포(Prediction Error Distribution)에 관한 유용한 정보를 얻을 수 있다. 동일한 잔차와 동일한 가중치(Weighting)를 사용하여 두 지표를 계산하는 경우 평균 제곱근 오차는 항상 평균 절대 오차보다 크거나 같다. 두 평가 지표 사이에 상당한 차이가 존재한다면 오류 크기(Error Magnitude)의 변동성이 크거나 비정상적으로 큰 예측 편차가 존재할 가능성이 있으며, 이러한 경우 잔차 분석(Residual Analysis)을 통한 추가적인 조사가 필요하다.

중앙값 절대 오차(Median Absolute Error, MedAE)는 절대 예측 편차의 산술 평균(Arithmetic Mean)이 아니라 중앙값(Median)을 측정한다. 중앙값은 극단적인 관측값에 상대적으로 민감하지 않기 때문에 일반적인 예측 성능(Typical Prediction Performance)을 강건하게 나타낼 수 있다. 그러나 중앙값 절대 오차는 소수의 샘플에 영향을 미치는 심각한 실패(Severe Failure)를 가릴 수 있다. 따라서 상대적으로 큰 오류와 잔차 분포(Residual Distribution)의 상위 영역(Upper Region)을 설명하는 평가 지표와 함께 해석해야 한다.

평균 오차(Mean Error, ME)는 평균 부호 오차(Mean Signed Error)라고도 하며, 관측값과 예측값 사이의 부호를 포함한 차이(Signed Difference)에 대한 평균을 측정한다. 평균 절대 오차 및 평균 제곱 오차와 달리 양의 잔차와 음의 잔차가 계산 과정에서 서로 상쇄될 수 있다. 따라서 평균 오차는 전반적인 예측 정확도를 측정하기보다는 체계적 예측 편향(Systematic Prediction Bias)을 식별하는 데 주로 유용하다. 평균 오차가 0에 가깝다고 해서 개별 예측(Individual Prediction)이 반드시 정확하다는 것을 의미하지는 않는다.

평균 절대 백분율 오차(Mean Absolute Percentage Error, MAPE)는 각각의 실제 관측값에 대한 상대적인 절대 예측 편차(Relative Absolute Prediction Deviation)를 나타낸다. 계산된 측정값은 일반적으로 백분율(Percentage)로 보고되므로 원래 목표 변수의 단위와 독립적으로 예측 오류를 해석할 수 있다. 평균 절대 백분율 오차는 절대적인 수치 편차(Absolute Numerical Deviation)보다 상대적 예측 정확도(Relative Prediction Accuracy)가 더 중요한 예측 응용 분야(Forecasting Application)와 비즈니스 응용 분야(Business Application)에서 특히 유용하다.

직관적인 해석에도 불구하고 평균 절대 백분율 오차는 중요한 수학적 한계(Mathematical Limitation)를 가진다. 실제 관측된 목표값이 0에 가까워지면 상대적으로 작은 절대 편차도 매우 큰 백분율 오차(Percentage Error)를 발생시킬 수 있다. 관측값이 정확히 0이면 일반적인 계산 방식에서는 값이 정의되지 않는다(Undefined). 또한 평균 절대 백분율 오차는 크기가 작은 목표값과 관련된 오류에 더 높은 가중치를 부여하므로 서로 다른 수치 범위(Heterogeneous Numerical Range)에 대한 평가 결과를 왜곡할 수 있다.

대칭 평균 절대 백분율 오차(Symmetric Mean Absolute Percentage Error, sMAPE)는 관측값과 예측값 모두의 크기를 사용하여 절대 예측 편차를 정규화(Normalization)함으로써 백분율 기반 평가(Percentage-based Evaluation)를 개선한다. 일반적인 수식에서는 0%에서 200% 사이의 값을 생성한다. 이러한 접근 방식은 기존 평균 절대 백분율 오차의 일부 한계를 완화하지만, 여전히 0에 가까운 값(Near-zero Value)에 민감하며 관측값과 예측값이 모두 0인 경우에 적용할 명시적인 계산 규칙(Explicit Convention)이 필요하다.

가중 절대 백분율 오차(Weighted Absolute Percentage Error, WAPE)는 절대 예측 오류의 합을 실제 관측된 목표값의 절댓값 합으로 나누어 계산한다. 이러한 집계 전략(Aggregation Strategy)은 각각의 관측값으로 독립적으로 나누는 연산을 방지하므로 개별적으로 0인 목표값(Zero-valued Target)을 처리할 수 있다. 그러나 전체 분모(Aggregate Denominator)가 0인 경우에는 가중 절대 백분율 오차도 정의되지 않으며, 목표값의 크기가 작은 샘플에서 나타나는 상대적으로 낮은 예측 성능을 가릴 수 있다.

결정계수(Coefficient of Determination)는 일반적으로 R 제곱(R-squared, R²)으로 표현되며, 실제 관측된 목표값의 평균을 기반으로 하는 기준 예측(Reference Prediction)과 비교하여 회귀 성능(Regression Performance)을 평가한다. 결정계수는 잔차 제곱합(Residual Sum of Squares, RSS)과 전체 제곱합(Total Sum of Squares, TSS)을 비교한다. 일반적인 평가 지표의 정의에 따르면 값이 1이면 완벽한 예측(Perfect Prediction)을 나타내며, 값이 0이면 평균 기반 기준 모델(Mean-based Reference Model)과 동일한 성능을 나타낸다.

음의 결정계수(Negative R-squared Value)는 평가된 예측 결과가 실제 관측된 목표값의 평균을 기반으로 하는 기준 예측보다 낮은 성능을 나타낸다는 것을 의미한다. 이러한 결과는 신경망을 이전에 접하지 않은 데이터셋(Unseen Dataset)에서 평가할 때 발생할 수 있으며, 불충분한 학습(Insufficient Learning), 부적절한 모델 용량(Model Capacity), 데이터 분포 차이(Distribution Difference)를 나타낼 수 있다. 결정계수는 목표값의 변동성(Target Variability)에도 의존하며, 모든 관측된 목표값이 동일한 경우 일반적인 수식에서는 수학적으로 정의되지 않는다.

정규화된 회귀 평가 지표(Normalized Regression Metric)는 서로 다른 수치적 척도(Numerical Scale) 또는 물리적 단위를 사용하는 예측 과제 사이의 비교를 용이하게 한다. 정규화된 평균 제곱근 오차(Normalized Root Mean Squared Error, NRMSE)는 평균 제곱근 오차를 목표값의 평균(Mean), 표준편차(Standard Deviation), 관측 범위(Observed Range) 등으로 나누어 계산할 수 있다. 그러나 이러한 정규화 전략(Normalization Strategy)은 서로 다른 해석을 제공하며 불안정한 분모(Unstable Denominator)를 발생시킬 수 있다. 따라서 의미 있고 재현 가능한 비교를 위해 선택된 정규화 절차를 명시적으로 문서화해야 한다.

잔차 분포 분석(Residual Distribution Analysis)은 회귀 평가의 범위를 집계된 수치적 측정값(Aggregate Numerical Measurement) 이상으로 확장한다. 부호를 포함한 잔차(Signed Residual)와 절대 잔차(Absolute Residual)의 분포를 조사하면 체계적 과소 추정(Systematic Underestimation), 과대 추정(Overestimation), 비대칭 오류 패턴(Asymmetric Error Pattern), 비정상적으로 큰 편차를 식별할 수 있다. 절대 오차의 90번째 또는 95번째 백분위수(Percentile)와 같은 분위수 기반 측정값(Quantile-based Measurement)은 상대적으로 불리한 조건에서의 예측 신뢰성(Prediction Reliability)에 관한 추가적인 정보를 제공한다.

이분산성(Heteroscedasticity)은 서로 다른 입력 조건(Input Condition)이나 목표값 범위(Target Range)에 따라 예측 오류의 크기 또는 분산(Variance)이 변화할 때 발생한다. 신경망은 작은 목표값에 대해서는 정확한 예측을 생성하면서 크기가 큰 목표값(High-magnitude Target)에 대해서는 상당히 큰 편차를 나타낼 수 있다. 대표적인 하위 그룹(Subgroup)과 수치 구간(Numerical Interval)에 걸쳐 회귀 평가 지표를 분석하면 이러한 조건부 성능 차이(Conditional Performance Difference)를 식별하고 모델에 대한 표적 개선(Targeted Improvement)을 지원할 수 있다.

다중 출력 회귀(Multi-output Regression)는 신경망이 여러 개의 연속 변수를 동시에 예측하기 때문에 추가적인 평가 과제(Evaluation Challenge)를 발생시킨다. 개별 출력(Individual Output)은 서로 다른 물리적 단위, 수치 범위(Numerical Range), 운영상 중요도(Operational Importance)를 가질 수 있다. 적절한 집계 전략을 적용하기 전에 출력별 회귀 평가 지표(Output-specific Regression Metric)를 계산하면 수치적 척도가 큰 변수가 전체 평가를 지배하는 것을 방지하고 개별 예측 능력(Individual Prediction Capability)을 더욱 명확하게 파악할 수 있다.

회귀 평가에는 응용 분야별 허용 기준(Application-specific Acceptance Criteria)을 반영하는 허용 오차 기반 측정값(Tolerance-based Measurement)도 포함할 수 있다. 예를 들어, 산업용 중량 추정 시스템(Industrial Weight Estimation System)은 예측 편차가 5그램의 허용 범위(Allowable Deviation) 이내에 포함되는 예측의 비율을 기준으로 평가할 수 있다. 이러한 측정값은 수치 예측 성능(Numerical Prediction Performance)을 운영 요구사항(Operational Requirement)과 직접적으로 연결하지만, 기존의 회귀 오차 지표(Regression Error Metric)를 대체하기보다는 보완하는 방식으로 사용되어야 한다.

신뢰할 수 있는 회귀 평가를 수행하려면 목표값 변환(Target Transformation), 측정 단위(Measurement Unit), 샘플 가중치(Sample Weighting), 집계 절차(Aggregation Procedure)의 일관성을 유지해야 한다. 학습 과정에서 목표값이 표준화(Standardization)되거나 로그 변환(Logarithmic Transformation)된 경우, 운영 평가 지표(Operational Metric)를 계산하기 전에 일반적으로 예측값을 원래 목표값의 척도(Original Target Scale)로 복원해야 한다. 또한 배치 크기(Batch Size)가 서로 다르거나 비선형 변환(Nonlinear Transformation)이 포함된 경우에는 평가 배치(Evaluation Batch) 전반에 걸쳐 평가 지표를 올바르게 집계해야 한다.

궁극적으로 효과적인 회귀 평가(Regression Evaluation)를 수행하려면 단일 수치 점수(Numerical Score)에 의존하기보다는 상호 보완적인 여러 측정값을 활용해야 한다. 평균 절대 오차(MAE), 평균 제곱 오차(MSE), 평균 제곱근 오차(RMSE), 백분율 기반 오차(Percentage-based Error), 결정계수(R-squared), 잔차 통계(Residual Statistics), 허용 오차 기반 평가 지표(Tolerance-based Metric)는 신경망 예측 동작(Neural Network Prediction Behavior)의 서로 다른 측면을 설명한다. 이러한 측정값을 체계적인 오류 분석(Systematic Error Analysis)과 결합하면 실제 회귀 응용 분야에서 모델 비교(Model Comparison), 일반화 평가(Generalization Assessment), 지속적인 개선(Continuous Improvement)을 수행하기 위한 신뢰할 수 있는 기반을 구축할 수 있다.

## 13.03 Confusion Matrix and Error Table [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

혼동 행렬(Confusion Matrix)과 오류 테이블(Error Table)은 집계된 평가 지표(Aggregate Evaluation Metric)를 넘어 신경망(Neural Network)의 예측 동작(Predictive Behavior)을 분석하기 위한 기본적인 도구이다. 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), 회귀 오차 측정값(Regression Error Measurement)은 모델 성능에 대한 정량적 요약(Quantitative Summary)을 제공하지만, 개별 예측이 어떻게 실패하는지를 완전히 설명하지는 못한다. 상세한 오류 분석(Error Analysis)은 체계적 취약점(Systematic Weakness), 예측 오류 사이의 관계, 모델 신뢰성(Model Reliability)을 개선할 수 있는 기회를 드러낸다.

혼동 행렬(Confusion Matrix)은 분류 과제(Classification Task)에서 실제 클래스 레이블(Actual Class Label)과 예측 클래스 레이블(Predicted Class Label) 사이의 관계를 구조적으로 표현한 것이다. 각 행렬 요소(Matrix Element)는 실제 범주와 예측 범주의 특정 조합에 해당하는 샘플의 개수를 나타낸다. 분류 결과(Classification Outcome)를 체계적으로 구성함으로써 혼동 행렬은 올바른 예측(Correct Prediction), 잘못된 예측(Incorrect Prediction), 클래스별 성능(Class-specific Performance)을 이해하기 위한 종합적인 기반을 제공한다.

이진 분류(Binary Classification)에서 혼동 행렬은 참 양성(True Positive, TP), 참 음성(True Negative, TN), 거짓 양성(False Positive, FP), 거짓 음성(False Negative, FN)을 나타내는 네 가지 요소로 구성된다. 참 양성과 참 음성은 올바른 분류 결과에 해당하며, 거짓 양성과 거짓 음성은 서로 다른 유형의 예측 실패(Prediction Failure)를 나타낸다. 이러한 네 가지 수량은 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), 특이도(Specificity) 및 기타 다양한 분류 평가 지표(Classification Metric)를 계산하기 위한 수학적 기반(Mathematical Foundation)을 형성한다.

혼동 행렬의 해석(Interpretation)은 행(Row)과 열(Column)을 배치하는 데 사용되는 규칙(Convention)에 따라 달라진다. 일반적으로 채택되는 규칙은 실제 클래스 레이블을 행에 배치하고 예측 클래스 레이블을 열에 배치하는 것이다. 이러한 배열 방식에서는 대각선 요소(Diagonal Element)가 올바른 예측을 나타내며, 비대각선 요소(Off-diagonal Element)는 분류 오류(Classification Error)를 나타낸다. 평가 결과(Evaluation Result)가 잘못 해석되는 것을 방지하기 위해 선택된 행렬 방향(Matrix Orientation)을 명시적으로 문서화해야 한다.

다중 클래스 분류(Multiclass Classification)에서 혼동 행렬은 목표 범주(Target Category)의 개수에 대응하는 차원(Dimension)을 가진 정사각 행렬 구조(Square Matrix Structure)로 확장된다. 각각의 대각선 요소는 특정 클래스에 속하는 샘플 중 올바르게 분류된 샘플의 개수를 나타낸다. 비대각선 요소는 한 범주에 속하는 샘플이 다른 범주로 얼마나 빈번하게 잘못 할당되는지를 보여주며, 서로 다른 클래스 사이의 관계와 학습된 결정 경계(Learned Decision Boundary)에 대한 상세한 분석을 가능하게 한다.

표준 단일 레이블 분류(Standard Single-label Classification)에서 혼동 행렬의 모든 요소를 합한 값은 평가된 전체 샘플 수(Total Number of Evaluated Samples)에 해당한다. 특정 행의 합(Row Sum)은 해당 클래스에 실제로 속하는 샘플의 개수를 나타내며, 특정 열의 합(Column Sum)은 해당 클래스로 예측된 샘플의 개수를 나타낸다. 이러한 관계는 유용한 일관성 검사(Consistency Check)를 제공하며 클래스별 평가 지표(Class-specific Evaluation Metric)의 계산을 지원한다.

원시 혼동 행렬(Raw Confusion Matrix)은 절대 샘플 수(Absolute Sample Count)를 제공하며, 이는 분류 오류의 수치적 발생 빈도(Numerical Frequency)와 운영상 영향(Operational Impact)을 이해하는 데 유용하다. 그러나 클래스 분포(Class Distribution)가 심각하게 불균형한 경우 다수 클래스(Majority Class)와 관련된 큰 수치가 전체 해석을 지배할 수 있다. 정규화된 혼동 행렬(Normalized Confusion Matrix)은 선택된 전체 합계에 대한 상대적 비율(Proportion)로 분류 결과를 표현함으로써 이러한 한계를 해결한다.

행 단위 정규화(Row-wise Normalization)는 각 행렬 요소를 해당 클래스에 실제로 속하는 전체 샘플 수로 나누어 계산한다. 일반적인 행렬 배치 규칙에 따르면 대각선 요소는 클래스별 재현율(Class-specific Recall)을 나타내며, 비대각선 요소는 다른 범주로 잘못 할당된 샘플의 비율을 나타낸다. 이러한 정규화 방법(Normalization Method)은 샘플 빈도(Sample Frequency)가 상당히 다른 클래스 사이의 인식 성능(Recognition Performance)을 비교하는 데 특히 유용하다.

열 단위 정규화(Column-wise Normalization)는 각 행렬 요소를 해당 클래스로 할당된 전체 예측 수로 나누어 계산한다. 따라서 대각선 요소는 클래스별 정밀도(Class-specific Precision)를 나타내며, 비대각선 요소는 잘못된 예측의 구성(Composition of Incorrect Predictions)을 설명한다. 행 정규화 혼동 행렬(Row-normalized Confusion Matrix)과 열 정규화 혼동 행렬(Column-normalized Confusion Matrix)을 비교하면 탐지 누락(Missed Detection), 잘못된 할당(Incorrect Assignment), 예측 범주의 신뢰성(Reliability of Predicted Categories)에 대한 상호 보완적인 관점을 확보할 수 있다.

혼동 행렬은 비대칭 분류 오류(Asymmetric Classification Error)를 식별하는 데 특히 유용하다. 신경망은 특정 범주의 샘플을 다른 범주로 빈번하게 잘못 분류하면서도 반대 방향에서는 거의 오류를 발생시키지 않을 수 있다. 이러한 비대칭성(Asymmetry)은 불균등한 클래스 분포(Unequal Class Distribution), 중첩된 특징 표현(Overlapping Feature Representation), 샘플 다양성(Sample Diversity)의 차이 또는 학습된 특징 공간(Learned Feature Space)의 특정 영역에 유리하게 형성된 결정 경계 특성(Decision Boundary Characteristics)으로 인해 발생할 수 있다.

클래스별 혼동 패턴(Class-specific Confusion Pattern)은 신경망의 표현 능력(Representational Capacity)에 존재하는 한계를 드러낼 수 있다. 유사한 시각적 특성(Visual Characteristics), 수치적 특성(Numerical Characteristics), 의미론적 특성(Semantic Characteristics)을 공유하는 범주 사이에서는 상당한 상호 혼동(Mutual Confusion)이 발생할 수 있다. 이러한 관계를 조사하면 추가적인 판별 특징(Discriminative Feature), 개선된 신경망 아키텍처(Neural Network Architecture), 더욱 대표성 있는 학습 샘플(Representative Training Sample), 수정된 분류 목적(Classification Objective)이 체계적인 예측 오류를 감소시킬 수 있는지를 판단할 수 있다.

혼동 행렬은 분류 결정 임계값(Classification Decision Threshold)과도 밀접한 관계를 가진다. 이진 분류에서 임계값을 변경하면 참 양성, 거짓 양성, 참 음성, 거짓 음성의 개수가 변화한다. 서로 다른 임계값에서 생성된 혼동 행렬을 비교하면 엔지니어는 대안적인 의사결정 정책(Alternative Decision Policy)이 초래하는 운영상 결과(Operational Consequence)를 조사하고, 서로 상충하는 오류 유형(Competing Error Type) 사이에서 적절한 균형을 선택할 수 있다.

산업용 분류 시스템(Industrial Classification System)에서 거짓 양성과 거짓 음성은 서로 다른 운영상 결과를 초래하는 경우가 많다. 정상 제품(Normal Product)을 결함 제품(Defective Product)으로 잘못 식별하면 검사 비용(Inspection Cost)과 재료 낭비(Material Waste)가 증가할 수 있으며, 결함 제품을 정상 제품으로 잘못 판정하면 품질(Quality)이나 안전성(Safety)이 저하될 수 있다. 따라서 혼동 행렬 분석(Confusion Matrix Analysis)은 모든 잘못된 예측을 동일하게 중요한 것으로 처리하기보다는 응용 분야별 오류 비용(Domain-specific Error Cost)을 반영해야 한다.

혼동 행렬이 실제 범주와 예측 범주 사이의 관계를 요약하는 반면, 오류 테이블(Error Table)은 개별 예측 결과(Individual Prediction Outcome)에 관한 상세한 정보를 보존한다. 일반적으로 오류 테이블에는 샘플 식별자(Sample Identifier), 실제 정답 레이블(Ground-truth Label), 예측 레이블(Predicted Label), 신뢰도 점수(Confidence Score), 오류 표시자(Error Indicator), 관련 메타데이터(Metadata)가 포함된다. 이러한 샘플 수준 표현(Sample-level Representation)은 집계된 통계적 측정값(Aggregate Statistical Measurement)만으로는 충분히 설명할 수 없는 특정 실패 사례를 엔지니어가 조사할 수 있도록 한다.

효과적인 오류 테이블은 여러 평가 실험(Evaluation Experiment)에 걸쳐 일관된 구조(Consistent Structure)를 유지해야 한다. 각각의 레코드(Record)는 식별 가능한 평가 샘플(Evaluation Sample)에 대응해야 하며, 해당 예측 결과를 재현하는 데 충분한 정보를 포함해야 한다. 데이터셋 버전(Dataset Version), 모델 체크포인트 식별자(Model Checkpoint Identifier), 전처리 구성(Preprocessing Configuration), 평가 설정(Evaluation Setting)은 기록된 결과와 연계하여 관리함으로써 추적성(Traceability)과 재현 가능한 오류 분석(Reproducible Error Analysis)을 지원해야 한다.

분류 과제에서 오류 테이블에는 예측 확률(Predicted Probability), 대안 클래스 순위(Alternative Class Ranking), 가장 높은 점수를 가진 범주 사이의 차이(Score Difference)가 포함될 수 있다. 이러한 추가적인 측정값은 모호한 예측(Ambiguous Prediction)과 높은 신뢰도를 가진 잘못된 의사결정(Confidently Incorrect Decision)을 구분하는 데 도움이 된다. 경쟁하는 클래스 점수 사이의 차이가 작으면 결정 경계 부근의 불확실성(Uncertainty)을 나타낼 수 있으며, 높은 신뢰도를 가진 잘못된 예측은 모델이나 데이터셋에 더욱 심각한 결함(Deficiency)이 존재함을 나타낼 수 있다.

회귀 오류 테이블(Regression Error Table)은 유사한 원칙을 따르지만 범주 할당(Categorical Assignment)이 아닌 수치적 예측 편차(Numerical Prediction Deviation)에 중점을 둔다. 일반적인 레코드에는 실제 관측 목표값(Observed Target Value), 예측값(Predicted Value), 부호를 포함한 잔차(Signed Residual), 절대 오차(Absolute Error), 제곱 오차(Squared Error), 수학적으로 적절한 경우의 상대 오차(Relative Error)가 포함된다. 이러한 측정값은 체계적 예측 편향(Systematic Prediction Bias), 극단적 편차(Extreme Deviation), 수치적 목표값 범위(Numerical Target Range)에 따른 성능 차이를 상세하게 조사할 수 있도록 지원한다.

예측 오류의 크기(Prediction Error Magnitude) 또는 잘못된 예측의 신뢰도(Incorrect Prediction Confidence)에 따라 오류 테이블을 정렬하는 것은 모델 실패(Model Failure)를 조사하기 위한 실용적인 출발점이 된다. 가장 큰 회귀 편차(Regression Deviation) 또는 가장 높은 신뢰도를 가진 분류 오류(Classification Error)와 관련된 샘플은 특별한 주의가 필요한 경우가 많다. 그러나 비정상적이거나 극단적인 관측값(Extreme Observation)에만 의존하여 결론을 도출하는 것을 방지하기 위해 일반적인 실패 사례(Ordinary Failure Case)를 대표하는 샘플도 함께 조사해야 한다.

오류 범주화(Error Categorization)는 관측 가능한 특성(Observable Characteristics)이나 추정되는 원인(Suspected Cause)에 따라 개별 예측 실패를 의미 있는 그룹으로 구성하는 과정이다. 일반적인 오류 범주에는 부정확한 주석(Inaccurate Annotation), 불충분한 특징 정보(Insufficient Feature Information), 모호한 클래스 정의(Ambiguous Class Definition), 분포 변화(Distribution Shift), 손상된 입력(Corrupted Input), 불충분한 학습 데이터 포괄 범위(Inadequate Training Coverage)가 포함된다. 일관된 오류 범주를 유지하면 반복적으로 발생하는 문제를 정량화하고 발생 빈도와 운영상 중요도에 따라 개선 조치(Corrective Action)의 우선순위를 설정할 수 있다.

하위 그룹 분석(Subgroup Analysis)은 예측 결과를 상황별 메타데이터(Contextual Metadata)와 연계함으로써 오류 테이블의 활용 범위를 확장한다. 실제 응용 분야에서 관련 메타데이터에는 센서 식별자(Sensor Identifier), 데이터 취득 조건(Acquisition Condition), 환경 특성(Environmental Characteristics), 제품 범주(Product Category), 수치적 운영 범위(Numerical Operating Range)가 포함될 수 있다. 이러한 하위 그룹 내에서 오류를 집계하면 전체 평가 데이터셋에서 만족스러운 결과를 나타내더라도 특정 조건에서 신경망 성능이 저하되는 상황을 식별할 수 있다.

혼동 행렬과 오류 테이블은 전체 평가 데이터셋(Evaluation Dataset)에 걸쳐 일관되게 수집된 예측 결과로부터 생성되어야 한다. 클래스 순서(Class Ordering), 레이블 매핑(Label Mapping), 결정 임계값(Decision Threshold), 샘플 가중치(Sample Weight), 무시 대상 레이블(Ignored Label)은 전체 평가 과정에서 일관되게 유지되어야 한다. 잘못된 레이블 인덱싱(Label Indexing)이나 일관되지 않은 집계 절차(Aggregation Procedure)는 기반 신경망이 정확한 예측을 생성하는 경우에도 오해를 유발하는 혼동 패턴(Misleading Confusion Pattern)을 발생시킬 수 있다.

다중 레이블 분류(Multilabel Classification)는 개별 샘플이 여러 범주에 동시에 속할 수 있으므로 특화된 혼동 행렬 분석(Specialized Confusion Matrix Analysis)이 필요하다. 일반적인 다중 클래스 혼동 행렬(Multiclass Confusion Matrix)에 의존하기보다는 각각의 레이블에 대해 독립적인 이진 혼동 행렬(Binary Confusion Matrix)을 구성할 수 있다. 이러한 레이블별 혼동 행렬(Label-specific Confusion Matrix)은 개별 인식 능력(Individual Recognition Capability)의 평가를 지원하며, 오류 테이블은 예측 레이블 조합(Predicted Label Combination)과 실제 레이블 조합(Actual Label Combination) 사이의 관계에 관한 정보를 보존한다.

비교 오류 분석(Comparative Error Analysis)은 서로 다른 신경망 아키텍처, 학습 구성(Training Configuration), 모델 체크포인트(Model Checkpoint)에 따라 예측 실패가 어떻게 변화하는지를 조사한다. 공통 샘플 식별자(Common Sample Identifier)를 사용하여 오류 테이블을 정렬하고 대응시키면 엔지니어는 수정된 예측(Corrected Prediction), 새롭게 발생한 실패(Newly Introduced Failure), 지속적인 취약점(Persistent Weakness)을 식별할 수 있다. 이러한 접근 방식은 전체 정확도(Overall Accuracy)나 평균 예측 오차(Average Prediction Error)의 변화만을 비교하는 것보다 모델 개선(Model Improvement)에 관한 더욱 상세한 증거를 제공한다.

혼동 행렬과 오류 테이블 분석을 통해 얻어진 결과는 후속 모델 개발(Subsequent Model Development)을 안내해야 한다. 특정 클래스 사이에서 빈번하게 발생하는 혼동은 표적 데이터 수집(Targeted Data Collection)이나 레이블링 정책(Labeling Policy)의 수정을 유도할 수 있으며, 체계적인 회귀 편차(Systematic Regression Deviation)는 개선된 특징 스케일링(Feature Scaling)이나 수정된 손실 함수(Loss Function)를 요구할 수 있다. 제안된 개선 사항은 독립적인 테스트 데이터셋(Independent Test Dataset)을 기준으로 의사결정을 반복적으로 최적화하지 않으면서 통제된 실험(Controlled Experiment)을 통해 검증되어야 한다.

궁극적으로 혼동 행렬(Confusion Matrix)과 오류 테이블(Error Table)은 집계 수준(Aggregate Level)과 개별 샘플 수준(Individual Sample Level) 모두에서 신경망의 예측 실패를 이해하기 위한 상호 보완적인 프레임워크(Complementary Framework)를 구축한다. 혼동 행렬은 분류 결과 사이의 관계를 설명하며, 오류 테이블은 근본적인 원인(Underlying Cause)을 조사하는 데 필요한 상세한 증거(Detailed Evidence)를 제공한다. 이러한 도구를 평가 워크플로우(Evaluation Workflow)에 통합하면 체계적인 디버깅(Systematic Debugging), 신뢰할 수 있는 모델 비교(Reliable Model Comparison), 지속적인 성능 개선(Continuous Performance Improvement)을 지원할 수 있다.

## 13.04 Calibration and Uncertainty [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

확률 보정(Calibration)과 불확실성 추정(Uncertainty Estimation)은 예측 정확도(Predictive Accuracy)만으로는 신뢰할 수 있는 의사결정(Decision-making)을 보장할 수 없기 때문에 신경망 평가(Neural Network Evaluation)의 필수 구성 요소이다. 신경망은 대부분의 평가 샘플을 올바르게 분류하면서도 잘못된 예측에 과도한 신뢰도를 부여할 수 있다. 확률 보정은 예측 확률(Predicted Probability)이 실제 관측 결과(Observed Outcome)와 일치하는지를 분석하며, 불확실성 추정은 개별 예측(Individual Prediction)과 관련된 한계 및 변동성(Variability)을 조사한다.

신경망은 일반적으로 소프트맥스(Softmax)와 시그모이드(Sigmoid) 같은 출력 활성화 함수(Output Activation Function)를 통해 신뢰도 점수(Confidence Score)를 생성한다. 이러한 함수는 추정 확률(Estimated Probability)로 해석할 수 있는 값을 생성하지만, 그 출력값이 자동으로 예측의 정확성을 나타내는 신뢰할 수 있는 측정값이 되는 것은 아니다. 학습 목적(Training Objective), 모델 복잡도(Model Complexity), 데이터셋 특성(Dataset Characteristics), 최적화 절차(Optimization Procedure)는 예측 신뢰도와 실제 예측 성능 사이의 관계에 영향을 미칠 수 있다.

잘 보정된 분류 모델(Well-calibrated Classification Model)은 비교 가능한 예측 집단에서 실제 관측 빈도(Observed Frequency)에 대응하는 확률 추정값(Probability Estimate)을 생성한다. 예를 들어, 약 0.8의 신뢰도 점수가 부여된 샘플 중 약 80%가 올바르게 분류되어야 한다. 따라서 확률 보정은 개별 예측의 정확성보다는 예측 신뢰도(Predicted Confidence)와 경험적 정답률(Empirical Correctness) 사이의 통계적 일치(Statistical Agreement)를 설명한다.

과신(Overconfidence)은 신경망이 올바른 예측의 실제 관측 가능성보다 높은 확률을 부여할 때 발생한다. 반대로 과소 신뢰(Underconfidence)는 예측 확률이 해당 경험적 정답률(Empirical Correctness Rate)보다 체계적으로 낮을 때 발생한다. 두 조건 모두 신뢰도 기반 의사결정 정책(Confidence-based Decision Policy)의 효과를 감소시킬 수 있지만, 잘못된 예측이 상당한 운영상 결과(Operational Consequence)를 초래하는 경우에는 과신이 특히 중요한 문제가 된다.

확률 보정(Calibration)과 판별 능력(Discrimination)은 예측 성능의 서로 다른 측면을 나타낸다. 판별 능력은 신경망이 범주를 구별하거나 샘플의 순위를 올바르게 결정하는 능력을 설명하는 반면, 확률 보정은 확률 추정값의 신뢰성(Reliability)을 평가한다. 분류기(Classifier)는 높은 정확도(Accuracy)와 우수한 ROC-AUC 성능을 달성하면서도 낮은 확률 보정 성능을 나타낼 수 있다. 이는 이러한 특성을 독립적으로 평가하는 것이 중요하다는 것을 보여준다.

신뢰도 다이어그램(Reliability Diagram)은 예측 신뢰도와 실제 관측된 예측 정확도(Observed Prediction Accuracy) 사이의 관계를 시각적으로 표현한다. 평가 샘플(Evaluation Sample)은 신뢰도 구간(Confidence Interval)으로 분할되며, 각 구간 내에서 평균 신뢰도(Average Confidence)와 경험적 정확도(Empirical Accuracy)를 계산한다. 완벽하게 보정된 모델(Perfectly Calibrated Model)은 대각선 관계(Diagonal Relationship)를 따르며, 대각선으로부터의 편차는 모델이 과신 또는 과소 신뢰를 나타내는 영역을 의미한다.

기대 보정 오차(Expected Calibration Error, ECE)는 사전에 정의된 신뢰도 구간에 걸쳐 발생하는 확률 보정 불일치(Calibration Discrepancy)를 요약한다. 기대 보정 오차는 각 구간에서 관측된 정확도와 평균 신뢰도 사이의 절대 차이(Absolute Difference)에 대한 가중 평균(Weighted Average)을 계산한다. 각 구간에 부여되는 가중치(Weight)는 전체 평가 샘플 중 해당 구간에 포함된 샘플의 비율에 대응하므로 관측된 신뢰도 분포(Confidence Distribution) 전반에 걸친 확률 보정 성능을 나타낼 수 있다.

기대 보정 오차는 평가 과정에서 고려해야 하는 몇 가지 중요한 한계(Limitation)를 가진다. 수치적 결과는 신뢰도 구간의 개수, 구간 경계(Interval Boundary), 평가 샘플의 분포에 따라 달라진다. 고정 폭 구간(Fixed-width Interval)은 서로 크게 다른 개수의 샘플을 포함할 수 있으며, 샘플 수가 적은 구간(Sparsely Populated Interval)은 신뢰하기 어려운 추정값을 생성할 수 있다. 적응형 구간 분할(Adaptive Binning)은 이러한 한계 중 일부를 해결하는 데 도움이 된다.

최대 보정 오차(Maximum Calibration Error, MCE)는 여러 신뢰도 구간에 걸쳐 예측 신뢰도와 경험적 정확도 사이에서 발생하는 가장 큰 절대 불일치(Absolute Discrepancy)를 측정한다. 평균적인 확률 보정 동작을 강조하는 기대 보정 오차와 달리, 최대 보정 오차는 관측된 확률 보정 성능이 가장 낮은 영역(Worst Calibration Region)을 강조한다. 그러나 개별 신뢰도 구간에 상대적으로 적은 수의 평가 샘플이 포함된 경우 샘플링 변동성(Sampling Variability)에 민감할 수 있다.

음의 로그 우도(Negative Log-Likelihood, NLL)는 신경망이 실제 관측 결과에 부여한 확률을 평가한다. 올바른 결과에 낮은 확률을 부여하는 예측에는 상당한 불이익(Penalty)이 적용되므로, 이 지표는 높은 신뢰도를 가진 잘못된 의사결정(Confidently Incorrect Decision)에 민감하다. 음의 로그 우도는 확률적 예측 품질(Probabilistic Prediction Quality)을 평가하는 적정 점수 규칙(Proper Scoring Rule)이지만, 그 값에는 확률 보정 성능과 예측 판별 능력(Predictive Discrimination)이 모두 반영된다.

브라이어 점수(Brier Score)는 확률적 분류 성능(Probabilistic Classification Performance)을 평가하기 위한 또 다른 방법을 제공한다. 이진 분류(Binary Classification)에서는 예측된 양성 클래스 확률(Positive-class Probability)과 실제 관측된 이진 결과(Binary Outcome) 사이의 차이를 제곱한 후 평균을 계산한다. 낮은 브라이어 점수는 더욱 우수한 확률적 예측을 나타낸다. 이 지표는 확률 보정과 판별 능력의 특성을 모두 포함하며, 클래스 확률 벡터(Class Probability Vector)를 사용하여 다중 클래스 분류(Multiclass Classification)로 확장할 수 있다.

온도 스케일링(Temperature Scaling)은 신경망의 확률 보정 성능을 개선하기 위해 널리 사용되는 후처리 기법(Post-processing Technique)이다. 소프트맥스 함수를 적용하기 전에 출력 로짓(Output Logit)의 척도를 조정하는 양의 스칼라 온도 매개변수(Positive Scalar Temperature Parameter)를 도입한다. 온도 값이 1보다 크면 일반적으로 더욱 완만한 확률 분포(Softer Probability Distribution)가 생성되며, 1보다 작으면 더욱 뚜렷한 확률 분포(Sharper Probability Distribution)가 생성된다. 양의 스칼라 스케일링에서는 예측 클래스의 순위(Predicted Class Ranking)가 변경되지 않는다.

온도 매개변수(Temperature Parameter)는 별도의 확률 보정 데이터셋(Calibration Dataset)을 사용하여 최적화해야 하며, 일반적으로 음의 로그 우도를 최소화하는 방식으로 수행한다. 최적화 이후에는 보정된 모델(Calibrated Model)을 독립적인 테스트 데이터셋(Independent Test Dataset)에서 평가해야 한다. 온도 스케일링은 연산 비용(Computational Cost)이 낮고 효과적인 경우가 많지만, 단일 전역 매개변수(Global Parameter)만으로는 클래스별 보정 오류(Class-specific Calibration Error)나 분포 변화(Distribution Shift)로 인해 발생하는 변화를 충분히 수정하지 못할 수 있다.

기타 확률 보정 기법(Calibration Technique)에는 플랫 스케일링(Platt Scaling), 등장 회귀(Isotonic Regression), 클래스 의존적 보정 방법(Class-dependent Calibration Method)이 포함된다. 플랫 스케일링은 예측 점수(Prediction Score)에 대한 시그모이드 기반 변환(Sigmoid-based Transformation)을 학습하는 반면, 등장 회귀는 예측 점수와 관측 결과 사이의 유연한 단조 매핑(Monotonic Mapping)을 추정한다. 더욱 유연한 방법은 복잡한 확률 보정 패턴(Calibration Pattern)을 표현할 수 있지만, 일반적으로 과적합(Overfitting)의 위험을 줄이기 위해 충분한 확률 보정 데이터가 필요하다.

불확실성 추정(Uncertainty Estimation)은 신경망이 서로 다른 조건에서 얼마나 확신을 가지고 예측할 수 있는지를 조사함으로써 확률적 평가(Probabilistic Evaluation)의 범위를 확장한다. 낮은 최대 예측 확률(Maximum Predicted Probability)은 모호성(Ambiguity)을 나타낼 수 있지만, 기존의 신뢰도 점수가 반드시 모든 불확실성의 원인(Source of Uncertainty)을 포착하는 것은 아니다. 신뢰할 수 있는 불확실성 추정을 위해서는 관측값 자체에 내재된 변동성과 모델이 획득한 지식의 한계(Limitation of Acquired Knowledge)를 구분해야 한다.

우연적 불확실성(Aleatoric Uncertainty)은 데이터 생성 과정(Data Generation Process)에 내재된 변동성 또는 모호성을 나타낸다. 센서 잡음(Sensor Noise), 측정 오차(Measurement Error), 중첩된 클래스 특성(Overlapping Class Characteristics), 불완전한 관측(Incomplete Observation)은 동일한 관측 조건에서 추가적인 학습 샘플을 수집하는 것만으로는 제거할 수 없는 불확실성을 발생시킬 수 있다. 그럼에도 불구하고 개선된 센싱(Improved Sensing)이나 추가적인 정보성 입력 특징(Informative Input Feature)을 활용하면 개별 예측과 관련된 불확실성을 감소시킬 수 있다.

인식론적 불확실성(Epistemic Uncertainty)은 신경망이 학습 과정에서 획득한 지식의 한계를 나타낸다. 이는 불충분한 학습 데이터 포괄 범위(Insufficient Training Coverage), 익숙하지 않은 입력 패턴(Unfamiliar Input Pattern), 제한된 모델 용량(Limited Model Capacity), 모델 매개변수(Model Parameter)에 대한 불확실성으로 인해 발생할 수 있다. 제거할 수 없는 우연적 불확실성(Irreducible Aleatoric Uncertainty)과 달리, 인식론적 불확실성은 추가적인 대표성 있는 학습 데이터(Representative Training Data), 개선된 모델링 가정(Modeling Assumption), 더욱 유익한 학습 절차(Learning Procedure)를 통해 감소시킬 수 있다.

예측 엔트로피(Predictive Entropy)는 예측 확률 분포(Predicted Probability Distribution)와 관련된 불확실성에 대한 정량적 측정값(Quantitative Measurement)을 제공한다. 단일 범주에 확률이 집중된 분포는 상대적으로 낮은 엔트로피(Low Entropy)를 가지는 반면, 여러 범주에 유사한 확률을 할당하는 분포는 높은 엔트로피(High Entropy)를 가진다. 그러나 예측 엔트로피만으로는 우연적 불확실성과 인식론적 불확실성을 신뢰성 있게 구분할 수 없으며, 익숙하지 않은 입력(Unfamiliar Input)의 탐지를 보장할 수도 없다.

몬테카를로 드롭아웃(Monte Carlo Dropout, MC Dropout)은 반복적인 추론 연산(Repeated Inference Operation) 중에도 드롭아웃(Dropout)을 활성화된 상태로 유지함으로써 예측 불확실성(Predictive Uncertainty)을 추정한다. 각각의 순전파(Forward Pass)는 서로 다르게 무작위로 샘플링된 드롭아웃 구성(Dropout Configuration)을 사용하여 동일한 입력에 대한 여러 예측값을 생성한다. 평균 예측값(Mean Prediction)은 근사적인 예측 추정값(Approximate Predictive Estimate)을 제공하며, 개별 예측 사이의 변동성은 모델과 관련된 불확실성에 관한 정보를 제공한다.

심층 앙상블(Deep Ensemble)은 독립적으로 학습된 여러 신경망의 예측 결과를 결합하여 불확실성을 추정한다. 초기화(Initialization), 학습 순서(Training Order), 모델 구성(Model Configuration)의 차이는 다양한 예측 동작(Diverse Predictive Behavior)을 생성할 수 있다. 앙상블 구성원(Ensemble Member) 사이의 일치(Agreement)는 상대적으로 안정적인 예측(Stable Prediction)을 나타낼 수 있으며, 상당한 불일치(Disagreement)는 불확실성을 드러낼 수 있다. 그러나 앙상블 방법은 학습 비용(Training Cost), 메모리 요구사항(Memory Requirement), 추론 연산량(Inference Computation)을 증가시킨다.

베이지안 신경망(Bayesian Neural Network, BNN)은 모델 매개변수를 고정된 매개변수 값(Fixed Parameter Value)으로만 표현하는 대신 확률 분포(Probability Distribution)를 통해 표현한다. 가능한 매개변수 구성(Parameter Configuration)에 대해 적분(Integration)을 수행하여 예측값을 얻으며, 이를 통해 모델 매개변수에 대한 불확실성이 예측 분포(Predictive Distribution)에 반영되도록 한다. 대규모 신경망에서는 정확한 베이지안 추론(Exact Bayesian Inference)이 일반적으로 연산 측면에서 다루기 어렵기 때문에 실제 구현에서는 근사 추론 기법(Approximate Inference Technique)에 의존한다.

회귀 불확실성 추정(Regression Uncertainty Estimation)은 연속적인 수치 출력(Continuous Numerical Output) 주변의 분포 또는 구간을 예측하는 데 중점을 둔다. 신경망은 기대 목표값(Expected Target Value)과 조건부 분산(Conditional Variance)을 함께 추정하여 입력 조건에 따라 예측 불확실성이 달라지도록 할 수 있다. 이러한 이분산 회귀 모델(Heteroscedastic Regression Model)은 측정 잡음(Measurement Noise)이나 목표값의 변동성(Target Variability)이 전체 운영 범위(Operating Range)에 걸쳐 상당히 변화하는 경우 특히 유용하다.

예측 구간 평가(Prediction Interval Evaluation)는 불확실성 구간(Uncertainty Interval)이 의도된 포함률 수준(Coverage Level)에 따라 실제 관측 목표값을 포함하는지를 조사한다. 예를 들어, 명목상 95% 예측 구간(Nominal 95% Prediction Interval)은 관련 평가 조건에서 미래 관측값(Future Observation)의 약 95%를 포함해야 한다. 지나치게 넓은 구간은 높은 포함률(High Coverage)을 달성하면서도 제한적인 실용적 정보만을 제공할 수 있으므로, 구간 포함률(Interval Coverage)은 구간 폭(Interval Width)과 함께 고려되어야 한다.

적합 예측(Conformal Prediction)은 적절한 교환 가능성 가정(Exchangeability Assumption)하에서 통계적 포함률 보장(Statistical Coverage Guarantee)을 가지는 예측 구간(Prediction Interval) 또는 분류 예측 집합(Classification Prediction Set)을 구성하기 위한 프레임워크를 제공한다. 적합 예측은 확률 보정 데이터를 사용하여 예측 오류 또는 비적합도 점수(Nonconformity Score)를 기반으로 임계값(Threshold)을 결정한다. 그러나 일반적인 적합 예측의 보장은 조건부 보장(Conditional Guarantee)이 아닌 주변적 보장(Marginal Guarantee)이며, 상당한 분포 변화가 발생하는 경우 유효성이 유지되지 않을 수 있다.

분포 외 평가(Out-of-distribution Evaluation, OOD Evaluation)는 신경망이 학습 분포(Training Distribution)와 다른 입력을 접할 때 불확실성 측정값(Uncertainty Measurement)이 증가하는지를 조사한다. 최대 예측 확률(Maximum Predicted Probability), 예측 엔트로피(Predictive Entropy), 앙상블 불일치(Ensemble Disagreement), 기타 불확실성 점수(Uncertainty Score)는 익숙하지 않은 입력의 탐지(Unfamiliar-input Detection)를 지원할 수 있다. 그럼에도 불구하고 단일 불확실성 측정값이 모든 가능한 분포 변화나 이전에 접하지 않은 운영 조건에서 신뢰할 수 있는 탐지를 보장하는 것은 아니다.

신뢰도 인식 의사결정(Confidence-aware Decision-making)은 확률 보정과 불확실성 추정값을 활용하여 예측을 수용(Acceptance)할 것인지, 거부(Rejection)할 것인지, 추가 분석(Additional Analysis) 대상으로 전달할 것인지를 결정한다. 선택적 예측 시스템(Selective Prediction System)은 불확실성이 사전에 정의된 임계값(Predefined Threshold)을 초과하는 경우 의사결정을 보류(Abstention)할 수 있다. 예측 적용률(Prediction Coverage)과 오류 위험(Error Risk) 사이의 관계를 평가하면 이러한 예측 거부 정책(Rejection Policy)이 운영 신뢰성(Operational Reliability)을 개선하는지를 판단할 수 있다.

신뢰할 수 있는 확률 보정 및 불확실성 평가(Calibration and Uncertainty Evaluation)를 수행하려면 데이터셋 분할(Dataset Partitioning), 확률 변환(Probability Transformation), 평가 지표 정의(Metric Definition), 실험 절차(Experimental Procedure)의 일관성을 유지해야 한다. 확률 보정 매개변수(Calibration Parameter)는 최종 테스트 데이터셋을 사용하여 최적화해서는 안 되며, 불확실성 추정값은 대표적인 하위 그룹(Representative Subgroup)과 운영 조건(Operating Condition)에 걸쳐 평가되어야 한다. 불확실성 추정에 반복 추론이나 여러 신경망이 필요한 경우에는 추가 연산 부담(Computational Overhead)도 측정해야 한다.

궁극적으로 확률 보정(Calibration)과 불확실성 추정(Uncertainty Estimation)은 신경망 예측의 신뢰성을 평가함으로써 기존의 분류 평가 지표(Classification Metric)와 회귀 평가 지표(Regression Metric)를 보완한다. 신뢰도 다이어그램(Reliability Diagram), 보정 오차(Calibration Error), 적정 점수 규칙(Proper Scoring Rule), 예측 분포(Predictive Distribution), 불확실성 추정 방법(Uncertainty Estimation Method)은 모델 동작(Model Behavior)에 대한 서로 다른 관점을 제공한다. 이러한 요소를 평가 워크플로우(Evaluation Workflow)에 통합하면 신뢰도 인식 의사결정(Confidence-aware Decision-making), 체계적인 오류 분석(Systematic Error Analysis), 신뢰할 수 있는 모델 비교(Reliable Model Comparison)를 지원할 수 있다.

## 13.05 Ablation Study [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

제거 실험(Ablation Study)은 신경망(Neural Network) 또는 해당 학습 구성(Training Configuration) 내에서 개별 구성 요소(Individual Component)의 기여도를 조사하기 위해 사용되는 체계적인 실험 방법(Systematic Experimental Method)이다. 통제된 조건(Controlled Condition)에서 선택된 구성 요소를 제거(Removal), 대체(Replacement), 수정(Modification)함으로써 연구자는 이러한 변화가 예측 성능(Predictive Performance)에 어떠한 영향을 미치는지를 분석할 수 있다. 제거 실험은 모델 동작(Model Behavior)을 이해하고 특정 설계 결정(Design Decision)의 타당성을 판단하기 위한 경험적 증거(Empirical Evidence)를 제공한다.

신경망은 일반적으로 여러 아키텍처 구성 요소(Architectural Component), 활성화 함수(Activation Function), 정규화 방법(Normalization Method), 최적화 전략(Optimization Strategy), 규제 기법(Regularization Technique)을 포함한다. 전체 구성(Complete Configuration)이 만족스러운 성능을 달성하더라도 집계된 평가 지표(Aggregate Evaluation Metric)만으로는 각각의 구성 요소가 기여하는 정도를 독립적으로 설명할 수 없다. 제거 실험은 기준 구성(Reference Configuration)과 체계적으로 수정된 대안 구성(Modified Alternative Configuration) 사이의 통제된 비교(Controlled Comparison)를 통해 이러한 한계를 해결한다.

일반적으로 기준 모델(Baseline Model)이라고 불리는 기준 구성(Reference Configuration)은 제거 실험의 기반을 제공한다. 기준 구성은 하이퍼파라미터(Hyperparameter)와 평가 설정(Evaluation Setting)이 문서화된 명확한 신경망 아키텍처(Neural Network Architecture) 및 학습 절차(Training Procedure)를 나타내야 한다. 재현 가능한 기준 모델(Reproducible Baseline)을 확립하는 것은 필수적이다. 기준 성능(Reference Performance)의 불일치는 후속 실험 비교(Experimental Comparison)의 신뢰성을 저하시키거나 결과 해석을 어렵게 만들 수 있기 때문이다.

일반적인 제거 실험(Ablation Experiment)은 다른 실험 조건(Experimental Condition)을 가능한 한 일관되게 유지하면서 하나의 구성 요소를 수정한다. 예를 들어, 다층 신경망(Multilayer Neural Network)에서 나머지 아키텍처와 학습 구성을 유지한 상태로 정규화 계층(Normalization Layer)을 제거할 수 있다. 수정된 모델(Modified Model)을 기준 모델과 비교하면 정규화가 수렴 동작(Convergence Behavior), 예측 정확도(Predictive Accuracy), 일반화 성능(Generalization Performance)에 기여하는 정도를 독립적으로 분석하는 데 도움이 된다.

아키텍처 제거 실험(Architectural Ablation)은 신경망 내부의 구조적 구성 요소(Structural Component)가 가지는 중요성을 조사한다. 잔차 연결(Residual Connection), 은닉 계층(Hidden Layer), 어텐션 메커니즘(Attention Mechanism), 특징 융합 모듈(Feature Fusion Module), 특화 처리 분기(Specialized Processing Branch)를 개별적으로 제거하거나 대체할 수 있다. 이러한 실험은 아키텍처 복잡도(Architectural Complexity)가 의미 있는 예측 성능 향상에 기여하는지, 또는 학습 과제의 성능을 실질적으로 개선하지 않으면서 불필요한 추가 연산 부담(Computational Overhead)을 발생시키는지를 판단하는 데 도움이 된다.

활성화 함수 제거 실험(Activation Function Ablation)은 서로 다른 비선형 변환(Nonlinear Transformation)이 신경망 동작에 어떠한 영향을 미치는지를 분석한다. 정류 선형 유닛(Rectified Linear Unit, ReLU)을 사용하는 기준 구성은 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU), 시그모이드 가중 선형 유닛(Sigmoid Linear Unit, SiLU), 쌍곡 탄젠트(Hyperbolic Tangent, Tanh) 함수와 같은 대안과 비교할 수 있다. 이러한 비교에서는 활성화 함수와 초기화 전략(Initialization Strategy) 사이의 상호작용을 고려하면서 예측 성능, 수렴 속도(Convergence Speed), 기울기 안정성(Gradient Stability), 연산 요구사항(Computational Requirement)을 분석해야 한다.

정규화 제거 실험(Normalization Ablation)은 배치 정규화(Batch Normalization), 계층 정규화(Layer Normalization), 그룹 정규화(Group Normalization)와 같은 기법의 기여도를 평가한다. 정규화 계층을 제거하거나 대체하면 활성화 분포(Activation Distribution), 기울기 전파(Gradient Propagation), 최적화 안정성(Optimization Stability)에 영향을 미칠 수 있다. 이러한 이점이 모든 아키텍처 구성에서 반드시 동시에 발생하는 것은 아니므로 실험 결과에서는 학습 효율성(Training Efficiency)의 개선과 최종 일반화 성능(Final Generalization Performance)의 개선을 구분해야 한다.

규제 제거 실험(Regularization Ablation)은 드롭아웃(Dropout), 가중치 감쇠(Weight Decay), 데이터 증강(Data Augmentation), 조기 종료(Early Stopping)와 같은 기법이 일반화 성능에 어떠한 영향을 미치는지를 조사한다. 규제 구성 요소(Regularization Component)를 제거하면 학습 정확도(Training Accuracy)가 향상되는 반면 검증 성능(Validation Performance)이나 테스트 성능(Test Performance)은 저하될 수 있다. 학습 결과와 평가 결과를 함께 분석하면 조사 대상 기법이 과적합(Overfitting)을 효과적으로 제어하는지, 또는 모델에 과도한 제약(Excessive Constraint)을 부과하는지를 판단할 수 있다.

최적화 제거 실험(Optimization Ablation)은 최적화 알고리즘(Optimization Algorithm), 학습률 스케줄(Learning Rate Schedule), 모멘텀 메커니즘(Momentum Mechanism), 기울기 클리핑(Gradient Clipping)의 영향을 분석한다. 서로 다른 알고리즘은 서로 다른 하이퍼파라미터 설정(Hyperparameter Setting)에서 더 나은 성능을 나타낼 수 있으므로 최적화 전략 사이의 비교에는 신중한 실험 설계(Experimental Design)가 필요하다. 동일한 설정을 유지하면 특정 효과를 독립적으로 분석할 수 있는 반면, 개별적으로 조정된 구성(Independently Tuned Configuration)은 달성 가능한 성능(Achievable Performance)을 더욱 공정하게 비교할 수 있도록 한다.

손실 함수 제거 실험(Loss Function Ablation)은 서로 다른 학습 목적(Training Objective)이 학습된 표현(Learned Representation)과 예측 동작(Prediction Behavior)에 어떠한 영향을 미치는지를 조사한다. 분류 모델(Classification Model)은 표준 교차 엔트로피(Standard Cross-Entropy), 가중 교차 엔트로피(Weighted Cross-Entropy), 초점 손실(Focal Loss)을 사용하여 평가할 수 있으며, 회귀 모델(Regression Model)은 제곱 오차(Squared Error), 절대 오차(Absolute Error), 후버 손실(Huber Loss)을 비교할 수 있다. 이러한 실험은 학습 손실값(Training Loss Value)에만 의존하기보다는 과제별 평가 지표(Task-specific Metric)를 분석해야 한다.

데이터 관련 제거 실험(Data-related Ablation)은 개별 입력 특징(Input Feature), 데이터 소스(Data Source), 전처리 연산(Preprocessing Operation), 데이터 증강 전략(Data Augmentation Strategy)의 기여도를 평가한다. 선택된 입력 변수(Input Variable)나 학습 데이터 부분집합(Training Subset)을 제거하면 어떠한 정보가 예측 성능에 가장 크게 기여하는지를 확인할 수 있다. 그러나 상관관계를 가진 특징(Correlated Feature)은 서로의 역할을 보완할 수 있으므로 단일 특징을 제거하는 것만으로는 해당 특징이 학습 과정에서 가지는 전체 중요도(Feature Importance)를 반드시 밝혀낼 수 있는 것은 아니다.

제거 실험은 신경망의 깊이(Network Depth), 은닉 계층의 너비(Hidden-layer Width), 매개변수 개수(Parameter Count)를 체계적으로 수정함으로써 신경망 용량(Neural Network Capacity)을 조사할 수도 있다. 이러한 실험은 표현 능력(Representational Capacity), 최적화 난이도(Optimization Difficulty), 연산 비용(Computational Cost), 일반화(Generalization) 사이의 관계를 파악하는 데 도움이 된다. 모델 용량(Model Capacity)을 증가시키면 초기에는 성능이 향상될 수 있지만, 추가적인 복잡도는 궁극적으로 수확 체감(Diminishing Returns)이나 바람직하지 않은 자원 소비(Resource Consumption)를 초래할 수 있다.

구성 요소 제거(Component Removal)는 유효한 연산 동작(Valid Computational Behavior)을 유지할 수 있도록 신중하게 구현되어야 한다. 특정 계층을 제거하면 신경망 전체의 텐서 차원(Tensor Dimension), 매개변수 개수(Parameter Count), 활성화 분포(Activation Distribution), 기울기 전달 경로(Gradient Pathway)가 변경될 수 있다. 따라서 대체 연산(Replacement Operation)이나 호환 가능한 아키텍처 조정(Compatible Architectural Adjustment)이 필요할 수 있다. 이러한 수정은 실험 결과의 해석을 복잡하게 만드는 추가적인 효과(Additional Effect)를 발생시킬 수 있으므로 반드시 문서화해야 한다.

제거 실험이 신경망의 아키텍처나 학습 절차를 변경하는 경우에는 일반적으로 재학습(Retraining)이 필요하다. 이미 학습된 모델에서 특정 구성 요소를 단순히 비활성화하는 것은 해당 구성 요소가 없는 상태에서 달성할 수 있는 성능이 아니라 기존 구성 내에서 해당 구성 요소가 가지는 즉각적인 중요도(Immediate Importance)를 측정하는 것이다. 재학습 기반 제거 실험(Retraining-based Ablation)과 추론 시점 제거 실험(Inference-time Ablation)은 서로 다른 실험적 질문(Experimental Question)에 대한 답을 제공하므로 상호 교환 가능한 절차(Interchangeable Procedure)로 간주해서는 안 된다.

실험의 공정성(Experimental Fairness)을 확보하려면 데이터셋 분할(Dataset Partition), 전처리 절차(Preprocessing Procedure), 평가 지표(Evaluation Metric), 체크포인트 선택 정책(Checkpoint Selection Policy)을 일관되게 유지해야 한다. 학습 시간(Training Duration), 연산 예산(Computational Budget), 하이퍼파라미터 탐색 노력(Hyperparameter Search Effort)의 차이는 교란 요인(Confounding Factor)을 발생시킬 수 있다. 연구자는 실험의 목적이 동일한 조건에서 구성 요소를 비교하는 것인지, 또는 동등한 자원 제약(Resource Constraint)하에서 독립적으로 최적화된 구성을 비교하는 것인지를 명시적으로 정의해야 한다.

무작위 초기화(Random Initialization), 데이터 샘플링(Data Sampling), 확률적 최적화(Stochastic Optimization)는 제거 실험 결과에 상당한 변동성(Variability)을 발생시킬 수 있다. 따라서 단일 실험 실행(Single Experimental Run)에서 관측된 성능 차이는 조사 대상 구성 요소의 기여도가 아니라 무작위 변동(Random Variation)을 반영할 수 있다. 여러 난수 시드(Random Seed)를 사용하여 실험을 반복하고 평균 성능(Mean Performance)과 표준편차(Standard Deviation)를 보고하면 관측된 차이를 해석하기 위한 더욱 강력한 증거를 확보할 수 있다.

통계 분석(Statistical Analysis)은 성능 차이가 상대적으로 작은 경우 제거 실험의 신뢰성을 더욱 향상시킬 수 있다. 신뢰구간(Confidence Interval), 대응 비교(Paired Comparison), 적절한 통계적 검정(Statistical Test)은 실험 측정값(Experimental Measurement)과 관련된 불확실성(Uncertainty)을 파악하는 데 도움이 된다. 그러나 측정 가능한 성능 개선이 추가적인 연산 복잡도(Computational Complexity)나 구현 비용(Implementation Cost)을 정당화하기에는 지나치게 작을 수 있으므로 통계적 유의성(Statistical Significance)은 실질적 유의성(Practical Significance)과 함께 해석되어야 한다.

구성 요소 간 상호작용(Component Interaction)은 기존의 단일 구성 요소 제거 실험(Single-component Ablation)이 가지는 중요한 한계이다. 특정 정규화 기법은 특정 활성화 함수나 최적화 전략과 결합될 때만 상당한 이점을 제공할 수 있다. 따라서 각각의 구성 요소를 독립적으로 제거하면 두 구성 요소의 결합된 기여도(Combined Contribution)를 완전히 설명하지 못하는 결과가 나타날 수 있다. 요인 실험(Factorial Experiment)과 선택적인 다중 구성 요소 제거 실험(Multi-component Ablation)은 이러한 의존 관계(Dependency)를 조사하는 데 도움이 된다.

점진적 제거 실험(Progressive Ablation)은 일련의 구성에 걸쳐 모델 성능이 어떻게 변화하는지를 분석하기 위해 구성 요소를 순차적으로 제거하거나 추가한다. 최소 아키텍처(Minimal Architecture)에서 시작하여 구성 요소를 점진적으로 추가하면 개별 설계 결정의 점진적 이점(Incremental Benefit)을 확인할 수 있다. 그러나 이러한 기여도는 수정 순서(Order of Modification)에 따라 달라질 수 있으므로 구성 요소가 서로 상호작용하거나 보완하는 경우에는 실험 결과에 대한 신중한 해석(Careful Interpretation)이 필요하다.

제거 실험의 평가는 단일 예측 성능 지표(Predictive Performance Metric)를 넘어 확장되어야 한다. 분류 정확도(Classification Accuracy), 정밀도(Precision), 재현율(Recall), F1 점수(F1-score), 회귀 오차(Regression Error), 확률 보정 측정값(Calibration Measurement), 강건성 지표(Robustness Indicator)는 구성 요소 제거로 인해 발생하는 서로 다른 결과를 드러낼 수 있다. 전체 정확도(Overall Accuracy)를 향상시키는 수정이 동시에 소수 클래스 재현율(Minority-class Recall)을 감소시키거나 예측 불확실성(Prediction Uncertainty)을 증가시키고, 까다로운 운영 조건에서 성능 저하(Performance Degradation)를 발생시킬 수도 있다.

연산 효율성(Computational Efficiency)은 제거 실험 분석(Ablation Analysis)의 또 다른 중요한 평가 차원(Evaluation Dimension)이다. 매개변수 개수(Parameter Count), 부동소수점 연산량(Floating-point Operations, FLOPs), 추론 지연시간(Inference Latency), 처리량(Throughput), 메모리 소비량(Memory Consumption), 학습 시간(Training Duration)은 예측 성능과 함께 측정되어야 한다. 연산 요구사항을 상당히 증가시키면서 미미한 정확도 개선(Marginal Accuracy Improvement)만을 제공하는 구성 요소는 자원 제약이 있는 배포 환경(Resource-constrained Deployment Environment)에 적합하지 않을 수 있다.

상세한 오류 분석(Detailed Error Analysis)은 개별 수정 사항이 어떠한 샘플이나 운영 조건에 영향을 미치는지를 드러냄으로써 제거 실험 결과를 보완한다. 혼동 행렬(Confusion Matrix), 회귀 잔차(Regression Residual), 샘플 수준 오류 테이블(Sample-level Error Table)은 새롭게 발생한 실패(Newly Introduced Failure), 수정된 예측(Corrected Prediction), 지속적인 취약점(Persistent Weakness)을 식별할 수 있다. 이러한 관측 결과는 집계 성능(Aggregate Performance)이 변화하는 이유와 조사 대상 구성 요소가 운영상 중요한 한계(Operationally Important Limitation)를 해결하는지를 설명하는 데 도움이 된다.

제거 실험 결과(Ablation Result)는 기준 모델, 수정된 구성 요소, 학습 설정(Training Setting), 난수 시드(Random Seed), 연산 예산(Computational Budget), 평가 결과(Evaluation Outcome)를 식별할 수 있는 구조화된 실험 기록(Structured Experimental Record)을 통해 문서화되어야 한다. 기준 모델 대비 성능 차이(Performance Difference)와 함께 절대 성능값(Absolute Performance Value)을 보고하면 결과의 해석 가능성(Interpretability)이 향상된다. 부정적 결과(Negative Result) 역시 아키텍처와 학습 설계 결정에 관한 유용한 증거를 제공하므로 성공하지 못한 수정 사항도 함께 문서화해야 한다.

제거 실험 결과의 해석은 조사된 실험 조건(Investigated Experimental Condition)의 범위 내에서 이루어져야 한다. 특정 데이터셋이나 신경망 아키텍처에서 불필요한 것으로 나타난 구성 요소가 다른 응용 분야에서는 상당한 이점(Substantial Benefit)을 제공할 수 있다. 따라서 개별 실험 결과를 보편적으로 적용할 수 있는 설계 원칙(Universally Applicable Design Principle)으로 제시하기보다는 데이터셋 특성(Dataset Characteristics), 모델 용량(Model Capacity), 학습 예산(Training Budget), 구성 요소 간 상호작용을 고려하여 결론을 도출해야 한다.

궁극적으로 제거 실험(Ablation Study)은 신경망 설계(Neural Network Design)를 가정 중심 활동(Assumption-driven Activity)에서 증거 기반 엔지니어링 프로세스(Evidence-based Engineering Process)로 전환한다. 통제된 구성 요소 수정(Controlled Component Modification), 재현 가능한 실험(Reproducible Experiment), 통계적 평가(Statistical Evaluation), 연산 분석(Computational Analysis), 상세한 오류 조사(Detailed Error Investigation)는 모델 동작에 관한 상호 보완적인 증거(Complementary Evidence)를 제공한다. 제거 실험을 평가 워크플로우(Evaluation Workflow)에 통합하면 타당성이 입증된 아키텍처 의사결정(Justified Architectural Decision), 효율적인 모델 개발(Efficient Model Development), 신뢰할 수 있는 모델 비교(Reliable Model Comparison)를 지원할 수 있다.

## 13.06 Model Comparison Report [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

모델 비교 보고서(Model Comparison Report)는 여러 신경망 구성(Neural Network Configuration)의 예측 성능(Predictive Performance), 연산 효율성(Computational Efficiency), 신뢰성(Reliability), 실용적 적합성(Practical Suitability)을 요약하는 구조화된 평가 문서(Structured Evaluation Document)이다. 주요 목적은 실험 결과(Experimental Result)를 모델 선택(Model Selection)을 위한 의미 있는 증거로 전환하는 것이다. 단순히 가장 높은 정확도를 가진 모델을 식별하는 것이 아니라 경쟁하는 대안 모델(Competing Alternative Model)을 평가하기 위한 종합적인 기반을 확립한다.

비교 과정(Comparison Process)은 평가 목적(Evaluation Objective)과 대상 응용 분야의 요구사항(Application Requirement)을 정의하는 것에서 시작한다. 서로 다른 응용 분야에서는 분류 정확도(Classification Accuracy), 회귀 정밀도(Regression Precision), 추론 지연시간(Inference Latency), 메모리 효율성(Memory Efficiency), 예측 신뢰성(Prediction Reliability)을 우선적으로 고려할 수 있다. 명확하게 설정된 평가 목적은 임의적인 성능 순위(Arbitrary Performance Ranking)나 개별적인 통계 측정값이 아닌 관련 운영 요구사항(Operational Requirement)에 따라 후보 모델을 평가하도록 한다.

일반적으로 기준 모델(Baseline Model)이라고 불리는 참조 모델(Reference Model)은 비교 평가(Comparative Evaluation)를 위한 일관된 기반을 제공한다. 기준 모델은 일반적인 신경망 아키텍처(Neural Network Architecture), 기존 운영 모델(Production Model), 이전에 검증된 구성(Previously Validated Configuration)을 나타낼 수 있다. 각각의 후보 모델(Candidate Model)은 아키텍처 수정(Architectural Modification)이나 대안적인 학습 전략(Alternative Training Strategy)이 의미 있는 성능 개선을 제공하는지를 판단하기 위해 이러한 기준 모델과 비교되어야 한다.

실험 일관성(Experimental Consistency)은 신뢰할 수 있는 모델 비교 보고서를 작성하기 위한 필수 조건이다. 후보 모델은 동일한 데이터셋 분할(Dataset Partition), 호환 가능한 전처리 절차(Preprocessing Procedure), 일관된 레이블 정의(Label Definition), 동등한 평가 프로토콜(Evaluation Protocol)을 사용하여 평가되어야 한다. 실험 조건(Experimental Condition)의 차이는 기반 신경망 아키텍처와 독립적으로 측정된 성능에 영향을 미칠 수 있으므로 명시적으로 문서화해야 한다.

보고서는 재현성(Reproducibility)을 지원할 수 있도록 각각의 후보 모델에 대한 아키텍처와 학습 구성(Training Configuration)을 충분히 상세하게 설명해야 한다. 관련 정보에는 신경망 깊이(Network Depth), 은닉 계층 너비(Hidden-layer Width), 활성화 함수(Activation Function), 정규화 방법(Normalization Method), 손실 함수(Loss Function), 최적화 알고리즘(Optimization Algorithm), 규제 기법(Regularization Technique)이 포함된다. 데이터셋 버전(Dataset Version), 체크포인트 식별자(Checkpoint Identifier), 난수 시드(Random Seed), 소프트웨어 환경(Software Environment)도 함께 기록해야 한다.

분류 모델 비교(Classification Model Comparison)는 일반적으로 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), 특이도(Specificity), F1 점수(F1-score), 곡선 아래 면적 기반 평가 지표(Area-based Evaluation Metric)를 포함한다. 불균형 분류 문제(Imbalanced Classification Problem)에서는 매크로 평균 지표(Macro-averaged Metric), 균형 정확도(Balanced Accuracy), 정밀도-재현율 분석(Precision-Recall Analysis)이 전체 정확도보다 더욱 유용한 비교 정보를 제공할 수 있다. 선택된 평가 지표는 분류 과제(Classification Task)의 특성과 서로 다른 예측 오류(Prediction Error)가 초래하는 결과를 반영해야 한다.

회귀 모델 비교(Regression Model Comparison)는 일반적으로 평균 절대 오차(Mean Absolute Error, MAE), 평균 제곱 오차(Mean Squared Error, MSE), 평균 제곱근 오차(Root Mean Squared Error, RMSE), 결정계수(Coefficient of Determination, R²)를 포함한다. 중앙값 절대 오차(Median Absolute Error), 평균 부호 오차(Mean Signed Error)와 같은 추가적인 측정값은 강건성(Robustness)과 체계적 예측 편향(Systematic Prediction Bias)의 차이를 드러낼 수 있다. 모든 회귀 평가 지표는 일관된 목표값 단위(Target Unit), 평가 샘플(Evaluation Sample), 집계 절차(Aggregation Procedure)를 사용하여 계산해야 한다.

집계된 평가 지표(Aggregate Evaluation Metric)는 상세한 클래스별 성능(Class-specific Performance) 및 하위 그룹별 성능(Subgroup-specific Performance) 측정값으로 보완되어야 한다. 우수한 전체 정확도(Overall Accuracy)를 달성한 모델도 소수 클래스(Minority Class)나 충분히 대표되지 않은 운영 조건(Underrepresented Operating Condition)에서는 낮은 성능을 나타낼 수 있다. 의미 있는 하위 그룹(Subgroup)에 걸쳐 성능을 보고하면 평가 결과가 단일 수치값으로 요약될 때 숨겨질 수 있는 취약점(Weakness)을 식별하는 데 도움이 된다.

혼동 행렬(Confusion Matrix)은 후보 신경망 사이의 분류 오류 패턴(Classification Error Pattern)을 비교하기 위한 유용한 증거를 제공한다. 비대각선 요소(Off-diagonal Element)의 차이는 특정 모델이 특정 범주 사이의 혼동을 감소시키는지 또는 새롭게 발생시키는지를 보여준다. 원시 혼동 행렬(Raw Confusion Matrix)과 정규화된 혼동 행렬(Normalized Confusion Matrix)은 절대 오류 빈도(Absolute Error Frequency)를 클래스별 인식 성능(Class-specific Recognition Performance) 및 예측 신뢰성과 구분함으로써 비교 분석(Comparative Analysis)을 지원할 수 있다.

샘플 수준 오류 테이블(Sample-level Error Table)은 공통 샘플 식별자(Common Sample Identifier)를 통해 예측 결과를 대응시킴으로써 더욱 상세한 비교를 가능하게 한다. 엔지니어는 모든 모델에서 올바르게 예측된 샘플, 지속적으로 잘못 분류된 샘플, 모델마다 서로 다른 예측 결과를 나타내는 샘플을 조사할 수 있다. 이러한 비교는 후보 모델이 지속적인 취약점(Persistent Weakness)을 해결하는지, 또는 단순히 한 유형의 예측 오류를 다른 유형의 예측 오류로 대체하는지를 판단하는 데 도움이 된다.

회귀 잔차 분석(Regression Residual Analysis)은 수치 예측 모델(Numerical Prediction Model) 사이의 차이를 조사하기 위한 상호 보완적인 방법을 제공한다. 목표값 범위(Target Range)에 걸쳐 부호를 포함한 잔차(Signed Residual), 절대 오차(Absolute Error), 오차 분포(Error Distribution)를 비교하면 체계적인 과대 추정(Systematic Overestimation), 과소 추정(Underestimation), 극단적 관측값(Extreme Observation)에 대한 민감도(Sensitivity)를 확인할 수 있다. 이러한 분석 결과는 유사한 평균 회귀 오차(Average Regression Error)를 가진 모델이 상당히 다른 운영 동작(Operational Behavior)을 나타내는 이유를 설명하는 데 도움이 된다.

예측 확률(Predicted Probability)이 후속 의사결정(Downstream Decision)에 영향을 미치는 경우에는 확률 보정 측정값(Calibration Measurement)이 포함되어야 한다. 기대 보정 오차(Expected Calibration Error, ECE), 음의 로그 우도(Negative Log-Likelihood, NLL), 브라이어 점수(Brier Score)는 확률적 예측 품질(Probabilistic Prediction Quality)에 대한 상호 보완적인 관점을 제공한다. 분류 정확도가 다소 낮더라도 확률 보정 성능이 상당히 우수한 모델은 신뢰할 수 있는 신뢰도 추정값(Confidence Estimate)과 선택적 예측 정책(Selective Prediction Policy)에 의존하는 응용 분야에 더욱 적합할 수 있다.

불확실성 추정(Uncertainty Estimation)과 강건성 평가(Robustness Evaluation)는 모델 비교의 범위를 기존의 예측 성능 평가 이상으로 확장한다. 후보 모델은 잡음이 포함된 입력(Noisy Input), 익숙하지 않은 관측값(Unfamiliar Observation), 분포 변화(Distribution Shift), 까다로운 환경 조건(Challenging Environmental Condition)에서 평가되어야 한다. 예측 엔트로피(Predictive Entropy), 앙상블 불일치(Ensemble Disagreement), 예측 구간 포함률(Prediction Interval Coverage)을 평가하면 표준 평가 조건(Standard Evaluation Condition)에서는 명확하게 드러나지 않는 신뢰성의 차이를 확인할 수 있다.

학습 동작(Training Behavior)은 후보 신경망의 실용적 특성(Practical Characteristics)에 관한 추가적인 정보를 제공한다. 학습 및 검증 손실 추이(Training and Validation Loss Trajectory), 수렴 속도(Convergence Speed), 기울기 안정성(Gradient Stability), 하이퍼파라미터 설정에 대한 민감도(Hyperparameter Sensitivity)는 최적화하기 어려운 모델을 식별하는 데 도움이 된다. 서로 다른 초기화(Initialization) 조건에서도 일관되게 수렴하는 모델은 광범위한 수동 조정(Manual Tuning)이 필요한 모델보다 높은 개발 신뢰성(Development Reliability)을 제공할 수 있다.

연산 효율성(Computational Efficiency)은 특히 신경망이 자원 제약 환경(Resource-constrained Environment)에서 사용될 경우 주요 평가 차원(Evaluation Dimension)이 된다. 매개변수 개수(Parameter Count), 모델 저장 크기(Model Storage Size), 부동소수점 연산량(Floating-point Operations, FLOPs), 메모리 소비량(Memory Consumption), 추론 지연시간(Inference Latency), 처리량(Throughput)은 예측 정확도와 함께 측정되어야 한다. 이러한 측정값은 후보 모델이 요구하는 추가 연산 자원(Computational Resource)을 성능 개선 효과가 정당화할 수 있는지를 판단하는 데 도움이 된다.

추론 성능(Inference Performance)은 명확하게 문서화된 하드웨어 및 소프트웨어 조건(Hardware and Software Condition)에서 측정되어야 한다. 프로세서 아키텍처(Processor Architecture), 가속기 유형(Accelerator Type), 수치 정밀도(Numerical Precision), 배치 크기(Batch Size), 입력 차원(Input Dimension), 추론 프레임워크(Inference Framework)는 측정된 지연시간과 처리량에 상당한 영향을 미칠 수 있다. 일관되지 않은 실행 환경(Execution Environment)에서 수행된 비교는 서로 다른 신경망 아키텍처의 본질적인 연산 효율성(Intrinsic Computational Efficiency)에 대해 잘못된 결론을 초래할 수 있다.

지연시간 측정(Latency Measurement)은 평균 실행 시간(Average Execution Time)과 반복적인 추론 연산(Repeated Inference Operation)에서 발생하는 변동성(Variability)을 모두 고려해야 한다. 중앙값 지연시간(Median Latency)과 95번째 또는 99번째 백분위수(95th or 99th Percentile)와 같은 상위 백분위수 측정값(Upper-percentile Measurement)을 보고하면 실행시간 동작(Runtime Behavior)을 더욱 종합적으로 이해할 수 있다. 이러한 측정값은 간헐적인 지연(Occasional Delay)이 평균 처리 속도(Average Processing Speed)보다 더 중요한 결과를 초래할 수 있는 실시간 시스템(Real-time System)에서 특히 중요하다.

신경망 구성을 비교할 때는 학습 효율성(Training Efficiency)도 고려해야 한다. 전체 학습 시간(Total Training Duration), 가속기 활용률(Accelerator Utilization), 메모리 요구사항(Memory Requirement), 연산 예산(Computational Budget)은 개발 비용(Development Cost)에 관한 정보를 제공한다. 상당히 낮은 학습 자원 요구량으로 유사한 예측 성능을 달성하는 모델은 빈번한 재학습(Frequent Retraining), 지속적 학습(Continuous Learning), 대규모 실험(Large-scale Experimentation)이 필요한 경우 더욱 적합할 수 있다.

반복 실험 실행(Repeated Experimental Run)은 신경망 학습에서 발생하는 확률적 변동(Stochastic Variation)을 고려함으로써 모델 비교의 신뢰성을 향상시킨다. 무작위 초기화(Random Initialization), 데이터 순서(Data Ordering), 최적화 동작(Optimization Behavior)은 동일한 구성을 사용하더라도 서로 다른 결과를 생성할 수 있다. 평균 성능(Mean Performance), 표준편차(Standard Deviation), 실험 반복 횟수(Number of Experimental Repetitions)를 보고하면 일관된 성능 개선(Consistent Improvement)과 우연히 발생한 유리한 결과(Isolated Favorable Result)를 구분하는 데 도움이 된다.

통계 분석(Statistical Analysis)은 후보 모델이 상대적으로 작은 성능 차이(Performance Difference)를 나타내는 경우 추가적인 증거를 제공한다. 신뢰구간(Confidence Interval)과 적절한 대응 통계 비교(Paired Statistical Comparison)는 관측된 성능 개선이 실험 변동성(Experimental Variability)을 초과할 가능성이 있는지를 판단하는 데 도움이 된다. 그럼에도 불구하고 통계적 유의성(Statistical Significance)은 실질적 유의성(Practical Significance) 및 대상 응용 분야의 운영 요구사항과 함께 해석되어야 한다.

아키텍처 또는 학습 절차의 수정이 후보 모델의 성능에 기여하는 경우 제거 실험 결과(Ablation Study Result)가 모델 비교 보고서에 포함되어야 한다. 구성 요소 제거(Component Removal) 또는 대체(Component Replacement)를 포함하는 통제된 실험(Controlled Experiment)은 어떠한 설계 결정(Design Decision)이 측정 가능한 이점(Measurable Benefit)을 제공하는지를 설명하는 데 도움이 된다. 이러한 분석 결과를 포함하면 모델 비교가 근본적인 성능 차이(Underlying Performance Difference)에 대한 이해 없이 단순히 순위를 결정하는 활동으로 변질되는 것을 방지할 수 있다.

자원 제약(Resource Constraint)과 예측 성능은 모델 선택 과정에서 서로 상충하는 목적(Competing Objective)을 형성하는 경우가 많다. 대규모 신경망(Large Neural Network)은 우수한 정확도를 달성할 수 있지만 상당히 많은 메모리와 추론 시간(Inference Time)을 요구할 수 있다. 반대로 소형 모델(Compact Model)은 일부 예측 성능을 희생하는 대신 배포 효율성(Deployment Efficiency), 확장성(Scalability), 운영 유연성(Operational Flexibility)에서 상당한 개선을 제공할 수 있다.

파레토 분석(Pareto Analysis)은 서로 상충하는 여러 평가 차원에 걸쳐 모델을 비교하기 위한 체계적인 접근 방법(Systematic Approach)을 제공한다. 다른 평가 목적을 저하시키지 않고 특정 평가 목적을 개선할 수 있는 대안이 존재하지 않는 경우 해당 모델은 파레토 최적(Pareto-optimal) 상태에 있는 것으로 간주된다. 파레토 경계(Pareto Frontier)를 식별하면 예측 품질(Predictive Quality), 연산 효율성, 기타 응용 분야별 요구사항(Application-specific Requirement) 사이의 의미 있는 상충 관계(Trade-off)를 유지하면서 후보 모델의 범위를 좁힐 수 있다.

가중 점수화 방법(Weighted Scoring Method)은 여러 평가 기준(Evaluation Criterion)을 단일 의사결정 프레임워크(Decision Framework)로 결합해야 하는 경우 모델 선택을 지원할 수 있다. 개별 평가 지표는 정규화(Normalization)될 수 있으며, 운영상 중요도(Operational Importance)에 따라 가중치(Weight)가 부여될 수 있다. 그러나 가중치 결정(Weighting Decision)은 상대적 우선순위(Relative Priority)에 관한 가정을 도입하므로 정규화 절차(Normalization Procedure), 선택된 가중치(Selected Weight), 대안적인 가중치 구성(Alternative Weighting Configuration)에 대한 민감도를 문서화해야 한다.

운영 수용 기준(Operational Acceptance Criterion)은 최종 모델 선택(Final Model Selection) 이전에 확립되어야 한다. 이러한 기준은 최소 예측 정확도(Minimum Predictive Accuracy), 최대 허용 추론 지연시간(Maximum Allowable Inference Latency), 허용 가능한 회귀 오차(Acceptable Regression Error), 지정된 조건에서 요구되는 신뢰성(Required Reliability)을 정의할 수 있다. 필수 요구사항(Mandatory Requirement)을 충족하지 못하는 모델은 다른 평가 지표에서 우수한 결과를 달성한다는 이유만으로 선택되어서는 안 된다.

최종 비교 보고서(Final Comparison Report)는 실험 관측 결과(Experimental Observation), 해석(Interpretation), 권고 사항(Recommendation)을 구분해야 한다. 측정된 성능값(Measured Performance Value)은 문서화된 평가 조건에서 실제로 발생한 결과를 설명하는 반면, 해석은 관측된 차이가 발생한 잠재적 원인(Potential Cause)을 설명한다. 권고 사항은 해결되지 않은 불확실성(Unresolved Uncertainty), 실험적 한계(Experimental Limitation), 잠재적 배포 위험(Potential Deployment Risk)을 인정하면서 이러한 분석 결과를 응용 분야의 요구사항과 연결해야 한다.

모델 비교 보고서는 원본 실험 산출물(Original Experimental Artifact)에 대한 추적성(Traceability)을 유지해야 한다. 학습 로그(Training Log), 평가 출력(Evaluation Output), 모델 체크포인트(Model Checkpoint), 구성 파일(Configuration File), 데이터셋 식별자(Dataset Identifier)는 독립적 검증(Independent Verification)에 필요한 근거 자료(Supporting Evidence)를 제공한다. 이러한 연계 관계를 유지하면 향후 연구자와 엔지니어가 비교 결과를 재현하고, 불일치(Discrepancy)를 조사하며, 새로운 후보 모델을 사용할 수 있게 되었을 때 기존 결론을 갱신할 수 있다.

독립적인 테스트 데이터셋(Independent Test Dataset)은 모델 선택 결정을 반복적으로 최적화하는 데 사용하기보다는 최종 평가(Final Evaluation)를 위해 별도로 유지되어야 한다. 후보 모델 선별(Candidate Screening), 하이퍼파라미터 조정(Hyperparameter Adjustment), 확률 보정(Calibration), 수용 임계값 개발(Acceptance Threshold Development)은 적절한 검증 데이터셋(Validation Dataset)이나 확률 보정 데이터셋(Calibration Dataset)을 기반으로 수행되어야 한다. 이러한 분리(Separation)는 선택 편향(Selection Bias)을 감소시키고 최종적으로 보고되는 성능 추정값(Performance Estimate)의 신뢰성을 유지한다.

궁극적으로 모델 비교 보고서(Model Comparison Report)는 분류 평가 지표(Classification Metric), 회귀 평가 지표(Regression Metric), 혼동 행렬(Confusion Matrix), 오류 테이블(Error Table), 확률 보정 측정값(Calibration Measurement), 불확실성 추정값(Uncertainty Estimate), 제거 실험(Ablation Study)을 통합된 평가 프레임워크(Unified Evaluation Framework)로 결합한다. 예측 성능을 연산 요구사항(Computational Requirement) 및 운영 제약(Operational Constraint)과 함께 고려함으로써 모델 비교 보고서는 투명한 모델 선택(Transparent Model Selection), 재현 가능한 엔지니어링 의사결정(Reproducible Engineering Decision), 신뢰할 수 있는 신경망 배포(Reliable Neural Network Deployment)를 지원한다.
