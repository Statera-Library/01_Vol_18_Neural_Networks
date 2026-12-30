**Volume 18. Neural Networks**

# 05. Loss Functions and Objectives

## 05.00 Objective Function Concept

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

목적 함수(Objective Function)는 신경망(Neural Network)이 학습 과정에서 달성해야 하는 목표를 정의하는 수학적 표현이다. 목적 함수는 모델(Model)의 바람직한 동작을 계산적 방법을 통해 최적화할 수 있는 측정 가능한 수치로 변환한다. 목적 함수가 없다면 신경망은 예측이 정확한지, 매개변수(Parameter)가 적절한지, 또는 성능이 향상되고 있는지를 판단할 수 있는 명시적인 기준을 갖지 못한다.

목적 함수의 근본적인 목적은 학습 문제(Learning Problem)와 수학적 최적화(Mathematical Optimization) 사이의 연결 관계를 확립하는 것이다. 신경망은 연속적인 계산 계층(Computational Layer)을 통해 입력 데이터를 예측값으로 변환하며, 목적 함수는 이러한 예측의 품질을 평가한다. 이러한 평가는 신경망 전체의 가중치(Weight)와 편향(Bias) 조정을 유도하는 정량적 학습 신호(Quantitative Learning Signal)를 제공한다.

손실 함수(Loss Function), 비용 함수(Cost Function), 목적 함수(Objective Function)라는 용어는 흔히 혼용되지만, 서로 다른 수준의 수학적 추상화(Mathematical Abstraction)를 나타낼 수 있다. 손실 함수는 일반적으로 개별 예측과 관련된 오차를 측정하는 반면, 비용 함수는 여러 샘플의 손실을 집계한다. 목적 함수는 여기에 정규화 항(Regularization Term), 제약 조건(Constraint) 및 기타 최적화 요구사항을 추가로 포함할 수 있다.

지도 학습(Supervised Learning)에서 목적 함수는 일반적으로 예측 출력(Predicted Output)과 이에 대응하는 실제 정답 레이블(Ground-Truth Label)을 비교하여 구성된다. 이러한 값의 차이는 예측 오차(Prediction Error)를 나타내는 스칼라 값(Scalar Value)으로 변환된다. 신경망은 내부 매개변수를 조정하여 이 값을 최소화하려고 하며, 반복적인 학습 과정(Training Iteration)을 통해 입력 특징(Input Feature)과 기대 출력(Expected Output) 사이의 관계를 점진적으로 발견한다.

일반적인 지도 학습 목적 함수는 여러 학습 샘플에 대한 평균 손실(Average Loss)에 선택적으로 정규화 항을 결합한 형태로 표현할 수 있다. 예측 손실(Prediction Loss)은 신경망이 기대 출력을 얼마나 정확하게 재현하는지를 측정하며, 정규화(Regularization)는 바람직하지 않은 매개변수 구성을 억제한다. 가중 계수(Weighting Coefficient)는 전체 최적화 과정에서 정규화가 차지하는 상대적인 중요도를 결정한다.

목적 함수는 신경망의 학습 가능한 매개변수(Trainable Parameter)에 대한 함수로 동작한다. 특정 최적화 단계에서 학습 입력과 목표 출력은 일반적으로 고정되어 있지만, 가중치와 편향이 변경될 때마다 예측값은 달라진다. 결과적으로 목적 함수의 값은 매개변수 구성(Parameter Configuration)에 따라 변화하며, 가능한 학습 결과를 나타내는 다차원 최적화 지형(Multidimensional Optimization Landscape)을 형성한다.

순전파(Forward Pass) 과정에서는 입력 데이터가 신경망을 통과하여 예측값을 생성하고, 이후 목적 함수가 해당 예측값을 평가한다. 역전파(Backward Pass) 과정에서는 역전파 알고리즘(Backpropagation)이 학습 가능한 매개변수에 대한 목적 함수의 미분값(Derivative)을 계산한다. 이러한 미분값은 국소적인 매개변수 변화가 목적 함수의 값에 어떠한 영향을 미치는지를 나타내며, 기울기 기반 최적화(Gradient-Based Optimization)에 필요한 정보를 제공한다.

최적화 알고리즘(Optimizer)은 계산된 기울기(Gradient)를 사용하여 목적 함수를 개선하는 방향으로 신경망의 매개변수를 갱신한다. 경사 하강법(Gradient Descent)과 그 변형 알고리즘은 일반적으로 기울기의 반대 방향으로 이동하여 목적 함수를 최소화한다. 우도(Likelihood) 또는 기대 보상(Expected Reward)의 최대화와 같이 학습 문제가 최대화(Maximization) 형태로 정의된 경우에는 해당 함수의 부호를 반전시켜 최소화(Minimization) 문제로 변환할 수 있다.

목적 함수의 선택은 근본적으로 학습 과제(Learning Task)의 특성에 따라 달라진다. 회귀 문제(Regression Problem)에서는 연속적인 수치 예측값과 목표값 사이의 차이를 측정하는 목적 함수가 필요하다. 분류 문제(Classification Problem)에서는 예측된 클래스 확률(Class Probability) 또는 분류 점수(Classification Score)를 평가하는 목적 함수가 필요하다. 그 밖의 학습 과제에서는 유사도(Similarity), 재구성 품질(Reconstruction Quality) 또는 분포 일관성(Distributional Consistency)을 기반으로 하는 목적 함수가 필요할 수 있다.

회귀 과제(Regression Task)에서 평균 제곱 오차(Mean Squared Error, MSE)는 예측값과 실제값 사이의 제곱 차이의 평균을 측정하며, 큰 예측 오차에 더 높은 중요도를 부여한다. 평균 절대 오차(Mean Absolute Error, MAE)는 절대 차이의 평균을 측정하며, 일반적으로 극단적인 관측값에 대한 민감도가 낮다. 후버 손실(Huber Loss)은 이차적 오차 특성과 선형적 오차 특성을 결합하여 부드러운 최적화(Smooth Optimization)와 이상치(Outlier)에 대한 강건성(Robustness) 사이의 균형을 제공한다.

분류 목적 함수(Classification Objective)는 일반적으로 목표 레이블과 예측 확률 분포(Predicted Probability Distribution) 사이의 차이를 측정하기 위해 교차 엔트로피(Cross-Entropy)를 사용한다. 이진 교차 엔트로피(Binary Cross-Entropy)는 이진 분류(Binary Classification)와 독립적인 이진 레이블에 적합하며, 범주형 교차 엔트로피(Categorical Cross-Entropy)는 상호 배타적인 다중 클래스 분류(Multiclass Classification)에 널리 사용된다. 이러한 목적 함수는 잘못된 예측에 불이익을 부여하면서 올바른 클래스에 더 높은 확률을 할당하도록 신경망을 유도한다.

목적 함수는 확률 이론(Probability Theory) 및 통계적 추론(Statistical Inference)과도 중요한 관련성을 갖는다. 음의 로그 우도(Negative Log-Likelihood, NLL)는 관측 데이터의 우도를 최대화하는 문제를 최소화 문제로 변환한다. 적절한 확률적 가정(Probabilistic Assumption) 아래에서는 평균 제곱 오차와 교차 엔트로피와 같은 일반적인 손실 함수를 우도 기반 공식화(Likelihood-Based Formulation)로부터 유도할 수 있으며, 이를 통해 신경망 학습에 대한 통계적 해석(Statistical Interpretation)을 제공할 수 있다.

정보 이론(Information Theory)은 목적 함수 설계의 또 다른 이론적 기반을 제공한다. 쿨백-라이블러 발산(Kullback-Leibler Divergence, KL Divergence)은 두 확률 분포 사이의 차이를 측정하며 교차 엔트로피와 밀접한 관련성을 갖는다. 분포 기반 목적 함수(Distribution-Based Objective)는 확률적 예측(Probabilistic Prediction), 지식 증류(Knowledge Distillation), 표현 학습(Representation Learning) 또는 모델의 동작을 기준 확률 분포(Reference Probability Distribution)에 일치시키는 학습에서 특히 유용하다.

효과적인 목적 함수는 매개변수 공간(Parameter Space)의 관련 영역에서 의미 있는 기울기를 제공해야 한다. 대부분의 신경망 학습 알고리즘이 기울기 정보에 의존하기 때문에 미분 가능성(Differentiability)은 특히 중요하다. 그러나 모든 지점에서 엄격한 미분 가능성이 반드시 요구되는 것은 아니다. 일부 미분 불가능 함수(Non-Differentiable Function)는 부분 기울기(Subgradient) 또는 기타 적절한 계산 기법을 사용하여 최적화할 수 있기 때문이다.

목적 함수의 수학적 형태는 학습의 안정성(Training Stability)과 효율성(Training Efficiency)에 영향을 미친다. 매끄러운 영역(Smooth Region)은 일반적으로 예측 가능한 매개변수 갱신을 지원하지만, 가파른 기울기(Steep Gradient), 평탄한 영역(Flat Region), 불규칙한 곡률(Irregular Curvature)은 최적화 과정을 복잡하게 만들 수 있다. 심층 신경망(Deep Neural Network)은 일반적으로 안장점(Saddle Point), 지역 최솟값(Local Minimum), 유사한 목적 함수 값을 갖는 수많은 매개변수 구성을 포함하는 비볼록 최적화 지형(Nonconvex Optimization Landscape)을 형성한다.

목적 함수의 수치적 규모(Numerical Scale) 역시 학습 동작에 영향을 미친다. 목적 함수에 양의 상수(Positive Constant)를 곱하더라도 이론적인 최소화 해(Minimizer)는 변경되지 않지만, 기울기 크기(Gradient Magnitude)는 달라지며 실제 최적화 동역학(Optimization Dynamics)에 영향을 미칠 수 있다. 따라서 심층 학습 시스템에서 목적 함수를 구현할 때 적절한 정규화(Normalization), 축약 방식(Reduction Method), 학습률(Learning Rate) 선택 및 수치 정밀도(Numerical Precision)를 중요하게 고려해야 한다.

현대의 신경망은 일반적으로 모든 최적화 단계에서 전체 학습 데이터셋(Training Dataset)을 평가하는 대신 미니 배치(Mini-Batch)를 사용하여 학습한다. 각각의 미니 배치는 경험적 학습 목적 함수(Empirical Training Objective)와 해당 기울기에 대한 추정값을 제공한다. 개별 추정값에는 통계적 변동성(Statistical Variability)이 포함되지만, 반복적인 매개변수 갱신을 통해 신경망은 계산 효율성(Computational Efficiency)을 유지하면서 전체 목적 함수의 개선을 근사적으로 달성할 수 있다.

경험적 학습 목적 함수와 기저 데이터 분포(Underlying Data Distribution)에 대한 기대 목적 함수(Expected Objective)는 명확하게 구분해야 한다. 학습 손실(Training Loss)을 최소화한다고 해서 이전에 관측하지 못한 샘플에 대한 정확한 예측이 반드시 보장되는 것은 아니다. 학습의 보다 포괄적인 목적은 일반화(Generalization)를 달성하는 것이며, 이는 최적화 과정에서 학습한 관계가 학습 중에 접한 특정 사례를 넘어 새로운 데이터에서도 유용하게 유지되는 것을 의미한다.

정규화(Regularization)는 추가적인 수학적 선호 조건(Mathematical Preference)을 포함함으로써 목적 함수를 확장한다. L1 정규화(L1 Regularization)는 희소한 매개변수 구성(Sparse Parameter Configuration)을 유도하는 반면, L2 정규화(L2 Regularization)는 큰 매개변수 값에 불이익을 부여한다. 이러한 페널티(Penalty)는 모델 복잡도(Model Complexity)를 제어하고 과적합(Overfitting)을 감소시키는 데 도움이 될 수 있지만, 그 효과는 신경망 구조, 데이터셋, 최적화 알고리즘 및 적용된 정규화 강도(Regularization Strength)에 따라 달라진다.

클래스 불균형(Class Imbalance)은 목적 함수 설계에서 또 다른 중요한 문제를 제시한다. 특정 클래스가 다른 클래스보다 훨씬 빈번하게 나타나는 경우, 가중치가 적용되지 않은 목적 함수(Unweighted Objective)는 다수 클래스(Majority Class)의 샘플에 의해 지배될 수 있다. 클래스 가중치(Class Weighting)와 초점 손실(Focal Loss)은 개별 샘플의 기여도를 조정하여 필요한 경우 과소 대표 클래스(Underrepresented Class) 또는 예측하기 어려운 샘플에 더 높은 중요도를 부여할 수 있도록 한다.

복잡한 신경망은 여러 손실 구성 요소(Loss Component)를 포함하는 복합 목적 함수(Composite Objective Function)를 빈번하게 사용한다. 예를 들어 객체 검출 신경망(Object Detection Network)은 분류 정확도(Classification Accuracy), 경계 상자 위치 추정(Bounding Box Localization), 객체 신뢰도(Object Confidence)를 동시에 최적화할 수 있다. 각각의 구성 요소는 서로 다른 학습 요구사항을 나타내며, 가중 계수는 매개변수 최적화에 사용되는 통합 목적 함수(Combined Objective Function)에 이러한 요구사항이 기여하는 정도를 결정한다.

다중 과제 학습(Multi-Task Learning)은 공유 신경망(Shared Neural Network)이 여러 관련 과제를 수행하도록 학습함으로써 이러한 원리를 확장한다. 목적 함수는 분류(Classification), 회귀(Regression), 재구성(Reconstruction) 또는 기타 과제별 손실(Task-Specific Loss)을 결합할 수 있다. 개별 구성 요소는 서로 다른 수치적 규모와 상충하는 기울기 방향(Conflicting Gradient Direction)을 가질 수 있으므로, 목표로 하는 여러 과제에서 만족스러운 성능을 달성하기 위해서는 각각의 기여도 사이에 적절한 균형을 유지하는 것이 중요하다.

목적 함수는 평가 지표(Evaluation Metric)와도 구분해야 한다. 평가 지표는 특정 응용 요구사항에 따라 모델의 성능을 측정하는 반면, 학습 목적 함수(Training Objective)는 실질적인 최적화 신호(Optimization Signal)를 제공해야 한다. 정확도(Accuracy), F1 점수(F1-Score) 및 일부 검출 지표(Detection Metric)는 직접적인 기울기 기반 최적화에 적합하지 않을 수 있으므로, 신경망 학습 과정에서는 미분 가능한 대리 목적 함수(Differentiable Surrogate Objective)가 필요하다.

산업 응용(Industrial Application)에서 목적 함수 설계는 예측 오차가 실제 운영에 미치는 결과를 반영해야 한다. 제조 결함(Manufacturing Defect)을 검출하지 못하는 것은 정상 제품을 잘못 불량으로 판정하는 것보다 훨씬 큰 비용을 초래할 수 있다. 마찬가지로 로봇 인지(Robotic Perception)에서 큰 추정 오차(Estimation Error)는 작은 편차보다 더 심각한 결과를 발생시킬 수 있다. 비용 민감형 목적 함수(Cost-Sensitive Objective)는 이러한 차이를 학습 과정에 반영할 수 있다.

사용자 정의 목적 함수(Custom Objective Function)는 기존의 손실 함수로 충분히 표현할 수 없는 도메인 특화 요구사항(Domain-Specific Requirement)을 개발자가 도입할 수 있도록 한다. 이러한 요구사항에는 물리적 일관성(Physical Consistency), 기하학적 관계(Geometric Relationship), 시간적 연속성(Temporal Continuity) 또는 비대칭 오차 페널티(Asymmetric Error Penalty)가 포함될 수 있다. 그러나 추가되는 모든 목적 함수 구성 요소는 수학적으로 정당화되어야 하며, 의미 있는 기울기를 생성하고 의도한 모델 동작을 지원하는지 평가해야 한다.

궁극적으로 목적 함수는 신경망 학습의 수학적 방향을 정의한다. 신경망 구조(Network Architecture)는 모델이 어떠한 관계를 표현할 수 있는지를 결정하고, 역전파(Backpropagation)는 기울기가 어떻게 계산되는지를 결정하며, 최적화 알고리즘(Optimization Algorithm)은 매개변수가 어떻게 갱신되는지를 결정한다. 목적 함수는 이러한 메커니즘(Mechanism)이 공동으로 달성하고자 하는 목표를 확립하므로, 목적 함수의 설계는 신뢰할 수 있는 심층 학습 시스템(Deep Learning System)을 구축하기 위한 근본적인 요구사항이다.

## 05.01 MSE MAE and Huber Loss [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

평균 제곱 오차(Mean Squared Error, MSE), 평균 절대 오차(Mean Absolute Error, MAE), 후버 손실(Huber Loss)은 회귀 문제(Regression Problem)를 해결하기 위한 신경망(Neural Network) 학습에 사용되는 기본적인 손실 함수(Loss Function)이다. 이러한 함수는 예측된 수치와 이에 대응하는 실제 목표값(Ground-Truth Target) 사이의 차이를 정량화한다. 세 가지 목적 함수 모두 예측 오차를 감소시키는 것을 목표로 하지만, 오차 민감도(Error Sensitivity), 기울기 동작(Gradient Behavior), 이상치(Outlier)에 대한 강건성(Robustness) 측면에서 수학적 특성이 크게 다르다.

회귀 과제(Regression Task)에서 신경망은 입력 특징(Input Feature)으로부터 연속적인 출력값(Continuous Output Value)으로의 매핑(Mapping)을 학습한다. 예측값과 이에 대응하는 목표값 사이의 차이는 일반적으로 잔차(Residual) 또는 예측 오차(Prediction Error)라고 한다. 회귀 손실 함수(Regression Loss Function)는 이러한 잔차를 음이 아닌 수치로 변환하고, 이를 여러 학습 샘플에 걸쳐 집계하여 기울기 기반 최적화(Gradient-Based Optimization)를 통해 최소화할 수 있는 목적 함수를 확립한다.

평균 제곱 오차(MSE)는 예측값과 실제값 사이의 차이를 제곱한 값의 평균을 계산한다. N개의 샘플을 포함하는 데이터셋(Dataset)에서 MSE는 잔차 제곱의 합을 N으로 나눈 값으로 정의된다. 잔차를 제곱하면 양의 오차와 음의 오차가 서로 상쇄되지 않으며, 큰 예측 오차가 전체 손실에 불균형적으로 높은 비중으로 기여하게 된다. 이러한 특성은 큰 편차(Significant Deviation)를 감소시키도록 강하게 유도한다.

예를 들어 절대 오차(Absolute Error)가 각각 1, 2, 6단위인 세 가지 예측값을 고려할 수 있다. 각각의 제곱 오차(Squared Error)는 1, 4, 36이며, MSE는 약 13.67이 된다. 가장 큰 예측 오차는 전체 관측값의 3분의 1에 불과하지만 전체 손실의 대부분을 차지한다. 이러한 동작은 작은 편차보다 큰 예측 오차에 더 강한 페널티(Penalty)를 부여해야 하는 상황에서 MSE가 특히 적합한 이유를 보여준다.

예측값에 대한 제곱 오차의 미분값(Derivative)은 잔차에 비례한다. 따라서 큰 예측 오차는 더 큰 기울기 크기(Gradient Magnitude)를 생성하여 학습 과정에서 보다 강력한 매개변수 보정(Parameter Correction)을 유도한다. 예측값이 목표값에 가까워질수록 기울기는 점진적으로 감소한다. 이러한 연속적인 기울기 동작(Continuous Gradient Behavior)은 MSE를 역전파(Backpropagation)와 수치 최적화(Numerical Optimization)에 수학적으로 편리한 손실 함수로 만든다.

평균 제곱 오차는 최대 우도 추정(Maximum Likelihood Estimation, MLE)을 기반으로 하는 통계적 해석(Statistical Interpretation)도 갖는다. 예측 오차가 일정한 분산(Constant Variance)을 갖는 독립적인 가우시안 분포(Gaussian Distribution)를 따른다고 가정하면, MSE를 최소화하는 것은 관측된 목표값의 우도(Likelihood)를 최대화하는 것과 동일하다. 제곱 오차 기준에서 주어진 입력에 대한 모집단 수준의 최적 예측값은 목표 분포(Target Distribution)의 조건부 평균(Conditional Mean)에 해당한다.

수학적 장점에도 불구하고 MSE는 이상치(Outlier)와 손상된 학습 레이블(Corrupted Training Label)에 매우 민감하다. 소수의 극단적인 잔차(Extreme Residual)가 목적 함수(Objective Function)를 지배하여 최적화 방향을 비정상적인 관측값에 집중시킬 수 있다. 측정 오차(Measurement Error), 센서 고장(Sensor Failure), 신뢰할 수 없는 주석(Unreliable Annotation)이 포함된 데이터셋에서는 이러한 민감도가 일반적인 샘플에 대한 예측 정확도를 감소시키고 학습된 모델의 일반화 능력(Generalization Capability)에 부정적인 영향을 미칠 수 있다.

평균 절대 오차(MAE)는 예측값과 실제값 사이의 절대 차이(Absolute Difference)의 평균을 측정한다. MSE와 달리 MAE는 잔차를 제곱하지 않으므로 예측 오차가 전체 손실에 선형적(Linear)으로 기여한다. 10단위의 예측 오차는 1단위의 오차보다 정확히 10배만큼 손실에 기여한다. 이러한 선형 페널티(Linear Penalty)는 극단적인 관측값의 영향을 감소시키며, 학습 데이터에 비정상적으로 큰 오차가 포함된 경우 더 높은 강건성을 제공한다.

동일하게 1, 2, 6단위의 예측 오차를 사용하면 MAE는 3단위의 평균 손실(Average Loss)을 생성한다. 가장 큰 잔차는 여전히 중요하지만, 상대적인 기여도는 MSE를 사용하는 경우보다 상당히 작다. MAE의 또 다른 실용적인 장점은 수치가 목표 변수(Target Variable)와 동일한 측정 단위(Measurement Unit)로 표현된다는 것이다. 따라서 공학적 응용(Engineering Application)과 운영 환경(Operational Environment)에서 결과 오차를 보다 쉽게 해석할 수 있다.

예측값에 대한 절대 오차의 기울기는 예측값이 목표값보다 클 때 양수이며, 목표값보다 작을 때 음수이다. 잔차가 0이 아닌 경우 기울기의 크기는 일정하게 유지된다. MAE는 잔차가 0인 지점에서 미분 가능하지 않지만, 현대의 심층 학습 프레임워크(Deep Learning Framework)는 일반적으로 적절한 부분 기울기 규칙(Subgradient Convention)을 사용한다. 이를 통해 MAE를 자동 미분(Automatic Differentiation)과 신경망 학습에 효과적으로 활용할 수 있다.

MAE의 일정한 기울기 크기(Constant Gradient Magnitude)는 잔차의 크기와 관계없이 일관된 보정 신호(Corrective Signal)를 제공한다. 그러나 예측값이 목표값에 가까워지더라도 기울기가 점진적으로 감소하지 않기 때문에 정밀한 수렴(Precise Convergence)이 어려워질 수 있다. 최적화 알고리즘(Optimizer)과 학습률(Learning Rate)에 따라 매개변수 갱신이 최적해(Optimal Solution) 주변에서 진동할 수 있다. 적절한 학습률 스케줄(Learning Rate Schedule)은 학습 후반부에 이러한 현상을 완화하는 데 도움이 된다.

통계적 관점에서 MAE를 최소화하는 것은 일정한 척도(Constant Scale)를 갖는 독립적인 라플라스 오차 분포(Laplace Error Distribution) 아래에서 최대 우도 추정을 수행하는 것에 해당한다. 절대 오차 기준에서 모집단 수준의 최적 예측값은 조건부 평균이 아닌 조건부 중앙값(Conditional Median)이다. 이러한 차이는 목표 분포가 비대칭적(Asymmetric)이거나 극단값(Extreme Value)을 포함하는 경우 특히 중요하다. 중앙값(Median)은 일반적으로 비정상적인 관측값에 대한 민감도가 더 낮기 때문이다.

후버 손실(Huber Loss)은 MSE의 이차적 동작(Quadratic Behavior)과 MAE의 선형적 동작(Linear Behavior)을 결합한다. 일반적으로 델타(Delta)로 표시되는 양의 임계값 매개변수(Threshold Parameter)를 도입하여 두 가지 오차 영역(Error Regime) 사이의 전환점을 결정한다. 절대 잔차가 델타보다 작거나 같은 경우 손실은 이차식(Quadratic Expression)을 따르며, 잔차가 델타를 초과하면 손실은 선형적으로 증가하여 예외적으로 큰 예측 오차의 영향을 제한한다.

임계값 이내의 잔차에 대해 후버 손실은 잔차 제곱의 절반으로 정의된다. 더 큰 잔차에 대해서는 절대 잔차에서 델타의 절반을 뺀 값에 델타를 곱한 값으로 정의된다. 이러한 수학적 표현은 전환 경계(Transition Boundary)에서 손실값(Loss Value)과 일차 미분값(First Derivative)이 모두 연속성을 유지하도록 구성된다. 이를 통해 이차 오차 페널티(Quadratic Error Penalty)와 선형 오차 페널티(Linear Error Penalty) 사이의 매끄러운 연결(Smooth Connection)을 제공한다.

후버 손실의 기울기는 이차 영역(Quadratic Region)에서는 잔차에 비례하며, 해당 영역을 벗어나면 기울기의 크기가 델타로 제한된다. 이러한 기울기 동작은 정확한 예측값 주변에서 제곱 오차가 제공하는 세밀한 보정 능력(Fine-Grained Corrective Capability)과 극단적인 편차에 대한 절대 오차의 강건성을 결합한다. MSE와 달리 비정상적으로 큰 잔차가 예측 출력(Predicted Output)에 대해 무제한으로 큰 기울기를 생성할 수 없다.

임계값 매개변수는 후버 손실의 동작을 결정하는 핵심적인 역할을 수행한다. 충분히 큰 델타는 대부분의 잔차가 이차 영역에 머무르도록 하여 제곱 오차와 유사한 동작을 생성한다. 반면 작은 델타는 더 많은 잔차를 선형 영역(Linear Region)에 위치시켜 목적 함수의 이상치에 대한 강건성을 높인다. 적절한 스케일 조정(Scaling)을 적용하면 델타가 점차 작아질수록 후버 손실은 절대 오차의 동작에 가까워진다.

적절한 델타를 선택하기 위해서는 목표값의 단위, 예상 측정 잡음(Expected Measurement Noise), 잔차 분포(Residual Distribution), 운영상 허용 오차(Operational Error Tolerance)를 고려해야 한다. 온도 예측(Temperature Prediction)에 적합한 임계값이 무게 추정(Weight Estimation)이나 공간 위치 추정(Spatial Localization)에는 적합하지 않을 수 있다. 실제로 개발자는 기준 모델(Baseline Model)의 잔차 통계(Residual Statistics)를 분석하고 검증 데이터(Validation Data)를 사용하여 여러 임계값을 비교함으로써 정확도와 강건성 사이의 효과적인 균형을 찾을 수 있다.

학습 결과를 비교할 때는 MSE, MAE, 후버 손실의 수치적 규모(Numerical Scale)도 고려해야 한다. MSE는 목표값 측정 단위의 제곱으로 표현되는 반면, MAE는 원래의 측정 단위를 유지한다. 평균 제곱근 오차(Root Mean Squared Error, RMSE)는 MSE의 제곱근을 계산하여 원래의 측정 단위를 복원한다. 그러나 RMSE는 기저의 제곱 오차 공식화(Squared-Error Formulation)를 반영하기 때문에 여전히 MAE보다 큰 오차에 더 민감하다.

실제 신경망 구현(Neural Network Implementation)에서 이러한 손실 함수는 파이토치(PyTorch), 텐서플로(TensorFlow), 케라스(Keras)와 같은 프레임워크를 통해 쉽게 사용할 수 있다. 개발자는 예측 출력과 목표 텐서(Target Tensor)가 서로 호환되는 형태(Shape), 수치 자료형(Numerical Data Type), 측정 척도(Measurement Scale)를 갖도록 해야 한다. 잘못된 텐서 브로드캐스팅(Tensor Broadcasting)이나 의도하지 않은 차원 축약(Dimensional Reduction)은 학습 과정이 정상적으로 실행되는 것처럼 보이더라도 잘못된 손실값을 생성할 수 있다.

손실 축약(Loss Reduction)은 개별 예측 오차를 최종적인 스칼라 목적 함수(Scalar Objective)로 집계하는 방식을 결정한다. 평균 축약(Mean Reduction)은 관련 요소 전체에 대한 평균 손실을 계산하는 반면, 합계 축약(Sum Reduction)은 전체 기여도를 누적한다. 축약되지 않은 손실값(Unreduced Loss Value)은 샘플 가중치(Sample Weighting), 마스킹(Masking), 상세한 오차 분석(Error Analysis)을 지원할 수 있다. 서로 다른 배치 크기(Batch Size), 출력 차원(Output Dimension), 유효 관측값의 수를 포함하는 실험을 비교할 때는 일관된 축약 방식을 사용하는 것이 필수적이다.

다중 출력 회귀(Multi-Output Regression)에서는 목표 변수들이 상당히 다른 수치 범위(Numerical Range)와 물리적 단위(Physical Unit)를 가질 수 있다. 적절한 정규화(Normalization) 또는 가중치 조정(Weighting)이 없다면 잔차 크기가 큰 변수가 목적 함수를 지배할 수 있으며, 특히 MSE를 사용할 때 이러한 현상이 두드러진다. 목표 변수의 표준화(Standardization) 또는 과제별 손실 가중치(Task-Specific Loss Weight)를 할당하는 방법은 균형 잡힌 학습 신호(Balanced Learning Signal)를 확립하고 최적화 과정이 특정 출력 차원에 불균형적으로 집중되는 것을 방지하는 데 도움이 된다.

산업 회귀 응용(Industrial Regression Application)은 적절한 손실 함수를 선택하는 것이 실질적으로 얼마나 중요한지를 보여준다. 무게 추정(Weight Estimation), 치수 검사(Dimensional Inspection), 온도 예측(Temperature Forecasting), 로봇 위치 추정(Robotic Localization)에서 측정값은 일반적인 잡음과 간헐적인 극단적 편차를 모두 포함할 수 있다. 큰 오차가 상당한 운영 비용(Operational Cost)을 초래하는 경우 MSE가 유용하며, 비정상적인 관측값이 의미 있는 사건이 아닌 신뢰할 수 없는 측정에서 발생하는 경우에는 MAE와 후버 손실이 강건성을 향상시킬 수 있다.

회귀 손실 함수의 선택은 가장 낮은 학습 손실(Training Loss)에만 근거해서는 안 된다. 서로 다른 손실 함수는 서로 다른 수학적 규모(Mathematical Scale)를 갖기 때문에 원시 손실값(Raw Loss Value)을 직접 비교하는 것은 적절하지 않다. 대신 일관된 검증 지표(Validation Metric), 잔차 분포, 최대 오차(Maximum Error), 응용 분야별 성능 요구사항(Application-Specific Performance Requirement)을 사용하여 모델을 평가해야 한다. 또한 오차 분석 과정에서는 실제로 예측하기 어려운 샘플과 손상되거나 잘못 레이블링된 관측값을 구분해야 한다.

궁극적으로 MSE, MAE, 후버 손실은 허용 가능한 회귀 동작(Regression Behavior)을 정의하기 위한 서로 다른 수학적 접근 방식을 나타낸다. MSE는 큰 오차의 감소를 강조하고, MAE는 해석 가능하고 강건한 선형 페널티를 제공하며, 후버 손실은 매끄러운 최적화(Smooth Optimization)와 이상치에 대한 제어된 민감도(Controlled Sensitivity) 사이의 균형을 제공한다. 이러한 차이를 이해하면 개발자는 데이터 특성(Data Characteristic), 통계적 가정(Statistical Assumption), 최적화 요구사항(Optimization Requirement), 실제 공학적 제약 조건(Real-World Engineering Constraint)에 부합하는 목적 함수를 선택할 수 있다.

## 05.02 Binary Cross Entropy [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

이진 교차 엔트로피(Binary Cross-Entropy, BCE)는 이진 분류(Binary Classification) 및 독립적인 다중 레이블 분류(Multi-Label Classification) 문제를 해결하기 위한 신경망(Neural Network) 학습에 사용되는 기본적인 손실 함수(Loss Function)이다. 이 함수는 목표 레이블(Target Label)과 예측 확률(Predicted Probability) 사이의 차이를 측정하여 학습을 위한 정량적 목적 함수(Quantitative Objective Function)를 제공한다. 주로 수치적 거리(Numerical Distance)를 측정하는 회귀 손실 함수(Regression Loss Function)와 달리, BCE는 모델이 올바른 결과에 얼마나 효과적으로 확률을 할당하는지를 평가한다.

이진 분류는 입력 샘플(Input Sample)이 두 가지 가능한 범주 중 어느 범주에 속하는지를 판단하는 과정이다. 대표적인 사례로는 결함 검출(Defect Detection), 스팸 식별(Spam Identification), 장비 고장 예측(Equipment Failure Prediction), 객체 존재 인식(Object Presence Recognition) 등이 있다. 목표 레이블은 일반적으로 0 또는 1로 표현되며, 신경망은 입력값이 양성 클래스(Positive Class)에 속할 것으로 추정되는 가능성을 나타내는 확률을 출력한다.

이진 분류에서 예측 확률은 일반적으로 신경망의 원시 출력값(Raw Output)에 시그모이드 활성화 함수(Sigmoid Activation Function)를 적용하여 얻는다. 이러한 원시 출력값을 로짓(Logit)이라고 하며, 모든 실수 값(Real Numerical Value)을 가질 수 있다. 시그모이드 함수(Sigmoid Function)는 로짓을 0과 1 사이의 값으로 변환하여 모델에서 해당 예측값을 양성 결과(Positive Outcome)에 대한 추정 확률로 해석할 수 있도록 한다.

개별 학습 샘플에 대한 이진 교차 엔트로피는 두 로그 항(Logarithmic Term)의 합에 음의 부호를 적용한 형태로 정의된다. y가 목표 레이블을 나타내고 p가 예측 확률을 나타낸다면, 손실 함수는 BCE = −[y log(p) + (1 − y) log(1 − p)]로 표현된다. 첫 번째 항은 양성 결과에 할당된 확률을 평가하고, 두 번째 항은 음성 결과(Negative Outcome)에 할당된 확률을 평가한다.

목표 레이블이 1이면 두 번째 항은 0이 되며, 손실은 예측 확률에 대한 음의 로그(Negative Logarithm)로 단순화된다. 목표 레이블이 0이면 첫 번째 항은 0이 되며, 손실은 1에서 예측 확률을 뺀 값에 대한 음의 로그가 된다. 이러한 수학적 공식화(Mathematical Formulation)는 올바른 클래스(Correct Class)에 할당된 확률에 따라 모델에 페널티(Penalty)를 부여하도록 보장한다.

예를 들어 목표 레이블이 1이고 예측 확률이 0.9이면 BCE 손실값은 약 0.105가 된다. 예측 확률이 0.5로 감소하면 손실은 약 0.693으로 증가한다. 예측 확률이 0.1에 불과하면 손실은 약 2.303에 도달한다. 이러한 값은 BCE가 올바른 결과에 낮은 확률을 할당하는 예측에 대해 점점 더 큰 페널티를 부여하는 방식을 보여준다.

이진 교차 엔트로피의 중요한 특성은 올바른 결과에 할당된 확률에 대한 비대칭적 페널티(Asymmetric Penalty)이다. 높은 확신도를 갖는 올바른 예측은 작은 손실을 생성하는 반면, 높은 확신도를 갖는 잘못된 예측은 상당히 큰 손실을 생성한다. 올바른 결과에 할당된 확률이 0에 가까워질수록 이론적인 손실은 제한 없이 증가하며, 이를 통해 잘못된 예측에 대한 과도한 확신(Incorrect Confidence)을 강하게 억제한다.

이진 교차 엔트로피는 베르누이 확률 분포(Bernoulli Probability Distribution)를 기반으로 하는 직접적인 통계적 해석(Statistical Interpretation)을 갖는다. 이진 목표값(Binary Target)은 신경망이 확률 매개변수(Probability Parameter)를 추정하는 베르누이 확률 변수(Bernoulli Random Variable)로 모델링할 수 있다. 조건부 독립 관측값(Conditionally Independent Observation)을 가정하면 관측된 이진 레이블의 우도(Likelihood)를 최대화하는 것은 음의 로그 우도(Negative Log-Likelihood)를 최소화하는 것과 동일하며, 이를 통해 BCE 목적 함수가 유도된다.

BCE와 최대 우도 추정(Maximum Likelihood Estimation, MLE) 사이의 관계는 확률적 분류(Probabilistic Classification)에 대한 이론적 기반(Theoretical Foundation)을 제공한다. 적절한 조건에서 기대 BCE(Expected BCE)를 최소화하면 모델이 양성 클래스의 실제 조건부 확률(True Conditional Probability)을 추정하도록 유도할 수 있다. 그러나 유한한 학습 데이터셋(Finite Training Dataset), 모델의 한계(Model Limitation), 정규화(Regularization), 분포 변화(Distribution Shift)로 인해 실제 응용 환경에서 예측 확률이 완벽하게 보정되지 않을 수 있다.

이진 교차 엔트로피의 기울기 동작(Gradient Behavior)은 시그모이드 활성화 함수와 결합될 때 특히 유리하다. 출력 로짓(Output Logit)에 대한 결합 손실 함수(Combined Loss Function)의 미분값은 예측 확률에서 목표 레이블을 뺀 값으로 단순화된다. 이러한 수학적 표현은 직접적인 보정 학습 신호(Corrective Learning Signal)를 제공하며, 시그모이드 기반 이진 분류에 제곱 오차 손실(Squared-Error Loss)을 적용할 때 나타나는 추가적인 시그모이드 미분 인자(Sigmoid Derivative Factor)를 피할 수 있다.

모델이 높은 확신도로 잘못된 클래스를 예측할 경우, 시그모이드 함수가 포화 영역(Saturation Region) 근처에서 동작하더라도 로짓에 대한 BCE 기울기는 상당한 크기를 유지할 수 있다. 반면 시그모이드 활성화 함수와 평균 제곱 오차(Mean Squared Error, MSE)를 결합하면 이러한 영역에서 매우 작은 기울기가 생성될 수 있다. 이러한 차이는 확률적 이진 분류기(Probabilistic Binary Classifier)를 학습할 때 일반적으로 제곱 오차 목적 함수보다 BCE가 선호되는 이유를 설명한다.

수치적 안정성(Numerical Stability)은 이진 교차 엔트로피를 구현할 때 필수적으로 고려해야 하는 요소이다. 예측 확률이 0 또는 1에 극도로 가까워지면 해당 확률의 로그를 직접 계산하는 과정에서 수치적 오차(Numerical Error)가 발생할 수 있다. 유한 정밀도 연산(Finite-Precision Arithmetic)은 이러한 값을 정확한 경곗값(Boundary Value)으로 반올림할 수 있으며, 이로 인해 정의되지 않은 로그(Undefined Logarithm), 무한 손실(Infinite Loss), 유효하지 않은 기울기(Invalid Gradient)가 발생하여 학습 과정이 중단될 수 있다.

현대의 심층 학습 프레임워크(Deep Learning Framework)는 시그모이드 활성화 함수와 이진 교차 엔트로피를 하나의 연산으로 결합하는 수치적으로 안정적인 구현(Numerically Stable Implementation)을 제공하여 이러한 문제를 해결한다. 이러한 구현은 소프트플러스 함수(Softplus Function)와 같은 안정적인 수학적 변환(Mathematical Transformation)을 사용하여 로짓으로부터 손실을 직접 계산한다. 이 접근 방식은 포화될 가능성이 있는 확률값의 로그를 명시적으로 계산하지 않으므로 학습 과정의 신뢰성(Reliability)을 향상시킨다.

파이토치(PyTorch)에서 BCELoss는 이미 적절한 수치 범위(Numerical Range)로 변환된 확률값을 입력으로 요구한다. 반면 BCEWithLogitsLoss는 원시 로짓(Raw Logit)을 입력으로 받아 내부적으로 시그모이드 활성화 함수와 이진 교차 엔트로피를 결합한다. 후자는 수치적 안정성 때문에 일반적으로 학습에 더 선호된다. BCEWithLogitsLoss를 사용하기 전에 시그모이드 활성화 함수를 적용하면 예측값이 잘못하여 두 번 변환되며, 의도한 목적 함수가 변경된다.

텐서플로(TensorFlow)와 케라스(Keras)는 설정 가능한 from_logits 매개변수를 포함하는 BinaryCrossentropy를 제공한다. 이 매개변수가 활성화되면 손실 함수는 원시 로짓을 입력으로 요구하며, 내부적으로 필요한 안정적인 변환을 수행한다. 비활성화되면 손실 함수는 예측 확률을 입력으로 요구한다. 수학적으로 올바른 학습 동작(Training Behavior)을 얻기 위해서는 출력 계층 구성(Output Layer Configuration)과 손실 함수 사이의 일관성(Consistency)을 유지하는 것이 필수적이다.

이진 교차 엔트로피는 하나의 입력 샘플이 여러 범주에 동시에 속할 수 있는 다중 레이블 분류(Multi-Label Classification)에도 널리 사용된다. 신경망은 단일한 상호 배타적 클래스 분포(Mutually Exclusive Class Distribution)를 생성하는 대신 각각의 레이블에 대한 독립적인 로짓(Independent Logit)을 생성한다. BCE는 각 레이블에 대해 개별적으로 계산되며, 그 결과로 얻어진 손실값을 집계하여 전체 최적화 목적 함수(Overall Optimization Objective)를 확립한다.

예를 들어 산업 검사 이미지(Industrial Inspection Image)에는 긁힘(Scratch), 찍힘(Dent), 변색(Discoloration), 오염(Contamination)이 동시에 존재할 수 있다. 각각의 결함 범주(Defect Category)는 독립적인 이진 목표값으로 표현할 수 있다. 각 출력에 시그모이드 활성화 함수와 BCE를 적용하면 모델은 동일한 이미지 내에 존재하는 여러 결함을 예측할 수 있다. 소프트맥스 기반 분류(Softmax-Based Classification)와 달리 이러한 공식화에서는 서로 다른 범주의 확률 합이 반드시 1이 될 필요가 없다.

손실 축약(Loss Reduction)은 이진 교차 엔트로피 값이 여러 샘플과 출력 레이블에 걸쳐 집계되는 방식을 결정한다. 평균 축약(Mean Reduction)은 평균 손실을 생성하는 반면, 합계 축약(Sum Reduction)은 개별 기여도를 누적한다. 축약되지 않은 손실값(Unreduced Loss Value)을 사용하면 개발자는 샘플 가중치(Sample Weighting), 레이블별 가중치(Label-Specific Weighting), 사용할 수 없는 주석에 대한 마스킹(Masking)을 구현할 수 있다. 선택된 축약 방식은 기울기 크기(Gradient Magnitude)에 영향을 미치므로 비교 실험(Comparative Experiment)에서 일관되게 유지되어야 한다.

클래스 불균형(Class Imbalance)은 양성 샘플(Positive Sample)과 음성 샘플(Negative Sample)이 상당히 다른 빈도로 발생할 수 있기 때문에 이진 분류에서 중요한 문제를 제시한다. 예를 들어 산업 이상 탐지(Industrial Anomaly Detection)에서 불량 제품(Defective Product)은 전체 학습 데이터 중 매우 작은 비율만을 차지할 수 있다. 표준 BCE(Standard BCE)는 음성 샘플에 의해 지배될 수 있으며, 이로 인해 모델이 중요한 양성 사례를 식별하지 못하면서도 상대적으로 낮은 평균 손실(Average Loss)을 달성할 수 있다.

가중 이진 교차 엔트로피(Weighted Binary Cross-Entropy)는 양성 관측값과 음성 관측값에 서로 다른 중요도를 부여함으로써 이러한 한계를 해결한다. 양성 샘플의 기여도를 증가시키면 모델이 과소 대표 클래스(Underrepresented Class)를 보다 효과적으로 검출하도록 유도할 수 있다. 그러나 과도한 가중치 적용(Excessive Weighting)은 거짓 양성 예측(False-Positive Prediction)을 증가시키거나 확률 보정(Probability Calibration)을 왜곡할 수 있다. 따라서 가중 계수(Weighting Coefficient)는 검증 결과(Validation Result)와 응용 분야별 오차 비용(Application-Specific Error Cost)을 기반으로 선택해야 한다.

예측 확률을 이진 결정(Binary Decision)으로 변환하는 데 사용되는 확률 임계값(Probability Threshold)은 BCE 학습 목적 함수와 구분해야 한다. 일반적으로 0.5의 임계값이 사용되지만, 모든 응용 분야에서 반드시 최적의 값인 것은 아니다. 임계값 선택(Threshold Selection)은 학습 손실을 최소화하는 수학적 과정과 별개로 거짓 양성(False Positive)과 거짓 음성(False Negative)의 상대적인 영향, 클래스 발생 비율(Class Prevalence), 운영 요구사항(Operational Requirement)을 고려해야 한다.

BCE로 학습된 모델을 평가하기 위해서는 학습 손실(Training Loss)과 검증 손실(Validation Loss)을 모니터링하는 것 이상의 과정이 필요하다. 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), F1 점수(F1-Score), 수신자 조작 특성 곡선 아래 면적(ROC-AUC), 정밀도-재현율 곡선(Precision-Recall Curve)은 분류 성능에 대한 상호 보완적인 정보를 제공한다. 예측 확률이 후속 의사결정(Downstream Decision)에 영향을 미치는 경우에는 확률 보정도 검토해야 한다. 더 낮은 BCE를 갖는 모델이 모든 분류 지표(Classification Metric) 또는 결정 임계값(Decision Threshold)에서 반드시 더 높은 성능을 달성하는 것은 아니다.

궁극적으로 이진 교차 엔트로피는 이진 분류와 다중 레이블 분류를 위한 수학적 기반이 확립된 계산적으로 효과적인 목적 함수를 제공한다. 베르누이 우도(Bernoulli Likelihood)와의 연관성, 유의미한 기울기 동작(Informative Gradient Behavior), 안정적인 로짓 기반 구현(Logit-Based Implementation)과의 호환성은 BCE를 신경망 학습의 핵심 구성 요소(Fundamental Component)로 만든다. 적절한 가중치 조정, 확률 해석(Probability Interpretation), 수치적 안정성, 평가 방법(Evaluation Practice)은 신뢰할 수 있는 실제 분류 시스템(Real-World Classification System)을 구축하기 위한 필수적인 요소이다.

## 05.03 Categorical Cross Entropy [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

범주형 교차 엔트로피(Categorical Cross-Entropy, CCE)는 다중 클래스 분류(Multiclass Classification) 문제를 해결하기 위한 신경망(Neural Network) 학습에 사용되는 기본적인 손실 함수(Loss Function)이다. 이 함수는 목표 확률 분포(Target Probability Distribution)와 모델이 예측한 확률 분포(Predicted Probability Distribution) 사이의 차이를 측정한다. 잘못된 확률 할당(Probability Assignment)에 페널티를 부여함으로써 신경망이 여러 상호 배타적 범주(Mutually Exclusive Category)를 구분하도록 유도하는 효과적인 최적화 목적 함수(Optimization Objective)를 제공한다.

다중 클래스 분류에서 각각의 입력 샘플(Input Sample)은 일반적으로 사전에 정의된 클래스 집합 중 정확히 하나의 범주에 대응한다. 대표적인 사례로는 손글씨 숫자 인식(Handwritten Digit Recognition), 이미지 분류(Image Classification), 산업 제품 식별(Industrial Product Identification), 문서 분류(Document Categorization) 등이 있다. 두 가지 가능한 결과를 구분하는 이진 분류(Binary Classification)와 달리, 다중 클래스 분류에서는 모델이 여러 경쟁적인 대안(Competing Alternative)을 동시에 평가해야 한다.

다중 클래스 분류 신경망의 출력 계층(Output Layer)은 일반적으로 가능한 각 클래스에 대응하는 하나의 계산 유닛(Computational Unit)을 포함한다. 이러한 유닛은 서로 다른 범주에 대한 모델의 상대적인 선호도를 나타내는 로짓(Logit)이라는 원시 수치 점수(Raw Numerical Score)를 생성한다. 로짓은 정규화된 확률(Normalized Probability)이 아니므로 범주형 확률 분포(Categorical Probability Distribution)로 해석하기 위해서는 추가적인 수학적 변환(Mathematical Transformation)이 필요하다.

소프트맥스 활성화 함수(Softmax Activation Function)는 로짓의 집합을 정규화된 확률 분포로 변환한다. 이 함수는 각각의 로짓에 대한 지수 함수(Exponential Function) 값을 계산하고, 그 결과를 모든 클래스의 지수 함수 값의 합으로 나눈다. 결과적으로 모든 예측 확률은 음이 아닌 값을 가지며, 전체 확률의 합은 1이 된다. 특정 클래스의 상대적인 점수(Relative Score)가 증가하면 경쟁 클래스(Competing Class)에 할당되는 확률은 감소한다.

다중 클래스 분류에서 목표 레이블(Target Label)은 흔히 원-핫 인코딩(One-Hot Encoding)을 사용하여 표현된다. 다섯 개의 범주를 포함하는 분류 문제에서 목표 벡터(Target Vector)는 다섯 개의 요소로 구성되며, 올바른 클래스에 해당하는 위치에는 1이 할당되고 나머지 위치에는 모두 0이 할당된다. 이러한 표현 방식은 기대 범주형 분포(Expected Categorical Distribution)를 나타내며, 소프트맥스에 의해 생성된 확률 분포와 직접적으로 비교할 수 있도록 한다.

개별 학습 샘플에 대한 범주형 교차 엔트로피는 각각의 목표 확률(Target Probability)에 대응하는 예측 확률의 로그를 곱한 값의 합에 음의 부호를 적용한 형태로 정의된다. K가 클래스의 수를 나타내고, y가 목표 분포(Target Distribution)를 나타내며, p가 예측 분포(Predicted Distribution)를 나타낸다면 손실 함수는 CCE = −Σ yᵢ log(pᵢ)로 표현된다. 여기서 합산 연산(Summation)은 전체 K개의 클래스에 대해 수행된다.

목표 분포가 원-핫 벡터(One-Hot Vector)로 표현되는 경우에는 올바른 클래스에 해당하는 항만 손실에 직접적으로 기여한다. 따라서 범주형 교차 엔트로피는 올바른 범주에 할당된 확률에 대한 음의 로그(Negative Logarithm)로 단순화된다. 나머지 항은 모두 0이 되지만, 잘못된 클래스 역시 소프트맥스 함수에서 수행되는 정규화(Normalization)를 통해 손실에 간접적인 영향을 미친다.

예를 들어 올바른 범주가 두 번째 클래스인 세 개의 클래스 분류 문제를 고려할 수 있다. 예측 확률이 각각 0.1, 0.8, 0.1이면 CCE 손실값은 약 0.223이 된다. 올바른 클래스에 할당된 확률이 0.2로 감소하면 손실은 약 1.609로 증가한다. 이러한 동작은 학습 과정(Training Process)에서 모델이 올바른 범주에 더 높은 확률을 할당하도록 유도한다.

범주형 교차 엔트로피의 로그 기반 공식화(Logarithmic Formulation)는 높은 확신도를 갖는 잘못된 예측(Confident but Incorrect Prediction)에 상당한 페널티(Penalty)를 부여한다. 올바른 범주에 할당된 확률이 1에 가까워지면 손실은 0에 가까워진다. 반대로 해당 확률이 0에 가까워지면 이론적인 손실은 제한 없이 증가한다. 이러한 특성은 잘못된 예측에 대한 과도한 확신(Incorrect Confidence)을 억제하고, 심각하게 오분류된 샘플(Misclassified Sample)에 강력한 보정 신호(Corrective Signal)를 제공한다.

범주형 교차 엔트로피는 최대 우도 추정(Maximum Likelihood Estimation, MLE)을 통해 직접적인 통계적 해석(Statistical Interpretation)을 제공한다. 다중 클래스 목표값(Multiclass Target)은 신경망이 매개변수를 추정하는 범주형 확률 분포로부터 추출된 관측값(Observation)으로 모델링할 수 있다. 학습 관측값 사이의 조건부 독립성(Conditional Independence)을 가정하면, 관측된 클래스 레이블의 우도(Likelihood)를 최대화하는 것은 범주형 음의 로그 우도(Categorical Negative Log-Likelihood)를 최소화하는 것과 동일하다.

정보 이론적 관점(Information-Theoretic Perspective)에서 범주형 교차 엔트로피는 목표 분포에 따른 예측 확률의 음의 로그에 대한 기댓값(Expected Value)을 측정한다. 이는 목표 분포 대신 모델 분포(Model Distribution)를 사용하여 결과를 표현할 때 발생하는 추가적인 불확실성(Additional Uncertainty)과 목표 분포 자체의 내재적 엔트로피(Inherent Entropy)를 함께 나타낸다. 이러한 값을 최소화하면 예측 분포가 원하는 분포에 근접하도록 유도할 수 있다.

소프트맥스 활성화 함수와 범주형 교차 엔트로피의 결합은 특히 편리한 기울기 표현식(Gradient Expression)을 생성한다. 각각의 출력 로짓(Output Logit)에 대한 결합 손실 함수(Combined Loss Function)의 미분값(Derivative)은 해당 클래스의 예측 확률에서 이에 대응하는 목표 확률을 뺀 값과 동일하다. 이러한 단순화된 관계는 각각의 출력 유닛(Output Unit)에 유의미한 학습 신호(Learning Signal)를 제공하며, 신경망 전체에 걸쳐 효율적인 역전파(Backpropagation)를 지원한다.

올바른 클래스의 경우 예측 확률이 1보다 작으면 일반적으로 기울기(Gradient)는 음수가 되며, 경사 하강법(Gradient Descent)을 통해 해당 로짓이 증가하도록 유도한다. 잘못된 클래스의 경우 양의 기울기(Positive Gradient)는 해당 로짓이 감소하도록 유도한다. 이러한 동시적인 보정(Simultaneous Correction)은 범주 사이의 경쟁 관계(Competition)를 형성하며, 신경망이 적절한 클래스에 더 높은 확률을 할당하는 능력을 점진적으로 향상시킨다.

수치적 안정성(Numerical Stability)은 범주형 교차 엔트로피를 구현할 때 중요하게 고려해야 하는 요소이다. 소프트맥스 함수를 직접 계산하는 과정에는 지수 연산(Exponentiation)이 포함되며, 큰 양의 로짓에 대해서는 수치적 오버플로(Numerical Overflow)가 발생할 수 있다. 마찬가지로 극도로 작은 예측 확률은 언더플로(Underflow) 또는 정의되지 않은 로그 계산(Undefined Logarithmic Calculation)을 유발할 수 있다. 이러한 수치적 문제는 무한 손실(Infinite Loss)이나 유효하지 않은 기울기(Invalid Gradient)를 생성하여 신경망 학습의 신뢰성을 저하시킬 수 있다.

안정적인 구현 방식(Stable Implementation)은 로그-합-지수 변환(Log-Sum-Exp Transformation)을 사용하여 이러한 문제를 해결한다. 지수 연산을 수행하기 전에 최댓값에 해당하는 로짓(Maximum Logit)을 빼면 수학적 결과를 유지하면서 수치적 오버플로의 위험을 감소시킬 수 있다. 로그 소프트맥스(Log-Softmax)와 교차 엔트로피 계산을 결합하면 반올림된 확률값에 대한 로그를 명시적으로 계산하는 과정도 피할 수 있다. 이러한 기법은 대규모 학습(Large-Scale Training)과 혼합 정밀도 학습(Mixed-Precision Training) 환경에서 특히 중요하다.

파이토치(PyTorch)의 CrossEntropyLoss는 원시 로짓(Raw Logit)을 입력으로 받아 내부적으로 로그 소프트맥스와 음의 로그 우도 계산을 결합한다. 일반적인 하드 레이블 분류(Hard-Label Classification)에서는 명시적인 원-핫 벡터를 요구하는 대신 목표값을 정수형 클래스 인덱스(Integer Class Index)로 제공한다. CrossEntropyLoss에 예측값을 전달하기 전에 소프트맥스를 적용하는 것은 일반적으로 잘못된 방법이다. 해당 함수는 정규화되지 않은 점수(Unnormalized Score)를 입력으로 요구하며, 내부적으로 필요한 변환을 수행하기 때문이다.

텐서플로(TensorFlow)와 케라스(Keras)는 원-핫 레이블(One-Hot Label)을 포함하여 범주형 확률 벡터(Categorical Probability Vector)로 표현된 목표값에 대해 CategoricalCrossentropy를 제공한다. SparseCategoricalCrossentropy는 정수로 인코딩된 클래스 레이블(Integer-Encoded Class Label)에 대해 동등한 목적 함수를 제공한다. 두 구현 방식 모두 모델이 원시 로짓을 출력하는지 또는 정규화된 확률을 출력하는지를 지정하는 from_logits 매개변수를 지원한다. 올바른 설정(Configuration)은 손실 함수가 의도된 수치적 표현(Numerical Representation)을 입력받도록 보장한다.

희소 범주형 표현(Sparse Categorical Representation)은 클래스의 수가 많은 경우 특히 유용하다. 명시적인 원-핫 인코딩은 하나의 요소만 0이 아닌 값을 갖더라도 가능한 모든 범주에 대응하는 요소를 포함하는 목표 벡터를 요구한다. 정수형 클래스 인덱스를 사용하면 목표값의 저장 공간 요구사항(Storage Requirement)을 감소시키고 데이터 준비(Data Preparation)를 단순화할 수 있다. 하드 레이블(Hard Label)에 대해서는 희소 범주형 교차 엔트로피(Sparse Categorical Cross-Entropy)와 일반적인 범주형 교차 엔트로피가 수학적으로 동등한 학습 목적 함수(Learning Objective)를 나타낸다.

범주형 교차 엔트로피는 엄격한 원-핫 레이블뿐만 아니라 소프트 목표 분포(Soft Target Distribution)에 대해서도 동작할 수 있다. 소프트 목표값(Soft Target)은 여러 범주에 0이 아닌 확률을 할당함으로써 학습 목적 함수가 불확실성(Uncertainty) 또는 클래스 사이의 관계를 표현할 수 있도록 한다. 레이블 평활화(Label Smoothing), 지식 증류(Knowledge Distillation), 데이터 혼합(Data Mixing)과 같은 기법은 이러한 특성을 활용하여 학습 동작(Training Behavior)을 조정하고 일반화(Generalization) 또는 확률 보정(Probability Calibration)을 잠재적으로 향상시킨다.

레이블 평활화는 엄격한 원-핫 목표 분포를 확률이 다소 분산된 표현(Distributed Probability Representation)으로 대체한다. 올바른 클래스에 정확히 1의 확률을 할당하는 대신, 목표 분포는 전체 확률 질량(Probability Mass)의 일부를 다른 클래스에 할당한다. 이러한 기법은 과도한 확신(Excessive Confidence)을 억제할 수 있지만, 그 효과는 평활화 강도(Smoothing Strength), 데이터셋 특성(Dataset Characteristic), 의도된 확률 해석(Probability Interpretation)에 따라 달라진다.

클래스 불균형(Class Imbalance)은 빈번하게 발생하는 범주가 전체 목적 함수(Aggregate Objective)에 더 많은 샘플을 제공하기 때문에 다중 클래스 학습(Multiclass Learning)에 상당한 영향을 미칠 수 있다. 가중 범주형 교차 엔트로피(Weighted Categorical Cross-Entropy)는 개별 클래스에 서로 다른 중요도를 할당하여 발생 빈도가 낮지만 운영상 중요한 범주가 더 강력한 학습 신호를 받을 수 있도록 한다. 그러나 부적절한 가중치 적용(Weighting)은 예측 확률을 왜곡하거나 일반적인 범주에 대한 성능을 저하시킬 수 있으므로 검증 기반 선택(Validation-Based Selection)이 필수적이다.

손실 축약(Loss Reduction)은 개별 범주형 교차 엔트로피 값이 여러 학습 샘플에 걸쳐 집계되는 방식을 결정한다. 평균 축약(Mean Reduction)은 일반적으로 평균 손실(Average Loss)을 생성하는 반면, 합계 축약(Sum Reduction)은 모든 샘플의 전체 기여도를 누적한다. 축약되지 않은 손실값(Unreduced Loss Value)은 샘플 가중치(Sample Weighting), 주석 마스킹(Annotation Masking), 상세한 오차 분석(Error Analysis)을 가능하게 한다. 서로 다른 배치 크기(Batch Size) 또는 가중치 구성(Weighting Configuration)을 포함하는 실험을 비교할 때는 축약 규칙(Reduction Convention)을 신중하게 관리해야 한다.

분류 목적 함수를 선택할 때는 범주형 교차 엔트로피와 이진 교차 엔트로피(Binary Cross-Entropy, BCE)를 명확하게 구분해야 한다. CCE는 일반적으로 범주가 상호 배타적이며 전체적으로 정규화된 확률 분포를 형성하는 경우에 적합하다. BCE는 여러 레이블이 동일한 입력에 독립적으로 적용될 수 있는 경우에 더 적합하다. 호환되지 않는 목적 함수(Incompatible Objective)를 선택하면 출력 범주 사이에 잘못된 관계를 강제하여 의도된 학습 동작을 저해할 수 있다.

산업 분류 시스템(Industrial Classification System)에서 CCE는 일반적으로 제품 분류(Product Categorization), 기계 운전 상태 인식(Machine Operating-State Recognition), 재료 식별(Material Identification), 상호 배타적 결함 분류(Mutually Exclusive Defect Classification)에 적용된다. 그러나 낮은 범주형 교차 엔트로피가 운영상 중요한 모든 클래스의 정확한 인식을 보장하는 것은 아니다. 혼동 행렬(Confusion Matrix), 클래스별 정밀도(Class-Specific Precision)와 재현율(Recall), 매크로 평균 F1 점수(Macro-Averaged F1-Score), 확률 보정은 실제 분류 성능(Practical Classification Performance)에 대한 상호 보완적인 근거를 제공한다.

궁극적으로 범주형 교차 엔트로피는 다중 클래스 확률 추정(Multiclass Probability Estimation)과 신경망 최적화(Neural Network Optimization) 사이에 수학적 기반이 확립된 연결 관계를 형성한다. 소프트맥스 활성화 함수, 최대 우도 추정, 효율적인 기울기 계산(Efficient Gradient Computation), 안정적인 로짓 기반 구현(Stable Logit-Based Implementation)과의 호환성은 CCE를 다중 클래스 분류의 표준 목적 함수(Standard Objective Function)로 만든다. 적절한 목표값 인코딩(Target Encoding), 클래스 가중치(Class Weighting), 수치적 안정성 및 평가 방법(Evaluation Practice)은 신뢰할 수 있는 배포(Reliable Deployment)를 위한 필수적인 요소이다.

## 05.04 Negative Log Likelihood

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

음의 로그 우도(Negative Log-Likelihood, NLL)는 확률적 기계 학습(Probabilistic Machine Learning)과 신경망 학습(Neural Network Training)에 사용되는 기본적인 목적 함수(Objective Function)이다. 이 함수는 통계적 모델(Statistical Model)이 예측한 확률 분포(Probability Distribution)를 기반으로 관측 데이터를 얼마나 잘 설명하지 못하는지를 측정한다. 음의 로그 우도를 최소화함으로써 신경망은 관측된 결과의 우도(Likelihood)를 증가시키는 매개변수를 학습하며, 통계적 추론(Statistical Inference)과 기울기 기반 최적화(Gradient-Based Optimization) 사이의 수학적 연결 관계를 확립한다.

우도(Likelihood)는 특정 모델 매개변수(Model Parameter)의 집합이 관측된 데이터의 집합을 얼마나 잘 설명하는지를 나타낸다. 지정된 모델에서 발생 가능한 결과를 평가하는 확률(Probability)과 달리, 우도는 관측된 결과를 고정하고 서로 다른 매개변수 구성(Parameter Configuration)을 평가한다. 신경망 학습에서 이러한 매개변수는 일반적으로 주어진 입력에 대해 모델이 생성하는 확률 분포를 결정하는 가중치(Weight)와 편향(Bias)을 포함한다.

최대 우도 추정(Maximum Likelihood Estimation, MLE)은 관측된 학습 데이터(Training Data)의 우도를 최대화함으로써 모델 매개변수를 식별하는 통계적 방법(Statistical Method)이다. 지도 학습(Supervised Learning)에서 신경망은 각각의 입력에 대응하는 목표값의 조건부 확률(Conditional Probability)을 추정한다. 관측값들이 조건부 독립(Conditional Independence)이라는 가정하에 전체 데이터셋(Dataset)의 우도는 이러한 개별 조건부 확률의 곱으로 표현할 수 있다.

확률의 곱을 직접 최대화하는 것은 다수의 작은 확률값을 곱할 때 수치적 언더플로(Numerical Underflow)가 발생할 수 있으므로 상당한 계산상의 어려움(Computational Difficulty)을 초래한다. 자연로그(Natural Logarithm)를 적용하면 최댓값의 위치를 변경하지 않으면서 이러한 곱을 로그 확률(Logarithmic Probability)의 합으로 변환할 수 있다. 로그 함수(Logarithmic Function)는 단조 증가 함수(Monotonically Increasing Function)이므로 로그 우도(Log-Likelihood)를 최대화하는 것은 원래의 우도를 최대화하는 것과 수학적으로 동일하다.

신경망 최적화 알고리즘(Neural Network Optimization Algorithm)은 일반적으로 목적 함수를 최대화하는 대신 최소화하도록 공식화된다. 음의 로그 우도는 음의 부호(Negative Sign)를 도입함으로써 로그 우도의 최대화 문제(Maximization Problem)를 동등한 최소화 문제(Minimization Problem)로 변환한다. 조건부 독립성을 갖는 N개의 학습 샘플에 대해 목적 함수는 일반적으로 NLL = −Σ log p(yᵢ \| xᵢ; θ)로 표현되며, 여기서 θ는 학습 가능한 모델 매개변수(Trainable Model Parameter)를 나타낸다.

이산 분류 문제(Discrete Classification Problem)에서는 관측된 클래스에 할당된 확률이 음의 로그 우도에 대한 해당 클래스의 기여도를 결정한다. 높은 확률은 작은 손실을 생성하는 반면, 낮은 확률은 큰 손실을 생성한다. 예를 들어 올바른 클래스에 0.9의 확률을 할당하면 약 0.105의 손실이 발생하지만, 0.01의 확률을 할당하면 약 4.605라는 상당히 큰 손실이 발생한다.

따라서 음의 로그 우도는 관측된 결과에 매우 낮은 확률을 할당하는 예측에 강력한 페널티(Penalty)를 부여한다. 이산 분류(Discrete Classification)에서는 올바른 결과에 할당된 확률이 1에 가까워질수록 손실이 0에 가까워지는 반면, 해당 확률이 0에 가까워질수록 손실은 제한 없이 증가한다. 이러한 동작은 모델이 실제 관측값에 유의미한 확률 질량(Probability Mass)을 일관되게 할당하는 확률 분포를 생성하도록 유도한다.

이진 교차 엔트로피(Binary Cross-Entropy, BCE)는 베르누이 확률 분포(Bernoulli Probability Distribution)의 음의 로그 우도로부터 직접 유도할 수 있다. 목표 변수(Target Variable)가 0 또는 1의 값을 갖는 경우, 관측값의 우도는 양성 클래스(Positive Class)의 예측 확률을 사용하여 표현된다. 음의 로그를 적용하면 일반적인 BCE 표현식(Expression)이 생성되며, 이는 이진 분류 손실(Binary Classification Loss)이 일반적인 최대 우도 원리(Maximum Likelihood Principle)의 구체적인 응용 사례임을 보여준다.

범주형 교차 엔트로피(Categorical Cross-Entropy, CCE) 역시 관측된 목표값이 하드 클래스 레이블(Hard Class Label)로 표현되는 경우 범주형 확률 분포(Categorical Probability Distribution)의 음의 로그 우도에 해당한다. 신경망은 상호 배타적 클래스(Mutually Exclusive Class) 전체에 대해 정규화된 분포(Normalized Distribution)를 생성하며, NLL은 관측된 범주에 할당된 로그 확률을 평가한다. 이러한 동등성(Equivalence)은 다중 클래스 신경망 분류(Multiclass Neural Network Classification)에서 교차 엔트로피(Cross-Entropy)가 널리 사용되는 이유를 설명한다.

음의 로그 우도의 적용 가능성(Applicability)은 분류 문제를 넘어 연속형 회귀 문제(Continuous Regression Problem)로 확장된다. 확률적 회귀(Probabilistic Regression)에서 신경망은 결정론적 수치 추정값(Deterministic Numerical Estimate)만을 생성하는 대신 연속 확률 분포(Continuous Probability Distribution)의 매개변수를 예측한다. 목적 함수는 예측된 분포에서 관측된 목표값의 확률 밀도(Probability Density)를 평가하여 모델이 기댓값(Expected Value)과 예측 불확실성(Predictive Uncertainty)의 여러 측면을 함께 학습할 수 있도록 한다.

일정한 분산(Constant Variance)을 갖는 독립적인 가우시안 관측 오차(Gaussian Observation Error)를 가정하는 회귀 모델(Regression Model)에서 음의 로그 우도는 스케일이 조정된 평균 제곱 오차(Mean Squared Error, MSE) 목적 함수에 가산 상수(Additive Constant)를 더한 형태로 단순화된다. 이러한 변환은 최솟값의 위치를 변경하지 않으므로 지정된 가정하에서 MSE를 최소화하는 것은 가우시안 우도(Gaussian Likelihood)를 최대화하는 것과 동일하다. 이러한 관계는 제곱 오차 회귀(Squared-Error Regression)에 대한 통계적 근거(Statistical Justification)를 제공한다.

마찬가지로 일정한 척도(Constant Scale)를 갖는 라플라스 분포(Laplace Distribution)를 따르는 독립적인 오차를 가정하면, 평균 절대 오차(Mean Absolute Error, MAE)에 비례하는 음의 로그 우도 목적 함수와 가산 상수가 유도된다. 라플라스 분포의 더 두꺼운 꼬리(Heavier Tail)는 예측 오차(Prediction Error)에 대한 다른 통계적 해석(Statistical Interpretation)을 제공한다. 이러한 관계는 손실 함수의 선택이 관측값의 기저 분포(Underlying Distribution)에 대한 가정을 암묵적으로 설정한다는 것을 보여준다.

확률적 신경망(Probabilistic Neural Network)은 입력에 따라 달라지는 분포 매개변수(Distribution Parameter)를 예측할 수도 있다. 예를 들어 가우시안 회귀 모델(Gaussian Regression Model)은 각각의 관측값에 대해 조건부 평균(Conditional Mean)과 조건부 분산(Conditional Variance)을 모두 생성할 수 있다. 해당 모델의 음의 로그 우도는 분산으로 가중된 제곱 잔차(Variance-Weighted Squared Residual)와 로그 분산 항(Logarithmic Variance Term)을 포함한다. 이를 통해 신경망은 일반적으로 이분산 불확실성(Heteroscedastic Uncertainty)이라고 하는 입력 의존적 관측 잡음(Input-Dependent Observation Noise)을 표현할 수 있다.

로그 분산 항은 모델이 단순히 과도하게 큰 불확실성을 예측함으로써 잔차 페널티(Residual Penalty)를 감소시키는 것을 억제하기 때문에 특히 중요하다. 반대로 비현실적으로 작은 분산을 예측하면 관측값이 추정 평균(Estimated Mean)과 다를 때 상당히 큰 손실이 발생할 수 있다. 실제 구현에서는 분산값이 양수가 되도록 보장해야 하며, 분산이 0에 가까워지는 영역에서 불안정한 동작(Unstable Behavior)을 방지하기 위해 수치적 보호 기법(Numerical Safeguard)을 도입할 수 있다.

이산 확률(Discrete Probability)과 달리 연속 확률 밀도(Continuous Probability Density)는 0과 1 사이의 값으로 제한되지 않는다. 따라서 연속 분포(Continuous Distribution)에서 계산된 음의 로그 우도는 관측값에 대한 예측 확률 밀도가 1을 초과할 경우 음수가 될 수 있다. 그러므로 음의 손실값(Negative Loss Value)이 반드시 구현 오류(Implementation Error)를 의미하는 것은 아니다. 이러한 손실값의 해석은 가정된 확률 분포, 측정 단위(Measurement Unit), 목적 함수의 수학적 공식화(Mathematical Formulation)에 따라 달라진다.

음의 로그 우도의 기울기(Gradient)는 신경망이 예측 확률 분포를 어떻게 매개변수화(Parameterization)하는지에 따라 달라진다. 역전파(Backpropagation) 과정에서 미분값(Derivative)은 분포 매개변수와 이전 계산 계층(Computational Layer)을 통해 전파된다. 소프트맥스(Softmax)를 사용하여 매개변수화된 범주형 분포의 경우, 각각의 로짓(Logit)에 대한 기울기는 예측 확률(Predicted Probability)에서 이에 대응하는 목표 지시값(Target Indicator)을 뺀 값으로 단순화된다.

수치적 안정성(Numerical Stability)은 음의 로그 우도를 계산할 때 필수적인 요소이다. 극도로 작은 확률의 로그를 직접 계산하면 무한하거나 정의되지 않은 수치적 결과(Numerical Result)가 발생할 수 있기 때문이다. 안정적인 구현(Stable Implementation)은 가능한 경우 로그 확률(Log-Probability) 또는 로짓에 대해 직접 연산을 수행한다. 로그-합-지수(Log-Sum-Exp), 로그 소프트맥스(Log-Softmax), 수치적으로 안정적인 분포 함수(Numerically Stable Distribution Function)와 같은 기법은 계산 정확도(Computational Accuracy)를 유지하고 유효하지 않은 기울기(Invalid Gradient)가 발생할 위험을 감소시키는 데 도움이 된다.

파이토치(PyTorch)의 NLLLoss는 일반적인 확률이나 정규화되지 않은 로짓(Unnormalized Logit)이 아닌 로그 확률을 입력받도록 설계되었다. 다중 클래스 분류에서는 이러한 로그 확률을 일반적으로 클래스 차원(Class Dimension)에 대해 LogSoftmax를 적용하여 생성한다. 목표 텐서(Target Tensor)는 일반적으로 정수형 클래스 인덱스(Integer Class Index)를 포함하며, 이를 통해 손실 함수는 각각의 관측된 범주에 대응하는 로그 확률을 선택하고 필요한 음의 부호를 적용할 수 있다.

파이토치는 일반적인 하드 레이블 다중 클래스 분류(Hard-Label Multiclass Classification)를 위해 LogSoftmax와 NLLLoss를 결합한 CrossEntropyLoss도 제공한다. 이러한 통합 구현(Integrated Implementation)은 원시 로짓(Raw Logit)을 입력받고 내부적으로 필요한 수학적 변환을 수행한다. 로짓, 확률, 로그 확률 사이의 차이를 이해하는 것은 필수적이다. 잘못된 수치적 표현(Numerical Representation)을 제공하면 학습 코드(Training Code)가 오류 없이 실행되더라도 유효하지 않은 목적 함수(Invalid Objective Function)가 생성될 수 있기 때문이다.

손실 축약(Loss Reduction)은 개별 음의 로그 우도 값이 전체 학습 목적 함수(Overall Training Objective)에 기여하는 방식을 결정한다. 손실값을 합산하는 것은 조건부 독립 관측값의 음의 로그 우도에 직접적으로 대응하는 반면, 평균을 계산하는 것은 데이터셋 크기(Dataset Size)나 배치 크기(Batch Size)에 대한 의존성이 더 낮은 정규화된 목적 함수(Normalized Objective Function)를 생성한다. 축약되지 않은 손실값(Unreduced Loss Value)은 샘플 가중치(Sample Weighting), 마스킹(Masking), 개별 관측값에 대한 상세한 분석을 지원한다.

음의 로그 우도는 언어 모델링(Language Modeling), 음성 인식(Speech Recognition), 시계열 예측(Time-Series Forecasting)을 포함하는 순차적 예측 문제(Sequential Prediction Problem)에도 널리 적용된다. 자기회귀 모델(Autoregressive Model)에서는 시퀀스(Sequence)의 결합 확률(Joint Probability)을 이전 문맥(Preceding Context)이 주어졌을 때 각 후속 요소의 조건부 확률로 분해한다. 음의 로그를 적용하면 이러한 인수분해(Factorization)는 시퀀스 전체에 대한 조건부 손실(Conditional Loss)의 합으로 변환된다.

언어 모델링에서 토큰 수준의 평균 음의 로그 우도(Average Token-Level Negative Log-Likelihood)는 확률적 예측 성능(Probabilistic Prediction Performance)을 측정하는 일반적인 지표인 퍼플렉서티(Perplexity)와 밀접하게 관련된다. 자연로그를 사용하는 경우 퍼플렉서티는 평균 NLL에 지수 함수(Exponential Function)를 적용하여 계산한다. 낮은 퍼플렉서티는 모델이 관측된 토큰(Token)에 더 높은 기하 평균 확률(Geometric Mean Probability)을 할당한다는 것을 의미하지만, 이것만으로 의미적 정확성(Semantic Accuracy)이나 추론 능력(Reasoning Capability)이 입증되는 것은 아니다.

정규화(Regularization)는 모델 복잡도(Model Complexity)를 제어하고 일반화(Generalization)를 향상시키기 위해 음의 로그 우도 목적 함수에 통합될 수 있다. 베이지안 해석(Bayesian Interpretation)에 따르면 매개변수 사전 분포(Parameter Prior)의 음의 로그에 대응하는 페널티를 추가하면 최대 사후 확률 추정(Maximum A Posteriori Estimation, MAP) 목적 함수가 생성된다. 이러한 공식화는 타당한 모델 매개변수에 대한 사전 가정(Prior Assumption)을 최적화 과정에 통합함으로써 최대 우도 추정을 확장한다.

궁극적으로 음의 로그 우도는 분류(Classification), 회귀(Regression), 순차적 예측(Sequential Prediction) 전반에 걸쳐 확률적 신경망 학습을 위한 통합된 수학적 기반(Unified Mathematical Foundation)을 제공한다. 최대 우도 추정과의 관계는 일반적으로 사용되는 다양한 손실 함수의 통계적 기원(Statistical Origin)을 설명한다. 적절한 분포 가정(Distribution Assumption), 안정적인 수치적 구현(Numerical Implementation), 불확실성 표현(Uncertainty Representation), 일관된 평가(Consistent Evaluation)는 신뢰할 수 있는 확률적 학습 시스템(Probabilistic Learning System)을 개발하기 위한 필수적인 요소이다.

## 05.05 KL Divergence and Cross Entropy

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

쿨백-라이블러 발산(Kullback-Leibler Divergence, KL Divergence)과 교차 엔트로피(Cross-Entropy)는 확률적 기계 학습(Probabilistic Machine Learning)과 신경망 최적화(Neural Network Optimization)를 위한 수학적 기반을 제공하는 정보 이론(Information Theory)의 기본 개념이다. 두 수학적 측정량은 모두 확률 분포(Probability Distribution) 사이의 관계를 설명하며, 분류(Classification), 분포 정합(Distribution Matching), 지식 증류(Knowledge Distillation), 생성 모델링(Generative Modeling), 확률적 추론(Probabilistic Inference)에 널리 사용된다.

확률 분포는 발생 가능한 결과 전체에 걸쳐 확률 질량(Probability Mass) 또는 확률 밀도(Probability Density)가 어떻게 할당되는지를 설명한다. 신경망 학습(Neural Network Training)에서 목표 분포(Target Distribution)는 원하는 확률적 동작(Probabilistic Behavior)을 나타내는 반면, 예측 분포(Predicted Distribution)는 모델의 현재 추정 결과를 나타낸다. 이러한 분포를 비교하기 위해서는 단순히 수치적 거리(Numerical Distance)를 계산하는 것이 아니라 확률 할당(Probability Allocation)의 차이를 포착할 수 있는 수학적 측정 방법(Mathematical Measure)이 필요하다.

엔트로피(Entropy)는 확률 분포의 내재적 불확실성(Inherent Uncertainty)을 측정하는 정보 이론의 기본적인 측정량이다. 이산 분포(Discrete Distribution) P에 대해 엔트로피는 H(P) = −Σ P(x) log P(x)로 정의되며, 합산 연산(Summation)은 발생 가능한 모든 결과에 대해 수행된다. 하나의 결과에 집중된 분포는 0의 엔트로피를 갖는 반면, 균등 분포(Uniform Distribution)는 동일한 유한 결과 집합(Finite Set of Outcomes)에 대한 분포 중에서 최대 엔트로피(Maximum Entropy)를 갖는다.

교차 엔트로피는 다른 분포에 의해 할당된 확률의 음의 로그(Negative Logarithm)에 대한 기댓값(Expected Value)을 평가함으로써 엔트로피의 개념을 확장한다. 목표 분포 P와 예측 분포 Q가 주어지면 교차 엔트로피는 H(P, Q) = −Σ P(x) log Q(x)로 정의된다. 이러한 측정량은 P에 따라 생성된 관측값(Observation)을 Q에 의해 설정된 확률적 가정(Probabilistic Assumption)을 사용하여 표현할 때 발생하는 기대 정보 비용(Expected Information Cost)을 측정한다.

쿨백-라이블러 발산은 두 확률 분포의 확률 비율(Probability Ratio)에 대한 로그의 기댓값을 평가함으로써 두 분포 사이의 불일치(Discrepancy)를 측정한다. 이산 분포 P와 Q에 대해 KL 발산(KL Divergence)은 DKL(P \|\| Q) = Σ P(x) log[P(x)/Q(x)]로 정의된다. 기댓값은 기준 분포(Reference Distribution) P에 대해 계산되므로 비교 방향(Direction of Comparison)은 수학적 해석(Mathematical Interpretation)의 필수적인 구성 요소가 된다.

엔트로피, 교차 엔트로피, KL 발산 사이의 관계는 H(P, Q) = H(P) + DKL(P \|\| Q)로 표현된다. 따라서 교차 엔트로피는 목표 분포의 내재적 불확실성과 목표 분포 및 예측 분포 사이의 불일치로 인해 발생하는 추가적인 정보 비용(Additional Information Cost)으로 구성된다. 이러한 관계는 정보 이론과 확률적 학습 목적 함수(Probabilistic Learning Objective) 사이의 직접적인 연결 관계를 확립한다.

신경망 학습 과정에서 목표 분포가 고정되어 있으면 해당 분포의 엔트로피는 학습 가능한 매개변수(Trainable Parameter)에 대해 일정한 값을 유지한다. 따라서 교차 엔트로피를 최소화하는 것은 목표 분포에서 예측 분포로의 KL 발산을 최소화하는 것과 수학적으로 동일하다. 두 목적 함수(Objective Function)의 수치적 값(Numerical Value)은 서로 다를 수 있지만, 이러한 조건에서는 모델 매개변수(Model Parameter)에 대해 동일한 기울기(Gradient)를 생성한다.

예를 들어 0.8과 0.2의 확률을 포함하는 목표 분포 P와 0.6과 0.4의 확률을 포함하는 예측 분포 Q를 고려할 수 있다. 자연로그(Natural Logarithm)를 사용하면 P의 엔트로피는 약 0.5004이며, P와 Q 사이의 교차 엔트로피는 약 0.5919가 된다. 결과적으로 KL 발산은 약 0.0915이며, 이는 부정확한 예측 분포(Inaccurate Predicted Distribution)로 인해 발생하는 추가적인 정보 비용을 나타낸다.

KL 발산은 필요한 수학적 조건(Mathematical Condition)이 충족되는 유효한 확률 분포(Valid Probability Distribution)에 대해 항상 음이 아닌 값(Nonnegative Value)을 갖는다. 두 분포가 동일할 때 최솟값(Minimum Value)은 0이 되며, 확률이 0인 집합에서는 예외적으로 차이가 존재할 수 있다. 이러한 특성은 모델이 기준 분포의 확률적 동작을 재현하고자 하는 분포 정합에서 KL 발산을 특히 유용한 최적화 목적 함수(Optimization Objective)로 만든다.

음이 아닌 값을 갖는 특성에도 불구하고 KL 발산은 일반적으로 비대칭적(Asymmetric)이며 삼각 부등식(Triangle Inequality)을 만족하지 않기 때문에 수학적 거리 척도(Mathematical Distance Metric)에 해당하지 않는다. 구체적으로 DKL(P \|\| Q)는 반드시 DKL(Q \|\| P)와 동일하지는 않다. 분포의 순서를 반대로 변경하면 기댓값과 서로 다른 결과에 할당되는 상대적 중요도(Relative Importance)가 달라지므로 상당히 다른 최적화 동작(Optimization Behavior)이 발생할 수 있다.

일반적으로 순방향 KL 발산(Forward KL Divergence)이라고 하는 방향은 P가 목표 분포를 나타내고 Q가 모델 분포(Model Distribution)를 나타내는 DKL(P \|\| Q)를 평가한다. 이러한 공식화(Formulation)는 목표 분포에서 발생하는 결과에 모델이 충분하지 않은 확률을 할당하는 상황에 강력한 페널티(Penalty)를 부여한다. 제한된 모델 계열(Restricted Model Family)에서 순방향 KL 최소화(Forward KL Minimization)는 목표 분포와 그 다중 모드(Multiple Mode)를 보다 폭넓게 포괄하도록 유도하는 경우가 많다.

역방향 KL 발산(Reverse KL Divergence)은 모델 분포를 기댓값 계산의 기준으로 사용하여 DKL(Q \|\| P)를 평가한다. 이 방식은 목표 분포가 매우 낮은 확률을 갖는 영역에 모델이 확률을 할당하는 경우 강력한 페널티를 부여한다. 모델이 모든 목표 모드(Target Mode)를 정확하게 표현할 수 없는 경우 역방향 KL 최소화(Reverse KL Minimization)는 제한된 수의 고확률 영역(High-Probability Region) 주변에 확률을 집중시킬 수 있으며, 일반적으로 모드 탐색(Mode-Seeking)이라고 하는 동작을 나타낸다.

이러한 차이는 복잡한 확률 분포(Complex Probability Distribution)를 보다 단순한 매개변수 모델(Parametric Model)로 근사할 때 특히 중요하다. 표현 능력(Representational Capacity)이 충분하지 않은 모델은 서로 구별되는 여러 모드를 동시에 재현하지 못할 수 있다. KL 발산의 방향에 따라 최적화는 여러 모드를 포괄하거나 지배적인 모드(Dominant Mode)에 집중하는 방향을 선호할 수 있다. 이는 목적 함수의 선택(Objective Selection)이 학습된 분포(Learned Distribution)의 특성에 어떠한 영향을 미치는지를 보여준다.

교차 엔트로피는 목표 레이블(Target Label)을 범주형 확률 분포(Categorical Probability Distribution)로 표현할 수 있기 때문에 지도 분류(Supervised Classification)에서 널리 사용된다. 목표값이 원-핫 벡터(One-Hot Vector)로 인코딩되면 올바른 결과가 불확실성 없이 지정되므로 해당 분포의 엔트로피는 0이 된다. 이러한 표현 방식에서는 범주형 교차 엔트로피(Categorical Cross-Entropy)와 목표 분포에서 예측 분포로의 KL 발산이 각각의 학습 샘플(Training Sample)에 대해 동일한 수치적 값을 갖는다.

소프트 목표 분포(Soft Target Distribution)는 여러 결과에 대해 0이 아닌 확률(Nonzero Probability)을 포함하므로 일반적으로 양의 엔트로피(Positive Entropy)를 갖는다. 이러한 상황에서 교차 엔트로피와 KL 발산은 목표 분포의 엔트로피만큼 차이가 발생한다. 이러한 차이는 손실값(Loss Value)을 해석할 때 중요하다. 소프트 목표 분포를 완벽하게 재현하는 모델이라도 목표 엔트로피(Target Entropy)와 동일한 0이 아닌 교차 엔트로피를 생성하기 때문이다.

지식 증류(Knowledge Distillation)는 신경망 학습에서 KL 발산이 활용되는 대표적인 응용 사례이다. 규모가 더 크거나 성능이 더 우수한 교사 모델(Teacher Model)은 가능한 출력 전체에 대한 확률 분포를 생성하며, 학생 모델(Student Model)은 해당 분포를 근사하도록 학습한다. 일반적인 하드 레이블(Hard Label)과 달리 교사 모델의 확률(Teacher Probability)은 상대적 확신도(Relative Confidence)와 대안 클래스(Alternative Class) 사이의 관계에 대한 정보를 포함하므로 학생 신경망에 보다 풍부한 감독 신호(Supervision Signal)를 제공한다.

온도 스케일링(Temperature Scaling)은 지식 증류 과정에서 교사 모델과 학생 모델에 의해 생성되는 확률 분포를 조정하기 위해 빈번하게 적용된다. 소프트맥스(Softmax)를 적용하기 전에 로짓(Logit)을 온도 매개변수(Temperature Parameter)로 나누면 예측 확률의 집중도(Concentration)가 변경된다. 높은 온도는 클래스 사이의 관계를 드러내는 보다 부드러운 분포(Soft Distribution)를 생성하며, 적절한 온도 제곱 스케일링 계수(Temperature-Squared Scaling Factor)는 기울기 크기(Gradient Magnitude)의 변화를 보상하는 데 도움이 된다.

KL 발산은 잠재 공간(Latent Space)에서 입력 데이터의 확률적 표현(Probabilistic Representation)을 학습하는 변분 오토인코더(Variational Autoencoder, VAE)에서도 핵심적인 역할을 수행한다. 학습 목적 함수는 일반적으로 기대 재구성 손실(Expected Reconstruction Loss)과 근사 사후 분포(Approximate Posterior Distribution) 및 지정된 사전 분포(Prior Distribution) 사이의 KL 발산 항(KL Divergence Term)을 결합한다. 이러한 정규화(Regularization)는 샘플링(Sampling), 재구성(Reconstruction), 새로운 관측값의 생성(Generation)을 지원하는 구조화된 잠재 표현(Structured Latent Representation)을 형성하도록 유도한다.

변분 추론(Variational Inference)에서 KL 발산은 직접 계산하기 어려운 확률 분포를 근사하기 위해 사용된다. 계산 가능한 분포(Tractable Distribution)는 잠재 변수(Latent Variable) 또는 모델 매개변수에 대한 복잡한 사후 분포(Complex Posterior Distribution)를 근사하도록 최적화된다. 정확한 사후 분포(Exact Posterior Distribution)는 계산상 접근하기 어려울 수 있으므로 일반적으로 증거 하한(Evidence Lower Bound, ELBO)을 통해 최적화를 수행한다. ELBO는 해당 역방향 KL 최소화에 대해 동등한 최적화 목적 함수를 제공한다.

수치적 안정성(Numerical Stability)은 KL 발산과 교차 엔트로피를 구현할 때 필수적인 요소이다. 예측 분포가 양의 목표 확률(Positive Target Probability)을 갖는 결과에 0의 확률을 할당하면 순방향 KL 발산과 교차 엔트로피는 모두 무한대(Infinity)가 된다. 목표 확률이 0인 항은 일반적인 수학적 규칙에 따라 0으로 처리된다. 따라서 안정적인 로그 연산(Stable Logarithmic Operation)과 확률 경계(Probability Boundary)에 대한 신중한 처리는 신뢰할 수 있는 학습을 위해 필요하다.

파이토치(PyTorch)의 KLDivLoss는 일반적으로 모델 출력(Model Output)이 로그 확률(Log-Probability)로 표현되도록 요구하는 반면, 목표값은 기본적으로 확률값(Probability Value)으로 제공된다. log_target 옵션을 사용하면 목표값을 로그 형태(Logarithmic Form)로 제공할 수 있다. 개발자는 확률, 로짓, 로그 확률을 신중하게 구분해야 한다. 잘못된 입력 표현(Input Representation)이나 반대로 지정된 분포 순서(Distribution Ordering)는 수학적으로 의도하지 않은 최적화 목적 함수를 생성할 수 있기 때문이다.

손실 축약(Loss Reduction)은 구현 과정에서 고려해야 하는 또 다른 중요한 요소이다. 범주형 분포의 배치(Batch)에 대해 KL 발산은 결과 차원(Outcome Dimension) 전체의 기여도를 합산하고 샘플 전체에 대해 평균을 계산하는 방식으로 산출된다. 파이토치는 이러한 규칙을 따르는 batchmean 축약 방식을 제공한다. 반면 요소별 평균 축약(Elementwise Mean Reduction)은 출력 요소(Output Element)의 수와 관련된 추가적인 스케일링 계수(Scaling Factor)를 도입하여 기울기 크기에 영향을 미칠 수 있다.

궁극적으로 KL 발산과 교차 엔트로피는 확률 분포를 비교하고 확률적 학습 목적 함수를 정의하기 위한 상호 보완적인 수학적 도구(Complementary Mathematical Tool)를 제공한다. 엔트로피와의 관계는 분류의 통계적 기반(Statistical Foundation)을 설명하며, 보다 광범위한 응용은 분포 근사(Distribution Approximation), 지식 전달(Knowledge Transfer), 생성 모델링으로 확장된다. 올바른 분포 순서, 수치적 표현(Numerical Representation), 축약 규칙(Reduction Convention)은 효과적인 구현(Effective Implementation)을 위한 필수적인 요소이다.

## 05.06 Focal Loss and Class Imbalance [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

초점 손실(Focal Loss)은 신경망 학습(Neural Network Training) 과정에서 발생하는 클래스 불균형(Class Imbalance)과 쉽게 분류되는 샘플의 불균형적인 영향력을 해결하기 위해 설계된 특수한 분류 손실 함수(Classification Loss Function)이다. 이 함수는 정확하게 분류된 관측값의 기여도를 감소시키는 동적 조절 인자(Dynamic Modulation Factor)를 도입하여 기존의 교차 엔트로피 손실(Cross-Entropy Loss)을 확장한다. 이러한 메커니즘(Mechanism)은 모델이 분류하기 어려운 샘플, 오분류된 샘플(Misclassified Sample), 잠재적으로 과소 대표된 샘플(Underrepresented Sample)에 학습 능력을 집중하도록 유도한다.

클래스 불균형은 서로 다른 범주에 걸쳐 학습 샘플(Training Sample)의 분포가 상당히 불균등한 경우 발생한다. 이진 분류(Binary Classification)에서는 음성 샘플(Negative Sample)이 양성 샘플(Positive Sample)보다 훨씬 많을 수 있으며, 다중 클래스 데이터셋(Multiclass Dataset)은 소수의 지배적인 범주(Dominant Category)와 다수의 희소 범주(Rare Category)를 포함할 수 있다. 이러한 불균형은 신경망이 빈번하게 관측되는 클래스를 선호하도록 만들며, 높은 전체 정확도(Overall Accuracy)를 달성하더라도 소수 클래스(Minority Class)를 인식하는 능력을 저하시킬 수 있다.

클래스 불균형은 산업 검사(Industrial Inspection), 의료 영상 분석(Medical Image Analysis), 사기 탐지(Fraud Detection), 자율주행(Autonomous Driving), 로봇 인식(Robotic Perception)에서 특히 흔하게 발생한다. 예를 들어 제조 검사 데이터셋(Manufacturing Inspection Dataset)은 수천 개의 정상 제품(Normal Product)을 포함하지만 불량 제품(Defective Product)은 소수만 포함할 수 있다. 적절한 불균형 처리(Imbalance Handling) 없이 학습된 분류기(Classifier)는 대부분의 관측값을 정상으로 예측하여 높은 정확도를 달성하면서도 운영상 중요한 결함(Operationally Significant Defect)을 식별하지 못할 수 있다.

기존의 교차 엔트로피 손실은 올바른 클래스에 할당된 확률에 따라 각각의 학습 샘플을 평가한다. 잘못 분류된 샘플은 개별적으로 더 큰 손실을 생성하지만, 쉽게 분류되는 다수 클래스 샘플(Majority-Class Sample)의 누적 기여도(Accumulated Contribution)가 여전히 전체 목적 함수(Overall Objective)를 지배할 수 있다. 이러한 현상은 음성 관측값(Negative Observation)의 수가 양성 관측값(Positive Observation)의 수보다 극단적으로 많은 경우 특히 중요해진다.

초점 손실은 원래 밀집 객체 검출(Dense Object Detection)의 맥락에서 도입되었다. 밀집 객체 검출기는 이미지 전체에 걸쳐 다수의 후보 객체 위치(Candidate Object Location)를 평가한다. 대부분의 후보 위치는 실제 객체가 아닌 배경(Background)에 해당하므로 상당한 전경-배경 불균형(Foreground-Background Imbalance)이 발생한다. 레티나넷(RetinaNet) 객체 검출 아키텍처(Object Detection Architecture)는 분류 목적 함수(Classification Objective)를 수정함으로써 쉽게 분류되는 배경 샘플의 영향력을 감소시키고 검출기 학습(Detector Training)을 향상시킬 수 있음을 보여주었다.

초점 손실의 수학적 공식화(Mathematical Formulation)는 CE = −log(pₜ)로 표현되는 표준 교차 엔트로피 손실(Standard Cross-Entropy Loss)에서 출발한다. 여기서 pₜ는 올바른 클래스에 할당된 예측 확률(Predicted Probability)을 나타낸다. 이진 분류에서 목표값이 양성이면 pₜ는 예측된 양성 확률(Predicted Positive Probability)과 동일하며, 목표값이 음성이면 1에서 해당 확률을 뺀 값과 동일하다. 이러한 통합 표현(Unified Representation)을 통해 동일한 손실 표현식(Loss Expression)을 두 클래스에 모두 적용할 수 있다.

초점 손실은 (1 − pₜ)를 감마(Gamma) 제곱한 형태의 조절 인자(Modulation Factor)를 도입한다. 결과적인 목적 함수는 FL = −(1 − pₜ)ᵞ log(pₜ)로 표현되며, 여기서 감마는 음이 아닌 집중 매개변수(Focusing Parameter)이다. 올바른 클래스의 예측 확률이 증가할수록 조절 인자는 감소하며, 높은 확신도로 분류된 샘플(Confidently Classified Sample)의 기여도를 감소시키는 동시에 분류하기 어려운 관측값에 상대적으로 더 높은 중요도를 유지한다.

감마가 0이면 조절 인자는 1이 되며, 가중치가 적용되지 않은 초점 손실(Unweighted Focal Loss)은 기존의 교차 엔트로피 손실로 단순화된다. 감마를 증가시키면 정확하게 분류된 샘플에 대한 억제 효과(Suppression Effect)가 강화된다. 그러나 지나치게 큰 값은 중간 수준의 난이도를 갖는 샘플(Moderately Difficult Sample)로부터 얻을 수 있는 유용한 학습 신호(Learning Signal)를 감소시킬 수 있다. 또한 부적절한 최적화 설정(Optimization Setting)과 결합되면 수렴(Convergence)이 느려지거나 불안정한 학습 동작(Unstable Learning Behavior)이 발생할 수 있다.

예를 들어 pₜ = 0.9인 정확하게 분류된 샘플과 pₜ = 0.2인 다른 샘플을 고려할 수 있다. 감마가 2이면 각각의 조절 인자는 0.01과 0.64가 된다. 이에 대응하는 초점 손실값은 각각 약 0.00105와 1.030이다. 이러한 수치적 차이(Numerical Difference)는 초점 손실이 쉽게 분류되는 샘플(Easy Sample)의 상대적 기여도를 크게 감소시키면서도 분류하기 어려운 예측(Difficult Prediction)에 대한 유의미한 페널티(Penalty)를 유지하는 방식을 보여준다.

일반적으로 알파(Alpha)로 표시되는 추가적인 균형 조정 매개변수(Balancing Parameter)를 초점 손실에 통합하여 양성 클래스와 음성 클래스에 서로 다른 중요도를 할당할 수 있다. 알파 균형 초점 손실(Alpha-Balanced Focal Loss)은 FL = −αₜ(1 − pₜ)ᵞ log(pₜ)로 표현되며, 여기서 αₜ는 목표 클래스(Target Class)에 대응하는 가중치(Weight)를 나타낸다. 이러한 공식화는 클래스 의존적 가중치(Class-Dependent Weighting)와 예측 의존적 조절(Prediction-Dependent Modulation)을 하나의 최적화 목적 함수(Optimization Objective) 내에서 결합한다.

알파와 감마 매개변수는 서로 다르지만 상호 보완적인 목적을 수행한다. 알파는 할당된 중요도에 따라 클래스의 상대적 기여도(Relative Contribution)를 조정하는 반면, 감마는 분류 난이도(Classification Difficulty)에 따라 개별 샘플의 기여도를 조정한다. 따라서 클래스 가중치(Class Weighting)는 범주 사이의 차이를 처리하며, 초점 조절(Focal Modulation)은 샘플이 속한 클래스와 관계없이 쉽게 분류되는 관측값과 분류하기 어려운 관측값 사이의 차이를 처리한다.

초점 손실의 기울기 동작(Gradient Behavior)은 조절 인자가 모델의 예측에 의존하기 때문에 표준 교차 엔트로피 손실의 기울기 동작과 다르다. 역전파(Backpropagation) 과정에서 미분(Differentiation)은 로그 손실 항(Logarithmic Loss Term)과 조절 인자를 모두 고려해야 한다. 이러한 상호작용(Interaction)은 높은 확신도로 정확하게 분류된 예측과 관련된 기울기를 억제하는 동시에 여전히 분류하기 어려운 관측값에 대해 상대적으로 더 강력한 보정 신호(Corrective Signal)를 유지한다.

초점 손실은 학습 과정 전체에 걸쳐 변화하는 동적 샘플 가중치(Dynamic Sample Weighting)의 한 형태를 제공한다. 초기에 잘못된 예측을 생성하는 샘플은 목적 함수에 상당한 기여를 할 수 있지만, 모델이 해당 샘플을 정확하게 분류하는 방법을 학습함에 따라 그 기여도는 점진적으로 감소한다. 이러한 적응적 동작(Adaptive Behavior)은 학습 과정 전체에서 클래스 소속(Class Membership)에 따라 관측값에 고정된 중요도를 할당하는 정적 클래스 가중치(Static Class Weighting)와 구별된다.

다중 클래스 분류(Multiclass Classification)에서 초점 손실은 소프트맥스 확률(Softmax Probability)을 사용하여 올바른 범주에 할당된 확률을 선택하고 이에 대응하는 초점 조절을 적용하는 방식으로 공식화할 수 있다. 다중 레이블 분류(Multi-Label Classification)에서는 시그모이드 기반 초점 손실(Sigmoid-Based Focal Loss)을 각각의 레이블에 대해 독립적으로 계산할 수 있다. 적절한 공식화를 선택하기 위해서는 출력 범주(Output Category)가 상호 배타적(Mutually Exclusive)인지 또는 단일 입력 내에서 동시에 발생할 수 있는지를 이해해야 한다.

밀집 객체 검출은 배경 위치(Background Location)의 수가 전경 객체(Foreground Object)의 수보다 훨씬 많을 수 있기 때문에 초점 손실의 중요한 응용 분야에 해당한다. 초점 손실은 쉽게 인식되는 배경 영역(Background Region)의 누적 영향력을 감소시켜 분류 분기(Classification Branch)가 전경 객체와 분류하기 어려운 음성 샘플(Challenging Negative Sample)에 보다 효과적으로 집중하도록 한다. 위치 추정(Localization)과 경계 상자 회귀(Bounding-Box Regression)는 일반적으로 전체 검출 목적 함수(Overall Detection Objective) 내에서 별도의 손실 함수를 사용하여 처리된다.

의미론적 분할(Semantic Segmentation) 역시 중요한 객체 범주가 이미지에서 상대적으로 작은 부분만을 차지하는 경우 초점 손실의 이점을 얻을 수 있다. 예를 들어 도로 손상(Road Damage), 표면 결함(Surface Defect), 작은 장애물(Small Obstacle)은 제한된 수의 픽셀(Pixel)에만 대응할 수 있다. 픽셀 수준 초점 조절(Pixel-Level Focal Modulation)은 쉽게 분류되는 배경 영역의 영향력을 감소시킨다. 다만 공간적 중첩(Spatial Overlap)을 개선하기 위해 다이스 손실(Dice Loss) 또는 교집합 대 합집합 기반 손실(Intersection-over-Union-Based Loss)과 같은 추가적인 목적 함수가 필요할 수 있다.

클래스 불균형은 가중 교차 엔트로피 손실(Weighted Cross-Entropy Loss), 소수 클래스 과다 표본 추출(Minority-Class Oversampling), 다수 클래스 과소 표본 추출(Majority-Class Undersampling), 표적 데이터 증강(Targeted Data Augmentation)을 통해서도 해결할 수 있다. 이러한 접근 방식은 클래스의 상대적 중요도 또는 학습 관측값의 분포를 변경한다. 반면 초점 손실은 예측 난이도(Prediction Difficulty)에 따라 목적 함수를 수정하므로 초점 조절을 상호 보완적인 데이터 수준 불균형 보정 전략(Data-Level Imbalance Correction Strategy)과 결합할 수 있다.

그러나 여러 불균형 보정 기법(Imbalance Correction Technique)을 결합할 때는 각각의 효과가 누적될 수 있으므로 신중한 고려가 필요하다. 공격적인 소수 클래스 과다 표본 추출을 큰 클래스 가중치 및 강력한 초점 조절과 결합하면 희소 관측값(Rare Observation)에 대한 과도한 강조(Excessive Emphasis)가 발생할 수 있다. 이러한 구성은 거짓 양성 예측(False-Positive Prediction)을 증가시키고 주석 오류(Annotation Error)의 영향을 증폭시키며, 실제 운영 환경을 대표하는 데이터셋(Representative Operational Dataset)에 대한 일반화 성능(Generalization Performance)을 저하시킬 수 있다.

초점 손실은 유의미하지만 분류하기 어려운 샘플(Informative Difficult Sample)과 손상되거나 잘못 레이블링된 관측값(Incorrectly Labeled Observation)을 본질적으로 구분하지 않는다. 지속적으로 오분류되는 샘플은 상대적으로 높은 중요도를 유지하므로 잡음이 포함된 레이블(Noisy Label)과 모호한 주석(Ambiguous Annotation)이 학습 과정에서 과도한 관심을 받을 수 있다. 따라서 상당한 측정 불확실성(Measurement Uncertainty)이나 레이블링 불확실성(Labeling Uncertainty)을 포함하는 데이터셋에 초점 손실을 적용할 때는 효과적인 데이터 검증(Data Validation), 주석 품질 관리(Annotation Quality Control), 잔차 오차 분석(Residual Error Analysis)이 중요하다.

초점 손실은 확률 경계(Probability Boundary) 근처에서 불안정해질 수 있는 로그 확률 항(Logarithmic Probability Term)을 포함하기 때문에 수치적으로 안정적인 구현(Numerically Stable Implementation)이 필수적이다. 이진 분류에서는 초점 조절을 적용하기 전에 로짓(Logit)으로부터 직접 안정적인 이진 교차 엔트로피(Binary Cross-Entropy) 계산을 수행할 수 있다. 다중 클래스 분류에서는 로그 소프트맥스 연산(Log-Softmax Operation)이 불안정한 로그를 명시적으로 계산하지 않고 올바른 클래스의 로그 확률(Correct-Class Log-Probability)을 계산하기 위한 신뢰할 수 있는 기반을 제공한다.

파이토치(PyTorch)에서 개발자는 축약되지 않은 이진 또는 범주형 교차 엔트로피 값(Unreduced Binary or Categorical Cross-Entropy Value)과 이에 대응하는 로짓에서 유도된 확률을 사용하여 초점 손실을 구성할 수 있다. 텐서 형태(Tensor Shape), 클래스 인덱스(Class Index), 알파 가중치(Alpha Weight), 축약 방식(Reduction Method)은 계산 과정 전체에서 일관성을 유지해야 한다. 모든 샘플의 손실을 하나의 스칼라(Scalar)로 축약한 이후에 초점 조절을 적용하면 의도된 샘플별 가중치 메커니즘(Sample-Specific Weighting Mechanism)이 사라지게 된다.

알파와 감마의 선택은 특정 구성이 모든 상황에서 최적이라고 가정하는 대신 검증 실험(Validation Experiment)을 기반으로 이루어져야 한다. 0, 1, 2와 같은 감마 값은 비교 분석(Comparative Analysis)을 위한 유용한 시작점을 제공하며, 알파는 클래스 빈도(Class Frequency) 또는 운영상 오차 비용(Operational Error Cost)을 반영할 수 있다. 실험에서는 초점 조절의 효과를 독립적으로 분석하기 위해 일관된 데이터셋, 모델 아키텍처(Model Architecture), 학습 조건(Training Condition)을 유지해야 한다.

초점 손실로 학습된 모델을 평가하려면 소수 클래스 성능(Minority-Class Performance)을 적절하게 반영하는 평가 지표(Evaluation Metric)가 필요하다. 전체 정확도만으로는 희소 범주에 대한 상당한 실패를 발견하지 못할 수 있다. 클래스별 정밀도(Class-Specific Precision), 재현율(Recall), F1 점수(F1-Score), 매크로 평균 지표(Macro-Averaged Metric), 혼동 행렬(Confusion Matrix), 정밀도-재현율 곡선(Precision-Recall Curve)은 보다 유의미한 평가 근거를 제공한다. 객체 검출에서는 클래스별 평균 정밀도(Average Precision, AP)와 평균 정밀도의 평균(mean Average Precision, mAP)을 통해 초점 조절이 서로 다른 범주에 대한 인식 성능을 향상시키는지 확인할 수 있다.

초점 손실은 표준 우도 기반 분류 목적 함수(Standard Likelihood-Based Classification Objective)를 수정하므로 확률 보정(Probability Calibration)도 고려해야 한다. 특히 강력한 초점 조절이나 클래스 가중치가 적용되는 경우 예측 확신도(Predicted Confidence)는 실제 관측된 결과의 발생 빈도(Observed Outcome Frequency)와 직접적으로 일치하지 않을 수 있다. 따라서 예측 확률이 후속 운영 의사결정(Downstream Operational Decision)에 영향을 미치는 경우 실제 환경을 대표하는 검증 데이터(Representative Validation Data)를 사용하여 확률 보정 평가(Calibration Assessment)와 결정 임계값 최적화(Decision-Threshold Optimization)를 수행해야 한다.

궁극적으로 초점 손실은 신경망 학습 과정에서 쉽게 분류되는 관측값의 지배적인 영향력을 감소시키고 분류하기 어려운 샘플을 강조하기 위한 효과적인 메커니즘을 제공한다. 클래스 의존적 가중치와 예측 의존적 조절의 결합은 초점 손실을 불균형 분류(Imbalanced Classification), 밀집 객체 검출, 의미론적 분할에서 특히 가치 있는 손실 함수로 만든다. 신뢰할 수 있는 적용을 위해서는 적절한 매개변수 선택(Parameter Selection), 고품질 학습 데이터(High-Quality Training Data), 안정적인 구현(Stable Implementation), 종합적인 클래스별 평가(Comprehensive Class-Specific Evaluation)가 필요하다.

## 05.07 Custom Loss Functions [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

사용자 정의 손실 함수(Custom Loss Function)는 기존의 손실 함수(Conventional Loss Function)가 원하는 학습 동작(Learning Behavior)을 충분히 표현하지 못하는 경우 신경망 학습(Neural Network Training)을 유도하기 위해 설계되는 응용 분야별 수학적 목적 함수(Application-Specific Mathematical Objective)이다. 평균 제곱 오차(Mean Squared Error), 교차 엔트로피(Cross-Entropy), 초점 손실(Focal Loss)과 같은 표준 목적 함수(Standard Objective)는 다양한 문제에서 효과적이지만, 복잡한 응용 분야에서는 추가적인 제약 조건(Constraint), 특수한 페널티(Specialized Penalty), 또는 여러 최적화 기준(Optimization Criteria)의 결합이 필요한 경우가 많다.

사용자 정의 손실 함수의 설계는 모델 예측(Model Prediction)과 응용 분야 요구사항(Application Requirement) 사이의 관계를 명확하게 이해하는 것에서 시작된다. 개발자는 어떤 예측 오차(Prediction Error)가 허용 가능한지, 어떤 오차가 심각한 결과를 초래하는지, 그리고 학습 과정에서 어떤 특성을 보존해야 하는지를 식별해야 한다. 이러한 요구사항은 바람직하지 않은 모델 동작(Undesirable Model Behavior)을 정량화하고 유의미한 보정 신호(Corrective Signal)를 제공하는 수학적 표현식(Mathematical Expression)으로 변환된다.

신경망은 일반적으로 역전파(Backpropagation)를 통해 학습되므로 사용자 정의 손실 함수는 일반적으로 기울기 기반 최적화(Gradient-Based Optimization)를 지원해야 한다. 손실 함수의 수학적 연산(Mathematical Operation)은 미분 가능(Differentiable)하거나 적절한 부분 기울기(Subgradient) 또는 기울기 추정기(Gradient Estimator)를 적용할 수 있어야 한다. 이산적 의사결정(Discrete Decision), 불연속 임계값(Discontinuous Threshold), 미분 불가능한 연산(Non-Differentiable Operation)을 포함하는 목적 함수는 효과적인 학습 신호(Learning Signal)를 제공하기 위해 연속 근사(Continuous Approximation) 또는 미분 가능한 대리 함수(Differentiable Surrogate Function)가 필요할 수 있다.

가장 단순한 형태의 사용자 정의 손실은 응용 분야별 우선순위(Application-Specific Priority)를 반영하도록 기존 목적 함수를 수정하는 것이다. 예를 들어 평균 제곱 오차는 개별 샘플(Individual Sample)이나 출력 차원(Output Dimension)에 서로 다른 가중치(Weight)를 할당하는 방식으로 확장할 수 있다. 이러한 수정은 완전히 새로운 수학적 공식화(Mathematical Formulation)나 신경망 아키텍처(Neural Network Architecture)의 상당한 변경 없이도 중요한 관측값이 매개변수 갱신(Parameter Update)에 더 강하게 기여하도록 한다.

비대칭 손실 함수(Asymmetric Loss Function)는 예측 오차의 방향에 따라 서로 다른 실제적 결과(Practical Consequence)가 발생하는 경우 유용하다. 산업용 무게 추정(Industrial Weight Estimation)에서 운송되는 객체의 무게를 과소 추정(Underestimation)하는 것은 과대 추정(Overestimation)하는 것보다 더 큰 운영상 위험(Operational Risk)을 초래할 수 있다. 잔차(Residual)를 예측값에서 관측된 목표값을 뺀 값으로 정의하는 경우, 비대칭 목적 함수(Asymmetric Objective)는 양의 잔차(Positive Residual)보다 음의 잔차(Negative Residual)에 더 큰 페널티를 할당할 수 있다.

복합 손실 함수(Composite Loss Function)는 여러 수학적 목적 함수를 하나의 스칼라 손실(Scalar Loss)로 결합한다. 일반적인 공식화는 Ltotal = λ₁L₁ + λ₂L₂ + \... + λₙLₙ으로 표현되며, 각각의 구성 요소(Component)는 특정 학습 요구사항(Learning Requirement)을 나타내고 각각의 계수(Coefficient)는 해당 구성 요소의 상대적 기여도(Relative Contribution)를 제어한다. 이러한 접근 방식은 신경망이 단일 예측 오차 측정량(Prediction Error Measure)에만 집중하는 대신 여러 상호 보완적인 특성(Complementary Characteristic)을 동시에 최적화할 수 있도록 한다.

다중 작업 학습(Multi-Task Learning)은 하나의 공유 신경망(Shared Neural Network)이 분류(Classification), 회귀(Regression), 분할(Segmentation) 또는 기타 작업을 동시에 수행할 수 있기 때문에 복합 손실 함수에 빈번하게 의존한다. 각각의 출력 분기(Output Branch)는 적절한 손실 함수와 연결되며, 개별 손실은 학습 과정에서 결합된다. 결과적으로 생성되는 기울기(Gradient)는 작업별 계층(Task-Specific Layer)과 공유 특징 표현(Shared Feature Representation)에 모두 영향을 미치므로 관련 목적 함수 전반에 걸쳐 조정된 학습(Coordinated Learning)을 가능하게 한다.

예를 들어 산업용 시각 검사 시스템(Industrial Visual Inspection System)은 제품 범주(Product Category)를 분류하고 물리적 치수(Physical Dimension)를 추정하며 결함 영역(Defective Region)을 식별하는 작업을 동시에 수행할 수 있다. 이러한 시스템의 사용자 정의 목적 함수(Custom Objective)는 분류를 위한 범주형 교차 엔트로피(Categorical Cross-Entropy), 치수 회귀(Dimensional Regression)를 위한 후버 손실(Huber Loss), 분할을 위한 다이스 손실(Dice Loss)을 결합할 수 있다. 각각의 구성 요소는 통합 검사 시스템(Integrated Inspection System)의 특정 기능적 요구사항(Functional Requirement)을 반영하는 서로 다른 학습 신호를 제공한다.

손실 가중치 조정(Loss Weighting)은 개별 손실 구성 요소(Individual Loss Component)가 상당히 다른 수치적 규모(Numerical Scale)를 가질 수 있으므로 여러 목적 함수를 결합할 때 중요하게 고려해야 하는 요소이다. 큰 잔차 값을 갖는 회귀 손실(Regression Loss)은 두 작업이 동일하게 중요하더라도 분류 손실(Classification Loss)을 압도할 수 있다. 정규화(Normalization), 신중하게 선택된 가중 계수(Weighting Coefficient), 기울기 기반 균형 조정 기법(Gradient-Based Balancing Technique)은 하나의 목적 함수가 나머지 학습 요구사항을 압도하는 현상을 방지하는 데 도움이 된다.

정적 손실 가중치(Static Loss Weight)는 학습 과정 전체에서 일정하게 유지되는 반면, 동적 가중치 전략(Dynamic Weighting Strategy)은 개별 작업의 학습 진행 상태(Learning Progress)에 따라 계수를 조정한다. 적응적 접근 방식(Adaptive Approach)은 기울기 크기(Gradient Magnitude), 추정된 작업 불확실성(Estimated Task Uncertainty), 또는 상대적 손실 감소율(Relative Rate of Loss Reduction)을 고려할 수 있다. 이러한 메커니즘(Mechanism)은 서로 경쟁하는 목적 함수(Competing Objective) 사이의 균형을 향상시킬 수 있지만, 그 효과는 기저 가정(Underlying Assumption)과 작업 사이의 관계에 따라 달라진다.

제약 조건 기반 손실 함수(Constraint-Based Loss Function)는 수학적 요구사항(Mathematical Requirement)이나 물리적 요구사항(Physical Requirement)을 최적화 목적 함수(Optimization Objective)에 직접 통합한다. 모델의 예측이 알려진 관계(Known Relationship), 보존 법칙(Conservation Principle), 기하학적 제약(Geometric Restriction), 또는 허용 가능한 운영 범위(Acceptable Operating Range)를 위반하면 페널티를 부여할 수 있다. 이러한 페널티는 관측된 레이블(Observed Label)을 넘어서는 추가적인 감독 신호(Additional Supervision)를 제공하며, 확립된 도메인 지식(Domain Knowledge)과 공학적 요구사항(Engineering Requirement)에 일관된 예측을 생성하도록 유도할 수 있다.

예를 들어 이동 로봇(Mobile Robot)의 움직임을 추정하는 신경망은 물리적으로 타당하지 않은 속도 변화(Physically Implausible Velocity Change), 과도한 가속도(Excessive Acceleration), 또는 운동학적 제약 조건(Kinematic Constraint)의 위반에 대한 페널티를 포함할 수 있다. 예측 정확도(Prediction Accuracy)와 물리적 일관성(Physical Consistency)을 결합하면 추정된 궤적(Estimated Trajectory)의 실용성을 향상시킬 수 있다. 그러나 소프트 페널티(Soft Penalty)는 엄격한 제약 조건 충족(Strict Constraint Satisfaction)을 보장하지 않으므로 안전 필수 시스템(Safety-Critical System)에서는 독립적인 제약 조건 강제 메커니즘(Independent Enforcement Mechanism)이 여전히 필요할 수 있다.

물리 정보 기반 신경망(Physics-Informed Neural Network, PINN)은 제약 조건 기반 손실 설계(Constraint-Based Loss Design)의 특수한 응용 사례에 해당한다. 이러한 신경망의 목적 함수는 일반적으로 관측 데이터(Observed Data), 초기 조건(Initial Condition), 경계 조건(Boundary Condition), 지배 미분 방정식(Governing Differential Equation)의 잔차와 관련된 오차를 결합한다. 자동 미분(Automatic Differentiation)은 물리 방정식(Physical Equation)에 필요한 미분값(Derivative)을 계산할 수 있도록 하며, 이를 통해 신경망은 실험적 관측값(Experimental Observation)과 수학적 모델(Mathematical Model)을 모두 근사하는 해(Solution)를 학습할 수 있다.

정규화 항(Regularization Term)은 모델 복잡도(Model Complexity)를 제어하고 일반화(Generalization)를 향상시키기 위해 사용자 정의 손실 함수에 통합될 수도 있다. L1 정규화(L1 Regularization)는 선택된 매개변수의 절댓값 크기(Absolute Magnitude)에 페널티를 부여하는 반면, L2 정규화(L2 Regularization)는 해당 매개변수의 제곱 크기(Squared Magnitude)에 페널티를 부여한다. 추가적인 정규화 목적 함수(Regularization Objective)는 희소 표현(Sparse Representation), 부드러운 예측(Smooth Prediction), 일관된 특징 임베딩(Consistent Feature Embedding), 또는 입력 데이터의 섭동(Perturbation)에 대한 민감도 감소(Reduced Sensitivity)를 유도할 수 있다.

거리 척도 학습(Metric Learning)은 클래스 확률(Class Probability)을 직접 예측하는 대신 특징 표현(Feature Representation) 사이의 관계에 대해 동작하는 특수한 목적 함수를 도입한다. 대조 손실(Contrastive Loss)은 유사한 샘플(Similar Sample)이 임베딩 공간(Embedding Space)에서 서로 가까운 위치를 차지하도록 유도하는 동시에 비유사 샘플(Dissimilar Sample)을 분리한다. 삼중항 손실(Triplet Loss)은 기준 샘플(Anchor Sample), 양성 샘플(Positive Sample), 음성 샘플(Negative Sample)의 표현을 비교하여 양성 샘플까지의 거리가 음성 샘플까지의 거리보다 지정된 마진(Margin)만큼 작게 유지되도록 유도한다.

사용자 정의 목적 함수는 기존의 평가 지표(Evaluation Metric)를 직접 최적화하기 어려운 응용 분야에서도 중요하다. 분류 정확도(Classification Accuracy), 이산형 F1 점수(Discrete F1-Score), 임계값 기반 검출 지표(Threshold-Based Detection Metric)는 일반적으로 미분 불가능한 연산을 포함한다. 미분 가능한 대리 손실 함수(Differentiable Surrogate Loss Function)는 이러한 평가 지표의 특정 특성을 근사할 수 있으며, 이산적 평가 절차(Discrete Evaluation Procedure)를 직접 미분하지 않고도 기울기 기반 최적화를 통해 응용 분야와 관련된 성능(Application-Relevant Performance)을 향상시킬 수 있도록 한다.

의미론적 분할(Semantic Segmentation)에서 사용자 정의 손실 함수는 픽셀 수준 분류 목적 함수(Pixel-Level Classification Objective)와 영역 수준 중첩 목적 함수(Region-Level Overlap Objective)를 빈번하게 결합한다. 교차 엔트로피는 개별 픽셀 예측(Individual Pixel Prediction)을 평가하는 반면, 다이스 손실은 미분 가능한 공식화(Differentiable Formulation)를 사용하여 예측 영역(Predicted Region)과 목표 영역(Target Region) 사이의 중첩 정도(Degree of Overlap)를 측정한다. 이러한 목적 함수의 결합은 객체 경계(Object Boundary), 작은 전경 영역(Small Foreground Region), 클래스 불균형(Class Imbalance)이 중요한 고려사항인 경우 분할 성능(Segmentation Performance)을 향상시킬 수 있다.

샘플 마스킹(Sample Masking)은 사용자 정의 손실 설계의 또 다른 중요한 구성 요소이다. 실제 환경의 데이터셋(Real-World Dataset)은 학습 목적 함수에 기여해서는 안 되는 누락된 주석(Missing Annotation), 유효하지 않은 센서 측정값(Invalid Sensor Measurement), 또는 부분적으로 레이블링된 관측값(Partially Labeled Observation)을 포함할 수 있다. 이진 마스크(Binary Mask) 또는 연속형 마스크(Continuous Mask)는 개별 손실 요소(Individual Loss Element)의 기여도를 선택적으로 제어할 수 있다. 전체 유효 가중치(Total Valid Weight)를 기준으로 정규화하면 사용 가능한 관측값의 수가 서로 다른 배치(Batch) 사이에서도 일관된 손실 규모(Consistent Loss Scale)를 유지하는 데 도움이 된다.

수치적 안정성(Numerical Stability)은 사용자 정의 목적 함수의 구현 과정 전체에서 고려되어야 한다. 로그(Logarithm), 나눗셈(Division), 제곱근(Square Root), 지수 함수(Exponential Function)를 포함하는 연산은 입력값이 문제가 발생할 수 있는 수치적 범위(Numerical Range)에 접근할 때 무한대 값(Infinite Value)이나 유효하지 않은 기울기(Invalid Gradient)를 생성할 수 있다. 안정적인 수학적 공식화(Stable Mathematical Formulation), 적절한 분모 보호 기법(Denominator Safeguard), 적합한 수치 정밀도(Numerical Precision)는 의도된 최적화 동작(Optimization Behavior)을 불필요하게 변경하지 않으면서 학습 실패(Training Failure)를 방지하는 데 도움이 된다.

파이토치(PyTorch)에서 사용자 정의 손실 함수는 일반적인 텐서 연산(Tensor Operation)을 사용하거나 신경망 모듈 인터페이스(Neural Network Module Interface)를 상속하는 모듈(Module)을 정의하는 방식으로 구현할 수 있다. 계산 그래프(Computational Graph)가 온전하게 유지되는 경우 자동 미분은 지원되는 텐서 연산을 통해 기울기를 계산한다. 중간값(Intermediate Value)을 계산 그래프에서 분리된 텐서(Detached Tensor), 외부 수치 배열(External Numerical Array), 또는 일반적인 스칼라 값(Scalar Value)으로 변환하면 의도하지 않게 기울기 전파(Gradient Propagation)가 중단될 수 있다.

텐서플로(TensorFlow)와 케라스(Keras)는 호출 가능한 손실 함수(Callable Loss Function)와 손실 인터페이스(Loss Interface)의 하위 클래스(Subclass)를 통해 사용자 정의 목적 함수를 지원한다. 개발자는 미분 가능한 프레임워크 연산(Differentiable Framework Operation)을 사용하여 목표 텐서(Target Tensor)와 예측 출력(Predicted Output) 사이의 수학적 관계(Mathematical Relationship)를 정의할 수 있다. 중간 특징(Intermediate Feature), 모델 매개변수(Model Parameter), 또는 여러 출력 분기를 포함하는 보다 복잡한 목적 함수는 의도된 최적화 구조(Optimization Structure)를 유지하기 위해 추가적인 모델 수준 손실(Model-Level Loss)이나 사용자 정의 학습 루프(Customized Training Loop)가 필요할 수 있다.

사용자 정의 손실 함수를 대규모 학습(Large-Scale Training)에 적용하기 전에 검증(Verification)을 수행하는 것은 필수적이다. 개발자는 예상 결과(Expected Result)가 알려진 작은 예제를 사용하여 손실 함수의 수치적 출력(Numerical Output)을 평가하고, 경계 조건 근처에서의 동작을 조사하며, 정확하게 예측된 샘플에 적절한 페널티가 부여되는지 확인해야 한다. 기울기 검증(Gradient Checking)과 자동 미분 테스트(Automatic Differentiation Test)는 수학적 오류(Mathematical Error), 연결이 끊어진 계산 그래프(Disconnected Computational Graph), 예상하지 못한 기울기 크기(Unexpected Gradient Magnitude)를 식별하는 데 도움이 된다.

복합 목적 함수(Composite Objective)를 사용하여 학습할 때는 개별 손실 구성 요소를 모니터링(Monitoring)하는 것이 특히 중요하다. 전체 손실(Total Loss)이 감소하더라도 특정 작업의 성능 저하(Performance Degradation)가 가려질 수 있으며, 하나의 구성 요소가 최적화 과정을 지배하고 있음을 나타낼 수도 있다. 구성 요소별 손실(Component-Level Loss), 기울기 통계(Gradient Statistics), 작업별 검증 지표(Task-Specific Validation Metric)를 기록하면 학습 동역학(Training Dynamics)에 대한 가시성(Visibility)을 향상시키고 가중 계수의 체계적인 조정(Systematic Adjustment)을 지원할 수 있다.

궁극적으로 사용자 정의 손실 함수는 신경망 최적화(Neural Network Optimization)가 특수한 통계적 가정(Specialized Statistical Assumption), 물리적 제약 조건(Physical Constraint), 운영상 우선순위(Operational Priority), 응용 분야별 성능 요구사항(Application-Specific Performance Requirement)을 반영할 수 있도록 한다. 이러한 손실 함수의 효과는 수학적으로 타당한 공식화(Mathematically Sound Formulation), 유의미한 기울기(Meaningful Gradient), 균형 잡힌 목적 함수 구성 요소(Balanced Objective Component), 신뢰할 수 있는 수치적 구현(Reliable Numerical Implementation)에 따라 달라진다. 신중한 검증과 종합적인 평가(Comprehensive Evaluation)는 사용자 정의 목적 함수가 임의로 정의된 학습 손실(Arbitrarily Defined Training Loss)을 단순히 감소시키는 데 그치지 않고 실제 모델 동작(Practical Model Behavior)을 향상시키도록 보장하는 데 중요하다.
