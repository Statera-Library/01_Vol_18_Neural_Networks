**Volume 18. Neural Networks**

# 09. Regularization and Generalization

## 09.00 Overfitting and Underfitting

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

과적합(Overfitting)과 과소적합(Underfitting)은 신경망 학습(Neural Network Training)에서 발생하는 두 가지 근본적인 문제로, 모델이 이전에 관찰하지 않은 데이터에 대해 일반화(Generalization)할 수 있는 능력에 직접적인 영향을 미친다. 신경망은 매우 복잡한 비선형 관계(Nonlinear Relationship)를 근사할 수 있지만, 학습 능력과 사용 가능한 학습 데이터의 특성 사이에 적절한 균형이 유지되어야 한다. 성공적인 학습은 단순히 학습 오차를 최소화하는 것이 아니라 의미 있는 패턴을 발견하는 것을 요구한다.

과적합(Overfitting)은 신경망이 학습 데이터셋(Training Dataset)을 지나치게 잘 학습하면서 무작위 잡음(Random Noise), 무관한 상관관계(Irrelevant Correlation), 레이블 오류(Labeling Error), 개별 샘플에 특화된 특성까지 학습할 때 발생한다. 과적합된 모델은 매우 높은 학습 정확도(Training Accuracy)를 달성하면서도 이전에 관찰하지 않은 데이터에서는 낮은 성능을 나타낼 수 있다. 이러한 현상은 신경망이 대상 문제를 지배하는 근본적인 관계보다 학습 데이터셋에 특화된 정보를 학습했음을 의미한다.

과소적합(Underfitting)은 신경망이 학습 데이터에 존재하는 핵심적인 관계를 충분히 학습하지 못할 때 발생한다. 이러한 문제는 일반적으로 불충분한 모델 용량(Model Capacity), 부족한 학습, 부적절한 아키텍처 선택(Architectural Choice), 과도한 정규화(Regularization), 비효율적인 최적화(Optimization)로 인해 발생한다. 과소적합된 모델은 충분한 표현력을 가진 내부 표현(Internal Representation)을 형성하지 못하기 때문에 학습 데이터셋과 검증 데이터셋 모두에서 상대적으로 높은 오차를 나타낸다.

과적합과 과소적합의 차이는 경험적 위험(Empirical Risk)과 기대 위험(Expected Risk) 사이의 관계를 통해 이해할 수 있다. 경험적 위험은 학습 데이터셋에서 측정된 평균 예측 오차(Prediction Error)를 의미하며, 기대 위험은 근본적인 데이터 분포(Data Distribution) 전체에서 예상되는 예측 오차를 의미한다. 신경망 학습의 근본적인 목적은 유한한 학습 샘플을 대상으로 최적화를 수행하면서도 기대 위험을 최소화하는 것이다.

학습 성능(Training Performance)과 검증 성능(Validation Performance) 사이의 차이는 일반화 격차(Generalization Gap)라고 한다. 큰 일반화 격차는 일반적으로 과적합을 나타내며, 특히 학습 손실(Training Loss)이 지속적으로 감소하는 동안 검증 손실(Validation Loss)이 증가할 때 이러한 현상이 명확하게 나타난다. 그러나 작은 일반화 격차가 반드시 성공적인 학습을 의미하지는 않는다. 신경망이 과소적합된 경우 학습 성능과 검증 성능이 모두 낮은 수준에 머무를 수 있기 때문이다.

학습 및 검증 학습 곡선(Learning Curve)은 이러한 문제를 식별하기 위한 실질적인 진단 정보(Diagnostic Information)를 제공한다. 성공적인 학습 과정에서는 신경망이 유용한 표현을 발견함에 따라 학습 손실과 검증 손실이 일반적으로 함께 감소한다. 과적합이 시작되면 학습 손실은 지속적으로 감소하지만 검증 손실은 정체되거나 증가할 수 있다. 과소적합은 일반적으로 두 데이터셋 모두에서 지속적으로 높은 손실이 나타나는 특징을 가진다.

모델 용량(Model Capacity)은 신경망이 복잡한 함수와 관계를 표현할 수 있는 능력을 의미한다. 계층(Layer), 은닉 뉴런(Hidden Neuron), 학습 가능한 매개변수(Trainable Parameter)의 수를 증가시키면 일반적으로 신경망이 근사할 수 있는 함수의 범위가 확장된다. 그러나 더 높은 표현 용량(Representational Capacity)이 반드시 더 우수한 일반화를 보장하지는 않는다. 신경망이 무관한 패턴과 잡음까지 암기(Memorization)할 수 있는 능력을 갖게 될 수 있기 때문이다.

고전적인 편향-분산 상충 관계(Bias-Variance Tradeoff)는 과적합과 과소적합을 이해하기 위한 이론적 프레임워크(Theoretical Framework)를 제공한다. 높은 편향(High Bias)을 가진 모델은 중요한 관계를 표현하지 못하도록 제한적인 가정을 적용하기 때문에 과소적합이 발생하기 쉽다. 높은 분산(High Variance)을 가진 모델은 학습 샘플의 변화에 지나치게 민감하게 반응하여 불안정한 예측과 과적합을 유발할 수 있다. 효과적인 학습을 위해서는 이러한 두 가지 예측 오차의 원인을 적절하게 관리해야 한다.

학습 데이터의 양(Quantity), 다양성(Diversity), 품질(Quality)은 일반화 성능에 큰 영향을 미친다. 작거나 반복성이 높은 데이터셋으로 학습된 대규모 신경망은 전이 가능한 특징(Transferable Feature)을 학습하는 대신 개별 샘플을 암기할 수 있다. 대표성 있는 학습 샘플의 다양성을 증가시키면 일반적으로 신경망이 의미 있는 관계와 우연한 상관관계를 구별하는 능력이 향상된다. 그러나 품질이 낮은 데이터를 추가하면 새로운 문제가 발생할 수도 있다.

데이터 품질(Data Quality)은 특히 중요하다. 신경망은 잘못된 레이블이 지정된 샘플(Mislabeled Sample), 측정 오차(Measurement Error), 중복 관측값(Duplicated Observation), 편향된 데이터 수집 절차(Biased Data Collection Procedure)로부터 잘못된 관계를 학습할 수 있기 때문이다. 과매개변수화된 신경망(Overparameterized Neural Network)은 무작위로 할당된 레이블에 대해서도 거의 완벽한 학습 정확도를 달성할 수 있다. 따라서 낮은 학습 손실만으로는 모델이 의미 있는 지식을 획득하거나 신뢰할 수 있는 예측 능력을 개발했다고 판단할 수 없다.

허위 상관관계(Spurious Correlation)는 과적합을 유발하는 또 다른 중요한 원인이다. 신경망은 목표 레이블(Target Label)을 배경 색상, 환경 조건, 카메라 특성 또는 원하는 출력과 우연히 상관관계를 가지는 기타 부수적인 특징과 연관시킬 수 있다. 이러한 관계는 학습 성능을 향상시킬 수 있지만, 모델이 새로운 환경에 직면하면 사라질 수 있으며 결과적으로 예측 정확도(Prediction Accuracy)가 크게 저하될 수 있다.

적절한 데이터셋 분할(Dataset Partitioning)은 실제 일반화와 단순 암기를 구별하는 데 필수적이다. 학습 데이터(Training Data)는 매개변수 최적화에 사용하고, 검증 데이터(Validation Data)는 모델 선택(Model Selection)과 하이퍼파라미터 조정(Hyperparameter Tuning)에 사용하며, 테스트 데이터(Test Data)는 독립적인 최종 평가에 사용해야 한다. 이러한 데이터셋 사이의 정보 누출(Information Leakage)은 잘못된 성능 추정치를 생성하고 과적합을 은폐할 수 있으며, 특히 중복되거나 밀접하게 관련된 샘플이 여러 데이터 분할에 포함될 때 이러한 문제가 심화된다.

정규화(Regularization)는 학습 과정을 수정하거나 모델의 동작을 제한하여 일반화 성능을 향상시키도록 설계된 다양한 기법을 포함한다. 명시적 정규화(Explicit Regularization) 방법에는 L1 정규화(L1 Regularization), L2 정규화(L2 Regularization), 가중치 감쇠(Weight Decay), 드롭아웃(Dropout), 레이블 스무딩(Label Smoothing)이 포함된다. 이러한 기법은 서로 다른 메커니즘을 통해 바람직하지 않은 해를 억제하고, 신경망이 개별 학습 샘플과 우연한 통계적 관계에 덜 의존하는 표현을 개발하도록 지원한다.

L1 정규화와 L2 정규화는 모델 매개변수와 관련된 페널티(Penalty)를 최적화 목적 함수(Optimization Objective)에 추가한다. L1 정규화는 희소성(Sparsity)을 유도하는 반면, L2 정규화는 매개변수의 크기가 지나치게 커지는 것을 억제한다. 가중치 감쇠(Weight Decay) 역시 최적화 과정을 통해 매개변수 값이 작아지도록 유도한다. 적절한 정규화 강도(Regularization Strength)는 과적합을 감소시킬 수 있지만, 지나치게 강한 페널티는 학습을 제한하고 과소적합을 유발할 수 있다.

드롭아웃(Dropout)은 학습 과정에서 선택된 신경망 활성값(Neural Activation)을 무작위로 비활성화하여 일반화 성능을 향상시킨다. 이러한 확률적 메커니즘(Stochastic Mechanism)은 특정 뉴런에 대한 과도한 의존성을 감소시키고 신경망이 유용한 정보를 여러 내부 표현에 분산하도록 유도한다. 그러나 지나치게 높은 드롭아웃 확률(Dropout Probability)은 정보 전파(Information Propagation)를 방해하고 유효 학습 용량(Effective Learning Capacity)을 감소시켜 신경망이 학습 데이터셋에 충분히 적합하지 못하도록 만들 수 있다.

데이터 증강(Data Augmentation)은 관련 목표 정보를 유지하는 변환(Transformation)을 통해 학습 샘플의 실질적인 다양성을 확장함으로써 과적합 문제를 완화한다. 이미지 변환(Image Transformation), 제어된 잡음 주입(Controlled Noise Injection), 시간적 교란(Temporal Perturbation), 기타 도메인 특화 변형(Domain-Specific Modification)은 무관한 변화에 대한 불변성(Invariance)을 유도할 수 있다. 그러나 부적절한 데이터 증강은 의미 있는 특징을 왜곡하거나 비현실적인 샘플을 생성하고 과소적합을 심화시킬 수 있다.

조기 종료(Early Stopping)는 검증 성능이 더 이상 충분히 개선되지 않을 때 학습을 종료함으로써 과적합을 제어한다. 최적화 초기 단계에서 신경망은 개별 샘플에 특화된 세부 정보를 학습하기 전에 주요하고 광범위하게 유용한 패턴을 먼저 학습하는 경우가 많다. 따라서 우수한 검증 성능과 관련된 체크포인트(Checkpoint)를 선택하면 신경망이 달성 가능한 최소 학습 손실에 도달하지 않더라도 일반화 성능을 향상시킬 수 있다.

레이블 스무딩(Label Smoothing)은 전체 목표 확률을 하나의 클래스(Class)에 집중시키는 대신 다른 클래스에도 작은 확률을 할당함으로써 경성 분류 목표(Hard Classification Target)를 수정한다. 이러한 기법은 과도한 예측 확신도(Prediction Confidence)를 억제하고 분류 작업(Classification Task)에서 일반화 성능을 향상시킬 수 있다. 그러나 지나친 레이블 스무딩은 클래스 사이의 중요한 차이를 약화시키고 신경망이 정확한 결정 경계(Decision Boundary)를 학습하는 능력을 감소시킬 수 있다.

최적화 동작(Optimization Behavior) 역시 과적합과 과소적합 사이의 균형에 영향을 미친다. 학습률(Learning Rate), 배치 크기(Batch Size), 초기화 전략(Initialization Strategy), 최적화 알고리즘 선택(Optimizer Selection), 학습 기간(Training Duration)은 학습 과정에서 발견되는 해에 영향을 미친다. 부적절한 최적화는 충분한 표현력을 가진 신경망이 학습 데이터에 적합하지 못하도록 만들 수 있으며, 지나치게 장기간 수행되는 최적화는 암기를 증가시킬 수 있다. 이러한 상태를 진단하기 위해서는 최적화 실패(Optimization Failure)와 모델 용량의 한계를 구별해야 한다.

현대 딥러닝(Modern Deep Learning)은 모델 용량의 증가가 반드시 과적합의 증가로 이어진다는 고전적인 가정을 더욱 복잡하게 만든다. 고도로 과매개변수화된 신경망(Highly Overparameterized Neural Network)은 학습 데이터셋을 암기할 수 있을 만큼 충분한 매개변수를 가지고 있음에도 불구하고 우수한 일반화 성능을 달성하는 경우가 있다. 이중 하강(Double Descent)과 암묵적 정규화(Implicit Regularization) 같은 현상은 일반화가 아키텍처, 최적화 동역학(Optimization Dynamics), 데이터 분포, 학습된 표현(Learned Representation) 사이의 상호작용에 의존한다는 사실을 보여준다.

실질적인 엔지니어링(Practical Engineering) 환경에서 과적합을 개선하기 위해서는 대표성 있는 학습 데이터를 증가시키고, 데이터 품질을 향상시키며, 적절한 정규화를 적용하고, 아키텍처를 단순화하거나 학습 기간을 조정할 수 있다. 과소적합을 개선하기 위해서는 모델 용량을 증가시키고, 특징 표현(Feature Representation)을 개선하며, 과도한 정규화를 완화하거나 최적화 설정을 개선해야 할 수 있다. 이러한 개선 조치는 무분별하게 적용하기보다 통제된 실험(Controlled Experiment)을 통해 평가되어야 한다.

산업용 신경망 응용(Industrial Neural Network Application)에서는 분포 변화(Distribution Shift) 상황에서의 일반화도 고려해야 한다. 고정된 조명 조건에서 학습된 시각 검사 모델(Visual Inspection Model)은 조명이 변경될 때 낮은 성능을 나타낼 수 있으며, 로봇 인식 모델(Robotic Perception Model)은 익숙하지 않은 객체, 표면 또는 센서 구성(Sensor Configuration)에 직면할 수 있다. 이러한 실패는 반드시 전통적인 과적합만으로 발생하는 것은 아니며, 더욱 광범위한 데이터셋 포괄 범위(Dataset Coverage), 도메인 적응(Domain Adaptation), 환경 특화 검증(Environment-Specific Validation)이 필요할 수 있다.

신뢰할 수 있는 진단(Reliable Diagnosis)을 위해서는 종합 정확도(Aggregate Accuracy)에만 의존하지 않고 다양한 성능 지표(Performance Metric)를 평가해야 한다. 클래스별 정밀도(Precision)와 재현율(Recall), 회귀 오차(Regression Error), 예측 확신도(Prediction Confidence), 하위 그룹 성능(Subgroup Performance), 환경 변화에 대한 강건성(Robustness)은 평균 성능 지표에 의해 가려진 취약점을 발견할 수 있도록 지원한다. 서로 다른 무작위 시드(Random Seed)와 적절한 데이터셋 분할을 활용한 반복 실험(Repeated Experiment)은 관찰된 일반화 동작에 대한 신뢰도를 더욱 향상시킨다.

궁극적으로 과적합과 과소적합을 관리하는 것은 표현 용량(Representational Capacity), 최적화 효과성(Optimization Effectiveness), 학습 데이터 품질(Training Data Quality), 정규화 강도(Regularization Strength) 사이의 균형을 유지하는 지속적인 과정이다. 잘 설계된 신경망은 개별 관측값에 지나치게 의존하지 않으면서 핵심적인 관계를 학습할 수 있어야 한다. 이러한 균형은 이후에 다루는 다양한 정규화 기법의 기반을 형성하며, 신뢰성(Reliability), 전이 가능성(Transferability), 강건성(Robustness)을 갖춘 딥러닝 시스템(Deep Learning System)의 개발을 지원한다.

## 09.01 L1 L2 and Weight Decay [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

L1 정규화(L1 Regularization), L2 정규화(L2 Regularization), 가중치 감쇠(Weight Decay)는 신경망(Neural Network)의 복잡도(Complexity)를 제어하고 일반화 능력(Generalization Capability)을 향상시키기 위한 근본적인 기법이다. 이러한 방법은 바람직하지 않은 매개변수 구성(Parameter Configuration), 특히 과도한 모델 민감도(Model Sensitivity) 또는 암기(Memorization)와 관련된 구성을 억제함으로써 최적화 과정(Optimization Process)을 수정한다. 이들의 공통적인 목적은 학습 데이터셋을 넘어 신뢰할 수 있는 예측 성능(Predictive Performance)을 달성하는 것이다.

일반적인 신경망 학습(Neural Network Training)은 학습 가능한 매개변수(Trainable Parameter)를 조정하여 작업 특화 손실 함수(Task-Specific Loss Function)를 최소화하는 것을 목표로 한다. 그러나 경험적 학습 손실(Empirical Training Loss)만을 최소화하면 무작위 잡음(Random Noise)이나 개별 샘플에 특화된 관계에 적합한 해가 생성될 수 있다. 정규화(Regularization)는 학습 과정에 추가적인 선호 조건을 도입하여 최적화 알고리즘(Optimizer)이 예측 정확도(Prediction Accuracy)와 적절한 모델 복잡도(Model Complexity) 사이의 균형을 유지하는 매개변수 구성을 발견하도록 유도한다.

L1 정규화(L1 Regularization)는 선택된 모델 매개변수의 절댓값(Absolute Value) 합에 비례하는 페널티(Penalty)를 추가함으로써 기존 손실 함수를 수정한다. 정규화된 목적 함수(Regularized Objective Function)는 J(w) = L(w) + λΣ\|wᵢ\|로 표현할 수 있다. 여기서 L(w)는 기존 작업 손실(Task Loss), wᵢ는 개별 매개변수(Individual Parameter), λ는 정규화 강도(Regularization Strength)를 제어하는 계수를 의미한다. 따라서 절댓값이 큰 매개변수는 전체 목적 함수에 더 큰 영향을 미친다.

0이 아닌 매개변수에 대한 L1 페널티의 미분값(Derivative)은 매개변수의 크기(Magnitude)가 아니라 부호(Sign)에 의해 결정된다. 양의 가중치(Positive Weight)는 양의 페널티 기울기(Penalty Gradient)를 가지며, 음의 가중치(Negative Weight)는 음의 페널티 기울기를 가진다. 0에서는 절댓값 함수(Absolute Value Function)를 미분할 수 없지만, 부분기울기 방법(Subgradient Method)을 적용할 수 있다. 이러한 수학적 특성(Mathematical Property)은 최적화 과정에서 매개변수가 0에 가까워지도록 유도한다.

L1 정규화의 대표적인 특징은 모델 매개변수의 희소성(Sparsity)을 유도할 수 있다는 것이다. 희소성은 많은 매개변수가 0이 되거나 0에 충분히 가까워짐으로써 실질적인 영향을 미치는 연결(Connection)의 수가 감소하는 상태를 의미한다. 이러한 동작은 특징 선택(Feature Selection), 모델 해석 가능성(Model Interpretability), 매개변수 가지치기(Parameter Pruning)를 지원할 수 있다. 다만 일반적인 기울기 기반 최적화 알고리즘(Gradient-Based Optimizer)이 반드시 정확한 0 값을 생성하는 것은 아니다.

L1 정규화는 데이터셋에 많은 입력 특징(Input Feature)이 포함되어 있으며, 그중 일부가 제한적인 예측 정보(Predictive Information)만을 제공하는 경우 특히 유용하다. 다층 퍼셉트론(Multilayer Perceptron)에서 입력 계층(Input Layer)에 L1 페널티를 적용하면 신경망이 관련성이 낮은 특징에 대한 의존성을 감소시키도록 유도할 수 있다. 그러나 정보가 여러 연결을 통해 전파될 수 있으므로 개별 가중치의 희소성이 반드시 특정 특징의 완전한 제거(Feature Elimination)를 의미하는 것은 아니다.

L1 정규화의 효과성(Effectiveness)은 선택된 정규화 계수(Regularization Coefficient)에 크게 의존한다. 상대적으로 작은 계수는 학습된 매개변수에 거의 영향을 미치지 않을 수 있지만, 지나치게 큰 계수는 중요한 연결을 억제하고 표현 용량(Representational Capacity)을 감소시킬 수 있다. 따라서 적절한 계수를 선택하기 위해서는 예측 성능, 매개변수 희소성(Parameter Sparsity), 일반화 격차(Generalization Gap)를 함께 분석하는 검증 실험(Validation Experiment)이 필요하다.

L2 정규화(L2 Regularization)는 선택된 모델 매개변수의 제곱값(Squared Value) 합에 비례하는 페널티를 도입한다. 목적 함수는 J(w) = L(w) + (λ/2)Σwᵢ²로 표현할 수 있다. 여기서 1/2 계수는 미분(Differentiation)을 단순화하여 λwᵢ와 동일한 페널티 기울기를 생성한다. L1 정규화와 달리 L2 페널티 기울기의 크기는 각 매개변수의 크기에 비례하여 증가한다.

L2 정규화의 주요 효과는 작은 가중치가 활성 상태를 유지하도록 허용하면서 지나치게 큰 가중치(Excessively Large Weight)를 억제하는 것이다. 큰 매개변수에는 강한 보정 기울기(Corrective Gradient)가 적용되는 반면, 작은 매개변수에는 상대적으로 약한 보정이 적용된다. 결과적으로 L2 정규화는 높은 희소성을 가진 구조보다는 크기가 감소된 매개변수 분포(Parameter Distribution)를 형성하며, 유용한 정보가 신경망 전체에 분산된 상태로 유지되도록 한다.

큰 매개변수 값은 입력 변화(Input Variation)에 대한 과도한 민감도를 유발할 수 있으며, 특히 여러 계층에 걸친 변환(Transformation)이 작은 교란(Perturbation)을 증폭시키는 경우 이러한 문제가 심화될 수 있다. L2 정규화는 큰 가중치를 억제함으로써 더욱 부드러운 예측 함수(Smooth Predictive Function)를 유도하고 적당한 입력 교란에 대한 강건성(Robustness)을 향상시킬 수 있다. 그러나 신경망 아키텍처(Neural Network Architecture)와 정규화(Normalization) 역시 함수적 동작(Functional Behavior)에 영향을 미치므로 작은 매개변수 값만으로 평활성(Smoothness)이나 일반화가 보장되는 것은 아니다.

L1 정규화와 L2 정규화 사이의 수학적 차이(Mathematical Difference)는 학습된 표현(Learned Representation)에 서로 다른 영향을 미치는 이유를 설명한다. L1 정규화는 0이 아닌 가중치에 일정한 크기의 페널티 기울기(Constant-Magnitude Penalty Gradient)를 적용하는 반면, L2 정규화는 매개변수 크기에 의존하는 기울기(Magnitude-Dependent Gradient)를 적용한다. 따라서 L1은 영향력이 낮은 매개변수를 더욱 적극적으로 억제하는 경향이 있으며, L2는 여러 개의 작은 매개변수에 예측 기여도를 분산시키는 경향이 있다.

확률론적 관점(Probabilistic Perspective)에서 L1 정규화와 L2 정규화는 최대 사후 확률 추정(Maximum A Posteriori Estimation)을 통해 해석할 수 있다. 적절한 가능도(Likelihood)와 스케일링(Scaling) 가정하에서 L1 정규화는 모델 매개변수에 대한 라플라스 사전분포(Laplace Prior)에 대응하며, L2 정규화는 가우시안 사전분포(Gaussian Prior)에 대응한다. 이러한 해석은 정규화가 바람직한 매개변수 구성에 대한 사전 가정(Prior Assumption)을 학습 과정에 어떻게 반영하는지 보여준다.

가중치 감쇠(Weight Decay)는 최적화 과정에서 매개변수의 크기를 직접 감소시키는 밀접하게 관련된 정규화 기법이다. 가중치 감쇠는 반드시 손실 함수에 추가적인 항을 도입하는 대신, 각 매개변수 갱신(Parameter Update) 과정에서 선택된 매개변수에 축소 연산(Shrinkage Operation)을 적용한다. 이러한 메커니즘은 제어되지 않는 매개변수 증가(Parameter Growth)를 억제하며, 작업 특화 목적 함수(Task-Specific Objective Function)를 명시적으로 수정하지 않고도 일반화 성능을 향상시킬 수 있다.

모멘텀(Momentum)이 없는 표준 확률적 경사 하강법(Stochastic Gradient Descent)에서는 일관된 계수 정의를 적용할 경우 가중치 감쇠와 L2 정규화가 수학적으로 동등(Mathematically Equivalent)할 수 있다. L2 정규화가 적용된 갱신식(Update Equation)은 w_new = (1 − ηλ)w − η∇L(w)로 표현할 수 있으며, 여기서 η는 학습률(Learning Rate)을 의미한다. 곱셈 계수(Multiplicative Factor)는 기존 매개변수의 크기를 감소시키며, 나머지 항은 일반적인 기울기 기반 갱신(Gradient-Based Update)을 수행한다.

이러한 동등성(Equivalence)은 일반적으로 Adam, AdaGrad, RMSProp과 같은 적응형 최적화 알고리즘(Adaptive Optimization Algorithm)에서는 성립하지 않는다. L2 정규화가 손실 기울기(Loss Gradient)에 통합되면 정규화에 의한 기여분도 최적화 알고리즘의 적응형 스케일링 메커니즘(Adaptive Scaling Mechanism)을 통해 처리된다. 결과적으로 서로 다른 매개변수는 누적 기울기 통계(Accumulated Gradient Statistics)와 최적화 알고리즘의 내부 상태(Internal State)에 따라 서로 다른 유효 정규화 강도(Effective Regularization Strength)를 경험할 수 있다.

분리형 가중치 감쇠(Decoupled Weight Decay)는 매개변수 축소(Parameter Shrinkage)를 적응형 기울기 처리(Adaptive Gradient Processing)로부터 분리함으로써 이러한 한계를 해결한다. AdamW는 이러한 접근 방식을 구현한 대표적인 최적화 알고리즘이다. AdamW는 작업 손실 기울기(Task Loss Gradient)를 기반으로 적응형 갱신(Adaptive Update)을 계산하는 동시에 가중치 감쇠를 독립적으로 적용한다. 이러한 분리는 가중치 감쇠의 동작을 더욱 예측 가능하게 만들고 정규화 강도의 체계적인 조정(Systematic Tuning)을 용이하게 한다.

가중치 감쇠의 누적 영향(Cumulative Effect)은 감쇠 계수(Decay Coefficient), 학습률 스케줄(Learning Rate Schedule), 최적화 단계(Optimization Step)의 수에 따라 달라진다. 상대적으로 작은 계수라도 장기간의 학습 과정에서 반복적으로 적용되면 상당한 매개변수 축소 효과를 생성할 수 있다. 따라서 배치 크기(Batch Size), 학습 기간(Training Duration), 학습률 스케줄을 변경하면 명목상 가중치 감쇠 계수(Nominal Weight Decay Coefficient)가 동일하더라도 실질적인 정규화 동작(Effective Regularization Behavior)이 달라질 수 있다.

실질적인 신경망 구현(Practical Neural Network Implementation)에서 정규화는 반드시 모든 학습 가능한 매개변수에 균일하게 적용되는 것은 아니다. 편향 매개변수(Bias Parameter)와 정규화 계층(Normalization Layer)에 관련된 스케일링 매개변수(Scaling Parameter) 또는 이동 매개변수(Shifting Parameter)는 가중치 감쇠의 적용 대상에서 제외되는 경우가 많다. 이러한 매개변수는 일반적인 연결 가중치(Connection Weight)와 서로 다른 기능적 역할을 수행하므로 무분별하게 페널티를 적용하면 활성값 분포(Activation Distribution)를 방해하거나 최적화 효과성(Optimization Effectiveness)을 감소시킬 수 있다.

계층별 정규화(Layer-Specific Regularization)는 서로 다른 신경망 구성 요소가 상이한 학습 특성(Learning Characteristic)을 나타낼 때 추가적인 유연성(Flexibility)을 제공한다. 예를 들어, 사전 학습된 특징 추출기(Pretrained Feature Extractor)는 새롭게 초기화된 분류 헤드(Classification Head)보다 약한 정규화가 필요할 수 있다. 마찬가지로 임베딩 계층(Embedding Layer), 합성곱 계층(Convolutional Layer), 완전 연결 계층(Fully Connected Layer)은 매개변수 분포와 기능적 역할(Functional Responsibility)에 따라 서로 다른 감쇠 계수를 적용함으로써 이점을 얻을 수 있다.

L1 정규화와 L2 정규화는 하나의 최적화 목적 함수(Optimization Objective Function) 내에서 결합할 수도 있으며, 이러한 접근 방식은 일반적으로 엘라스틱 넷 정규화(Elastic Net Regularization)라고 한다. 결합된 페널티(Combined Penalty)는 매개변수 희소성과 제어된 가중치 크기(Controlled Weight Magnitude)를 동시에 유도한다. 이러한 접근 방식은 특징 선택과 안정적인 분산 표현(Distributed Representation)이 동시에 요구되는 경우 유용할 수 있지만, 여러 정규화 계수를 도입하면 하이퍼파라미터 선택(Hyperparameter Selection)의 복잡도가 증가한다.

적절한 정규화 계수를 선택하기 위해서는 일반적으로 여러 자릿수 규모에 걸친 체계적인 실험(Systematic Experimentation)이 필요하다. 로그 스케일 탐색 전략(Logarithmic Search Strategy)은 약한 정규화, 중간 수준의 정규화, 강한 정규화 설정을 효율적으로 조사할 수 있다. 최적의 정규화 계수는 신경망의 크기만으로 결정할 수 없으므로 검증 손실(Validation Loss), 작업 특화 성능 지표(Task-Specific Performance Metric), 매개변수 노름(Parameter Norm), 학습 안정성(Training Stability)을 함께 모니터링해야 한다.

정규화 진단(Regularization Diagnostics)에서는 기존 작업 손실(Original Task Loss)과 전체 정규화 목적 함수(Complete Regularized Objective Function)를 구별해야 한다. 명시적인 매개변수 페널티(Explicit Parameter Penalty)를 적용하여 학습된 모델은 예측 성능이 향상되더라도 전체 학습 목적 함수 값이 더 크게 나타날 수 있다. 학습 데이터셋과 검증 데이터셋에서 정규화 페널티를 제외한 작업 손실(Unregularized Task Loss)을 비교하면 과적합(Overfitting), 과소적합(Underfitting), 정규화의 실제 기여도(Actual Contribution)를 식별하기 위한 더욱 일관된 평가 기준을 확보할 수 있다.

현대 딥러닝 프레임워크(Modern Deep Learning Framework)는 이러한 기법을 구현하기 위한 다양한 메커니즘을 제공한다. L1 페널티와 L2 페널티는 선택된 매개변수 텐서(Parameter Tensor)로부터 명시적으로 계산하여 학습 목적 함수(Training Objective Function)에 추가할 수 있다. 반면 최적화 알고리즘 수준의 가중치 감쇠(Optimizer-Level Weight Decay)는 매개변수 그룹(Parameter Group)을 통해 설정할 수 있다. 개발자는 실험 결과를 해석하기 전에 해당 프레임워크가 결합형 L2 정규화(Coupled L2 Regularization)를 구현하는지, 분리형 가중치 감쇠(Decoupled Weight Decay)를 구현하는지 확인해야 한다.

산업용 신경망 응용(Industrial Neural Network Application)에서 적절한 정규화는 모델이 측정 잡음(Measurement Noise), 환경 변화(Environmental Variation), 제한된 학습 샘플(Limited Training Sample)에 직면할 때 예측 안정성(Predictive Stability)을 향상시킬 수 있다. 예를 들어, 시각 검사 신경망(Visual Inspection Network)은 크기가 큰 개별 연결에 대한 의존성을 감소시킴으로써 이점을 얻을 수 있다. 그러나 매개변수 정규화(Parameter Regularization)만으로는 불충분한 데이터셋 포괄 범위(Dataset Coverage), 분포 변화(Distribution Shift), 체계적인 레이블 오류(Systematic Labeling Error)를 해결할 수 없다.

궁극적으로 L1 정규화(L1 Regularization), L2 정규화(L2 Regularization), 가중치 감쇠(Weight Decay)는 신경망 학습을 제어하기 위한 상호 보완적인 메커니즘(Complementary Mechanism)을 제공한다. L1 정규화는 주로 희소성을 유도하고, L2 정규화는 큰 매개변수 값을 억제하며, 분리형 가중치 감쇠는 최적화 과정에서 매개변수 축소를 직접 제어한다. 이러한 기법을 효과적으로 적용하기 위해서는 모델 용량(Model Capacity), 최적화 동역학(Optimization Dynamics), 데이터 특성(Data Characteristic), 검증 성능(Validation Performance) 사이의 균형을 유지하여 신뢰할 수 있는 일반화(Reliable Generalization)를 달성해야 한다.

## 09.02 Dropout and Variants [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

드롭아웃(Dropout)은 학습 과정에서 확률적 교란(Stochastic Perturbation)을 도입하여 신경망(Neural Network)의 일반화 능력(Generalization Capability)을 향상시키도록 설계된 널리 사용되는 정규화 기법(Regularization Technique)이다. L1 정규화(L1 Regularization) 및 L2 정규화(L2 Regularization)와 같은 매개변수 기반 정규화 방법(Parameter-Based Regularization Method)과 달리 드롭아웃은 신경망의 활성 계산 구조(Active Computational Structure)를 일시적으로 수정한다. 이러한 메커니즘은 개별 뉴런(Neuron)에 대한 과도한 의존성을 억제하고 더욱 강건한 내부 표현(Robust Internal Representation)을 형성하도록 유도한다.

드롭아웃의 근본적인 원리(Fundamental Principle)는 각 학습 반복(Training Iteration)에서 신경망 활성값(Neural Activation)의 일부를 무작위로 비활성화하는 것이다. 적용 대상이 되는 각각의 활성값은 유지(Retention)되거나 억제(Suppression)될 확률을 독립적으로 할당받는다. 결과적으로 신경망은 연속적인 순전파(Forward Pass) 과정에서 서로 다른 유효 구성(Effective Configuration)으로 동작하며, 활성 상태로 유지되는 나머지 구성 요소가 유용한 예측 기능(Predictive Functionality)을 유지하도록 유도한다.

드롭아웃의 수학적 공식화(Mathematical Formulation)는 베르누이 분포(Bernoulli Distribution)에서 샘플링된 이진 무작위 마스크(Binary Random Mask)를 사용한다. h가 기존 활성값 벡터(Activation Vector)를 나타내고 p가 드롭아웃 확률(Dropout Probability)을 나타낸다면, 각 마스크 요소(Mask Element)는 1 − p의 유지 확률(Retention Probability)로 샘플링된다. 결과 활성값 벡터는 기존 활성값과 샘플링된 마스크 사이의 원소별 곱셈(Element-Wise Multiplication)을 통해 계산되며, 선택된 활성값을 일시적으로 0으로 설정한다.

현대 신경망 프레임워크(Modern Neural Network Framework)는 일반적으로 유지된 활성값을 유지 확률의 역수(Reciprocal)로 스케일링하는 역 드롭아웃(Inverted Dropout)을 구현한다. 변환된 활성값은 h_drop = (m × h)/(1 − p)로 표현할 수 있으며, 여기서 m은 이진 마스크(Binary Mask)를 나타낸다. 이러한 스케일링(Scaling)은 학습 과정에서 활성값 크기의 기댓값(Expected Activation Magnitude)을 유지하며, 일반적인 추론(Inference) 과정에서 추가적인 활성값 스케일링이 필요하지 않도록 한다.

역전파(Backward Pass) 과정에서 드롭아웃은 순전파 과정에서 생성된 동일한 무작위 마스크를 통해 기울기 전파(Gradient Propagation)에 영향을 미친다. 비활성화된 뉴런은 억제된 활성값을 통한 기울기 기여분(Gradient Contribution)을 전달받지 않으며, 유지된 활성값은 적절한 스케일링과 함께 정상적으로 역전파에 참여한다. 이러한 메커니즘은 매개변수 갱신(Parameter Update)에 확률적 변동성(Stochastic Variability)을 도입하고, 신경망이 변화하는 계산 조건(Computational Condition)에서도 효과적으로 유지되는 표현을 학습하도록 유도한다.

드롭아웃은 흔히 근사적 앙상블 학습 기법(Approximate Ensemble Learning Technique)으로 해석된다. 무작위로 생성된 각각의 마스크는 기존 신경망과 매개변수를 공유하는 임시 부분 신경망(Temporary Subnetwork)을 정의한다. 수많은 마스크를 활용한 학습은 공유 매개변수(Shared Parameter)를 다양한 계산 구성(Computational Configuration)에 노출시킨다. 추론 과정에서는 전체 신경망이 가능한 모든 부분 신경망을 명시적으로 평가하지 않고도 이러한 부분 신경망의 결합을 효율적으로 근사(Approximation)한다.

드롭아웃에 대한 또 다른 중요한 해석은 뉴런 사이의 과도한 공동 적응(Co-Adaptation)을 감소시키는 것이다. 충분한 정규화가 적용되지 않으면 특정 뉴런은 다른 뉴런이 동시에 활성화되는 상태에 지나치게 의존할 수 있다. 이러한 의존성(Dependency)은 익숙하지 않은 입력(Unfamiliar Input)에 적절하게 반응하지 못하는 취약한 표현(Fragile Representation)을 생성할 수 있다. 활성값을 무작위로 억제하면 뉴런이 다양한 활성 신경망 구성 요소의 조합에서도 유용하게 유지되는 특징(Feature)을 개발하도록 유도할 수 있다.

드롭아웃 확률(Dropout Probability)은 확률적 정규화(Stochastic Regularization)의 강도를 결정하는 핵심 하이퍼파라미터(Hyperparameter)이다. 0.2의 확률은 각 순전파 과정에서 적용 대상 활성값의 약 20%를 억제하며, 0.5의 확률은 약 절반을 억제한다. 적절한 드롭아웃 확률은 모델 아키텍처(Model Architecture), 데이터셋 특성(Dataset Characteristic), 학습 기간(Training Duration), 다른 정규화 메커니즘(Regularization Mechanism)의 적용 여부에 따라 달라진다.

지나치게 높은 드롭아웃 확률은 신경망의 유효 표현 용량(Effective Representational Capacity)을 크게 감소시킬 수 있다. 너무 많은 활성값이 억제되면 정보 전파(Information Propagation)의 신뢰성이 감소하고, 기울기 추정값(Gradient Estimate)의 잡음이 증가하며, 최적화 수렴(Optimization Convergence)이 느려질 수 있다. 이러한 효과는 과소적합(Underfitting)을 유발할 수 있으며, 특히 기존 신경망의 용량이 이미 제한적이거나 대상 문제가 세부적인 특징 상호작용(Feature Interaction)을 요구하는 경우 더욱 심각해질 수 있다.

일반적인 드롭아웃(Conventional Dropout)은 다층 퍼셉트론(Multilayer Perceptron) 및 기타 완전 연결 아키텍처(Fully Connected Architecture)의 은닉 계층(Hidden Layer)에 주로 적용된다. 드롭아웃은 일반적으로 비선형 활성화 함수(Nonlinear Activation Function) 이후에 배치되어 생성된 특징 표현(Feature Representation)을 정규화한다. 입력 특징(Input Feature)에 직접 드롭아웃을 적용하는 것도 가능하지만, 필수적인 입력 정보를 무작위로 제거하면 학습 효과성(Learning Effectiveness)이 크게 저하될 수 있으므로 신중한 고려가 필요하다.

표준 드롭아웃(Standard Dropout)은 합성곱 신경망(Convolutional Neural Network)에서 상대적으로 효과가 낮을 수 있다. 이는 인접한 공간적 활성값(Spatial Activation)이 높은 상관관계를 가진 정보를 포함하는 경우가 많기 때문이다. 개별 활성값을 무작위로 억제하더라도 주변 위치에 충분한 중복 정보(Redundant Information)가 남아 있어 의도한 정규화 효과(Regularization Effect)가 감소할 수 있다. 특수한 드롭아웃 변형(Dropout Variant)은 무작위 억제 메커니즘의 공간적 구조(Spatial Structure) 또는 채널별 구조(Channel-Wise Structure)를 수정하여 이러한 한계를 해결한다.

공간 드롭아웃(Spatial Dropout)은 개별 공간 요소(Spatial Element)를 독립적으로 비활성화하는 대신 전체 특징 채널(Feature Channel)을 억제한다. 선택된 채널은 특징 맵(Feature Map) 내부의 모든 공간적 위치(Spatial Location)에서 제거되며, 합성곱 신경망이 유용한 정보를 여러 채널에 분산하도록 유도한다. 이러한 구조적 정규화(Structured Regularization) 접근 방식은 인접한 활성값이 강한 공간적 상관관계(Spatial Correlation)를 나타내고 일반적인 드롭아웃이 충분한 교란을 제공하지 못하는 경우 특히 효과적일 수 있다.

드롭블록(DropBlock)은 합성곱 특징 맵(Convolutional Feature Map) 내부의 연속적인 공간 영역(Contiguous Spatial Region)을 무작위로 억제함으로써 구조적 드롭아웃(Structured Dropout)을 확장한다. 고립된 활성값을 제거하는 대신 의미 있는 지역 특징(Local Feature)을 집합적으로 표현할 수 있는 인접한 값들의 그룹을 제거한다. 이러한 메커니즘은 신경망이 더욱 광범위한 문맥 정보(Contextual Information)를 활용하도록 유도하고 특정 공간 영역에 대한 과도한 의존성을 감소시키며, 특히 심층 시각 인식 아키텍처(Deep Visual Recognition Architecture)에서 유용하다.

드롭커넥트(DropConnect)는 뉴런 활성값 대신 개별 신경망 연결(Network Connection)을 무작위로 억제함으로써 확률적 정규화를 도입한다. 학습 과정에서는 이진 마스크가 선택된 가중치 행렬(Weight Matrix)에 직접 적용되어 계산 그래프(Computation Graph)에서 특정 연결을 일시적으로 제거한다. 이러한 접근 방식은 서로 다른 구조적 변동성(Structural Variability)을 생성하며, 학습 반복에 따라 사용 가능한 입력 연결(Incoming Connection)이 변화하는 동안에도 뉴런 자체는 활성 상태를 유지할 수 있도록 한다.

가우시안 드롭아웃(Gaussian Dropout)은 이진 활성값 억제(Binary Activation Suppression)를 가우시안 분포(Gaussian Distribution)에서 샘플링된 곱셈 잡음(Multiplicative Noise)으로 대체한다. 잡음 분포(Noise Distribution)는 일반적으로 평균(Mean)이 1이고 분산(Variance)이 원하는 정규화 강도와 관련되도록 구성된다. 일반적인 드롭아웃과 달리 가우시안 드롭아웃은 선택된 활성값을 명시적으로 0으로 설정하는 대신 활성값의 크기를 연속적으로 교란함으로써 대안적인 형태의 확률적 정규화를 제공한다.

알파 드롭아웃(Alpha Dropout)은 스케일된 지수 선형 유닛(Scaled Exponential Linear Unit, SELU) 활성화 함수를 사용하는 자기 정규화 신경망(Self-Normalizing Neural Network)에 필요한 통계적 특성(Statistical Property)을 유지하도록 설계된 특수한 변형이다. 일반적인 드롭아웃은 이러한 아키텍처에서 유지되는 활성값 평균(Activation Mean)과 분산(Activation Variance)을 교란할 수 있다. 알파 드롭아웃은 억제된 활성값을 음의 포화값(Negative Saturation Value)으로 대체하고 아핀 변환(Affine Transformation)을 적용하여 적절한 통계적 적률(Statistical Moment)을 유지함으로써 이러한 문제를 해결한다.

변분 드롭아웃(Variational Dropout)은 드롭아웃 동작을 신경망 매개변수에 대한 근사 베이지안 추론(Approximate Bayesian Inference)과 연관시키는 확률론적 해석(Probabilistic Interpretation)을 도입한다. 일부 공식화 방식에서는 드롭아웃 비율(Dropout Rate)을 수동으로 지정하는 대신 학습할 수 있도록 한다. 이러한 접근 방식은 적응형 정규화(Adaptive Regularization), 불확실성 추정(Uncertainty Estimation), 모델 희소화(Model Sparsification)를 지원할 수 있지만, 그 효과성은 적용된 확률론적 가정(Probabilistic Assumption)과 최적화 절차(Optimization Procedure)에 따라 달라진다.

순환 신경망(Recurrent Neural Network)에 드롭아웃을 적용할 때는 특별한 주의가 필요하다. 시간 단계(Time Step)마다 독립적으로 변경되는 마스크가 시간적 정보 전파(Temporal Information Propagation)를 방해할 수 있기 때문이다. 일부 순환 신경망 구현에서 변분 드롭아웃(Variational Dropout)이라고도 불리는 고정 드롭아웃(Locked Dropout)은 하나의 시퀀스(Sequence) 내에서 여러 시간 단계에 걸쳐 동일한 드롭아웃 마스크를 재사용한다. 이러한 전략은 시간적 의존성(Temporal Dependency)의 표현에서 높은 일관성(Consistency)을 유지하면서 정규화를 도입한다.

확률적 깊이(Stochastic Depth)는 학습 과정에서 전체 잔차 변환(Residual Transformation)을 무작위로 우회하는 구조적 드롭아웃 관련 기법이다. 개별 뉴런이나 연결을 억제하는 대신 잔차 정보 경로(Residual Information Path)를 유지하면서 선택된 계산 분기(Computational Branch)를 일시적으로 제거한다. 이러한 메커니즘은 매우 깊은 신경망(Very Deep Neural Network)을 서로 다른 유효 깊이(Effective Depth)를 가진 아키텍처에 노출시킴으로써 학습 가능성(Trainability)과 일반화 성능을 향상시킬 수 있다.

드롭패스(DropPath)는 신경망 아키텍처 내부의 계산 경로(Computational Path) 또는 분기(Branch)에 확률적 억제(Stochastic Suppression)를 적용한다. 드롭패스는 확률적 깊이와 밀접하게 관련되어 있으며, 잔차 신경망(Residual Network), 비전 트랜스포머(Vision Transformer), 모듈형 아키텍처(Modular Architecture)에서 일반적으로 사용된다. 학습 과정에서 선택된 변환 경로(Transformation Path)를 무작위로 제거함으로써 드롭패스는 서로 다른 신경망 구성 요소가 특정 분기에 지나치게 의존하지 않으면서 유용한 기능을 유지하도록 유도한다.

트랜스포머 아키텍처(Transformer Architecture)는 임베딩 표현(Embedding Representation), 어텐션 확률(Attention Probability), 순방향 변환(Feedforward Transformation), 잔차 분기 출력(Residual Branch Output)을 포함한 여러 위치에 드롭아웃을 적용한다. 각각의 적용 위치(Placement)는 정보 처리(Information Processing)의 서로 다른 측면에 영향을 미친다. 어텐션 드롭아웃(Attention Dropout)은 어텐션 분포(Attention Distribution)를 정규화하며, 순방향 드롭아웃(Feedforward Dropout)은 중간 특징 표현(Intermediate Feature Representation)을 수정한다. 적절한 적용 위치와 확률 선택은 아키텍처 및 학습 규모(Training Scale)에 따라 달라진다.

드롭아웃과 정규화(Normalization) 사이의 상호작용(Interaction)은 신중한 아키텍처 설계 고려(Architectural Consideration)를 요구한다. 배치 정규화(Batch Normalization)는 학습 과정에서 활성값 통계(Activation Statistics)를 추정하는 반면, 드롭아웃은 활성값 분포(Activation Distribution)에 무작위 변화를 도입한다. 배치 정규화 이전에 드롭아웃을 적용하면 학습 통계(Training Statistics)와 추론 통계(Inference Statistics) 사이에 불일치(Discrepancy)가 발생할 수 있다. 따라서 드롭아웃은 정규화 및 활성화 이후에 배치되는 경우가 많지만, 최적의 적용 순서(Optimal Ordering)는 신경망 아키텍처에 따라 달라진다.

몬테카를로 드롭아웃(Monte Carlo Dropout)은 추론 과정에서도 확률적 마스크(Stochastic Mask)를 의도적으로 유지함으로써 일반적인 드롭아웃을 확장한다. 동일한 입력에 대해 여러 번의 순전파(Multiple Forward Pass)를 수행하여 하나의 결정론적 결과(Deterministic Result)가 아닌 예측 분포(Prediction Distribution)를 생성한다. 이러한 예측 사이의 변동성(Variability)은 인식론적 불확실성(Epistemic Uncertainty)에 대한 근사적인 측정값을 제공할 수 있지만, 신뢰할 수 있는 불확실성 추정을 위해서는 여전히 적절한 검증(Validation)과 보정(Calibration)이 필요하다.

실질적인 드롭아웃 구현(Practical Dropout Implementation)을 위해서는 학습 모드(Training Mode)와 평가 모드(Evaluation Mode)를 정확하게 구별해야 한다. 표준 학습 과정에서는 무작위 마스크가 생성되며 유지된 활성값은 적절하게 스케일링된다. 일반적인 평가(Evaluation) 및 추론 과정에서는 결정론적 출력(Deterministic Output)을 생성하기 위해 드롭아웃을 비활성화한다. 신경망을 적절한 동작 모드(Operating Mode)로 전환하지 못하면 예상하지 못한 예측 변동성(Prediction Variability)이 발생하고 성능 측정(Performance Measurement)의 유효성이 손상될 수 있다.

궁극적으로 드롭아웃(Dropout)과 그 변형 기법(Dropout Variant)은 신경망 계산(Neural Computation)의 확률적 수정(Stochastic Modification)을 통해 일반화 성능을 향상시키기 위한 유연한 메커니즘을 제공한다. 일반적인 드롭아웃은 개별 활성값을 정규화하는 반면, 특수한 변형 기법은 채널(Channel), 공간 영역(Spatial Region), 연결(Connection), 시간적 표현(Temporal Representation), 계산 경로(Computational Path)를 대상으로 동작한다. 이러한 기법을 효과적으로 적용하기 위해서는 정규화 강도(Regularization Strength), 아키텍처 특성(Architectural Characteristic), 최적화 안정성(Optimization Stability), 검증 성능(Validation Performance) 사이의 균형을 유지해야 한다.

## 09.03 Data Augmentation Overview

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

데이터 증강(Data Augmentation)은 학습 데이터의 실질적인 다양성(Effective Diversity)을 증가시킴으로써 신경망(Neural Network)의 일반화 능력(Generalization Capability)을 향상시키는 근본적인 정규화 기법(Regularization Technique)이다. 모델 매개변수(Model Parameter)를 직접 제한하거나 신경망 아키텍처(Network Architecture)를 수정하는 대신, 데이터 증강은 기존 학습 샘플(Training Sample)에 의미 있는 변화를 도입한다. 이러한 변화는 신경망이 개별 관측값을 암기(Memorization)하는 대신 전이 가능한 표현(Transferable Representation)을 학습하도록 유도한다.

데이터 증강의 근본적인 원리(Fundamental Principle)는 특정 변환(Transformation)이 입력의 본질적인 의미론적 정보(Semantic Information)를 변경하지 않으면서 입력을 수정할 수 있다는 가정에 기반한다. 예를 들어, 객체 이미지는 적당한 회전(Rotation), 평행 이동(Translation), 밝기 조정(Brightness Adjustment) 이후에도 여전히 인식할 수 있다. 학습 과정에서 신경망을 이러한 변화에 노출시킴으로써 데이터 증강은 변화하는 입력 조건(Input Condition)에서도 신뢰성을 유지하는 예측 함수(Predictive Function)의 개발을 유도한다.

수학적 관점(Mathematical Perspective)에서 데이터 증강은 기존 학습 샘플을 수정된 표현(Modified Representation)으로 매핑하는 변환 함수(Transformation Function)를 도입한다. x가 입력(Input)을 나타내고 y가 해당 목표값(Target)을 나타낸다면, 증강된 샘플(Augmented Sample)은 T(x)로 표현할 수 있으며, 대응하는 목표값은 변경되지 않거나 적절하게 변환된다. 이후 학습 목적 함수(Learning Objective Function)는 기존 학습 샘플과 변환된 학습 샘플 모두에 대한 예측 오차(Prediction Error)를 포함한다.

데이터 증강은 도메인 특화 사전 지식(Domain-Specific Prior Knowledge)을 신경망 학습(Neural Network Training)에 통합하는 메커니즘으로 해석할 수 있다. 엔지니어가 대상 환경(Target Environment) 내에서 의미 있는 변화를 반영하는 변환을 선택하면, 어떤 입력 특성(Input Characteristic)이 예측에 영향을 미쳐야 하고 어떤 특성이 무관하게 유지되어야 하는지를 암묵적으로 전달하게 된다. 이러한 접근 방식은 신경망이 유한한 학습 데이터로부터 모든 바람직한 불변성(Invariance)을 독립적으로 발견해야 하는 필요성을 감소시킨다.

불변성(Invariance)과 등변성(Equivariance)은 효과적인 데이터 증강 전략(Augmentation Strategy)의 기반을 형성하는 중요한 개념이다. 불변성은 입력에 변환을 적용하더라도 예측 출력(Predicted Output)이 변경되지 않아야 하는 상황을 의미한다. 등변성은 입력 변환에 일관되게 대응하여 출력도 변경되어야 하는 상황을 의미한다. 이미지 분류(Image Classification)는 일반적으로 적절한 불변성으로부터 이점을 얻는 반면, 객체 검출(Object Detection)과 분할(Segmentation)은 공간적으로 일관된 목표값 변환(Target Transformation)을 요구하는 경우가 많다.

기하학적 증강(Geometric Augmentation)은 학습 이미지의 공간적 특성(Spatial Characteristic)을 수정하기 위해 컴퓨터 비전(Computer Vision)에서 널리 사용된다. 대표적인 변환에는 수평 반전(Horizontal Flipping), 회전(Rotation), 평행 이동(Translation), 크기 조정(Scaling), 자르기(Cropping), 원근 왜곡(Perspective Distortion)이 포함된다. 이러한 연산은 신경망을 객체 위치(Object Position), 방향(Orientation), 겉보기 크기(Apparent Size)의 다양한 변화에 노출시킨다. 그러나 기하학적 변환은 대상 응용 분야의 물리적 제약(Physical Constraint) 및 의미론적 제약(Semantic Constraint)과 일관성을 유지해야 한다.

광도 증강(Photometric Augmentation)은 이미지의 기하학적 구조(Geometric Structure)를 반드시 변경하지 않으면서 시각적 외관(Visual Appearance)을 수정한다. 밝기 조정(Brightness Adjustment), 대비 수정(Contrast Modification), 채도 변경(Saturation Change), 색상 교란(Color Jitter), 감마 보정(Gamma Correction)이 대표적인 예이다. 이러한 변환은 신경망이 조명(Illumination), 카메라 노출(Camera Exposure), 환경 조건(Environmental Condition)의 변화에 덜 민감해지도록 유도하며, 이러한 변화로 인해 예측 신뢰성(Predictive Reliability)이 저하되는 문제를 완화할 수 있다.

잡음 주입(Noise Injection)은 측정 불확실성(Measurement Uncertainty)에 대한 강건성(Robustness)을 향상시키기 위해 학습 샘플에 제어된 교란(Controlled Perturbation)을 도입한다. 가우시안 잡음(Gaussian Noise), 임펄스 잡음(Impulse Noise), 센서 잡음(Sensor Noise), 양자화 교란(Quantization Disturbance)은 실제 데이터 획득(Real-World Data Acquisition) 과정에서 발생하는 불완전성을 모사할 수 있다. 잡음 기반 증강(Noise-Based Augmentation)의 효과성은 필수적인 정보를 유지하면서 예상되는 운영 조건(Operational Condition)을 반영하는 현실적인 잡음 분포(Noise Distribution)와 크기를 선택하는 데 달려 있다.

무작위 지우기(Random Erasing)와 컷아웃(Cutout)은 학습 이미지에서 선택된 영역을 제거함으로써 인위적인 가림(Artificial Occlusion)을 도입한다. 이러한 기법은 신경망이 하나의 판별 특징(Discriminative Feature)이나 국소적인 시각 패턴(Localized Visual Pattern)에 지나치게 의존하는 것을 억제한다. 부분적으로 가려진 객체(Partially Occluded Object)를 학습함으로써 신경망은 더욱 분산된 특징 표현(Distributed Feature Representation)을 개발하고, 가림(Occlusion), 정보 누락(Missing Information), 불완전한 관측(Incomplete Observation)에 대해 더욱 강건해질 수 있다.

믹스업(Mixup)은 선형 보간(Linear Interpolation)을 통해 기존 입력과 해당 목표값의 쌍을 결합함으로써 합성 학습 샘플(Synthetic Training Sample)을 생성한다. 두 샘플이 (x₁, y₁)과 (x₂, y₂)로 표현된다면, 증강된 표현(Augmented Representation)은 공통 보간 계수(Shared Interpolation Coefficient)를 사용하여 구성된다. 이러한 접근 방식은 학습 샘플 사이의 부드러운 전이(Smooth Transition)를 유도하고 과도한 예측 확신도(Prediction Confidence)와 불규칙한 결정 경계(Irregular Decision Boundary)를 감소시킬 수 있다.

컷믹스(CutMix)는 하나의 이미지에 포함된 공간 영역(Spatial Region)을 다른 이미지의 대응 영역으로 대체함으로써 샘플 결합 증강(Sample-Combination Augmentation)을 확장한다. 분류 목표값(Classification Target)은 일반적으로 기존 샘플이 기여하는 상대적인 영역 비율(Relative Area)에 따라 결합된다. 일반적인 믹스업과 달리 컷믹스는 복합 학습 샘플(Composite Training Sample)을 도입하면서 국소적인 시각 구조(Localized Visual Structure)를 유지하며, 신경망이 여러 판별 영역(Discriminative Region)을 활용하여 객체를 인식하도록 유도한다.

모자이크 증강(Mosaic Augmentation)은 여러 학습 이미지를 하나의 합성 이미지(Composite Image)로 결합하며, 특히 객체 검출(Object Detection)과 밀접하게 관련된다. 이러한 기법은 객체 크기(Object Scale), 공간적 배치(Spatial Arrangement), 배경 문맥(Background Context), 객체 밀도(Object Density)에 다양한 변화를 도입한다. 경계 상자 주석(Bounding Box Annotation)은 결과 이미지와 일관되도록 변환되어야 한다. 모자이크 증강은 학습 데이터의 다양성을 향상시킬 수 있지만, 과도하게 적용하면 비현실적인 공간 관계(Unrealistic Spatial Relationship)가 생성될 수 있다.

객체 검출(Object Detection)과 분할(Segmentation)을 위한 증강 전략은 입력과 주석(Annotation)의 동기화된 변환(Synchronized Transformation)을 요구한다. 이미지가 회전되거나 크기가 조정되거나 잘리거나 반전되면 해당 경계 상자(Bounding Box), 분할 마스크(Segmentation Mask), 핵심점(Keypoint)도 이에 따라 갱신되어야 한다. 잘못된 주석 변환(Annotation Transformation)은 증강된 이미지가 시각적으로 합리적으로 보이더라도 최적화(Optimization)와 일반화(Generalization)를 저해할 수 있는 체계적인 레이블 오류(Systematic Labeling Error)를 도입한다.

시계열 증강(Time-Series Augmentation)은 관련된 시간적 관계(Temporal Relationship)를 유지하면서 순차적 관측값(Sequential Observation)에 의미 있는 변화를 도입한다. 일반적인 접근 방식에는 지터링(Jittering), 크기 스케일링(Magnitude Scaling), 시간 이동(Temporal Shifting), 윈도우 슬라이싱(Window Slicing), 시간 왜곡(Time Warping)이 포함된다. 이러한 기법은 신호 진폭(Signal Amplitude), 샘플링 조건(Sampling Condition), 이벤트 지속 시간(Event Duration)의 변화에 대한 강건성을 향상시킬 수 있다. 그러나 부적절한 변환은 시간적 의존성(Temporal Dependency)을 파괴하거나 대상 이벤트(Target Event)의 의미를 변경할 수 있다.

오디오 증강(Audio Augmentation)은 음성 인식(Speech Recognition), 음향 분류(Acoustic Classification), 환경 소리 분석(Environmental Sound Analysis)에서 일반적으로 사용된다. 관련 기법에는 배경 잡음 주입(Background Noise Injection), 시간 신축(Time Stretching), 음높이 이동(Pitch Shifting), 잔향 시뮬레이션(Reverberation Simulation), 주파수 마스킹(Frequency Masking)이 포함된다. 스펙어그먼트(SpecAugment)는 선택된 시간 영역(Temporal Region)이나 주파수 영역(Frequency Region)을 마스킹함으로써 시간-주파수 표현(Time-Frequency Representation)에 직접 동작하며, 신경망이 불완전한 관측으로부터 강건한 음향 특징(Robust Acoustic Feature)을 추출하도록 유도한다.

텍스트 증강(Text Augmentation)은 작은 언어적 수정(Linguistic Modification)만으로도 의미론적 의미(Semantic Meaning)가 크게 변경될 수 있기 때문에 고유한 어려움을 가진다. 동의어 대체(Synonym Replacement), 바꿔 쓰기(Paraphrasing), 역번역(Back Translation), 제어된 토큰 마스킹(Controlled Token Masking), 문맥 기반 단어 대체(Contextual Word Substitution)는 언어적 다양성(Linguistic Diversity)을 증가시킬 수 있다. 그러나 잘못된 지도 정보(Misleading Supervision)가 도입되지 않도록 감성(Sentiment), 사실적 관계(Factual Relationship), 의도(Intent), 문법적 구조(Grammatical Structure)와 같은 작업 특화 정보(Task-Specific Information)를 유지해야 한다.

표 형식 데이터 증강(Tabular Data Augmentation)은 특징 분포(Feature Distribution), 통계적 의존성(Statistical Dependency), 도메인 특화 제약(Domain-Specific Constraint)에 대한 신중한 고려를 요구한다. 제어된 수치적 교란(Controlled Numerical Perturbation), 보간(Interpolation), 합성 소수 클래스 샘플 생성(Synthetic Minority Sample Generation)은 학습 데이터의 다양성을 증가시킬 수 있다. 그러나 상관관계가 있는 변수(Correlated Variable)를 독립적으로 수정하면 물리적으로 불가능하거나 통계적으로 일관되지 않은 관측값이 생성될 수 있으므로, 구조화된 데이터셋(Structured Dataset)에서는 도메인 인지 검증(Domain-Aware Validation)이 특히 중요하다.

합성 데이터 생성(Synthetic Data Generation)은 시뮬레이션(Simulation), 절차적 생성(Procedural Generation), 생성 모델(Generative Model)을 통해 새로운 학습 샘플을 생성함으로써 일반적인 데이터 증강을 확장한다. 변분 오토인코더(Variational Autoencoder), 생성적 적대 신경망(Generative Adversarial Network), 확산 모델(Diffusion Model)은 관측된 데이터 분포(Observed Data Distribution)와 유사한 샘플을 생성할 수 있다. 합성 샘플은 데이터셋 포괄 범위(Dataset Coverage)를 향상시킬 수 있지만, 그 유용성은 현실성(Realism), 다양성(Diversity), 주석 정확도(Annotation Accuracy), 운영 환경과의 호환성(Compatibility)에 따라 달라진다.

자동화된 증강 방법(Automated Augmentation Method)은 전적으로 수동 구성(Manual Configuration)에 의존하지 않고 효과적인 변환 정책(Transformation Policy)을 식별하는 것을 목표로 한다. 오토어그먼트(AutoAugment)는 적절한 변환 조합(Transformation Combination)을 탐색하는 반면, 랜드어그먼트(RandAugment)는 더 적은 수의 제어 매개변수(Control Parameter)를 통해 정책 선택(Policy Selection)을 단순화한다. 이러한 접근 방식은 엔지니어링 작업 부담(Engineering Effort)을 감소시킬 수 있지만, 증강 정책은 여전히 작업 특화 요구사항(Task-Specific Requirement)과 계산 자원 제약(Computational Constraint)을 기준으로 평가되어야 한다.

오프라인 증강(Offline Augmentation)은 학습 이전에 변환된 샘플을 생성하고 이를 추가적인 데이터셋 항목(Dataset Entry)으로 저장한다. 이러한 접근 방식은 재현 가능한 학습 샘플(Reproducible Training Sample)을 제공하며, 계산 비용이 높은 전처리(Computationally Expensive Preprocessing)를 단순화할 수 있다. 반면 온라인 증강(Online Augmentation)은 학습 과정에서 동적으로 변환을 생성하여 신경망을 각 에포크(Epoch)에 걸쳐 잠재적으로 서로 다른 변화에 노출시킨다. 온라인 증강은 일반적으로 추가적인 저장 공간 요구사항(Storage Requirement)을 감소시키면서 더 높은 다양성을 제공한다.

증강 강도(Augmentation Strength)는 학습 과정에서 적용되는 변환의 크기(Magnitude), 빈도(Frequency), 구성(Composition)을 결정한다. 약한 증강(Weak Augmentation)은 충분한 정규화 효과를 제공하지 못할 수 있는 반면, 지나치게 공격적인 증강(Aggressive Augmentation)은 필수적인 정보를 제거하고 과소적합(Underfitting)을 심화시킬 수 있다. 적절한 증강 강도는 데이터셋 크기(Dataset Size), 모델 용량(Model Capacity), 작업 복잡도(Task Complexity), 예상되는 환경 변화(Environmental Variation)에 따라 달라진다. 적절한 균형을 식별하기 위해서는 검증 실험(Validation Experiment)이 필요하다.

데이터 증강은 가중치 감쇠(Weight Decay), 드롭아웃(Dropout), 레이블 스무딩(Label Smoothing), 조기 종료(Early Stopping)를 포함한 다른 정규화 기법과 상호작용(Interaction)한다. 이러한 방법을 결합하면 각각 신경망 학습의 서로 다른 측면에 영향을 미치므로 상호 보완적인 일반화 효과(Complementary Generalization Benefit)를 제공할 수 있다. 그러나 여러 가지 강력한 정규화 메커니즘(Regularization Mechanism)을 동시에 적용하면 최적화를 지나치게 제한하고 학습 난이도(Training Difficulty)를 증가시키며 예측 정확도(Prediction Accuracy)를 감소시킬 수 있다.

신경망 작업 흐름(Neural Network Workflow)에 데이터 증강을 통합할 때는 적절한 데이터셋 분할(Dataset Partitioning)이 필수적이다. 일반적으로 학습 데이터셋(Training Dataset), 검증 데이터셋(Validation Dataset), 테스트 데이터셋(Test Dataset)은 증강된 샘플을 생성하기 전에 분리되어야 한다. 그렇지 않으면 동일한 기존 관측값의 변환된 버전이 서로 다른 데이터 분할에 포함되어 정보 누출(Information Leakage)과 잘못된 성능 추정(Misleading Performance Estimation)을 유발할 수 있다. 일반적인 검증 과정은 인위적인 학습 데이터의 다양성보다 현실적인 대상 조건(Realistic Target Condition)을 반영해야 한다.

산업 응용 분야(Industrial Application)에서 데이터 증강은 현실적인 운영 조건(Realistic Operating Condition)과 물리적 제약(Physical Constraint)을 반영해야 한다. 시각 검사 시스템(Visual Inspection System)은 조명, 객체 방향(Object Orientation), 표면 외관(Surface Appearance), 센서 잡음의 변화를 요구할 수 있으며, 로봇 인식 시스템(Robotic Perception System)은 시뮬레이션된 가림(Simulated Occlusion)과 환경 다양성(Environmental Diversity)으로부터 이점을 얻을 수 있다. 도메인 특화 증강(Domain-Specific Augmentation)은 운영 강건성(Operational Robustness)을 향상시킬 수 있지만, 대표성 있는 실제 데이터 수집(Representative Real-World Data Collection)을 완전히 대체할 수는 없다.

궁극적으로 데이터 증강(Data Augmentation)은 신경망 정규화(Neural Network Regularization)와 일반화(Generalization)를 위한 데이터 중심 접근 방식(Data-Centered Approach)을 제공한다. 그 효과성은 의미 있는 목표 정보(Target Information)를 유지하면서 현실적이고 충분히 다양한 입력 변화(Input Variation)를 도입하는 데 달려 있다. 성공적인 데이터 증강 전략은 향상된 학습 데이터의 다양성이 신뢰할 수 있는 예측 성능(Reliable Predictive Performance)으로 이어지도록 도메인 지식(Domain Knowledge), 통제된 실험(Controlled Experimentation), 적절한 변환 강도(Transformation Strength), 독립적인 검증(Independent Validation)을 요구한다.

## 09.04 Early Stopping [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

조기 종료(Early Stopping)는 학습 데이터셋(Training Dataset)에 대한 과도한 적합이 발생하기 전에 학습 과정(Training Process)을 종료함으로써 신경망(Neural Network)의 일반화 능력(Generalization Capability)을 향상시키는 널리 사용되는 정규화 기법(Regularization Technique)이다. 목적 함수(Objective Function)나 신경망 계산(Network Computation)을 수정하는 명시적 정규화 방법(Explicit Regularization Method)과 달리 조기 종료는 최적화 기간(Optimization Duration)을 제어한다. 주요 목적은 학습에 사용되지 않은 데이터에서도 신뢰성 있게 동작하는 학습된 표현(Learned Representation)을 유지하는 것이다.

신경망 학습(Neural Network Training)의 초기 단계에서 모델이 가용 데이터 내의 의미 있는 관계를 발견함에 따라 최적화(Optimization)는 일반적으로 학습 손실(Training Loss)과 검증 손실(Validation Loss)을 모두 감소시킨다. 학습이 지속되면 신경망은 잡음(Noise), 이상치(Outlier), 샘플 특화 특성(Sample-Specific Characteristic)에 점차 적응할 수 있다. 이러한 동작은 학습 성능(Training Performance)이 지속적으로 향상되는 상황에서도 검증 성능(Validation Performance)이 저하되는 현상을 유발할 수 있다.

조기 종료의 근본적인 원리(Fundamental Principle)는 전체 학습 과정에서 독립적인 검증 데이터셋(Independent Validation Dataset)에 대한 모델 성능(Model Performance)을 모니터링하는 것이다. 사전에 정의된 기준(Predefined Criteria)에 따라 검증 성능이 더 이상 향상되지 않으면 학습을 종료한다. 일반적으로 마지막 학습 반복(Training Iteration)에서 획득한 매개변수를 그대로 유지하는 대신, 관측된 최상의 검증 성능(Best Validation Performance)에 해당하는 모델 매개변수(Model Parameter)를 복원한다.

학습 곡선(Learning Curve)은 조기 종료를 이해하기 위한 중요한 기반을 제공한다. 학습 데이터 곡선(Training Learning Curve)은 학습 데이터셋에 대한 성능 변화를 나타내는 반면, 검증 데이터 곡선(Validation Learning Curve)은 이전에 학습에 사용되지 않은 검증 샘플(Validation Sample)에 대한 성능을 나타낸다. 이러한 곡선 사이의 괴리(Divergence)는 과적합(Overfitting)이 증가하고 있음을 나타낼 수 있으며, 특히 학습 손실이 지속적으로 감소하는 동시에 검증 손실이 일관되게 증가하기 시작하는 경우 더욱 명확하게 나타난다.

수학적 관점(Mathematical Perspective)에서 조기 종료는 학습 기간(Training Duration)을 암묵적 정규화 매개변수(Implicit Regularization Parameter)로 도입한다. w(t)가 t번의 최적화 단계(Optimization Step) 이후의 모델 매개변수를 나타낸다면, 가장 낮은 검증 손실(Lowest Validation Loss)에 해당하는 학습 단계를 식별함으로써 선호되는 매개변수 구성(Parameter Configuration)을 선택할 수 있다. 이러한 접근 방식은 학습 목적 함수(Training Objective Function)에 반드시 추가적인 페널티(Penalty)를 도입하지 않고도 최적화 궤적(Optimization Trajectory)을 제한한다.

조기 종료는 유효 모델 용량(Effective Model Capacity)의 개념과 밀접하게 관련되어 있다. 신경망의 아키텍처 용량(Architectural Capacity)은 변경되지 않지만, 점차 복잡해지는 관계에 적합할 수 있는 능력은 최적화 과정 전반에 걸쳐 발달한다. 적절한 단계에서 학습을 종료하면 신경망이 학습 샘플을 암기(Memorization)하기 위해 전체 용량을 활용하는 것을 방지할 수 있으며, 이를 통해 학습된 예측 함수(Learned Predictive Function)의 복잡도(Complexity)를 제어할 수 있다.

모니터링 지표(Monitoring Metric)의 선택은 조기 종료의 효과성(Effectiveness)을 결정하는 데 중요한 역할을 한다. 검증 손실은 예측 오차(Prediction Error)에 대한 연속적인 측정값(Continuous Measurement)을 제공하므로 일반적으로 선택된다. 그러나 분류 정확도(Classification Accuracy), F1 점수(F1 Score), 평균 절대 오차(Mean Absolute Error, MAE), 평균 정밀도 평균(Mean Average Precision, mAP)이 대상 응용 분야의 운영 목표(Operational Objective)와 평가 요구사항(Evaluation Requirement)을 직접적으로 반영하는 경우에는 이러한 지표가 더욱 적절할 수 있다.

모니터링 지표는 최적화 방향(Optimization Direction)에 따라 해석되어야 한다. 손실 함수(Loss Function)와 오차 지표(Error Metric)는 일반적으로 최소화(Minimization)하는 반면, 정확도(Accuracy), 재현율(Recall), F1 점수 및 유사한 성능 지표(Performance Indicator)는 일반적으로 최대화(Maximization)한다. 모니터링 방향(Monitoring Direction)을 잘못 구성하면 조기 종료 메커니즘이 성능 향상을 성능 저하로 해석하여 조기 학습 중단(Premature Termination)이나 부적절한 모델 매개변수 선택(Model Parameter Selection)을 유발할 수 있다.

신경망 학습 과정에서 검증 성능이 반드시 단조롭게 향상(Monotonic Improvement)되는 것은 아니다. 확률적 기울기 갱신(Stochastic Gradient Update), 무작위 데이터 증강(Random Data Augmentation), 드롭아웃(Dropout), 제한된 검증 샘플(Limited Validation Sample)은 측정된 성능에 변동(Fluctuation)을 도입할 수 있다. 따라서 단 한 번의 성능 개선 실패 이후 즉시 학습을 종료하면 모델이 적절한 매개변수 구성에 도달하기 전에 잠재적으로 효과적인 최적화 과정이 중단될 수 있다.

인내 매개변수(Patience Parameter)는 학습이 종료되기 전에 충분한 성능 향상 없이 연속적으로 수행될 수 있는 검증 평가(Validation Evaluation)의 횟수를 지정함으로써 일시적인 성능 변동(Temporary Performance Fluctuation)에 대응한다. 상대적으로 짧은 인내 값(Patience Value)은 신속한 학습 종료를 가능하게 하지만 무작위 변동(Random Fluctuation)에 대한 민감도를 증가시킨다. 더 긴 인내 값은 성능 회복(Performance Recovery)을 위한 더 많은 기회를 제공하지만, 계산 비용(Computational Cost)과 불필요한 학습 기간을 증가시킬 수 있다.

일반적으로 min_delta라고 불리는 최소 개선 임계값(Minimum Improvement Threshold)은 의미 있는 진전(Meaningful Progress)으로 인정되기 위해 필요한 성능 변화의 크기를 정의한다. 이러한 임계값(Threshold)이 없으면 극히 작은 수치적 개선(Numerical Improvement)이 인내 카운터(Patience Counter)를 반복적으로 초기화할 수 있다. 적절하게 선택된 임계값은 실질적으로 유의미한 개선(Practically Significant Improvement)을 측정 잡음(Measurement Noise), 수치적 변동(Numerical Fluctuation), 무시할 수 있는 검증 성능 변화와 구별하는 데 도움이 된다.

조기 종료는 모니터링이 활성화되기 전에 준비 기간(Warm-Up Period) 또는 최소 학습 기간(Minimum Training Duration)을 포함할 수도 있다. 초기 최적화 단계에서 무작위로 초기화된 매개변수(Randomly Initialized Parameter)는 불안정한 예측(Unstable Prediction)과 불규칙한 검증 곡선(Irregular Validation Curve)을 생성할 수 있다. 충분한 사전 학습 기간(Preliminary Training Period)을 허용하면 신경망이 의미 있는 내부 표현(Internal Representation)을 개발하기 전에 종료 메커니즘(Stopping Mechanism)이 일시적인 동작(Transient Behavior)에 지나치게 일찍 반응하는 것을 방지할 수 있다.

모델 체크포인트 저장(Model Checkpointing)은 신뢰할 수 있는 조기 종료를 위한 필수적인 상호 보완 메커니즘(Complementary Mechanism)이다. 모니터링되는 검증 지표(Validation Metric)가 새로운 최상의 값을 달성할 때마다 해당 모델 매개변수를 저장할 수 있다. 학습이 종료된 이후 최적 체크포인트(Best Checkpoint)를 복원하면 선택된 모델이 종료 시점(Stopping Point)에 도달한 잠재적으로 저하된 매개변수 구성이 아니라, 관측된 가장 우수한 검증 성능을 나타내도록 보장할 수 있다.

최적 학습 에포크(Best Training Epoch)와 종료 에포크(Stopping Epoch) 사이의 구별은 실험 결과(Experimental Result)를 해석하는 데 중요하다. 검증 성능이 특정 에포크(Epoch)에서 최적값에 도달하면 학습은 인내 매개변수 설정(Patience Configuration)에 따라 몇 차례의 추가 에포크 동안 지속될 수 있다. 따라서 종료 에포크는 학습 종료 시점(Termination Point)을 나타내는 반면, 최적 에포크는 후속 평가(Subsequent Evaluation) 및 배포(Deployment)를 위해 선택된 매개변수 구성을 식별한다.

조기 종료는 학습률 스케줄링(Learning Rate Scheduling)과 밀접하게 상호작용(Interaction)한다. 일시적인 검증 성능 정체(Validation Plateau)는 모델이 일반화 잠재력(Generalization Potential)을 모두 소진했다는 의미보다는 현재 학습률(Learning Rate)이 추가적인 최적화에 적합하지 않음을 나타낼 수 있다. 학습률을 감소시키면 추가적인 성능 향상이 가능할 수 있다. 따라서 최적화 회복(Optimization Recovery)을 위한 충분한 기회를 제공하도록 조기 종료의 인내 값과 학습률 감소 정책(Learning Rate Reduction Policy)을 조율해야 한다.

조기 종료의 효과성은 검증 데이터셋의 품질(Quality)과 대표성(Representativeness)에 크게 의존한다. 규모가 작거나 편향되어 있거나 잡음이 많은 검증 데이터셋은 일반화 성능(Generalization Performance)에 대한 신뢰할 수 없는 추정값(Unreliable Estimate)을 생성할 수 있다. 이러한 상황에서 선택된 체크포인트는 실질적인 예측 성능 향상(Genuine Predictive Improvement)이 아니라 검증 샘플 내의 무작위 변화를 반영할 수 있다. 따라서 대표성 있는 검증 데이터(Representative Validation Data)는 신뢰할 수 있는 학습 종료 결정(Stopping Decision)에 필수적이다.

데이터 누출(Data Leakage)은 조기 종료의 신뢰성(Reliability)을 크게 저해할 수 있다. 검증 샘플이 학습 샘플과 중복되거나 밀접하게 관련된 관측값을 포함하면 측정된 검증 성능이 인위적으로 낙관적(Artificially Optimistic)으로 나타날 수 있다. 따라서 적절한 데이터셋 분할(Dataset Partitioning)은 데이터 증강(Data Augmentation)과 기타 데이터 의존적 전처리 절차(Data-Dependent Preprocessing Procedure) 이전에 수행되어야 하며, 이를 통해 학습 종료 결정이 실질적으로 독립적인 검증 정보(Independent Validation Information)에 기반하도록 해야 한다.

조기 종료는 최종 테스트 데이터셋(Final Test Dataset)에 의존해서는 안 된다. 반복적인 모니터링은 실질적으로 평가 정보(Evaluation Information)를 모델 선택(Model Selection) 과정에 통합하기 때문이다. 검증 데이터셋은 학습 종료(Training Termination)와 체크포인트 선택(Checkpoint Selection)을 유도하는 역할을 담당하며, 테스트 데이터셋(Test Dataset)은 최종 평가(Final Evaluation)까지 독립적으로 유지되어야 한다. 이러한 분리(Separation)는 선택 편향(Selection Bias)을 감소시키고 일반화 성능에 대한 더욱 신뢰할 수 있는 추정(Credible Estimation)을 지원한다.

현대 딥러닝 프레임워크(Modern Deep Learning Framework)에서 조기 종료는 일반적으로 콜백(Callback) 또는 사용자 정의 학습 루프 메커니즘(Custom Training Loop Mechanism)을 통해 구현된다. 텐서플로(TensorFlow)와 케라스(Keras)는 구성 가능한 조기 종료 콜백(Configurable Early Stopping Callback)을 제공하는 반면, 파이토치(PyTorch) 학습 작업 흐름(Training Workflow)은 명시적인 모니터링 로직(Explicit Monitoring Logic)을 구현하는 경우가 많다. 구현 방식과 관계없이 필수 구성 요소에는 지표 추적(Metric Tracking), 개선 감지(Improvement Detection), 인내 횟수 계산(Patience Counting), 체크포인트 관리(Checkpoint Management), 제어된 학습 종료(Controlled Training Termination)가 포함된다.

실질적인 조기 종료 구현(Practical Early Stopping Implementation)은 관측된 최상의 검증 지표와 충분한 개선 없이 연속적으로 수행된 평가 횟수를 나타내는 카운터(Counter)를 유지한다. 의미 있는 개선이 발생할 때마다 최적 지표(Best Metric)가 갱신되고 카운터가 초기화되며 모델 체크포인트(Model Checkpoint)가 저장된다. 그렇지 않으면 카운터가 설정된 인내 한계(Patience Limit)에 도달할 때까지 증가하며, 해당 한계에 도달하면 학습 과정의 종료가 실행된다.

체크포인트 관리는 추론을 위한 모델 복원(Model Restoration for Inference)과 중단된 학습의 재개(Interrupted Training Resumption)를 구별해야 한다. 일반적인 추론(Inference)에는 모델 매개변수만으로 충분할 수 있지만, 재현 가능한 학습 재개(Reproducible Training Continuation)를 위해서는 일반적으로 최적화 알고리즘 상태(Optimizer State), 학습률 스케줄러 상태(Learning Rate Scheduler State), 난수 생성기 상태(Random Number Generator State), 관련 학습 메타데이터(Training Metadata)가 필요하다. 이러한 구성 요소를 보존하면 일관된 실험 복구(Experimental Recovery)와 재현성(Reproducibility)을 지원할 수 있다.

분산 신경망 학습(Distributed Neural Network Training)에서 조기 종료는 여러 연산 장치(Computational Device)에 걸쳐 조율된 검증 측정(Coordinated Validation Measurement)과 동기화된 종료 결정(Synchronized Termination Decision)을 요구한다. 검증 지표는 전체 검증 데이터셋을 대표할 수 있도록 적절하게 집계(Aggregation)되어야 한다. 종료 기준(Stopping Criterion)이 충족되면 모든 참여 학습 프로세스(Training Process)는 동기화 실패(Synchronization Failure)와 불완전한 체크포인트 생성(Incomplete Checkpoint Generation)을 방지하기 위해 일관되게 종료되어야 한다.

조기 종료는 가중치 감쇠(Weight Decay), 드롭아웃(Dropout), 데이터 증강(Data Augmentation), 레이블 스무딩(Label Smoothing)과 결합하여 상호 보완적인 정규화 효과(Complementary Regularization Effect)를 제공할 수 있다. 이러한 기법들이 매개변수 크기(Parameter Magnitude)를 제한하거나 확률적 교란(Stochastic Perturbation)을 도입하거나 실질적인 데이터 다양성(Effective Data Diversity)을 증가시키는 반면, 조기 종료는 최적화 기간을 제한한다. 그러나 과도한 결합 정규화(Combined Regularization)는 과소적합(Underfitting)을 유발하고 신경망이 충분한 예측 정확도(Predictive Accuracy)를 달성하는 것을 방해할 수 있다.

계산적 관점(Computational Perspective)에서 조기 종료는 불필요한 학습 시간(Training Time), 에너지 소비(Energy Consumption), 하드웨어 사용량(Hardware Utilization)을 감소시킬 수 있다. 이러한 이점은 대규모 신경망(Large Neural Network)을 학습하거나 광범위한 하이퍼파라미터 최적화 실험(Hyperparameter Optimization Experiment)을 수행할 때 특히 중요해진다. 그럼에도 불구하고 지나치게 이른 학습 종료는 추가적인 최적화 단계가 필요한 의미 있는 성능 향상을 포기하게 만들 수 있으므로, 계산 효율성(Computational Efficiency)은 예측 품질(Predictive Quality)과 균형을 유지해야 한다.

산업용 신경망 응용(Industrial Neural Network Application)에서 조기 종료는 제한된 계산 자원 예산(Computational Budget)과 엄격한 신뢰성 요구사항(Reliability Requirement)하에서 체계적인 모델 선택(Systematic Model Selection)을 지원한다. 시각 검사(Visual Inspection), 예지 보전(Predictive Maintenance), 로봇 인식 시스템(Robotic Perception System)은 대표성 있는 운영 조건(Representative Operating Condition) 전반에서 일반화할 수 있는 체크포인트를 선택함으로써 이점을 얻을 수 있다. 궁극적으로 효과적인 조기 종료는 신뢰할 수 있는 검증 지표(Reliable Validation Metric), 적절한 인내 값(Appropriate Patience), 의미 있는 개선 임계값(Meaningful Improvement Threshold), 체계적인 체크포인트 관리(Disciplined Checkpoint Management)를 요구한다.

## 09.05 Label Smoothing [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

레이블 스무딩(Label Smoothing)은 지도 학습(Supervised Learning) 과정에서 사용되는 목표 확률 분포(Target Probability Distribution)를 수정함으로써 신경망(Neural Network)의 일반화 능력(Generalization Capability)을 향상시키는 정규화 기법(Regularization Technique)이다. 올바른 클래스에 절대적인 확신도를 할당하고 나머지 모든 클래스에 0의 확률을 할당하는 대신, 레이블 스무딩은 목표 확률의 일부를 대안 클래스(Alternative Class)에 분산시킨다. 이러한 접근 방식은 과도한 예측 확신도(Prediction Confidence)를 억제한다.

일반적인 분류 문제(Classification Problem)는 원-핫 인코딩(One-Hot Encoding)을 사용하여 목표 레이블(Target Label)을 표현하는 경우가 많다. 이러한 표현에서 올바른 클래스(Correct Class)는 1의 확률값을 할당받으며, 나머지 모든 클래스는 0의 확률값을 할당받는다. 이러한 표현 방식은 명확한 지도 신호(Supervisory Signal)를 제공하지만, 특히 학습 데이터가 제한적이거나 모호한 관측값(Ambiguous Observation)을 포함하는 경우 신경망이 점차 극단적인 출력 확률(Output Probability)을 생성하도록 유도할 수 있다.

레이블 스무딩의 근본적인 원리(Fundamental Principle)는 경성 목표 분포(Hard Target Distribution)를 완화된 확률 분포(Softened Probability Distribution)로 대체하는 것이다. 작은 스무딩 계수(Smoothing Coefficient)는 기존 목표값으로부터 대안 클래스에 재분배되는 확률 질량(Probability Mass)의 크기를 결정한다. 결과적으로 생성된 지도 신호는 여전히 올바른 클래스를 선호되는 예측(Preferred Prediction)으로 식별하면서, 신경망이 제공된 주석(Annotation)을 절대적으로 확실한 관측값으로 취급하는 것을 억제한다.

수학적으로 레이블 스무딩은 q′ = (1 − ε)q + εu로 표현할 수 있으며, 여기서 q는 기존 목표 분포(Original Target Distribution), u는 기준 확률 분포(Reference Probability Distribution), ε는 스무딩 계수를 나타낸다. 기준 분포는 일반적으로 가능한 모든 클래스에 대한 균등 분포(Uniform Distribution)로 설정된다. 이러한 공식화(Mathematical Formulation)는 올바른 클래스와 잘못된 클래스 사이의 확률 차이를 감소시키면서 목표 분포의 정규화(Normalization)를 유지한다.

K개의 클래스를 포함하는 분류 문제에서 균등 레이블 스무딩(Uniform Label Smoothing)은 올바른 클래스에 1 − ε + ε/K의 목표 확률(Target Probability)을 할당하고, 각각의 잘못된 클래스에 ε/K의 확률을 할당한다. 예를 들어, K가 10이고 ε가 0.1인 경우 올바른 클래스는 0.91의 확률을 할당받으며, 각각의 잘못된 클래스는 0.01의 확률을 할당받는다. 결과적으로 생성된 모든 목표 확률의 합(Probability Sum)은 1이 된다.

대안적인 공식화(Alternative Formulation)는 스무딩 확률(Smoothing Probability)을 잘못된 클래스에만 분배한다. 이러한 규칙에서는 올바른 클래스에 1 − ε의 확률을 할당하고, 각각의 잘못된 클래스에는 ε/(K − 1)의 확률을 할당한다. 두 가지 공식화 방식은 유사한 정규화 목적(Regularization Objective)을 추구하지만, 수치적 동작(Numerical Behavior)에는 약간의 차이가 존재한다. 개발자는 서로 다른 프레임워크의 실험 구성(Experimental Configuration)을 비교할 때 어떤 규칙이 구현되어 있는지 확인해야 한다.

레이블 스무딩은 일반적으로 범주형 교차 엔트로피 손실(Categorical Cross-Entropy Loss)과 결합하여 사용된다. q′가 스무딩된 목표 분포(Smoothed Target Distribution)를 나타내고 p가 예측 확률 분포(Predicted Probability Distribution)를 나타낸다면, 손실은 모든 클래스에 대한 q′ᵢ log(pᵢ)의 합에 음수를 취하여 계산된다. 일반적인 원-핫 교차 엔트로피(One-Hot Cross-Entropy)와 달리 이러한 목적 함수(Objective Function)는 대안 클래스에 지나치게 작은 확률을 할당하는 예측에 페널티(Penalty)를 부과함으로써 극단적인 출력 분포(Extreme Output Distribution)를 억제한다.

레이블 스무딩이 도입되면 교차 엔트로피 손실의 기울기 동작(Gradient Behavior)이 변화한다. 소프트맥스 기반 분류(Softmax-Based Classification)에서 각 출력 로짓(Output Logit)에 대한 기울기(Gradient)는 예측 확률과 해당 목표 확률 사이의 차이에 의해 결정된다. 경성 목표값(Hard Target)을 스무딩된 목표값(Smoothed Target)으로 대체하면 이러한 차이가 수정되며, 올바르게 분류된 학습 샘플에 대해 로짓 사이의 간격을 무한히 증가시키려는 최적화 압력(Optimization Pressure)이 감소한다.

레이블 스무딩을 적용하지 않은 상태에서 분리 가능한 데이터(Separable Data)를 학습하는 신경망은 올바른 분류를 달성한 이후에도 출력 로짓의 크기(Output Logit Magnitude)를 지속적으로 증가시킬 수 있다. 이러한 동작은 일반화 성능(Generalization Performance)의 상응하는 개선 없이 매우 높은 확신도를 가진 예측(Highly Confident Prediction)을 생성할 수 있다. 레이블 스무딩은 유한한 선호 확률값(Finite Preferred Probability Value)을 도입하여 로짓 차이(Logit Difference)를 무한히 증가시키려는 유인을 감소시키고 더욱 완화된 출력 표현(Output Representation)을 유도한다.

예측 확신도(Prediction Confidence)는 실질적인 신경망 응용(Practical Neural Network Application)에서 중요한 고려사항이다. 모델은 잘못된 예측(Incorrect Prediction)에 대해서도 1에 가까운 확률을 할당할 수 있으며, 이는 상당한 신뢰성 문제(Reliability Concern)를 유발한다. 레이블 스무딩은 지나치게 집중된 확률 분포(Excessively Concentrated Probability Distribution)를 억제함으로써 이러한 경향을 감소시킬 수 있다. 그러나 확신도가 감소한다고 해서 예측 확률이 실제로 예측이 올바를 가능성을 정확하게 나타낸다는 것이 자동으로 보장되는 것은 아니다.

확률 보정(Probability Calibration)은 예측 확신도(Predicted Confidence)와 관측된 예측 정확도(Observed Prediction Accuracy) 사이의 관계를 나타낸다. 잘 보정된 분류기(Well-Calibrated Classifier)는 80%의 확신도가 할당된 예측들에 대해 실제로 약 80%의 정확도를 달성해야 한다. 레이블 스무딩은 일부 응용 분야에서 보정 성능(Calibration Performance)을 향상시킬 수 있지만, 과도한 스무딩은 지나치게 낮은 확신도를 가진 예측(Underconfident Prediction)을 생성할 수 있다. 따라서 보정 품질(Calibration Quality)은 적절한 검증 지표(Validation Metric)를 사용하여 독립적으로 평가되어야 한다.

정보 이론적 관점(Information-Theoretic Perspective)에서 레이블 스무딩은 집중도가 낮은 예측 분포(Less Concentrated Predictive Distribution)에 대한 선호 조건을 도입한다. 균등 기준 분포(Uniform Reference Distribution)가 사용되면 교차 엔트로피 목적 함수(Cross-Entropy Objective)는 모든 클래스에 대해 극단적으로 낮은 예측 확률을 억제하는 기여 항(Contribution Term)을 포함한다. 이러한 동작은 엔트로피 기반 정규화(Entropy-Based Regularization)와 관련되어 있지만, 레이블 스무딩이 예측 엔트로피(Prediction Entropy)를 직접 최대화하는 것과 수학적으로 동일한 것은 아니다.

레이블 스무딩은 지도 정보(Supervisory Information)에 불확실성(Uncertainty)을 통합하는 방법으로도 해석할 수 있다. 실제 환경의 주석(Real-World Annotation)은 인간의 판단 오류(Human Judgment Error), 모호한 클래스 경계(Ambiguous Class Boundary), 불완전한 문맥 정보(Incomplete Contextual Information)를 포함할 수 있다. 모든 주석을 절대적으로 확실한 정보로 취급하면 신경망이 신뢰할 수 없는 구분 관계(Unreliable Distinction)를 학습하도록 유도할 수 있다. 완화된 목표값(Softened Target)은 기존 분류 신호(Classification Signal)를 제거하지 않으면서 제한적인 불확실성을 반영하는 메커니즘을 제공한다.

스무딩 계수(Smoothing Coefficient)는 레이블 스무딩의 강도를 결정하는 핵심 하이퍼파라미터(Hyperparameter)이다. 계수가 0이면 일반적인 경성 레이블 학습(Hard-Label Training)과 동일하게 동작하는 반면, 더 큰 계수는 점차 많은 확률을 대안 클래스에 분배한다. 지나치게 큰 계수는 올바른 클래스와 잘못된 클래스 사이의 구분을 약화시키고 판별 학습 효과성(Discriminative Learning Effectiveness)을 감소시키며 과소적합(Underfitting)을 유발하는 요인이 될 수 있다.

적절한 스무딩 강도(Smoothing Strength)는 데이터셋 특성(Dataset Characteristic), 클래스 분포(Class Distribution), 주석 품질(Annotation Quality), 모델 용량(Model Capacity), 작업 복잡도(Task Complexity)에 따라 달라진다. 0.05 또는 0.1과 같은 값은 초기 실험 설정(Initial Experimental Setting)으로 일반적으로 검토되지만, 모든 상황에서 최적의 값을 의미하는 것은 아니다. 최종 계수를 선택하기 전에 체계적인 검증(Systematic Validation)을 통해 분류 정확도(Classification Accuracy), 교차 엔트로피 손실(Cross-Entropy Loss), 확신도 분포(Confidence Distribution), 보정 성능(Calibration Performance)을 분석해야 한다.

균등 레이블 스무딩(Uniform Label Smoothing)은 모든 대안 클래스가 재분배된 확률을 동일한 비율로 할당받아야 한다고 가정한다. 이러한 가정은 클래스가 서로 다른 의미론적 관계(Semantic Relationship)를 나타내는 경우 적절하지 않을 수 있다. 예를 들어, 시각적으로 유사한 객체 범주(Visually Similar Object Category)는 관련성이 없는 범주보다 더욱 쉽게 혼동될 수 있다. 클래스 의존적 레이블 스무딩(Class-Dependent Label Smoothing)은 클래스 사이의 의미 있는 관계를 반영하는 비균등 기준 분포(Nonuniform Reference Distribution)를 사용하여 이러한 한계를 해결한다.

적응형 레이블 스무딩(Adaptive Label Smoothing)은 스무딩 강도 또는 목표 분포가 샘플, 클래스, 학습 단계(Training Stage)에 따라 변화하도록 허용함으로써 일반적인 접근 방식을 확장한다. 모호한 특성(Ambiguous Characteristic)을 가진 샘플에는 더욱 강한 스무딩이 적용될 수 있는 반면, 명확하게 구별할 수 있는 샘플은 더욱 집중된 목표 분포(Concentrated Target Distribution)를 유지할 수 있다. 이러한 방법은 유연한 지도 학습(Flexible Supervision)을 제공할 수 있지만, 그 효과성은 샘플 난이도(Sample Difficulty) 또는 주석 불확실성(Annotation Uncertainty)을 추정하기 위한 신뢰할 수 있는 메커니즘에 따라 달라진다.

레이블 스무딩은 신경망 학습 과정에서 두 기법 모두 연성 목표 분포(Soft Target Distribution)를 사용한다는 점에서 지식 증류(Knowledge Distillation)와 관련되어 있다. 지식 증류는 일반적으로 학습된 교사 모델(Trained Teacher Model)로부터 목표 확률을 도출하는 반면, 일반적인 레이블 스무딩은 사전에 정의된 확률 분포(Predefined Probability Distribution)를 사용하여 목표값을 구성한다. 균등 스무딩(Uniform Smoothing)과 달리 교사 모델이 생성한 목표값(Teacher-Generated Target)은 클래스 사이의 세부적인 관계를 전달하고 학습된 결정 구조(Learned Decision Structure)에 대한 추가적인 정보를 제공할 수 있다.

믹스업(Mixup)과 컷믹스(CutMix) 역시 여러 학습 샘플의 레이블을 결합하여 완화된 분류 목표값(Softened Classification Target)을 생성한다. 그러나 이러한 기법의 목표 분포는 해당 입력 데이터(Input Data)에 적용된 변환을 반영하는 반면, 일반적인 레이블 스무딩은 반드시 입력을 변경하지 않고도 목표 분포를 수정한다. 지나친 목표값 완화(Excessive Target Softening)는 의미 있는 지도 정보(Meaningful Supervisory Information)의 강도를 감소시킬 수 있으므로 이러한 기법을 결합할 때는 신중한 구성이 필요하다.

다중 레이블 분류(Multilabel Classification)에서는 하나의 관측값에 대해 여러 클래스가 동시에 유효한 목표값(Valid Target)을 나타낼 수 있다. 따라서 일반적인 다중 클래스 레이블 스무딩(Multiclass Label Smoothing)은 수정 없이 직접 적용할 수 없다. 대신 스무딩은 이진 목표값(Binary Target)에 독립적으로 적용하여 양성 레이블(Positive Label)과 음성 레이블(Negative Label)을 중간 확률값(Intermediate Probability Value)에 가깝게 이동시킬 수 있다. 적절한 공식화 방식은 손실 함수와 클래스 확률(Class Probability)에 대한 의도된 해석에 따라 달라진다.

레이블 스무딩은 이미지 분류(Image Classification), 음성 인식(Speech Recognition), 자연어 처리(Natural Language Processing)에 광범위하게 적용할 수 있다. 시퀀스 예측 작업(Sequence Prediction Task)에서는 각각의 유효한 예측 위치(Valid Prediction Position)에 대한 목표 토큰 분포(Target Token Distribution)에 스무딩을 적용할 수 있다. 그러나 패딩 토큰(Padding Token)과 무시되는 목표 위치(Ignored Target Position)는 적절하게 제외되어야 하며, 특수한 어휘 집합 제약(Vocabulary Constraint)에 따라 학습 과정에서 사용되는 기준 분포를 수정해야 할 수 있다.

상당한 클래스 불균형(Class Imbalance)을 포함하는 데이터셋에서는 균등 레이블 스무딩을 적용할 때 추가적인 고려가 필요하다. 모든 클래스에 확률을 균등하게 재분배하는 것은 클래스 가중치 적용(Class Weighting), 소수 클래스 지도 학습(Minority-Class Supervision), 기존 샘플링 전략(Sampling Strategy)과 상호작용할 수 있다. 스무딩은 일반화 성능을 향상시킬 수 있지만 불균등한 클래스 빈도(Unequal Class Frequency)를 직접적으로 해결하지는 않는다. 따라서 소수 클래스 재현율(Minority-Class Recall)과 클래스별 정밀도(Class-Specific Precision)에 미치는 영향을 독립적으로 평가해야 한다.

레이블 스무딩은 적당한 수준의 주석 잡음(Annotation Noise)에 대한 강건성(Robustness)을 향상시킬 수 있지만, 손상된 지도 정보(Corrupted Supervision)에 대한 완전한 해결책으로 간주해서는 안 된다. 학습 샘플에 잘못된 클래스 레이블(Incorrect Class Label)이 할당되어 있는 경우 일반적인 스무딩은 여전히 해당 잘못된 클래스에 가장 높은 목표 확률을 할당한다. 심각한 레이블 오류(Labeling Error)를 해결하기 위해서는 데이터셋 정제(Dataset Cleaning), 잡음 인지 손실 함수(Noise-Aware Loss Function), 불확실성 기반 샘플 가중치 적용(Uncertainty-Based Sample Weighting)과 같은 추가적인 접근 방식이 필요하다.

현대 딥러닝 프레임워크(Modern Deep Learning Framework)는 레이블 스무딩을 구현하기 위한 편리한 메커니즘을 제공한다. 파이토치(PyTorch)는 교차 엔트로피 손실 내부에서 구성 가능한 레이블 스무딩(Configurable Label Smoothing)을 지원하며, 텐서플로(TensorFlow)와 케라스(Keras)는 범주형 분류 목적 함수(Categorical Classification Objective)에 대응하는 옵션을 제공한다. 개발자는 구현 방식이 의도된 수학적 공식화와 일치하도록 목표값 형식(Target Format), 스무딩 규칙(Smoothing Convention), 클래스 가중치 적용 동작(Class Weighting Behavior), 손실 축약 설정(Loss Reduction Setting)을 확인해야 한다.

드롭아웃(Dropout)과 달리 레이블 스무딩은 확률적 활성값 마스킹(Stochastic Activation Masking)이나 특수한 추론 구성(Special Inference Configuration)을 요구하지 않는다. 레이블 스무딩은 기본 신경망 아키텍처(Underlying Network Architecture)를 변경하지 않으면서 학습 과정의 지도 목표값(Supervisory Target)을 수정한다. 추론(Inference) 과정에서는 일반적인 출력 활성화 함수(Output Activation Function)를 통해 예측 확률을 획득한다. 평가 과정에서는 스무딩된 학습 목표값을 실제 주석으로 취급하는 대신 기존 정답 레이블(Original Ground-Truth Label)과 적절한 평가 지표(Evaluation Metric)를 사용해야 한다.

궁극적으로 레이블 스무딩(Label Smoothing)은 지도 학습 목적 함수(Supervised Learning Objective) 내의 과도한 확실성(Excessive Certainty)을 감소시킴으로써 신경망 정규화(Neural Network Regularization)를 위한 목표값 중심 접근 방식(Target-Centered Approach)을 제공한다. 그 효과성은 판별 학습(Discriminative Learning), 예측 확신도(Prediction Confidence), 주석 신뢰성(Annotation Reliability), 일반화 성능(Generalization Performance) 사이의 균형을 유지하는 데 달려 있다. 적절하게 구성되고 독립적으로 검증된 레이블 스무딩은 추가적인 아키텍처 복잡도(Architectural Complexity)나 상당한 추론 오버헤드(Inference Overhead)를 도입하지 않으면서 더욱 신뢰할 수 있는 분류 모델(Reliable Classification Model)의 개발을 지원할 수 있다.

## 09.06 Bias Variance and Capacity

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

편향(Bias), 분산(Variance), 모델 용량(Model Capacity)은 신경망(Neural Network)의 일반화 동작(Generalization Behavior)을 이해하기 위한 근본적인 개념이다. 이러한 개념은 학습 알고리즘(Learning Algorithm)이 데이터의 내재적 관계(Underlying Data Relationship), 학습 샘플의 변화(Training Sample Variation), 아키텍처 복잡도(Architectural Complexity)에 어떻게 반응하는지를 설명한다. 이들의 상호작용(Interaction)을 이해하는 것은 과소적합(Underfitting)과 과적합(Overfitting)을 진단하고, 적절한 신경망 아키텍처를 선택하며, 효과적인 정규화 전략(Regularization Strategy)을 설계하기 위한 이론적 기반(Theoretical Foundation)을 제공한다.

편향(Bias)은 학습 알고리즘이 입력과 출력 사이의 내재적 관계를 정확하게 표현하지 못하도록 제한하는 가정(Assumption)으로 인해 발생하는 체계적인 예측 오차(Systematic Prediction Error)를 의미한다. 높은 편향(High Bias)을 가진 모델은 서로 다른 학습 데이터셋(Training Dataset)에 대해서도 일관되게 부정확한 예측을 생성할 수 있다. 이러한 동작은 모델 아키텍처(Model Architecture)가 지나치게 제한적이거나 최적화(Optimization)가 충분한 표현력을 가진 매개변수 구성(Expressive Parameter Configuration)을 발견하지 못하는 경우에 자주 발생한다.

분산(Variance)은 학습 데이터셋의 변화에 대한 학습 알고리즘의 민감도(Sensitivity)를 나타낸다. 높은 분산(High Variance)을 가진 모델은 동일한 기저 모집단(Underlying Population)에서 추출된 서로 다른 샘플을 사용하여 학습할 때 상당히 다른 예측을 생성할 수 있다. 이러한 민감도는 학습 과정이 안정적인 관계(Stable Relationship)보다 샘플 특화 특성(Sample-Specific Characteristic)을 포착하고 있음을 나타낼 수 있으며, 과적합과 신뢰할 수 없는 일반화(Unreliable Generalization)의 가능성을 증가시킨다.

모델 용량(Model Capacity)은 신경망이 서로 다른 함수를 표현하고 데이터 내의 복잡한 관계(Complex Relationship)를 포착할 수 있는 능력을 나타낸다. 모델 용량은 아키텍처 깊이(Architectural Depth), 계층 너비(Layer Width), 매개변수 개수(Parameter Count), 활성화 함수(Activation Function), 연결 패턴(Connectivity Pattern), 구조적 제약(Structural Constraint)의 영향을 받는다. 더 큰 용량을 가진 신경망은 잠재적으로 더욱 정교한 함수(Sophisticated Function)를 표현할 수 있지만, 실제 학습 동작(Learning Behavior)은 최적화와 정규화(Regularization)에도 의존한다.

고전적인 편향-분산 분해(Classical Bias-Variance Decomposition)는 제곱 오차 손실(Squared-Error Loss)하에서 기대 예측 오차(Expected Prediction Error)를 분석하기 위한 수학적 프레임워크(Mathematical Framework)를 제공한다. 기저 목표 함수(Underlying Target Function) f(x)와 분산이 σ²인 독립적인 영평균 관측 잡음(Independent Zero-Mean Observation Noise)을 가정하면, 기대 예측 오차는 편향 제곱(Squared Bias), 분산(Variance), 비가약 잡음(Irreducible Noise)으로 분해할 수 있다. 이러한 분해는 학습 동작과 관련된 오차를 관측값 자체에 내재된 불확실성(Inherent Uncertainty)으로부터 분리한다.

편향 제곱(Squared Bias)은 학습 알고리즘의 기대 예측값(Expected Prediction)과 기저 목표 함수 사이의 차이를 측정한다. 독립적으로 샘플링된 데이터셋(Independently Sampled Dataset)을 사용하여 여러 모델을 학습하면, 이들의 평균 예측값(Average Prediction)은 특정 입력에 대한 기대 예측값을 나타낸다. 이러한 평균 예측값과 실제 목표 함수(True Target Function) 사이의 차이는 무작위 학습 변동(Random Training Fluctuation)이 아니라 학습 절차(Learning Procedure)의 체계적인 한계(Systematic Limitation)를 반영한다.

분산(Variance)은 서로 다른 학습 데이터셋에 걸쳐 개별 모델의 예측값(Individual Model Prediction)이 평균 예측값으로부터 벗어나는 정도에 대한 기대 제곱 편차(Expected Squared Deviation)를 측정한다. 학습 샘플의 적당한 변화와 관계없이 유사한 예측을 생성하는 학습 알고리즘은 상대적으로 낮은 분산(Low Variance)을 나타낸다. 반대로 상당한 예측 차이(Prediction Difference)는 데이터셋 구성(Dataset Composition)에 대한 높은 민감도와 이전에 관측되지 않은 데이터에 직면했을 때 잠재적으로 감소하는 안정성(Stability)을 나타낸다.

비가약 잡음(Irreducible Noise)은 사용 가능한 입력 표현(Input Representation)하에서 학습 알고리즘을 개선하는 것만으로 제거할 수 없는 예측 불확실성(Prediction Uncertainty)을 나타낸다. 측정 오차(Measurement Error), 관측되지 않은 변수(Unobserved Variable), 환경적 교란(Environmental Disturbance), 본질적으로 확률적인 과정(Inherently Stochastic Process)이 이러한 구성 요소에 기여할 수 있다. 비가약 잡음을 인식하면 엔지니어가 모든 예측 오차를 부적절한 모델 아키텍처나 불충분한 학습(Insufficient Training)의 증거로 해석하는 것을 방지할 수 있다.

고전적인 편향-분산 상충 관계(Classical Bias-Variance Trade-Off)는 모델 유연성(Model Flexibility)의 증가가 체계적인 근사 오차(Systematic Approximation Error)를 감소시키는 동시에 학습 데이터 변화에 대한 민감도를 증가시킬 수 있는 방식을 설명한다. 낮은 용량의 모델(Low-Capacity Model)은 높은 편향과 낮은 분산을 나타낼 수 있는 반면, 지나치게 유연한 모델(Excessively Flexible Model)은 낮은 편향(Low Bias)과 높은 분산을 나타낼 수 있다. 적절한 균형(Appropriate Balance)은 특정 데이터 및 학습 조건에서 기대 일반화 오차(Expected Generalization Error)를 최소화할 수 있다.

과소적합(Underfitting)은 신경망이 학습 데이터 내의 의미 있는 관계를 충분히 포착하지 못할 때 자주 발생한다. 이러한 상태는 불충분한 아키텍처 용량(Insufficient Architectural Capacity), 과도한 정규화(Excessive Regularization), 부적절한 입력 표현(Inappropriate Input Representation), 불충분한 최적화(Inadequate Optimization)로 인해 발생할 수 있다. 높은 학습 오차(Training Error)와 높은 검증 오차(Validation Error)가 동시에 나타나는 것은 과소적합을 의미할 수 있지만, 근본적인 원인(Underlying Cause)을 식별하기 위해서는 추가적인 진단(Diagnostics)이 필요하다.

과적합(Overfitting)은 신경망이 이전에 관측되지 않은 데이터에 효과적으로 전이되지 않는 학습 데이터 특화 특성(Training-Specific Characteristic)을 학습할 때 발생한다. 과적합을 경험하는 모델은 낮은 학습 오차를 달성하면서도 상대적으로 높은 검증 오차를 나타내는 경우가 많다. 이러한 동작은 일반적으로 학습 샘플에 대한 과도한 민감도(Excessive Sensitivity), 불충분한 데이터 다양성(Insufficient Data Diversity), 부적절한 모델 용량(Inappropriate Model Capacity), 최적화 과정에서의 불충분한 정규화(Inadequate Regularization)와 관련된다.

신경망 동작(Neural Network Behavior)을 분석할 때는 아키텍처 용량(Architectural Capacity)과 유효 용량(Effective Capacity)을 구별해야 한다. 아키텍처 용량은 신경망이 이론적으로 표현할 수 있는 함수의 범위를 나타내는 반면, 유효 용량은 학습 절차가 실제로 활용하는 복잡도를 나타낸다. 초기화(Initialization), 최적화 알고리즘(Optimization Algorithm), 학습 기간(Training Duration), 정규화 강도(Regularization Strength), 데이터셋 특성(Dataset Characteristic)은 기본 아키텍처를 변경하지 않고도 유효 용량에 상당한 영향을 미칠 수 있다.

신경망 너비(Network Width)를 증가시키면 일반적으로 개별 계층(Individual Layer) 내에서 표현할 수 있는 특징(Feature)의 수가 증가한다. 신경망 깊이(Network Depth)를 증가시키면 여러 변환(Multiple Transformation)의 합성(Composition)이 가능해지고 계층적 특징 학습(Hierarchical Feature Learning)을 지원할 수 있다. 그러나 더 큰 너비나 깊이가 자동으로 일반화 성능을 향상시키는 것은 아니다. 표현상의 이점(Representational Benefit)은 대상 문제(Target Problem)의 구조, 사용 가능한 데이터, 최적화 효과성(Optimization Effectiveness)에 따라 달라지기 때문이다.

매개변수 개수(Parameter Count)는 신경망 용량(Neural Network Capacity)을 측정하기 위한 편리하지만 불완전한 측정 기준(Measurement Criterion)을 제공한다. 유사한 수의 학습 가능한 매개변수(Trainable Parameter)를 포함하는 두 신경망도 연결 구조(Connectivity), 매개변수 공유(Parameter Sharing), 활성화 함수, 아키텍처의 귀납적 편향(Architectural Inductive Bias)의 차이로 인해 상당히 다른 표현 능력(Representational Capability)을 나타낼 수 있다. 따라서 용량 평가(Capacity Assessment)는 전체 매개변수 개수에만 의존하지 않고 기능적 구조(Functional Structure)를 고려해야 한다.

귀납적 편향(Inductive Bias)은 학습 알고리즘이 가능한 수많은 함수 중에서 특정 해(Solution)를 선택하도록 유도하는 가정(Assumption)을 의미한다. 합성곱 아키텍처(Convolutional Architecture)는 지역성(Locality)과 매개변수 공유를 통합하는 반면, 순환 아키텍처(Recurrent Architecture)는 순차적 관계(Sequential Relationship)를 강조한다. 적절한 귀납적 편향은 탐색 공간(Search Space)을 대상 도메인(Target Domain)의 의미 있는 구조적 특성(Structural Property)을 반영하는 함수로 제한함으로써 학습 효율성(Learning Efficiency)과 일반화 성능을 향상시킬 수 있다.

정규화 기법(Regularization Technique)은 편향, 분산, 유효 모델 용량(Effective Model Capacity) 사이의 관계에 영향을 미친다. L1 정규화(L1 Regularization)와 L2 정규화(L2 Regularization)는 매개변수 구성을 제한하고, 드롭아웃(Dropout)은 확률적 계산 교란(Stochastic Computational Perturbation)을 도입하며, 데이터 증강(Data Augmentation)은 실질적인 학습 데이터 다양성(Effective Training Diversity)을 확장한다. 이러한 메커니즘은 개별 학습 샘플에 대한 과도한 민감도를 감소시킬 수 있지만, 지나치게 강한 정규화는 편향을 증가시키고 신경망이 필수적인 관계(Essential Relationship)를 학습하는 것을 방해할 수 있다.

조기 종료(Early Stopping)는 최적화 기간(Optimization Duration)을 제한함으로써 유효 용량을 제어한다. 신경망은 초기 단계에서 광범위하게 적용할 수 있는 패턴(Broadly Applicable Pattern)을 학습한 이후 점차 잡음이나 샘플 특화 세부 정보(Sample-Specific Detail)에 적응할 수 있다. 따라서 적절한 종료 시점(Stopping Point)을 선택하면 아키텍처 용량을 변경하지 않고도 분산을 감소시킬 수 있다. 그러나 지나치게 이른 학습 종료(Premature Termination)는 신경망이 의미 있는 표현 학습(Representation Learning)을 완료하지 못하게 함으로써 체계적인 예측 오차를 증가시킬 수 있다.

학습 데이터셋 크기(Training Dataset Size)는 모델 용량과 일반화 사이의 관계에 큰 영향을 미친다. 높은 표현력을 가진 신경망(Highly Expressive Neural Network)을 작은 데이터셋으로 학습하면 개별 관측값에 민감해질 수 있는 반면, 더 크고 대표성 있는 데이터셋(Representative Dataset)은 학습된 함수(Learned Function)에 더욱 강한 제약을 제공할 수 있다. 따라서 데이터 다양성(Data Diversity)을 증가시키면 신경망이 상당한 표현 용량(Representational Capacity)을 유지하면서도 분산을 감소시킬 수 있다.

학습 곡선(Learning Curve)은 편향 및 분산 문제(Bias and Variance Problem)를 진단하기 위한 실질적인 증거(Practical Evidence)를 제공한다. 학습 오차와 검증 오차가 모두 높은 상태로 유지되는 경우 불충분한 용량이나 비효율적인 최적화(Ineffective Optimization)가 원인일 수 있다. 학습 오차는 낮아지지만 검증 오차가 상당히 높은 상태로 유지되는 경우 학습 데이터에 대한 과도한 민감도가 관련되어 있을 수 있다. 이러한 패턴은 데이터셋 품질(Dataset Quality) 및 정규화 설정(Regularization Setting)과 함께 해석되어야 한다.

반복 학습 실험(Repeated Training Experiment)은 예측 변동성(Prediction Variability)에 대한 경험적 추정값(Empirical Estimate)을 제공할 수 있다. 서로 다르게 샘플링된 데이터셋이나 무작위 초기화 시드(Random Initialization Seed)를 사용하여 동일한 아키텍처를 학습하면 엔지니어가 예측값과 평가 지표(Evaluation Metric)의 안정성을 분석할 수 있다. 데이터셋 재샘플링(Dataset Resampling)은 학습 관측값에 대한 민감도를 측정하는 반면, 시드 변화(Seed Variation)는 주로 최적화 관련 변동성(Optimization-Related Variability)을 나타낸다. 이러한 변동성의 원인을 구별하면 더욱 정확한 진단(Accurate Diagnosis)을 지원할 수 있다.

현대 딥러닝(Modern Deep Learning)은 모델 용량의 증가가 항상 일반적인 U자형 일반화 오차 곡선(U-Shaped Generalization Error Curve)을 생성한다는 가정에 의문을 제기한다. 과매개변수화된 신경망(Overparameterized Neural Network)은 때때로 0에 가까운 학습 오차(Near-Zero Training Error)를 달성하면서도 우수한 검증 성능(Strong Validation Performance)을 유지할 수 있다. 이러한 관찰은 매개변수 개수와 보간 능력(Interpolation Ability)만으로 일반화를 완전히 설명할 수 없음을 나타내며, 특히 최적화가 구조화된 해(Structured Solution) 또는 상대적으로 단순한 해(Relatively Simple Solution)에 대한 선호를 도입하는 경우 더욱 그러하다.

이중 하강 현상(Double Descent Phenomenon)은 모델 용량과 일반화 사이의 관계에 대한 확장된 관점(Extended Perspective)을 제공한다. 특정 학습 환경(Learning Setting)에서 테스트 오차(Test Error)는 초기에는 감소하다가 보간 임계점(Interpolation Threshold) 부근에서 증가하고, 이후 모델 용량이 지속적으로 증가함에 따라 다시 감소한다. 이러한 동작은 고전적인 편향-분산 상충 관계가 고도로 과매개변수화된 신경망(Highly Overparameterized Neural Network)의 성능을 모든 상황에서 예측할 수 있는 것은 아님을 보여준다.

암묵적 정규화(Implicit Regularization)는 상당한 아키텍처 용량을 가진 신경망이 여전히 효과적으로 일반화할 수 있는 이유를 설명하는 데 도움이 된다. 최적화 알고리즘, 초기화 방식(Initialization Scheme), 학습률 스케줄(Learning Rate Schedule), 학습 동역학(Training Dynamics)은 명시적인 정규화 페널티(Explicit Regularization Penalty)가 없는 경우에도 특정 매개변수 구성을 선호할 수 있다. 이러한 선호 조건은 학습된 함수의 유효 복잡도(Effective Complexity)에 영향을 미치며, 적절한 조건하에서 학습 관측값에 대한 민감도를 감소시킬 수 있다.

산업용 신경망 응용(Industrial Neural Network Application)에서 적절한 용량 선택(Capacity Selection)은 예측 정확도(Predictive Accuracy), 강건성(Robustness), 계산 효율성(Computational Efficiency), 배포 제약(Deployment Constraint) 사이의 균형을 요구한다. 더 큰 신경망은 근사 오차(Approximation Error)를 감소시킬 수 있지만 불필요한 추론 지연 시간(Inference Latency)이나 메모리 요구사항(Memory Requirement)을 증가시킬 수 있다. 더 작은 신경망은 안정적인 동작(Stable Operation)을 제공하면서도 미세한 패턴(Subtle Pattern)을 포착하지 못할 수 있다. 따라서 적절한 아키텍처 및 정규화 구성(Regularization Configuration)을 식별하기 위해서는 대표성 있는 검증 데이터셋(Representative Validation Dataset)이 필수적이다.

궁극적으로 편향(Bias), 분산(Variance), 모델 용량(Model Capacity)은 신경망 일반화(Neural Network Generalization)를 이해하기 위한 상호 보완적인 관점(Complementary Perspective)을 제공한다. 효과적인 모델 개발(Model Development)은 체계적인 근사 오차를 제어하고, 바람직하지 않은 예측 변동성을 제한하며, 충분한 표현 용량을 선택하는 것을 요구한다. 이러한 요소의 상호작용은 체계적인 실험(Systematic Experimentation), 독립적인 검증(Independent Validation), 학습 곡선 분석(Learning Curve Analysis), 기저 데이터 생성 과정(Underlying Data-Generating Process)에 대한 고려를 통해 평가되어야 한다.

## 09.07 Generalization in Deep Learning

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

딥러닝에서의 일반화(Generalization in Deep Learning)는 학습된 신경망(Trained Neural Network)이 학습 과정에서 접하지 않은 데이터에 대해 정확하고 신뢰할 수 있는 예측을 생성하는 능력을 의미한다. 일반화 성능이 우수한 모델(Well-Generalized Model)은 개별 학습 샘플(Training Sample)을 단순히 암기하는 대신, 사용 가능한 관측값의 범위를 넘어 적용할 수 있는 의미 있는 관계를 포착한다. 따라서 일반화는 실용적이고 신뢰할 수 있는 딥러닝 시스템(Deep Learning System)을 개발하기 위한 근본적인 요구사항(Fundamental Requirement)이다.

학습 성능(Training Performance)과 일반화 성능(Generalization Performance) 사이의 구별은 신경망을 평가하는 데 필수적이다. 학습 성능은 모델이 최적화(Optimization) 과정에서 사용된 관측값에 얼마나 효과적으로 적합하는지를 측정하는 반면, 일반화 성능은 이전에 관측되지 않은 데이터(Unseen Data)에 대한 예측 효과성(Predictive Effectiveness)을 나타낸다. 특히 모델이 샘플 특화 특성(Sample-Specific Characteristic)을 학습하는 경우 우수한 학습 정확도(Training Accuracy)가 반드시 높은 일반화 성능을 의미하는 것은 아니다.

통계적 학습 관점(Statistical Learning Perspective)에서 신경망 학습은 유한한 학습 데이터셋(Finite Training Dataset)에 대해 계산된 평균 손실(Average Loss)을 나타내는 경험적 위험(Empirical Risk)을 최소화하고자 한다. 더욱 포괄적인 목적은 기저 데이터 생성 분포(Underlying Data-Generating Distribution)에 대한 기대 위험(Expected Risk)을 최소화하는 것이다. 전체 모집단 분포(Population Distribution)는 일반적으로 알려져 있지 않으므로, 학습 알고리즘(Learning Algorithm)은 제한적이고 잠재적으로 불완전한 관측값으로부터 유용한 예측 함수(Predictive Function)를 추정해야 한다.

일반화 격차(Generalization Gap)는 경험적 학습 성능(Empirical Training Performance)과 이전에 관측되지 않은 데이터에 대한 기대 성능(Expected Performance) 사이의 차이를 나타낸다. 실제로 이러한 격차는 독립적인 검증 데이터셋(Independent Validation Dataset) 또는 테스트 데이터셋(Test Dataset)을 사용하여 추정된다. 상당한 일반화 격차는 과적합(Overfitting), 불충분한 데이터 다양성(Insufficient Data Diversity), 분포 차이(Distributional Difference)를 나타낼 수 있다. 그러나 학습 성능과 평가 성능(Evaluation Performance)이 모두 낮은 상태에서는 작은 일반화 격차가 반드시 성공적인 학습을 의미하는 것은 아니다.

모델 용량(Model Capacity)은 일반화 동작(Generalization Behavior)을 결정하는 데 중요한 역할을 한다. 불충분한 표현 용량(Representational Capacity)을 가진 신경망은 중요한 관계를 포착하지 못하여 과소적합(Underfitting)을 유발할 수 있다. 높은 표현력을 가진 신경망(Highly Expressive Neural Network)은 의미 있는 패턴과 관련성이 없는 학습 세부 정보를 모두 학습할 수 있다. 적절한 용량 선택(Capacity Selection)은 아키텍처 복잡도(Architectural Complexity), 데이터셋 특성(Dataset Characteristic), 최적화 동역학(Optimization Dynamics), 정규화 강도(Regularization Strength)에 대한 고려를 요구한다.

편향-분산 상충 관계(Bias-Variance Trade-Off)는 일반화 오차(Generalization Error)를 해석하기 위한 고전적인 프레임워크(Classical Framework)를 제공한다. 높은 편향(High Bias)은 학습된 예측 함수(Learned Predictive Function)의 체계적인 한계(Systematic Limitation)를 반영하는 반면, 높은 분산(High Variance)은 학습 샘플 변화에 대한 민감도(Sensitivity)를 반영한다. 이러한 프레임워크는 여전히 유용하지만, 현대 딥러닝(Modern Deep Learning)은 고도로 과매개변수화된 신경망(Highly Overparameterized Neural Network)이 상당한 표현 용량에도 불구하고 때때로 우수한 일반화 성능을 달성할 수 있음을 보여준다.

명시적 정규화(Explicit Regularization)는 학습 과정에 제약 조건(Constraint)이나 수정 사항(Modification)을 도입함으로써 일반화 성능을 향상시킨다. L1 정규화(L1 Regularization)는 희소 매개변수 구성(Sparse Parameter Configuration)을 유도하는 반면, L2 정규화(L2 Regularization)는 큰 매개변수 크기(Parameter Magnitude)에 페널티(Penalty)를 부과한다. 가중치 감쇠(Weight Decay)는 매개변수 증가(Parameter Growth)를 제어하기 위한 또 다른 메커니즘을 제공한다. 이러한 접근 방식은 불필요하게 복잡한 해(Complex Solution)를 억제할 수 있지만, 그 효과성은 적절한 하이퍼파라미터 선택(Hyperparameter Selection)에 따라 달라진다.

드롭아웃(Dropout)은 학습 과정에서 선택된 신경망 유닛(Neural Network Unit)을 무작위로 비활성화함으로써 일반화를 촉진한다. 이러한 메커니즘은 내부 특징(Internal Feature) 사이의 과도한 의존성(Excessive Dependency)을 감소시키고 분산 표현(Distributed Representation)의 개발을 유도한다. 신경망을 다양한 활성화 구성(Activation Configuration)에 노출함으로써 드롭아웃은 과적합에 대한 저항성(Resistance to Overfitting)을 향상시킬 수 있다. 그러나 과도한 드롭아웃은 의미 있는 특징 학습(Feature Learning)을 방해하고 예측 정확도(Predictive Accuracy)를 감소시킬 수 있다.

데이터 증강(Data Augmentation)은 기존 학습 샘플에 의미 있는 변형(Meaningful Variation)을 도입함으로써 일반화 성능을 향상시킨다. 기하학적 변환(Geometric Transformation), 광도 조정(Photometric Adjustment), 잡음 주입(Noise Injection), 샘플 결합 기법(Sample Combination Technique)은 신경망을 더욱 광범위한 입력 조건(Input Condition)에 노출할 수 있다. 효과적인 데이터 증강은 정확한 예측에 필요한 의미론적 정보(Semantic Information)를 유지하면서 관련 변환에 대한 불변성(Invariance) 또는 등변성(Equivariance)을 유도한다.

조기 종료(Early Stopping)와 레이블 스무딩(Label Smoothing)은 일반화 성능을 향상시키기 위한 상호 보완적인 메커니즘(Complementary Mechanism)을 제공한다. 조기 종료는 학습 데이터 특화 세부 정보(Training-Specific Detail)에 대한 과도한 적응을 방지하기 위해 최적화 기간(Optimization Duration)을 제한하는 반면, 레이블 스무딩은 분류 목표값(Classification Target)에 포함된 과도한 확실성(Excessive Certainty)을 감소시킨다. 두 기법 모두 기본 신경망 아키텍처(Underlying Neural Network Architecture)에 상당한 변경을 요구하지 않으면서 학습된 예측 함수에 영향을 미친다.

암묵적 정규화(Implicit Regularization)는 정규화 페널티(Regularization Penalty)를 명시적으로 도입하지 않고도 학습 절차(Learning Procedure)에서 발생하는 일반화 효과(Generalization Effect)를 나타낸다. 확률적 경사 하강법(Stochastic Gradient Descent), 초기화 전략(Initialization Strategy), 학습률 스케줄(Learning Rate Schedule), 최적화 궤적(Optimization Trajectory)은 학습 데이터에 적합하는 수많은 매개변수 구성 중에서 특정 해(Particular Solution)를 선호할 수 있다. 이러한 선호 조건은 학습된 표현(Learned Representation)의 복잡도(Complexity)와 안정성(Stability)에 영향을 미칠 수 있다.

최적화 지형(Optimization Landscape)의 기하학적 구조(Geometry) 역시 일반화와 관련하여 연구되어 왔다. 상대적으로 평탄한 영역(Flat Region)에 위치한 해는 날카로운 영역(Sharp Region)에 위치한 해와 비교하여 작은 매개변수 교란(Parameter Perturbation)에 대한 민감도가 낮을 수 있다. 그러나 평탄도 측정(Flatness Measurement)은 매개변수화(Parameterization)와 스케일링(Scaling)에 따라 달라지므로, 최적화 지형의 기하학적 구조만으로 모든 일반화 성능을 보편적으로 설명할 수는 없다.

과매개변수화(Overparameterization)는 현대 딥러닝 아키텍처(Modern Deep Learning Architecture)의 중요한 특성을 나타낸다. 신경망은 학습 관측값의 수보다 훨씬 많은 학습 가능한 매개변수(Trainable Parameter)를 포함하면서도 이전에 관측되지 않은 데이터에 대해 정확한 예측을 생성할 수 있다. 이러한 동작은 일반화가 사용 가능한 매개변수 개수(Parameter Count)뿐만 아니라 아키텍처 구조(Architectural Structure), 최적화 선호 조건(Optimization Preference), 학습된 함수의 유효 복잡도(Effective Complexity)에도 의존한다는 것을 시사한다.

이중 하강 현상(Double Descent Phenomenon)은 모델 용량과 일반화 사이의 관계에 대한 기존 해석을 확장한다. 특정 조건에서 테스트 오차(Test Error)는 보간 임계점(Interpolation Threshold) 부근에서 증가한 이후 모델 용량이 지속적으로 증가함에 따라 다시 감소한다. 이러한 동작은 모델 복잡도(Model Complexity)와 예측 오차(Prediction Error) 사이의 고전적인 U자형 관계(Classical U-Shaped Relationship)가 현대 심층 신경망(Modern Deep Neural Network)의 특성을 모든 상황에서 설명하지는 못한다는 것을 보여준다.

귀납적 편향(Inductive Bias)은 신경망이 학습하도록 유도되는 관계의 유형에 영향을 미친다. 합성곱 신경망(Convolutional Neural Network, CNN)은 공간적 지역성(Spatial Locality)과 매개변수 공유(Parameter Sharing)를 통합하는 반면, 시퀀스 지향 아키텍처(Sequence-Oriented Architecture)는 순서가 있는 관측값(Ordered Observation) 사이의 관계를 강조한다. 적절한 귀납적 편향은 학습 알고리즘의 구조를 기저 데이터 생성 과정(Underlying Data-Generating Process)의 의미 있는 특성과 일치시킴으로써 일반화 성능을 향상시킬 수 있다.

학습 데이터 품질(Training Data Quality)은 일반화 성능을 결정하는 가장 영향력 있는 요소 중 하나이다. 정확한 주석(Accurate Annotation), 대표성 있는 관측값(Representative Observation), 충분한 샘플 다양성(Sample Diversity), 일관된 측정 절차(Consistent Measurement Procedure)는 학습을 위한 신뢰할 수 있는 기반을 제공한다. 체계적 편향(Systematic Bias), 중복 샘플(Duplicated Sample), 잘못된 레이블(Incorrect Label)을 해결하지 않고 데이터셋 크기(Dataset Size)만 증가시키면 제한적인 성능 향상만 얻을 수 있으며, 바람직하지 않은 예측 관계(Undesirable Predictive Relationship)를 강화할 수 있다.

독립 동일 분포(Independently and Identically Distributed, IID) 조건에서의 일반화는 학습 샘플과 평가 샘플(Evaluation Sample)이 동일한 기저 확률 분포(Underlying Probability Distribution)에서 생성된다고 가정한다. 이러한 가정은 이론적 분석(Theoretical Analysis)을 단순화하지만, 실제 환경(Practical Environment)은 이러한 가정을 위반하는 경우가 많다. 센서 특성(Sensor Characteristic), 환경 조건(Environmental Condition), 사용자 행동(User Behavior), 운영 절차(Operational Procedure)의 변화는 학습 데이터와 배포 데이터(Deployment Data) 사이에 상당한 차이를 도입할 수 있다.

분포 변화(Distribution Shift)는 배포 데이터의 통계적 특성(Statistical Property)이 학습 데이터의 통계적 특성과 달라질 때 발생한다. 공변량 변화(Covariate Shift)는 입력 분포(Input Distribution)의 변화를 포함하고, 레이블 변화(Label Shift)는 특정 가정하에서 클래스 확률(Class Probability)의 변화를 포함하며, 개념 변화(Concept Shift)는 입력과 목표값 사이의 관계 변화를 포함한다. 이러한 차이를 식별하는 것은 일반적인 과적합의 범위를 넘어서는 일반화 실패(Generalization Failure)를 이해하는 데 필수적이다.

분포 외 일반화(Out-of-Distribution Generalization, OOD Generalization)는 신경망이 학습 환경(Training Environment)과 다른 조건에서도 예측 효과성을 유지할 수 있는 능력을 나타낸다. 일반적인 테스트 데이터셋에서 우수한 성능을 달성한다고 해서 이러한 능력이 반드시 보장되는 것은 아니다. 도메인 일반화(Domain Generalization), 다양한 학습 환경(Diverse Training Environment), 불변 표현 학습(Invariant Representation Learning), 적절한 데이터 증강은 이전에 관측되지 않은 조건에 대한 적응 능력(Adaptability)을 향상시키는 데 도움이 될 수 있다.

지름길 학습(Shortcut Learning)은 신뢰할 수 있는 일반화에 대한 중요한 장애 요소를 나타낸다. 신경망은 학습 데이터셋 내에서는 정확한 예측을 제공하지만 변화된 조건에서는 실패하는 피상적 상관관계(Superficial Correlation)를 활용할 수 있다. 예를 들어, 이미지 분류기(Image Classifier)는 의미 있는 객체 특징(Object Feature) 대신 배경 특성(Background Characteristic)에 의존할 수 있다. 이러한 지름길 학습 동작(Shortcut Behavior)을 식별하기 위해서는 통제된 평가(Controlled Evaluation), 반사실적 예시(Counterfactual Example), 예측 오차에 대한 체계적인 분석(Systematic Analysis)이 필요하다.

전이 학습(Transfer Learning)은 이전에 학습된 신경망(Previously Trained Neural Network)에서 획득한 표현을 활용함으로써 일반화 성능을 향상시킬 수 있다. 사전 학습 모델(Pretrained Model)은 제한된 레이블 데이터(Labeled Data)를 사용하여 관련 작업에 적응시킬 수 있는 유용한 특징을 포함하는 경우가 많다. 그러나 원천 도메인(Source Domain)과 대상 도메인(Target Domain) 사이의 상당한 차이는 전이 효과성(Transfer Effectiveness)을 감소시킬 수 있다. 따라서 적절한 미세 조정 전략(Fine-Tuning Strategy)과 독립적인 대상 도메인 검증(Independent Target-Domain Validation)이 필요하다.

강건성(Robustness)과 일반화(Generalization)는 밀접하게 관련되어 있지만 서로 구별되는 특성이다. 일반화는 이전에 관측되지 않은 데이터에 대한 예측 성능을 다루는 반면, 강건성은 교란(Perturbation), 외란(Disturbance), 환경 변화(Environmental Change)하에서 허용 가능한 성능(Acceptable Performance)을 유지할 수 있는 능력을 나타낸다. 모델은 일반적인 샘플링 조건(Sampling Condition)에서는 효과적으로 일반화하면서도 센서 잡음(Sensor Noise), 이미지 손상(Image Corruption), 적대적 교란(Adversarial Perturbation)에 대해서는 민감하게 반응할 수 있다.

예측 보정(Prediction Calibration)은 일반화 품질(Generalization Quality)에 대한 추가적인 관점을 제공한다. 잘 보정된 신경망(Well-Calibrated Neural Network)은 관측된 예측 정확도(Observed Prediction Accuracy)에 대응하는 확신도 추정값(Confidence Estimate)을 생성한다. 신뢰할 수 있는 보정(Reliable Calibration)은 예측 결과가 불확실성(Uncertainty)하에서 운영 의사결정(Operational Decision-Making)을 지원하는 경우 특히 중요하다. 분류 정확도(Classification Accuracy)만으로는 서로 다른 샘플과 운영 조건 전반에서 확신도 추정값이 신뢰성을 유지하는지를 판단할 수 없다.

독립적인 검증 및 테스트(Independent Validation and Testing)는 일반화 성능에 대한 신뢰할 수 있는 추정값(Credible Estimate)을 획득하는 데 필수적이다. 검증 데이터셋(Validation Dataset)은 하이퍼파라미터 선택, 정규화 조정(Regularization Adjustment), 체크포인트 선택(Checkpoint Selection)을 지원하는 반면, 테스트 데이터셋은 최종 성능 평가(Final Performance Assessment)를 제공한다. 테스트 결과를 반복적으로 사용하여 모델 개발(Model Development)을 유도하면 선택 편향(Selection Bias)이 도입되고 평가 과정(Evaluation Process)의 독립성(Independence)이 저해된다.

데이터셋 분할(Dataset Partitioning)은 관측값 사이의 관계와 의도된 배포 환경(Intended Deployment Environment)을 반영해야 한다. 데이터셋에 시간적으로 상관된 측정값(Temporally Correlated Measurement), 반복 관측값(Repeated Observation), 동일한 물리적 객체(Identical Physical Object)에서 생성된 샘플이 포함되어 있는 경우 무작위 샘플 분할(Random Sample Splitting)은 적절하지 않을 수 있다. 그룹 기반 분할(Group-Based Splitting), 시간 기반 분할(Time-Based Splitting), 위치 기반 분할(Location-Based Splitting) 전략은 실제 운영 조건(Operational Condition)에서의 일반화에 대해 더욱 현실적인 평가를 제공할 수 있다.

학습 곡선 분석(Learning Curve Analysis)은 일반화의 한계(Generalization Limitation)가 불충분한 데이터(Insufficient Data), 부적절한 모델 용량(Inadequate Model Capacity), 과도한 적합(Excessive Fitting) 중 어떤 요인에서 발생하는지를 판단하는 데 도움이 된다. 서로 다른 데이터셋 크기와 최적화 단계(Optimization Stage)에 걸쳐 학습 성능과 검증 성능(Validation Performance)을 비교하면 적절한 개선 조치(Corrective Measure)를 선택하기 위한 근거를 확보할 수 있다. 이러한 분석은 학습 성능과 검증 성능 사이의 차이뿐만 아니라 절대적인 예측 오차(Absolute Prediction Error)도 고려해야 한다.

반복 실험(Repeated Experiment)과 절제 연구(Ablation Study)는 일반화에 영향을 미치는 요소를 평가하기 위한 체계적인 방법(Systematic Method)을 제공한다. 서로 다른 무작위 시드(Random Seed), 정규화 강도, 아키텍처 구성(Architectural Configuration), 데이터셋 구성(Dataset Composition)을 사용하여 모델을 학습하면 성능 변동성(Performance Variability)을 파악할 수 있다. 통제된 비교(Controlled Comparison)는 실질적인 성능 향상(Genuine Improvement)을 무작위 실험 변동(Random Experimental Fluctuation)과 구별하는 데 도움이 되며, 재현 가능한 모델 개발(Reproducible Model Development)을 지원한다.

산업용 딥러닝 응용(Industrial Deep Learning Application)에서 일반화는 실험실 벤치마크(Laboratory Benchmark)에만 의존하는 것이 아니라 대표성 있는 운영 조건(Representative Operational Condition)을 기준으로 평가되어야 한다. 시각 검사 시스템(Visual Inspection System)은 조명(Lighting), 제품 방향(Product Orientation), 제조 공차(Manufacturing Tolerance)의 변화를 수용할 수 있어야 한다. 로봇 인식 시스템(Robotic Perception System)은 환경 변화, 센서 외란(Sensor Disturbance), 이전에 관측되지 않은 객체 구성(Unseen Object Configuration) 전반에서 신뢰할 수 있는 성능을 유지해야 한다.

운영 데이터 분포(Operational Data Distribution)는 시간에 따라 변화할 수 있으므로 모델 배포(Model Deployment) 이후에도 일반화 성능을 지속적으로 모니터링해야 한다. 지속적인 성능 모니터링(Continuous Performance Monitoring), 드리프트 감지(Drift Detection), 주기적 검증(Periodic Validation), 통제된 모델 갱신(Controlled Model Update)은 새롭게 발생하는 한계를 식별하는 데 도움이 된다. 새로운 조건에 대한 적응이 이전에 획득한 능력(Previously Acquired Capability)을 불필요하게 저하시키지 않도록 재학습(Retraining)은 대표성 있는 관측값과 독립적인 평가를 기반으로 수행되어야 한다.

궁극적으로 딥러닝에서의 일반화(Generalization in Deep Learning)는 데이터 품질(Data Quality), 아키텍처 용량(Architectural Capacity), 귀납적 편향(Inductive Bias), 최적화 동역학(Optimization Dynamics), 정규화 전략(Regularization Strategy) 사이의 상호작용(Interaction)으로부터 발생한다. 어떠한 개별 기법도 모든 환경에서 신뢰할 수 있는 성능을 보장하지는 않는다. 효과적인 신경망 개발(Neural Network Development)은 체계적인 실험(Systematic Experimentation), 대표성 있는 평가(Representative Evaluation), 적절한 복잡도 제어(Complexity Control), 실제 배포 조건(Real-World Deployment Condition)에 대한 지속적인 고려를 요구한다.
