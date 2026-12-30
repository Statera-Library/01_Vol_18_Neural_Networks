**Volume 18. Neural Networks**

# 08. Normalization

## 08.00 Why Normalization is Needed

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

정규화(Normalization)는 데이터(Data)와 중간 표현(Intermediate Representation)의 수치적 규모(Numerical Scale) 및 통계적 특성(Statistical Properties)을 제어함으로써 학습 과정의 안정성(Stability), 효율성(Efficiency), 신뢰성(Reliability)을 향상시키는 신경망 설계(Neural Network Design)의 핵심 기법이다. 신경망이 더욱 깊고 복잡해질수록 효과적인 정보 전파(Information Propagation), 기울기 계산(Gradient Computation), 매개변수 최적화(Parameter Optimization)를 위해 적절한 활성화 분포(Activation Distribution)를 유지하는 것이 중요해진다.

신경망(Neural Network)은 여러 계산 계층(Computational Layer)에 걸쳐 입력 데이터(Input Data)를 연속적으로 변환하면서 학습한다. 각 계층은 가중 결합(Weighted Combination), 편향 조정(Bias Adjustment), 비선형 활성화 함수(Nonlinear Activation Function)를 적용하여 새로운 표현(Representation)을 생성한다. 적절한 정규화가 이루어지지 않으면 이러한 표현의 수치적 크기가 점진적으로 증가하거나 감소하여 학습 과정을 방해하는 불리한 계산 조건(Computational Condition)이 형성될 수 있다.

정규화가 필요한 주요 이유 중 하나는 입력 특징(Input Feature) 간의 수치적 규모 차이이다. 실제 데이터셋(Real-world Dataset)에는 서로 다른 단위와 범위로 측정된 변수(Variable)가 포함되는 경우가 많다. 예를 들어 산업 모니터링 시스템(Industrial Monitoring System)은 온도(Temperature), 압력(Pressure), 회전 속도(Rotational Speed), 진동 진폭(Vibration Amplitude), 전류(Electrical Current)를 동시에 처리할 수 있다. 이러한 변수들은 유사한 예측 중요도(Predictive Importance)를 가지더라도 수치적 크기에서는 상당한 차이를 나타낼 수 있다.

입력 특징의 수치적 규모가 크게 다르면 기울기 기반 최적화(Gradient-based Optimization)의 효율성이 저하될 수 있다. 크기가 큰 특징은 불균형적으로 큰 기울기(Gradient)를 생성할 수 있는 반면, 크기가 작은 특징은 상대적으로 약한 매개변수 갱신(Parameter Update)에 기여할 수 있다. 결과적으로 최적화 알고리즘(Optimizer)은 서로 다른 특징 차원(Feature Dimension)에서 적절한 매개변수 값을 찾기 위해 더 작은 학습률(Learning Rate)과 추가적인 학습 반복(Training Iteration)을 필요로 할 수 있다.

입력 표준화(Input Standardization)는 평균(Mean)과 표준편차(Standard Deviation) 같은 통계적 특성을 활용하여 수치적 특징을 변환함으로써 이러한 문제를 해결한다. 일반적으로 사용되는 방법은 각 특징에서 평균을 빼고 그 결과를 표준편차로 나누는 것이다. 이러한 변환은 학습 데이터셋(Training Dataset)에서 평균이 약 0이고 분산(Variance)이 1인 특징을 생성하여 최적화 과정에서 보다 비교 가능한 수치적 조건(Numerical Condition)을 형성한다.

정규화는 최적화 문제(Optimization Problem)의 조건화(Conditioning)도 개선한다. 특징의 규모가 크게 다르면 손실 지형(Loss Landscape)은 특정 방향에서는 급격한 곡률(Curvature)을 나타내고 다른 방향에서는 상대적으로 평탄한 길쭉한 영역을 형성할 수 있다. 기울기 하강법(Gradient Descent)은 가파른 방향에서 진동(Oscillation)하면서 평탄한 방향에서는 느리게 진행될 수 있다. 적절한 정규화는 규모와 관련된 불균형을 줄이고 더욱 효율적인 수렴(Convergence)을 지원한다.

정규화의 중요성은 입력 전처리(Input Preprocessing)에만 국한되지 않는다. 심층 신경망(Deep Neural Network)에서는 학습 과정에서 모델 매개변수(Model Parameter)가 갱신됨에 따라 중간 활성화 분포(Intermediate Activation Distribution)가 변화한다. 각 계층은 이전 계층에서 생성된 표현을 입력으로 받으며, 앞선 계층의 매개변수 변화는 후속 계층 입력의 통계적 특성을 변화시킬 수 있다. 이러한 상호작용(Interaction)은 심층 아키텍처(Deep Architecture)의 최적화 과정에 추가적인 복잡성을 발생시킨다.

내부 공변량 변화(Internal Covariate Shift)라는 개념은 학습 과정에서 발생하는 중간 활성화 분포의 변화를 설명하기 위해 처음 도입되었다. 정규화는 이러한 변화와 관련된 학습의 어려움을 감소시키는 메커니즘(Mechanism)으로 제안되었다. 그러나 후속 연구에서는 정규화의 이점이 활성화 분포의 안정화뿐만 아니라 최적화 기하 구조(Optimization Geometry), 매개변수화(Parameterization), 기울기 동작 특성(Gradient Behavior)의 개선에서도 발생한다는 사실을 보여준다.

정규화가 필요한 또 다른 중요한 이유는 불리한 활성화 포화(Activation Saturation)를 방지하기 위해서이다. 시그모이드(Sigmoid)와 쌍곡탄젠트(Hyperbolic Tangent) 같은 비선형 활성화 함수는 미분값(Derivative)이 매우 작아지는 영역을 가진다. 입력값이 이러한 포화 영역(Saturation Region)에 반복적으로 진입하면 역전파(Backpropagation) 과정에서 기울기 신호(Gradient Signal)가 크게 약화될 수 있다. 활성화 크기(Activation Magnitude)를 제어하면 이러한 함수가 더욱 유리한 조건에서 동작하도록 지원할 수 있다.

정류 선형 유닛(Rectified Linear Unit, ReLU)과 그 변형 함수(Variant)는 특정 포화 관련 문제를 감소시키지만 수치적 안정성(Numerical Stability)의 필요성을 완전히 제거하지는 않는다. 큰 양의 활성화값(Positive Activation)은 연속적인 계층을 통과하면서 과도한 크기로 전파될 수 있으며, 불리한 활성화 분포는 일부 뉴런(Neuron)을 비활성 상태로 만들 수 있다. 정규화는 적절한 초기화(Initialization) 및 아키텍처 설계(Architectural Design)와 결합하여 이러한 문제를 완화할 수 있다.

기울기 전파(Gradient Propagation)는 심층 신경망 학습에서 고려해야 할 또 다른 핵심 요소이다. 역전파 과정에서 기울기는 연쇄 법칙(Chain Rule)을 반복적으로 적용하여 계산된다. 연속적인 변환이 기울기의 크기를 지속적으로 증폭하거나 감쇠시키면 기울기 폭발(Exploding Gradient) 또는 기울기 소실(Vanishing Gradient)이 발생할 수 있다. 정규화는 기울기 동작 특성을 개선할 수 있지만 모든 아키텍처에서 안정적인 기울기 전파를 독립적으로 보장하지는 않는다.

따라서 가중치 초기화(Weight Initialization)와 정규화는 상호 보완적인 기능(Complementary Function)을 수행한다. 초기화는 학습이 시작되기 전에 유리한 통계적 조건(Statistical Condition)을 형성하는 반면, 정규화는 모델 매개변수가 변화하는 과정에서 선택된 표현을 조절하도록 지원한다. 자비에 초기화(Xavier Initialization)와 허 초기화(He Initialization) 같은 기법은 적절한 초기 조건(Initial Condition)을 제공하며, 정규화는 최적화 과정 전반에서 관리 가능한 활성화 규모를 지속적으로 유지하도록 지원한다.

대부분의 활성화 정규화(Activation Normalization) 방법은 통계적 변환(Statistical Transformation)과 선택적으로 적용되는 학습 가능한 매개변수(Learnable Parameter)를 함께 사용한다. 활성화 크기를 조정한 이후 신경망은 학습 가능한 크기 조정 계수(Trainable Scaling Factor)와 편향 항(Bias Term)을 적용할 수 있다. 이러한 매개변수는 모델이 표준화된 분포에 영구적으로 제한되지 않고 유용한 표현 규모(Representation Scale)와 오프셋(Offset)을 복원할 수 있도록 한다. 따라서 정규화는 상당한 표현 유연성(Representational Flexibility)을 유지하면서 학습 가능성(Trainability)을 향상시킬 수 있다.

배치 정규화(Batch Normalization)는 미니배치(Mini-batch)에서 계산된 통계량(Statistics)을 활용하여 활성화값을 정규화하는 널리 사용되는 기법이며, 합성곱 아키텍처(Convolutional Architecture)에서는 일반적으로 공간 차원(Spatial Dimension)도 함께 고려한다. 배치 정규화는 학습 과정에서 활성화 분포를 조절함으로써 더 큰 학습률과 빠른 수렴을 지원하는 경우가 많다. 그러나 그 효과는 추정된 통계량의 신뢰성과 학습 배치(Training Batch)의 특성에 따라 달라진다.

배치 정규화가 미니배치 통계량(Mini-batch Statistics)에 의존한다는 특성은 실용적인 제약(Practical Limitation)을 발생시킨다. 배치 크기(Batch Size)가 극단적으로 작거나 학습 샘플(Training Sample) 간의 상관관계(Correlation)가 강하면 통계적 추정값(Statistical Estimate)의 신뢰성이 저하될 수 있다. 또한 학습 시점의 배치 통계량(Batch Statistics)과 추론 시점의 누적 통계량(Running Statistics) 간의 차이는 예측 품질(Prediction Quality)에 영향을 줄 수 있다. 이러한 제약은 배치 구성(Batch Composition)에 독립적으로 동작하는 정규화 방법의 필요성을 제기한다.

계층 정규화(Layer Normalization)는 개별 샘플 내부의 지정된 특징 차원(Feature Dimension)에 걸쳐 정규화 통계량을 계산함으로써 이러한 제약 중 일부를 해결한다. 배치 정규화와 달리 계층 정규화의 동작에는 동일한 미니배치에 포함된 다른 샘플의 통계적 정보가 필요하지 않다. 이러한 특성으로 인해 계층 정규화는 시퀀스 모델링(Sequence Modeling), 순환 아키텍처(Recurrent Architecture), 트랜스포머 기반 신경망(Transformer-based Neural Network)에 특히 적합하다.

인스턴스 정규화(Instance Normalization)와 그룹 정규화(Group Normalization)는 활성화 분포를 제어하기 위한 대안적인 전략(Alternative Strategy)을 제공한다. 인스턴스 정규화는 일반적으로 각 샘플 내부에서 개별 특징 채널(Feature Channel)을 공간 차원에 걸쳐 정규화한다. 반면 그룹 정규화는 채널을 여러 그룹(Group)으로 분할하고 각 그룹 내부에서 통계량을 계산한다. 이러한 접근 방식은 통계적 안정성(Statistical Stability), 표현 보존(Representation Preservation), 배치 크기에 대한 독립성(Independence from Batch Size) 사이에서 서로 다른 균형을 제공한다.

제곱평균제곱근 정규화(Root Mean Square Normalization, RMSNorm)는 평균을 명시적으로 빼지 않고 표현의 제곱평균제곱근 크기(Root Mean Square Magnitude)에 따라 표현의 규모를 재조정함으로써 정규화 과정을 단순화한다. 이러한 접근 방식은 활성화 규모에 대한 제어를 유지하면서 특정 계산 연산(Computational Operation)을 감소시킨다. RMSNorm은 대규모 언어 모델(Large Language Model, LLM)과 높은 계산량을 요구하는 기타 트랜스포머 아키텍처(Transformer Architecture)에서 특히 중요한 정규화 기법으로 활용되고 있다.

정규화(Normalization)와 규제(Regularization)는 실제 효과가 일부 중첩될 수 있지만 서로 구분되어야 한다. 규제는 주로 과도한 모델 복잡성(Model Complexity)이나 특정 학습 패턴(Training Pattern)에 대한 의존성을 억제함으로써 일반화(Generalization) 성능을 향상시키는 것을 목적으로 한다. 반면 정규화는 주로 수치적 조건화(Numerical Conditioning)와 최적화 안정성(Optimization Stability)을 개선하는 데 목적이 있다. 다만 배치 정규화에서 발생하는 통계적 변동(Statistical Fluctuation)은 추가적인 규제 유사 효과(Regularization-like Effect)를 제공할 수 있다.

정규화와 학습률 선택(Learning Rate Selection) 사이의 관계도 중요하다. 활성화 크기가 적절하게 제어되지 않는 신경망은 상대적으로 큰 학습률을 적용할 때 불안정해질 수 있다. 적절한 정규화는 더 큰 매개변수 갱신에 대한 허용 범위(Tolerance)를 확대하여 최적화 지형(Optimization Landscape)을 더욱 효율적으로 탐색할 수 있도록 지원하는 경우가 많다. 그러나 학습률은 여전히 아키텍처, 최적화 알고리즘, 학습 조건(Training Condition)에 따라 적절하게 선택되어야 한다.

정규화 요구사항(Normalization Requirement)은 신경망 아키텍처에 따라 달라진다. 합성곱 신경망(Convolutional Neural Network, CNN)은 공간적 특징 표현(Spatial Feature Representation)을 조절하기 위해 배치 정규화 또는 그룹 정규화를 자주 사용한다. 순환 신경망(Recurrent Neural Network, RNN)은 순차적 처리 단계(Sequential Processing Step)에 걸쳐 일관성을 유지하는 정규화 방법으로부터 이점을 얻는 경우가 많다. 트랜스포머 아키텍처는 반복적인 어텐션(Attention) 및 순방향 신경망 변환(Feedforward Transformation)을 안정화하기 위해 일반적으로 계층 정규화 또는 RMSNorm을 사용한다.

정규화는 모델 평가(Model Evaluation)와 배포(Deployment) 과정에서도 동일하게 중요하다. 입력 표준화에 사용되는 통계적 매개변수(Statistical Parameter)는 반드시 학습 데이터(Training Data)만을 사용하여 계산해야 하며, 검증(Validation), 테스트(Test), 운영 환경 추론(Production Inference) 과정에서 일관되게 적용되어야 한다. 평가 데이터셋(Evaluation Dataset)에서 이러한 매개변수를 독립적으로 다시 계산하면 데이터 누출(Data Leakage)이나 일관되지 않은 변환(Inconsistent Transformation)이 발생하여 보고된 성능의 신뢰성을 저하시킬 수 있다.

정규화는 다양한 장점을 제공하지만 무분별하게 적용되어서는 안 된다. 특정 응용 분야(Application Domain)는 절대적인 신호 크기(Absolute Signal Magnitude), 강도 변화(Intensity Variation), 물리적으로 의미 있는 측정 규모(Physically Meaningful Measurement Scale)에 의존한다. 이러한 경우 부적절한 정규화는 중요한 예측 정보(Predictive Information)를 제거할 수 있다. 엔지니어는 어떤 차원을 정규화해야 하는지, 어떤 통계적 특성을 보존해야 하는지, 그리고 정규화가 의도된 학습 목표(Learning Objective)에 적합한지를 판단해야 한다.

궁극적으로 정규화는 신경망 학습과 추론(Inference) 과정 전반에 걸쳐 유리한 계산 조건을 형성하기 위한 체계적인 메커니즘(Systematic Mechanism)을 제공한다. 정규화의 주요 이점에는 개선된 수치적 조건화, 관리 가능한 활성화 크기, 향상된 기울기 동작 특성, 잠재적으로 더욱 빠른 수렴 등이 포함된다. 적절한 정규화 전략(Normalization Strategy)을 선택하기 위해서는 신경망 아키텍처, 데이터 특성(Data Characteristics), 최적화 방법(Optimization Method), 운영 제약조건(Operational Constraint)에 대한 종합적인 이해가 필요하다.

## 08.01 Input Standardization [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

입력 표준화(Input Standardization)는 수치적 입력 특징(Numerical Input Feature)을 신경망(Neural Network)에 공급하기 전에 통계적으로 비교 가능한 규모(Scale)로 변환하는 전처리 기법(Preprocessing Technique)이다. 주요 목적은 특징 간의 수치적 크기 차이를 줄이고, 최적화 효율성(Optimization Efficiency)을 향상시키며, 안정적인 기울기 전파(Gradient Propagation)를 지원함으로써 학습에 유리한 수치적 조건(Numerical Condition)을 형성하는 것이다. 특히 데이터셋(Dataset)에 이질적인 수치 변수(Heterogeneous Numerical Variable)가 포함된 경우 중요하다.

실제 데이터셋(Real-world Dataset)에는 서로 다른 물리적 단위(Physical Unit), 수치적 범위(Numerical Range), 통계적 분포(Statistical Distribution)를 가진 특징이 포함되는 경우가 많다. 예를 들어 산업 모니터링 데이터셋(Industrial Monitoring Dataset)은 온도(Temperature), 압력(Pressure), 회전 속도(Rotational Speed), 진동 진폭(Vibration Amplitude), 전류(Electrical Current)를 포함할 수 있다. 이러한 측정값은 동일한 운영 시스템(Operational System)을 설명하지만 수치적 크기가 수십 배에서 수천 배 이상 차이 날 수 있으며, 이는 신경망 학습에 불리한 조건을 형성한다.

표준화되지 않은 특징(Unstandardized Feature)이 신경망에 공급되면 수치적 크기가 큰 변수는 가중 합산(Weighted Summation)과 기울기 계산(Gradient Computation)에 불균형적으로 큰 영향을 미칠 수 있다. 반대로 크기가 작은 특징은 상대적으로 약한 매개변수 갱신(Parameter Update)을 발생시킬 수 있다. 이러한 차이는 개별 특징의 실제 예측 중요도(Predictive Importance)를 반드시 반영하는 것이 아니라 측정 규모(Measurement Scale)의 차이에서 발생한다.

가장 널리 사용되는 입력 표준화 방법은 Z-점수 표준화(Z-score Standardization)이며, 각 수치적 특징에서 평균(Mean)을 빼고 그 결과를 표준편차(Standard Deviation)로 나누어 변환한다. 입력값 x에 대한 표준화된 값(Standardized Value)은 z = (x − μ) / σ로 표현되며, 여기서 μ는 특징의 평균(Feature Mean), σ는 특징의 표준편차(Feature Standard Deviation)를 나타낸다. 이러한 변환은 평균이 0이고 분산(Variance)이 1인 학습 특징 분포(Training Feature Distribution)를 생성한다.

일반적으로 중심화(Centering)라고 불리는 평균 차감(Mean Subtraction)은 특징의 분포를 0 중심 표현(Zero-centered Representation)으로 이동시킨다. 중심화는 신경망의 가중치(Weight)와 편향(Bias)이 별도로 처리해야 하는 체계적인 수치적 오프셋(Systematic Numerical Offset)을 감소시킨다. 또한 0 중심 입력(Zero-centered Input)은 동작 범위의 중심 부근에서 가장 큰 미분값(Derivative)을 나타내는 쌍곡탄젠트(Hyperbolic Tangent)와 같은 활성화 함수(Activation Function)에 더욱 유리한 조건을 형성할 수 있다.

표준편차로 나누는 과정은 분산 스케일링(Variance Scaling)을 수행하여 서로 다른 초기 크기를 가진 특징들이 비교 가능한 통계적 산포(Statistical Dispersion)를 나타내도록 한다. 수치적 변동(Numerical Variation)이 큰 특징은 압축(Compression)되고 상대적으로 변동이 작은 특징은 확장(Expansion)된다. 이러한 연산은 임의의 측정 단위(Measurement Unit)가 최적화 과정을 지배하는 현상을 방지하는 데 도움이 되지만 모든 특징이 예측에 동일하게 기여한다는 것을 보장하지는 않는다.

입력 표준화는 기울기 기반 최적화 문제(Gradient-based Optimization Problem)의 조건화(Conditioning)를 개선한다. 특징의 규모가 크게 다르면 손실 지형(Loss Landscape)은 특정 매개변수 방향(Parameter Direction)에서는 가파른 곡률(Steep Curvature)을 나타내고 다른 방향에서는 상대적으로 평탄한 곡률(Flat Curvature)을 나타낼 수 있다. 결과적으로 기울기 하강법(Gradient Descent)은 가파른 영역에서 진동(Oscillation)하면서 평탄한 방향에서는 느리게 진행될 수 있다. 표준화는 이러한 규모 관련 불균형(Scale-related Disparity)을 감소시키고 수렴 효율성(Convergence Efficiency)을 향상시킬 수 있다.

입력 표준화와 학습률 선택(Learning Rate Selection) 사이의 관계는 특히 중요하다. 적절하게 스케일링되지 않은 입력(Poorly Scaled Input)으로 학습하는 신경망은 불안정한 매개변수 갱신(Unstable Parameter Update)을 방지하기 위해 극도로 작은 학습률(Learning Rate)을 필요로 할 수 있다. 표준화된 입력(Standardized Input)은 기울기 크기(Gradient Magnitude)의 불균형을 감소시켜 보다 실용적인 학습률 설정(Learning Rate Configuration)을 가능하게 하는 경우가 많다. 그러나 최적의 학습률은 여전히 아키텍처(Architecture), 최적화 알고리즘(Optimizer), 학습 목표(Training Objective)에 따라 달라진다.

입력 표준화는 자비에 초기화(Xavier Initialization)와 허 초기화(He Initialization) 같은 가중치 초기화 기법(Weight Initialization Technique)과도 상호 보완적인 역할을 수행한다. 이러한 방법은 신경망 계층(Neural Network Layer)을 통한 수치적 신호(Numerical Signal)의 전파에 관한 가정을 기반으로 초기 가중치 분포(Initial Weight Distribution)를 설정한다. 입력 특징의 크기가 적절하게 제어되지 않으면 이러한 가정의 효과가 감소할 수 있다. 표준화된 입력은 활성화 전파(Activation Propagation)와 기울기 전파를 위한 보다 예측 가능한 초기 조건(Initial Condition)을 제공한다.

표준화(Standardization)는 때때로 정규화(Normalization)와 혼용되지만, 많은 전처리 환경에서 이러한 용어는 서로 다른 변환(Transformation)을 의미한다. 표준화는 일반적으로 특징을 중심화하고 통계적 산포에 따라 크기를 조정하는 것을 의미한다. 반면 최소-최대 정규화(Min-Max Normalization)는 수치적 값을 0에서 1과 같은 사전에 정의된 범위(Predefined Range)로 변환한다. 최소-최대 정규화와 달리 Z-점수 표준화는 고정된 상한(Upper Bound)이나 하한(Lower Bound)을 설정하지 않는다.

최소-최대 정규화는 입력 변수가 제한된 수치적 구간(Bounded Numerical Interval) 내에 유지되어야 하는 경우 유용할 수 있다. 그러나 최솟값(Minimum Value)과 최댓값(Maximum Value)에 의존하기 때문에 극단적인 관측값(Extreme Observation)에 민감하다. 단 하나의 비정상적으로 큰 측정값도 나머지 값을 좁은 구간(Narrow Interval)으로 압축할 수 있다. Z-점수 표준화 역시 이상치(Outlier)에 민감하지만 관측된 극단값(Observed Extreme Value)에만 의존하지 않고 전체 분포 수준의 통계량(Distribution-level Statistics)을 활용한다.

강건 스케일링(Robust Scaling)은 수치적 특징에 상당한 이상치 또는 두꺼운 꼬리 분포(Heavy-tailed Distribution)가 포함된 경우 대안적인 방법을 제공한다. 강건 스케일링은 평균과 표준편차를 사용하는 대신 일반적으로 중앙값(Median)을 빼고 그 결과를 사분위 범위(Interquartile Range, IQR)로 나눈다. 이러한 통계량은 극단적인 관측값에 상대적으로 덜 민감하기 때문에 비정상적인 값이 변환 과정을 지배하지 않으면서 일반적인 샘플 간의 의미 있는 차이를 보존할 수 있다.

입력 표준화가 임의의 특징 분포(Feature Distribution)를 반드시 가우시안 분포(Gaussian Distribution)로 변환하는 것은 아니다. 표준화된 특징은 일반적인 조건에서 평균이 0이고 분산이 1이지만, 왜도(Skewness), 다봉성(Multimodality), 두꺼운 꼬리(Heavy Tail)를 포함한 원래의 분포 특성(Distributional Characteristic)은 일반적으로 유지된다. 비대칭성이 매우 높은 분포(Highly Asymmetric Distribution)가 최적화 과정에서 어려움을 발생시키는 경우 로그 스케일링(Logarithmic Scaling)과 같은 추가적인 변환(Additional Transformation)이 적합할 수 있다.

표준화 통계량(Standardization Statistics)은 반드시 학습 데이터셋(Training Dataset)만을 사용하여 계산해야 한다. 계산된 평균과 표준편차는 이후 검증 데이터(Validation Data), 테스트 데이터(Test Data), 운영 환경 입력(Production Input)을 변환하는 데 재사용되어야 한다. 데이터 분할(Data Splitting) 이전에 전체 데이터셋에서 이러한 통계량을 계산하면 평가 샘플(Evaluation Sample)의 정보가 전처리 파이프라인(Preprocessing Pipeline)에 유입되며, 이는 데이터 누출(Data Leakage)의 한 형태에 해당한다.

교차 검증(Cross-validation) 과정에서는 각 학습 폴드(Training Fold) 내부에서 표준화를 독립적으로 적합(Fitting)해야 한다. 해당 검증 폴드(Validation Fold)는 그 폴드의 학습 분할(Training Partition)에서 얻은 통계량만을 사용하여 변환해야 한다. 이러한 절차는 평가 데이터(Evaluation Data)의 독립성(Independence)을 유지하고 실제 배포(Deployment) 과정에서는 이용할 수 없는 정보가 전처리 과정에 유입되는 것을 방지한다. 자동화된 전처리 파이프라인(Automated Preprocessing Pipeline)은 이러한 분리를 일관되게 유지하도록 지원할 수 있다.

상수 특징(Constant Feature)과 거의 일정한 특징(Nearly Constant Feature)은 표준편차가 0이거나 극도로 작을 수 있기 때문에 특별한 고려가 필요하다. 이러한 값으로 나누면 정의되지 않은 결과(Undefined Result)가 발생하거나 중요하지 않은 수치적 변동(Numerical Fluctuation)이 과도하게 증폭될 수 있다. 실제 구현(Practical Implementation)에서는 일반적으로 상수 특징에 안전한 스케일링 계수(Safe Scaling Factor)를 할당하거나, 정보가 부족한 변수(Uninformative Variable)를 제거하거나, 나눗셈 관련 계산 오류(Computational Error)를 방지하기 위해 작은 수치적 안정성 상수(Numerical Stability Constant)를 도입한다.

표 형식 데이터 기반 신경망 응용(Tabular Neural Network Application)에서는 일반적으로 각 연속형 수치 특징(Continuous Numerical Feature)에 대해 독립적으로 표준화를 수행한다. 원-핫 인코딩(One-hot Encoding)이나 학습된 임베딩(Learned Embedding)으로 표현되는 범주형 변수(Categorical Variable)는 일반적으로 서로 다른 전처리 전략(Preprocessing Strategy)을 필요로 한다. 이질적인 특징 유형(Heterogeneous Feature Type)에 무분별하게 표준화를 적용하면 의미 있는 표현(Meaningful Representation)이 왜곡될 수 있다. 따라서 특징별 전처리(Feature-specific Preprocessing)는 각 변수의 통계적 특성(Statistical Characteristic)과 의미적 특성(Semantic Characteristic)을 반영해야 한다.

컴퓨터 비전 응용(Computer Vision Application)에서는 일반적으로 학습 이미지(Training Image)에서 계산되거나 사전 학습 모델(Pretrained Model)에 의해 지정된 채널별 통계량(Channel-wise Statistics)을 사용하여 입력 표준화를 수행한다. 적색(Red), 녹색(Green), 청색(Blue) 채널은 일관된 수치적 조건을 형성하기 위해 독립적으로 중심화 및 스케일링될 수 있다. 전이 학습(Transfer Learning)을 사용하는 경우 사전 학습된 아키텍처(Pretrained Architecture)와 관련된 전처리 규약(Preprocessing Convention)을 유지하는 것이 학습된 특징 표현(Learned Feature Representation)을 보존하는 데 특히 중요하다.

시계열 모델링(Time-series Modeling)은 특징 분포가 시간에 따라 변화할 수 있기 때문에 추가적인 고려사항(Additional Consideration)을 발생시킨다. 표준화 통계량은 미래 관측값(Future Observation)을 포함하지 않고 과거 학습 관측값(Historical Training Observation)으로부터 추정해야 한다. 예측 응용(Forecasting Application)에서 미래 정보를 사용하여 정규화 매개변수(Normalization Parameter)를 계산하면 시간적 데이터 누출(Temporal Data Leakage)이 발생할 수 있다. 분포 변화(Distribution Change)가 크고 운영 규약(Operational Protocol)이 인과적 갱신(Causal Update)을 허용하는 경우 이동 표준화(Rolling Standardization) 또는 적응형 표준화(Adaptive Standardization)가 적합할 수 있다.

산업 인공지능 시스템(Industrial Artificial Intelligence System)은 표준화된 측정값(Standardized Measurement)의 물리적 의미(Physical Meaning)도 고려해야 한다. 센서 신호(Sensor Signal)는 설비 열화(Equipment Degradation), 환경 조건(Environmental Condition), 운영 안전 임계값(Operational Safety Threshold)과 관련된 절대적 크기(Absolute Magnitude)를 포함하는 경우가 많다. 모든 관측값 또는 측정 윈도우(Measurement Window)에 독립적인 표준화를 적용하면 이러한 의미 있는 차이가 의도치 않게 제거될 수 있다. 전처리 전략은 의도된 예측 목표(Prediction Objective)에 필요한 정보를 보존해야 한다.

입력 표준화는 전체 모델 생애주기(Model Lifecycle)에 걸쳐 일관되게 유지되어야 한다. 적합된 전처리 매개변수(Fitted Preprocessing Parameter)는 모델 가중치(Model Weight), 아키텍처 설정(Architecture Configuration), 특징 정의(Feature Definition)와 함께 저장되어야 한다. 운영 환경 추론(Production Inference) 과정에서 새롭게 유입되는 관측값은 학습 과정에서 사용된 것과 동일한 변환을 거쳐야 한다. 학습 전처리(Training Preprocessing)와 배포 전처리(Deployment Preprocessing) 사이의 차이는 신경망 자체가 정상적으로 동작하더라도 상당한 예측 오류(Prediction Error)를 발생시킬 수 있다.

현대 머신러닝 프레임워크(Modern Machine Learning Framework)는 입력 표준화를 구현하기 위한 다양한 메커니즘(Mechanism)을 제공한다. Scikit-learn은 StandardScaler와 RobustScaler 같은 전처리 추정기(Preprocessing Estimator)를 제공하며, NumPy는 직접적인 통계적 변환(Statistical Transformation)을 지원한다. PyTorch, TensorFlow, JAX는 데이터셋 파이프라인(Dataset Pipeline) 또는 모델 구성요소(Model Component)에 동등한 연산을 통합할 수 있다. 구현 방식(Implementation Method)과 관계없이 특징 차원(Feature Dimension), 통계적 매개변수(Statistical Parameter), 수치적 정밀도(Numerical Precision)를 일관되게 유지하는 것이 필수적이다.

입력 표준화는 배치 정규화(Batch Normalization)와 계층 정규화(Layer Normalization) 같은 활성화 정규화(Activation Normalization) 방법과도 구분되어야 한다. 입력 표준화는 주로 외부 데이터(External Data)가 신경망에 입력되기 전에 동작하는 반면, 활성화 정규화는 아키텍처 내부에서 생성되는 중간 표현(Intermediate Representation)을 조절한다. 이러한 기법들은 상호 보완적인 수치적 문제(Numerical Challenge)를 해결하며, 여러 계산 단계(Computational Stage)에 걸쳐 학습 안정성(Training Stability)을 향상시키기 위해 결합하여 사용할 수 있다.

입력 표준화의 효과는 표준화된 학습 설정(Standardized Training Configuration)과 표준화되지 않은 학습 설정(Unstandardized Training Configuration)을 비교하는 통제 실험(Controlled Experiment)을 통해 평가할 수 있다. 관련 평가 지표(Evaluation Indicator)에는 수렴 속도(Convergence Speed), 학습 손실 안정성(Training Loss Stability), 기울기 크기(Gradient Magnitude), 검증 성능(Validation Performance), 학습률 변화에 대한 민감도(Sensitivity to Learning Rate Changes)가 포함된다. 이러한 비교에서는 전처리의 영향을 분리하여 분석하기 위해 데이터셋 분할(Dataset Partition), 모델 아키텍처(Model Architecture), 초기화 전략(Initialization Strategy), 계산 자원 예산(Computational Budget)을 일관되게 유지해야 한다.

궁극적으로 입력 표준화는 임의적인 규모 차이(Arbitrary Scale Difference)를 감소시키고 최적화 조건(Optimization Condition)을 개선함으로써 신경망 학습을 위한 신뢰할 수 있는 수치적 기반(Numerical Foundation)을 형성한다. 성공적인 적용을 위해서는 적절한 통계적 추정(Statistical Estimation), 데이터 누출 방지(Data Leakage Prevention), 의미 있는 특징 정보(Meaningful Feature Information)의 보존, 학습과 추론(Inference) 사이의 일관성(Consistency)이 필요하다. 입력 표준화는 독립적인 전처리 연산(Preprocessing Operation)으로 취급되기보다는 전체 신경망 엔지니어링 작업 흐름(Neural Network Engineering Workflow)에 통합되어야 한다.

## 08.02 Batch Normalization [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

배치 정규화(Batch Normalization)는 중간 활성화값(Intermediate Activation)의 통계적 특성(Statistical Property)을 조절함으로써 신경망 학습(Neural Network Training)의 안정성(Stability)과 효율성(Efficiency)을 향상시키도록 설계된 정규화 기법(Normalization Technique)이다. 외부 데이터(External Data)가 신경망에 입력되기 전에 변환하는 입력 표준화(Input Standardization)와 달리, 배치 정규화는 계산 계층(Computational Layer) 내부에서 동작하며 학습 과정에서 모델 매개변수(Model Parameter)가 변화함에 따라 선택된 활성화 분포(Activation Distribution)를 동적으로 조정한다.

배치 정규화의 초기 도입 목적은 내부 공변량 변화(Internal Covariate Shift)를 해결하는 것이었다. 내부 공변량 변화는 앞선 신경망 매개변수가 갱신됨에 따라 중간 계층 입력(Intermediate Layer Input)의 분포가 변화하는 현상을 의미한다. 이러한 변화는 후속 계층(Subsequent Layer)이 지속적으로 변화하는 표현(Evolving Representation)에 적응해야 하기 때문에 최적화 난이도(Optimization Difficulty)를 증가시키는 것으로 가정되었다. 배치 정규화는 이러한 통계적 변화(Statistical Variation)와 관련된 어려움을 감소시키기 위해 도입되었다.

내부 공변량 변화는 배치 정규화의 역사적 배경(Historical Context)을 제공하지만, 배치 정규화의 효과를 분포 안정화(Distribution Stabilization)만으로 설명할 수는 없다. 후속 연구에서는 배치 정규화가 최적화 기하 구조(Optimization Geometry)를 개선하고, 매개변수 교란(Parameter Perturbation)에 대한 민감도(Sensitivity)를 감소시키며, 더욱 예측 가능한 기울기 동작 특성(Gradient Behavior)을 제공할 수 있음을 보여준다. 이러한 특성은 적절한 학습 조건(Training Condition)에서 신경망이 더욱 효율적으로 수렴(Convergence)할 수 있도록 지원한다.

배치 정규화의 기본 연산(Fundamental Operation)은 활성화값의 미니배치(Mini-batch)로부터 통계적 특성을 계산하는 과정으로 구성된다. 특정 특징 차원(Feature Dimension)에 대해 배치 평균(Batch Mean)은 샘플 전체의 활성화값을 평균하여 계산하며, 배치 분산(Batch Variance)은 해당 평균을 중심으로 활성화값이 분산된 정도를 측정한다. 이러한 통계량(Statistics)은 순전파(Forward Pass) 과정에서 해당 활성화값을 정규화하는 데 사용되는 임시 기준 분포(Temporary Reference Distribution)를 형성한다.

각 활성화값은 배치 평균을 빼고 그 결과를 배치 분산에 작은 양의 상수(Positive Constant)를 더한 값의 제곱근으로 나누어 정규화한다. 이러한 변환은 x̂ = (x − μB) / √(σB² + ε)로 표현할 수 있으며, 여기서 μB는 배치 평균, σB²는 배치 분산, ε는 수치적 안정성(Numerical Stability)을 제공하는 상수를 나타낸다. 결과적으로 정규화된 활성화값(Normalized Activation)은 정규화 대상 차원(Normalization Dimension) 내에서 평균이 0이고 분산이 약 1인 특성을 가진다.

배치 정규화는 이후 정규화된 활성화값에 학습 가능한 아핀 변환(Learnable Affine Transformation)을 적용한다. 출력값(Output Value)은 y = γx̂ + β로 표현되며, 여기서 γ는 학습 가능한 스케일링 매개변수(Trainable Scaling Parameter), β는 학습 가능한 이동 매개변수(Trainable Shifting Parameter)를 나타낸다. 이러한 매개변수는 신경망이 표준화된 분포(Standardized Distribution)에 영구적으로 제한되지 않고 적절한 활성화 크기(Activation Magnitude)와 오프셋(Offset)을 결정할 수 있도록 하여 표현 유연성(Representational Flexibility)을 보존한다.

수치적 안정성 상수(Numerical Stability Constant)인 엡실론(Epsilon)은 특징의 분산이 극도로 작아지는 경우 특히 중요하다. 이러한 상수가 없으면 0으로 나누기(Division by Zero)가 발생하거나 수치적 변동(Numerical Fluctuation)이 과도하게 증폭될 수 있다. 엡실론 값은 계산 정밀도(Computational Precision)와 활성화 특성(Activation Characteristic)을 고려하여 선택해야 한다. 현대 딥러닝 프레임워크(Deep Learning Framework)는 일반적으로 적절한 기본값(Default Value)을 제공하지만, 특수한 응용 분야(Specialized Application)에서는 조정이 필요할 수 있다.

배치 정규화는 학습(Training)과 추론(Inference) 과정에서 서로 다르게 동작한다. 학습 과정에서는 현재 미니배치로부터 정규화 통계량(Normalization Statistics)을 계산하여 변화하는 활성화 분포에 대응할 수 있도록 한다. 추론 과정에서는 일반적인 배치 정규화가 학습 모집단 평균(Training Population Mean)과 분산(Variance)에 대한 누적 추정값(Accumulated Estimate)을 사용함으로써 예측 결과(Prediction Result)가 임의의 추론 배치(Inference Batch) 구성에 의존하지 않도록 한다.

누적 통계량(Running Statistics)은 일반적으로 학습 과정에서 관측된 평균과 분산의 지수 이동 평균(Exponential Moving Average)을 사용하여 유지된다. 모멘텀 매개변수(Momentum Parameter)는 새롭게 관측된 통계량과 이전에 누적된 추정값의 상대적 영향력(Relative Influence)을 결정한다. 이러한 누적 통계량은 일반적으로 기울기 하강법(Gradient Descent)을 통해 최적화되는 매개변수가 아니라 학습 불가능한 모델 상태(Non-trainable Model State)로 관리된다. 모멘텀의 정의 방식(Momentum Convention)은 딥러닝 프레임워크에 따라 달라질 수 있다.

배치 정규화를 통과하는 역전파(Backward Pass)는 동일한 정규화 그룹(Normalization Group)에 포함된 샘플 간의 의존성(Dependency)을 발생시킨다. 각 샘플의 정규화된 출력값은 배치 평균과 분산에 의존하기 때문에 기울기 계산(Gradient Computation) 과정에서 다른 샘플의 기여도(Contribution)도 고려해야 한다. 자동 미분 프레임워크(Automatic Differentiation Framework)는 이러한 의존성을 체계적으로 처리하여 정규화 연산(Normalization Operation)과 학습 가능한 아핀 매개변수(Learnable Affine Parameter)가 종단 간 최적화(End-to-end Optimization)에 참여할 수 있도록 한다.

배치 정규화는 선형 변환(Linear Transformation)과 비선형 활성화 함수(Nonlinear Activation Function) 사이에 배치되는 경우가 많다. 일반적인 구성 순서(Conventional Sequence)는 완전 연결 계층(Fully Connected Layer) 또는 합성곱 계층(Convolutional Layer), 배치 정규화, 그리고 정류 선형 유닛(Rectified Linear Unit, ReLU)과 같은 활성화 함수로 이루어진다. 그러나 정규화 배치 위치(Normalization Placement)는 보편적인 필수 요구사항이 아니라 아키텍처 설계 결정(Architectural Decision)에 해당한다. 일부 잔차 아키텍처(Residual Architecture)는 정보 전파(Information Propagation)와 기울기 전파(Gradient Propagation)를 개선하기 위해 대안적인 배치 구조(Alternative Arrangement)를 사용한다.

완전 연결 신경망(Fully Connected Neural Network)에서 배치 정규화는 일반적으로 미니배치 전체에 걸쳐 각 특징 차원에 대한 통계량을 독립적으로 계산한다. 합성곱 신경망(Convolutional Neural Network, CNN)에서는 일반적으로 배치 차원(Batch Dimension)과 공간 차원(Spatial Dimension) 모두에 걸쳐 각 출력 채널(Output Channel)의 정규화 통계량을 독립적으로 계산한다. 이러한 채널별 접근 방식(Channel-wise Approach)은 학습된 합성곱 표현(Convolutional Representation)의 수치적 규모를 조절하면서 특징 맵(Feature Map)의 공간적 구조(Spatial Organization)를 보존한다.

배치 정규화의 실용적인 장점(Practical Advantage) 중 하나는 더 큰 학습률(Learning Rate)을 지원할 가능성이 있다는 것이다. 수치적 조건화(Numerical Conditioning)를 개선하고 특정 매개변수 변화(Parameter Change)에 대한 민감도를 감소시킴으로써 배치 정규화는 상당한 규모의 매개변수 갱신(Parameter Update)에 대한 최적화의 허용 범위(Tolerance)를 확대할 수 있다. 그러나 학습률 조정(Learning Rate Tuning), 적절한 가중치 초기화(Weight Initialization), 불안정한 기울기 동작(Unstable Gradient Behavior)을 방지하기 위한 기타 메커니즘(Mechanism)의 필요성을 제거하지는 않는다.

배치 정규화는 암묵적 규제 효과(Implicit Regularization Effect)를 발생시킬 수도 있다. 학습 과정에서 선택된 샘플에 따라 미니배치 통계량(Mini-batch Statistics)이 변화하기 때문에 정규화된 활성화값은 통계적 변동(Statistical Fluctuation)을 경험하며, 이는 학습 과정에 일정 수준의 확률적 특성(Stochasticity)을 도입한다. 이러한 동작은 일부 응용 분야에서 일반화(Generalization) 성능을 향상시킬 수 있지만, 가중치 감쇠(Weight Decay), 드롭아웃(Dropout), 데이터 증강(Data Augmentation)을 확실하게 대체할 수 있는 방법으로 간주해서는 안 된다.

배치 정규화의 효과는 부분적으로 미니배치 통계량의 신뢰성(Reliability)에 의존한다. 극도로 작은 배치(Small Batch)는 활성화 분포를 정확하게 추정하기에 충분한 관측값(Observation)을 제공하지 못할 수 있으며, 결과적으로 잡음이 많은 평균과 분산(Noisy Mean and Variance)이 생성될 수 있다. 이러한 제약은 고해상도 이미지 분할(High-resolution Image Segmentation), 3차원 인식(Three-dimensional Perception), 제한된 하드웨어 자원(Hardware Resource)을 활용한 대규모 신경망 학습(Large-scale Neural Network Training)과 같이 높은 메모리 사용량을 요구하는 응용 분야에서 특히 중요하다.

분산 학습(Distributed Training)은 개별 계산 장치(Computing Device)가 전체 미니배치(Global Mini-batch)의 서로 다른 부분집합(Subset)을 처리할 수 있기 때문에 추가적인 고려사항을 발생시킨다. 표준 배치 정규화(Standard Batch Normalization)는 일반적으로 각 장치에서 통계량을 독립적으로 계산하므로 유효 관측값 수(Effective Number of Observations)가 감소할 수 있다. 동기화 배치 정규화(Synchronized Batch Normalization)는 참여하는 장치 전체에서 통계량을 집계(Aggregation)함으로써 이러한 문제를 해결하지만, 필요한 통신(Communication)으로 인해 추가적인 계산 오버헤드(Computational Overhead)가 발생한다.

배치 정규화는 학습 분포(Training Distribution)와 배포 분포(Deployment Distribution) 사이의 관계에도 민감하다. 운영 환경 입력(Production Input)이 학습 데이터(Training Data)와 상당히 다르면 누적 통계량이 현재 활성화 분포를 더 이상 정확하게 나타내지 못할 수 있다. 이러한 불일치(Mismatch)는 예측 품질(Prediction Quality)을 저하시킬 수 있다. 상당한 분포 변화(Distribution Shift)가 예상되는 경우 도메인 적응(Domain Adaptation), 대표성 있는 재보정 데이터(Representative Recalibration Data), 대안적인 정규화 방법(Alternative Normalization Method)을 고려할 수 있다.

전이 학습(Transfer Learning)에서는 배치 정규화 계층(Batch Normalization Layer)을 신중하게 관리해야 한다. 사전 학습된 신경망(Pretrained Neural Network)을 작은 목표 데이터셋(Target Dataset)으로 미세 조정(Fine-tuning)하는 경우 누적 통계량을 갱신하면 신뢰성이 낮은 추정값(Unreliable Estimate)이 생성되거나 유용한 사전 학습 표현(Pretrained Representation)이 손상될 수 있다. 원천 도메인(Source Domain)과 목표 도메인(Target Domain) 사이의 유사성(Similarity)에 따라 실무자는 누적 통계량을 동결(Freezing)하거나, 아핀 매개변수(Affine Parameter)를 선택적으로 갱신하거나, 미세 조정 과정에서 정규화 계층이 적응하도록 허용할 수 있다.

현대 딥러닝 프레임워크는 배치 정규화를 위한 전용 구현(Dedicated Implementation)을 제공한다. PyTorch는 서로 다른 입력 구조(Input Structure)를 위한 BatchNorm1d, BatchNorm2d, BatchNorm3d를 제공하며, TensorFlow와 Keras는 설정 가능한 정규화 축(Normalization Axis)을 가진 BatchNormalization 계층을 제공한다. JAX 기반 프레임워크(JAX-based Framework) 역시 학습 가능한 매개변수와 통계적 상태(Statistical State)의 명시적 관리(Explicit Management)를 통해 배치 정규화를 지원한다. 올바른 설정(Configuration)은 텐서 배치 구조(Tensor Layout)와 학습 동작(Training Behavior)에 따라 달라진다.

배치 정규화를 구현할 때 학습 모드(Training Mode)와 평가 모드(Evaluation Mode)를 적절하게 관리하는 것은 필수적이다. PyTorch에서 model.train()은 학습 동작을 활성화하며, model.eval()은 일반적인 배치 정규화 계층의 평가 동작(Evaluation Behavior)을 활성화한다. 검증(Validation) 또는 배포(Deployment) 과정에서 모드 전환(Mode Switching)을 누락하면 예측 결과가 현재 배치 통계량(Current Batch Statistics)에 의존하게 될 수 있으며, 의도치 않게 누적 통계량이 변경될 수도 있다.

배치 정규화는 추론 과정에서 고정된 아핀 변환(Fixed Affine Transformation)을 앞선 선형 계층(Linear Layer) 또는 합성곱 계층의 가중치와 편향에 통합(Folding)함으로써 계산적으로 단순화할 수 있는 경우가 많다. 이러한 최적화(Optimization)는 관련 조건이 충족될 때 별도의 정규화 연산을 제거하여 메모리 접근(Memory Access)과 계산 오버헤드를 감소시킨다. 이러한 계층 융합(Layer Fusion)은 실시간 추론(Real-time Inference)과 자원이 제한된 엣지 컴퓨팅 응용(Resource-constrained Edge Computing Application)에서 특히 중요하다.

혼합 정밀도 학습(Mixed-precision Training)은 통계적 축약 연산(Statistical Reduction)과 분산 계산(Variance Computation)이 제한된 부동소수점 정밀도(Floating-point Precision)에 민감할 수 있기 때문에 배치 정규화에 추가적인 수치적 고려사항(Numerical Consideration)을 발생시킨다. 딥러닝 프레임워크는 다른 연산에서 저정밀도 형식(Reduced-precision Format)을 사용하더라도 핵심 정규화 계산(Critical Normalization Computation)을 더 높은 정밀도(Higher Precision)로 수행하는 경우가 많다. 적절한 정밀도 관리(Precision Management)는 가속 학습(Accelerated Training)의 전반적인 성능 이점을 희생하지 않으면서 수치적 불안정성(Numerical Instability)을 방지하도록 지원한다.

배치 정규화의 효과는 일관된 조건(Consistent Condition)에서 정규화가 적용된 아키텍처와 적용되지 않은 아키텍처를 비교하는 통제 실험(Controlled Experiment)을 통해 평가해야 한다. 관련 평가 지표(Evaluation Indicator)에는 수렴 속도(Convergence Speed), 활성화 분포, 기울기 크기(Gradient Magnitude), 검증 성능(Validation Performance), 추론 지연시간(Inference Latency)이 포함된다. 배치 크기(Batch Size)와 학습률에 대한 민감도를 평가하면 배치 정규화가 특정 응용 분야에 의미 있는 이점(Meaningful Benefit)을 제공하는지를 추가적으로 확인할 수 있다.

궁극적으로 배치 정규화는 중간 활성화값을 조절하고, 최적화 동작(Optimization Behavior)을 개선하며, 심층 신경망(Deep Neural Network)의 학습을 지원하는 실용적인 메커니즘(Practical Mechanism)을 제공한다. 성공적인 적용을 위해서는 배치 구성(Batch Composition), 통계적 신뢰성(Statistical Reliability), 아키텍처 내 배치 위치(Architectural Placement), 학습과 추론 간 일관성(Training-Inference Consistency)을 신중하게 고려해야 한다. 이러한 원리(Principle)에 대한 이해는 계층 정규화(Layer Normalization), 그룹 정규화(Group Normalization), 제곱평균제곱근 정규화(Root Mean Square Normalization, RMSNorm)와 같은 대안적인 정규화 방법을 평가하기 위한 기반(Foundation)을 형성한다.

## 08.03 Layer Normalization [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

계층 정규화(Layer Normalization)는 개별 샘플(Individual Sample) 내부에서 중간 신경망 표현(Intermediate Neural Network Representation)의 통계적 특성(Statistical Property)을 독립적으로 조절하는 정규화 기법(Normalization Technique)이다. 미니배치(Mini-batch)에 포함된 여러 샘플에 걸쳐 통계량을 계산하는 배치 정규화(Batch Normalization)와 달리, 계층 정규화는 지정된 특징 차원(Feature Dimension)에 걸쳐 통계량을 계산한다. 이러한 근본적인 차이로 인해 계층 정규화는 배치 구성(Batch Composition)에 대한 독립성(Independence)이 요구되는 아키텍처(Architecture)에 특히 적합하다.

계층 정규화의 주요 도입 목적은 다른 샘플에서 얻은 통계적 추정값(Statistical Estimate)에 의존하지 않으면서 학습 안정성(Training Stability)을 향상시키는 것이다. 일반적인 배치 정규화에서는 개별 샘플의 표현(Representation)이 동일한 미니배치에 포함된 다른 샘플의 영향을 받을 수 있다. 계층 정규화는 정규화 대상이 되는 각 샘플 또는 표현에 대해 독립적인 통계적 기준(Statistical Reference)을 설정함으로써 이러한 의존성(Dependency)을 제거한다.

계층 정규화의 기본 연산(Fundamental Operation)은 입력 텐서(Input Tensor)의 선택된 특징 차원에 걸쳐 평균(Mean)과 분산(Variance)을 계산하는 과정으로 구성된다. H개의 특징을 포함하는 은닉 표현(Hidden Representation)의 경우 평균은 H개의 활성화값(Activation Value)을 평균하여 계산하며, 분산은 해당 평균을 중심으로 활성화값이 분산된 정도를 측정한다. 이러한 통계량(Statistics)은 전체 미니배치가 아니라 개별 표현의 수치적 특성(Numerical Property)을 나타낸다.

각 활성화값은 계산된 평균을 빼고 그 결과를 분산에 작은 양의 상수(Positive Constant)를 더한 값의 제곱근으로 나누어 정규화한다. 이러한 변환(Transformation)은 x̂ᵢ = (xᵢ − μ) / √(σ² + ε)로 표현되며, 여기서 μ는 특징 평균(Feature Mean), σ²는 특징 분산(Feature Variance), ε는 수치적 안정성(Numerical Stability)을 보장하는 상수를 나타낸다. 결과적으로 생성된 표현은 정규화 대상 차원(Normalized Dimension)에 걸쳐 평균이 0이고 분산이 약 1인 특성을 가진다.

통계적 변환(Statistical Transformation) 이후 계층 정규화는 일반적으로 yᵢ = γᵢx̂ᵢ + βᵢ로 표현되는 학습 가능한 아핀 변환(Learnable Affine Transformation)을 적용한다. 스케일링 매개변수(Scaling Parameter) γᵢ와 이동 매개변수(Shifting Parameter) βᵢ는 신경망이 적절한 특징 크기(Feature Magnitude)와 오프셋(Offset)을 복원할 수 있도록 한다. 이러한 학습 가능한 매개변수(Trainable Parameter)는 최종 출력(Final Output)이 표준화된 분포(Standardized Distribution)에 영구적으로 제한되는 것을 방지함으로써 표현 유연성(Representational Flexibility)을 보존한다.

계층 정규화와 배치 정규화의 차이는 각각의 정규화 축(Normalization Axis)을 통해 이해할 수 있다. B × H 차원을 가진 입력 텐서에서 B는 배치 크기(Batch Size)를 나타내고 H는 은닉 특징 크기(Hidden Feature Size)를 나타낸다. 배치 정규화는 일반적으로 각 특징에 대해 B 차원에 걸쳐 통계량을 계산한다. 반면 계층 정규화는 각 샘플에 대해 독립적으로 H 차원에 걸쳐 통계량을 계산함으로써 근본적으로 다른 통계적 변환을 수행한다.

계층 정규화의 중요한 장점 중 하나는 학습(Training)과 추론(Inference) 과정에서 일관된 통계적 동작(Statistical Behavior)을 제공한다는 것이다. 정규화 통계량(Normalization Statistics)이 현재 표현으로부터 직접 계산되기 때문에 누적 평균(Running Mean)과 누적 분산(Running Variance)이 필요하지 않다. 결과적으로 신경망이 학습, 검증(Validation), 테스트(Test) 또는 운영 환경(Production Environment)에 배포되는지와 관계없이 정규화 연산(Normalization Operation)은 동일한 통계적 절차(Statistical Procedure)를 따른다.

계층 정규화는 신경망이 작은 배치 크기(Small Batch Size) 또는 가변 배치 크기(Variable Batch Size)로 동작해야 하는 경우 특히 유용하다. 배치 정규화는 미니배치에 포함된 관측값(Observation)의 수가 충분하지 않을 때 신뢰성이 낮은 통계적 추정값을 생성할 수 있다. 계층 정규화는 각 표현의 특징 차원에 의존하여 계산을 수행하므로 이러한 제약(Limitation)을 회피할 수 있으며, 배치 크기가 1인 경우에도 일관되게 동작할 수 있다.

배치 구성에 대한 계층 정규화의 독립성은 순환 신경망(Recurrent Neural Network, RNN)에서 특히 중요하다. 순환 아키텍처(Recurrent Architecture)는 은닉 상태(Hidden State)를 반복적으로 변환하면서 순차적 정보(Sequential Information)를 처리한다. 서로 다른 시퀀스(Sequence)와 시간적 위치(Temporal Position)에 걸쳐 배치 정규화를 적용하면 통계적 복잡성(Statistical Complexity)이 발생할 수 있다. 반면 계층 정규화는 개별 처리 단계(Processing Step)에서 은닉 표현을 조절하기 위한 일관된 메커니즘(Mechanism)을 제공한다.

장단기 기억 신경망(Long Short-Term Memory Network, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU) 같은 순환 아키텍처에서는 선택된 내부 변환(Internal Transformation)과 게이팅 메커니즘(Gating Mechanism)에 계층 정규화를 적용할 수 있다. 활성화 크기(Activation Magnitude)를 제어함으로써 바람직하지 않은 포화(Saturation)를 감소시키고 순환 상태 전이(Recurrent State Transition)와 관련된 수치적 조건(Numerical Condition)을 개선할 수 있다. 그러나 그 효과는 정규화 배치 위치(Normalization Placement), 순환 아키텍처, 시퀀스 데이터(Sequence Data)의 특성에 따라 달라진다.

트랜스포머 아키텍처(Transformer Architecture)는 계층 정규화의 가장 중요한 응용 분야 중 하나이다. 트랜스포머는 고차원 토큰 표현(High-dimensional Token Representation)에 어텐션 메커니즘(Attention Mechanism)과 순방향 신경망(Feedforward Neural Network)을 반복적으로 적용한다. 적절한 정규화가 이루어지지 않으면 반복적인 변환과 잔차 덧셈(Residual Addition)이 불리한 활성화 크기를 발생시킬 수 있다. 계층 정규화는 이러한 표현을 조절하고 여러 계산 블록(Computational Block)에 걸쳐 더욱 안정적인 최적화(Optimization)를 지원한다.

트랜스포머 기반 모델(Transformer-based Model)에서 계층 정규화는 일반적으로 각 토큰 표현의 은닉 특징 차원(Hidden Feature Dimension)에 걸쳐 독립적으로 적용된다. B × T × H 차원을 가진 입력 텐서에서 T는 시퀀스 길이(Sequence Length)를 나타내며, 정규화 통계량은 각 샘플에 포함된 개별 토큰에 대해 H 차원에 걸쳐 계산된다. 이러한 접근 방식은 정규화 연산 자체로 인해 서로 다른 토큰(Token)이나 시퀀스 사이에 직접적인 통계적 의존성(Statistical Dependency)이 발생하는 것을 방지한다.

트랜스포머 블록(Transformer Block) 내부에서 계층 정규화가 배치되는 위치는 학습 동작(Training Behavior)에 상당한 영향을 미친다. 후행 정규화(Post-Normalization)는 계산 하위 계층(Computational Sublayer)의 출력과 잔차 연결(Residual Connection)을 결합한 이후에 정규화를 적용한다. 이러한 구성 방식은 최초의 트랜스포머 아키텍처(Original Transformer Architecture)에서 사용되었다. 후행 정규화는 다양한 환경에서 효과적이지만, 매우 깊은 신경망(Deep Neural Network)에서는 특히 학습 초기 단계(Early Stage of Training)에 최적화의 어려움(Optimization Difficulty)을 발생시킬 수 있다.

선행 정규화(Pre-Normalization)는 어텐션 또는 순방향 변환(Feedforward Transformation) 이전에 계층 정규화를 적용하며, 잔차 연결은 더욱 직접적인 정보 전달 경로(Information Pathway)를 보존한다. 이러한 구성 방식은 기울기 전파(Gradient Propagation)를 개선하고 더욱 깊은 트랜스포머 아키텍처의 학습을 용이하게 하는 경우가 많다. 그러나 선행 정규화가 모든 응용 분야에서 우수한 성능을 보장하는 것은 아니며, 아키텍처 깊이(Architectural Depth), 초기화(Initialization), 학습률 스케줄(Learning Rate Schedule)은 여전히 중요한 고려사항이다.

계층 정규화는 역전파(Backpropagation) 과정에서 기울기 계산(Gradient Computation)에도 영향을 미친다. 정규화된 특징들이 공통의 평균과 분산을 공유하기 때문에 개별 특징과 관련된 기울기(Gradient)는 동일한 정규화 그룹(Normalization Group)에 포함된 다른 특징에도 부분적으로 의존한다. 자동 미분 프레임워크(Automatic Differentiation Framework)는 이러한 의존성을 체계적으로 계산하여 정규화 연산과 학습 가능한 아핀 매개변수(Learnable Affine Parameter)가 종단 간 신경망 최적화(End-to-end Neural Network Optimization)에 참여할 수 있도록 한다.

최적화 관점(Optimization Perspective)에서 계층 정규화는 활성화 규모(Activation Scale)와 오프셋의 특정 변화에 대한 민감도(Sensitivity)를 감소시킬 수 있다. 정규화 그룹에 포함된 모든 특징에 공통적인 양의 스케일링(Positive Scaling) 또는 가산 이동(Additive Shift)이 적용되면 적절한 수치적 조건에서 정규화된 표현(Normalized Representation)은 거의 변화하지 않는다. 이러한 특성은 최적화 동작(Optimization Behavior)을 개선할 수 있지만, 절대적인 특징 크기(Absolute Feature Magnitude)에 관한 일부 정보가 제거될 수 있다는 것을 의미하기도 한다.

계층 정규화는 기울기 소실(Vanishing Gradient)이나 기울기 폭발(Exploding Gradient)을 완전히 방지하는 메커니즘으로 해석되어서는 안 된다. 계층 정규화는 활성화 크기를 조절하고 기울기 동작 특성(Gradient Behavior)을 개선할 수 있지만, 기울기 전파는 가중치 행렬(Weight Matrix), 활성화 함수(Activation Function), 잔차 연결, 신경망 깊이(Network Depth)에도 의존한다. 따라서 효과적인 신경망 설계(Neural Network Design)는 정규화를 적절한 초기화, 아키텍처 구조(Architectural Structure), 최적화 전략(Optimization Strategy)과 결합하여 수행해야 한다.

수치적 안정성 상수(Numerical Stability Constant)인 엡실론(Epsilon)은 특징 분산이 극도로 작아지는 경우 중요한 역할을 수행한다. 거의 동일한 활성화값을 포함하는 표현에서는 이러한 상수가 없을 경우 나눗셈 관련 수치적 오류(Division-related Numerical Error)가 발생하거나 작은 변동(Small Fluctuation)에 대한 민감도가 과도하게 증가할 수 있다. 적절한 엡실론 값을 선택하기 위해서는 부동소수점 정밀도(Floating-point Precision), 활성화 특성(Activation Characteristic), 의도된 계산 아키텍처(Computational Architecture)의 수치적 요구사항(Numerical Requirement)을 고려해야 한다.

혼합 정밀도 학습(Mixed-precision Training)은 평균과 분산 계산에 반올림 오차(Rounding Error)에 민감할 수 있는 통계적 축약 연산(Statistical Reduction)이 포함되기 때문에 추가적인 고려사항을 발생시킨다. 현대 딥러닝 프레임워크(Deep Learning Framework)는 핵심 정규화 계산(Critical Normalization Computation)에 더 높은 정밀도의 누적 연산(Higher-precision Accumulation)을 사용하는 경우가 많다. 이러한 접근 방식은 어텐션 연산(Attention Operation), 행렬 곱셈(Matrix Multiplication), 기타 계산 집약적 변환(Computationally Intensive Transformation)이 저정밀도 산술 연산(Reduced-precision Arithmetic)의 이점을 활용하면서도 수치적 안정성을 유지하도록 지원한다.

계층 정규화는 합성곱 신경망(Convolutional Neural Network, CNN)에도 적용할 수 있지만, 그 통계적 동작은 일반적인 채널별 배치 정규화(Channel-wise Batch Normalization)와 다르다. 선택된 정규화 차원(Normalization Dimension)에는 채널(Channel), 공간 차원(Spatial Dimension) 또는 이러한 축의 조합(Combination of Axes)이 포함될 수 있다. 따라서 엔지니어는 의미 있는 공간 정보(Spatial Information)와 채널별 정보(Channel-specific Information)를 보존하기 위해 어떤 텐서 차원(Tensor Dimension)이 정규화에 참여해야 하는지를 신중하게 정의해야 한다.

현대 딥러닝 프레임워크는 계층 정규화를 위한 전용 구현(Dedicated Implementation)을 제공한다. PyTorch는 LayerNorm 모듈(Module)을 제공하며, TensorFlow와 Keras는 LayerNormalization 계층(Layer)을 제공하고, JAX 기반 프레임워크(JAX-based Framework)는 이에 상응하는 정규화 구성요소(Normalization Component)를 제공한다. 이러한 구현은 일반적으로 신경망 아키텍처의 요구사항에 따라 정규화 대상 차원, 수치적 안정성 상수, 학습 가능한 아핀 매개변수를 설정할 수 있도록 지원한다.

정규화 차원을 올바르게 지정하는 것은 신뢰할 수 있는 구현(Reliable Implementation)을 위해 필수적이다. 예를 들어 트랜스포머 표현(Transformer Representation)의 마지막 은닉 차원(Final Hidden Dimension)에 계층 정규화를 적용하는 것은 시퀀스 차원(Sequence Dimension)과 은닉 차원(Hidden Dimension)을 모두 포함하여 정규화하는 것과 다른 결과를 생성한다. 잘못된 축 선택(Incorrect Axis Selection)은 의도하지 않은 의존성(Unintended Dependency)을 발생시키거나 의미 있는 정보를 제거할 수 있으며, 의도된 수학적 공식(Mathematical Formulation)과 실제 계산 동작(Computational Behavior) 사이의 불일치(Inconsistency)를 발생시킬 수 있다.

계층 정규화는 규제 기법(Regularization Technique)과도 구분되어야 한다. 계층 정규화의 주요 목적은 모델 복잡성(Model Complexity)을 명시적으로 제한하는 것이 아니라 수치적 조건화(Numerical Conditioning)와 최적화 안정성(Optimization Stability)을 개선하는 것이다. 배치 정규화와 달리 계층 정규화는 변화하는 미니배치 통계량(Mini-batch Statistics)을 통해 확률적 변동(Stochastic Fluctuation)을 도입하지 않는다. 따라서 만족스러운 일반화(Generalization) 성능을 달성하기 위해 드롭아웃(Dropout), 가중치 감쇠(Weight Decay), 데이터 증강(Data Augmentation)과 같은 추가적인 규제 방법(Regularization Method)이 여전히 필요할 수 있다.

그룹 정규화(Group Normalization)와 제곱평균제곱근 정규화(Root Mean Square Normalization, RMSNorm)를 포함한 대안적인 정규화 기법(Alternative Normalization Technique)은 서로 다른 통계적 변환을 통해 관련 계산 문제(Computational Challenge)를 해결한다. 그룹 정규화는 특징을 여러 그룹(Group)으로 분할하는 반면, RMSNorm은 평균을 명시적으로 빼지 않고 표현의 크기(Representation Magnitude)를 조절한다. 이러한 차이에 대한 이해는 실무자가 아키텍처 요구사항(Architectural Requirement), 계산 효율성(Computational Efficiency), 표현 특성(Representation Characteristic)에 따라 적절한 정규화 전략(Normalization Strategy)을 선택할 수 있도록 한다.

궁극적으로 계층 정규화는 중간 신경망 표현을 조절하고 학습 안정성을 향상시키기 위한 배치 독립적 메커니즘(Batch-independent Mechanism)을 제공한다. 학습과 추론에 걸친 일관된 동작(Consistent Behavior), 가변 배치 크기와의 호환성(Compatibility), 순차적 아키텍처(Sequential Architecture)에 대한 적합성(Suitability)은 계층 정규화를 현대 딥러닝(Modern Deep Learning)의 핵심 구성요소(Fundamental Component)로 자리 잡게 한다. 성공적인 적용을 위해서는 정규화 축, 아키텍처 내 배치 위치(Architectural Placement), 수치적 정밀도(Numerical Precision), 정보 보존(Information Preservation)을 신중하게 고려해야 한다.

## 08.04 Instance Group and RMSNorm [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

인스턴스 정규화(Instance Normalization), 그룹 정규화(Group Normalization), 제곱평균제곱근 정규화(Root Mean Square Normalization, RMSNorm)는 신경망(Neural Network)에서 서로 다른 통계적 요구사항(Statistical Requirement)과 계산적 요구사항(Computational Requirement)을 해결하도록 설계된 대안적인 정규화 기법(Alternative Normalization Technique)이다. 이러한 방법들은 중간 표현(Intermediate Representation)을 조절한다는 공통의 목적을 가지지만, 정규화 차원(Normalization Dimension), 통계적 변환(Statistical Transformation), 계산 특성(Computational Characteristic), 특정 아키텍처(Architecture)에 대한 적합성(Suitability)에서 차이를 나타낸다.

인스턴스 정규화는 각 샘플(Sample)과 각 특징 채널(Feature Channel)에 대해 독립적으로 정규화를 수행한다. 여러 샘플에 걸쳐 통계량(Statistics)을 집계하는 배치 정규화(Batch Normalization)와 달리, 인스턴스 정규화는 개별 채널과 관련된 공간적 요소(Spatial Element)만을 사용하여 통계적 특성(Statistical Property)을 계산한다. 이러한 접근 방식은 샘플 간의 의존성(Dependency)을 제거하고 각 입력 인스턴스(Input Instance)가 자체적인 정규화 기준(Normalization Reference)을 설정할 수 있도록 한다.

N × C × H × W 차원을 가진 합성곱 특징 텐서(Convolutional Feature Tensor)의 경우 인스턴스 정규화는 각 샘플 N과 채널 C에 대해 독립적으로 공간 차원(Spatial Dimension) H와 W에 걸쳐 평균(Mean)과 분산(Variance)을 계산한다. 각 활성화값(Activation Value)은 해당 공간 평균(Spatial Mean)을 빼는 방식으로 중심화(Centering)되며, 그 결과를 공간 분산(Spatial Variance)에 작은 수치적 안정성 상수(Numerical Stability Constant)를 더한 값의 제곱근으로 나누어 스케일링(Scaling)한다.

정규화된 표현(Normalized Representation)은 x̂ = (x − μ) / √(σ² + ε)로 표현할 수 있으며, 여기서 평균과 분산은 개별 샘플과 채널에 해당하는 고유한 통계량이다. 이후 선택적인 학습 가능 아핀 변환(Optional Learnable Affine Transformation)을 통해 채널별 스케일링 매개변수(Channel-specific Scaling Parameter)와 이동 매개변수(Shifting Parameter)를 적용한다. 이러한 매개변수는 개별 입력 인스턴스의 통계적 독립성(Statistical Independence)을 유지하면서 추가적인 표현 유연성(Representational Flexibility)을 제공한다.

인스턴스 정규화는 신경망 스타일 전이(Neural Style Transfer)와 이미지 생성 응용(Image Generation Application)에서 특히 중요한 기법으로 부상하였다. 이러한 작업에서는 채널별 활성화 통계량(Channel-wise Activation Statistics)의 변화가 이미지 외관(Image Appearance), 대비(Contrast), 질감(Texture)의 차이와 관련되는 경우가 많다. 인스턴스별 통계적 특성(Instance-specific Statistical Characteristic)의 일부를 제거함으로써 인스턴스 정규화는 이미지 콘텐츠(Image Content)와 스타일 정보(Stylistic Information)의 분리를 용이하게 할 수 있다.

그러나 인스턴스별 통계 정보(Instance-specific Statistical Information)를 제거하는 것이 모든 상황에서 유익한 것은 아니다. 이미지 분류(Image Classification), 산업 검사(Industrial Inspection), 정량적 이미지 분석(Quantitative Image Analysis)에서는 절대적인 강도 수준(Absolute Intensity Level)이나 대비 차이(Contrast Difference)가 중요한 예측 정보(Predictive Information)를 포함할 수 있다. 인스턴스 정규화를 무분별하게 적용하면 이러한 특성이 억제되고 모델 성능(Model Performance)이 저하될 수 있다. 따라서 적합성은 제거되는 통계량의 의미적 중요성(Semantic Significance)에 따라 달라진다.

인스턴스 정규화는 누적 통계량(Running Statistics)이 비활성화된 경우 일반적으로 학습(Training)과 추론(Inference) 과정에서 동일한 통계적 절차(Statistical Procedure)를 따른다. 정규화 통계량(Normalization Statistics)이 각각의 개별 입력으로부터 계산되기 때문에 배치 크기(Batch Size)가 1인 경우에도 효과적으로 동작할 수 있다. 일부 프레임워크 구현(Framework Implementation)은 선택적으로 누적 통계량을 유지하므로 학습된 모델(Trained Model)을 배포하기 전에 선택된 설정(Configuration)을 이해하는 것이 중요하다.

그룹 정규화는 특징 채널을 사전에 정의된 그룹(Predefined Group)으로 분할하고 각 그룹 내부에서 독립적으로 정규화 통계량을 계산하는 대안적인 접근 방식(Alternative Approach)을 제공한다. 모든 채널을 개별적으로 처리하거나 전체 채널을 함께 정규화하는 대신, 그룹 정규화는 중간 수준의 통계적 구조(Intermediate Statistical Structure)를 형성한다. 이러한 설계는 정규화 과정에서 서로 다른 특징 채널이 어느 정도로 상호작용(Interaction)할 것인지를 결정하는 유연성(Flexibility)을 제공한다.

N × C × H × W 차원을 가진 입력 텐서(Input Tensor)의 경우 그룹 정규화는 C개의 채널을 G개의 그룹으로 분할하며, 일반적으로 전체 채널 수(Number of Channels)가 그룹 수(Number of Groups)로 나누어떨어져야 한다. 각 샘플 내부에서 평균과 분산은 특정 그룹에 속하는 채널과 관련 공간 차원 전체에 걸쳐 계산된다. 이후 각 그룹은 해당 그룹의 통계적 추정값(Statistical Estimate)을 사용하여 정규화된다.

정규화 이후 그룹 정규화는 일반적으로 학습 가능한 채널별 스케일링 매개변수(Learnable Channel-wise Scaling Parameter)와 이동 매개변수를 적용한다. 이러한 매개변수는 정규화 통계량이 그룹 내부에서 공유되더라도 개별 채널이 적절한 수치적 크기(Numerical Magnitude)와 오프셋(Offset)을 복원할 수 있도록 한다. 그룹 수준 통계량(Group-level Statistics)과 채널별 아핀 변환(Channel-specific Affine Transformation)의 결합은 통계적 조절(Statistical Regulation)과 표현 유연성 사이의 균형(Balance)을 제공한다.

그룹 수는 그룹 정규화의 통계적 동작(Statistical Behavior)을 결정하는 중요한 하이퍼파라미터(Hyperparameter)이다. 그룹 수가 증가하면 정규화 통계량을 공유하는 채널 수가 감소하며, 그룹 수가 감소하면 채널 간 상호작용(Cross-channel Interaction)이 증가한다. 최적의 그룹 설정(Optimal Group Configuration)은 채널 차원성(Channel Dimensionality), 아키텍처 구성(Architectural Organization), 공간 해상도(Spatial Resolution), 중간 특징 표현(Intermediate Feature Representation)의 통계적 특성에 따라 달라진다.

그룹 정규화는 인스턴스 정규화 및 계층 정규화(Layer Normalization)와 수학적 관계(Mathematical Relationship)를 형성한다. 그룹 수가 채널 수와 동일하면 통계적 변환은 인스턴스 정규화에 해당한다. 단 하나의 그룹만 사용하면 각 샘플의 모든 채널 차원(Channel Dimension)과 공간 차원에 걸쳐 정규화가 수행되며, 이는 특정 형태의 계층 정규화에 해당한다. 다만 아핀 매개변수 설정(Affine Parameter Configuration)은 서로 다를 수 있다.

그룹 정규화의 주요 장점(Principal Advantage) 중 하나는 미니배치 크기(Mini-batch Size)에 대한 독립성(Independence)이다. 일반적인 배치 정규화는 소수의 샘플만 동시에 처리하는 경우 신뢰성이 낮은 통계적 추정값(Unreliable Statistical Estimate)을 생성할 수 있다. 그룹 정규화는 각 개별 샘플 내부에서 통계량을 계산함으로써 이러한 제약(Limitation)을 회피하며, 하드웨어 메모리 제약(Hardware Memory Constraint)으로 인해 사용 가능한 배치 크기가 제한되는 응용 분야에 적합하다.

그룹 정규화는 객체 검출(Object Detection), 의미론적 분할(Semantic Segmentation), 3차원 인식(Three-dimensional Perception), 기타 메모리 집약적 컴퓨터 비전 응용(Memory-intensive Computer Vision Application)에서 자주 사용된다. 이러한 작업은 고해상도 입력(High-resolution Input)이나 계산 비용이 높은 특징 표현(Computationally Expensive Feature Representation)을 요구하는 경우가 많으므로 동시에 처리할 수 있는 샘플 수가 제한된다. 그룹 정규화는 이러한 조건에서 일관된 정규화 동작(Consistent Normalization Behavior)을 유지하기 위한 실용적인 메커니즘(Practical Mechanism)을 제공한다.

그룹 정규화는 고차원 공간 표현(High-dimensional Spatial Representation)을 처리하는 확산 모델(Diffusion Model)을 포함한 생성형 아키텍처(Generative Architecture)에서도 사용된다. 배치 구성(Batch Composition)에 대한 독립성은 개별 생성 샘플(Generated Sample)이 일관된 통계적 동작을 유지할 수 있도록 한다. 그럼에도 불구하고 서로 다른 계산 블록(Computational Block)은 상당히 다른 특징 분포(Feature Distribution)를 나타낼 수 있기 때문에 그룹 수의 선택과 정규화 배치 위치(Normalization Placement)는 여전히 중요하다.

일반적으로 RMSNorm으로 약칭되는 제곱평균제곱근 정규화(Root Mean Square Normalization)는 평균을 명시적으로 빼지 않고 표현의 크기(Representation Magnitude)를 조절하는 다른 정규화 원리(Normalization Principle)를 도입한다. 계층 정규화가 중심화와 분산 스케일링(Variance Scaling)을 모두 수행하는 반면, RMSNorm은 활성화값의 제곱평균제곱근 크기(Root Mean Square Magnitude)에 따라 스케일링하는 데 집중한다. 이러한 단순화된 수학적 공식(Simplified Formulation)은 정규화 과정에서 필요한 통계적 연산(Statistical Operation)의 수를 감소시킨다.

H개의 특징을 포함하는 은닉 표현(Hidden Representation)의 경우 제곱평균제곱근(Root Mean Square, RMS)은 RMS(x) = √((1/H) Σxᵢ²)로 계산된다. 수치적으로 안정적인 정규화 연산(Numerically Stable Normalization Operation)은 각 특징을 √((1/H) Σxᵢ² + ε)로 나누며, 여기서 ε는 작은 양의 상수(Positive Constant)를 나타낸다. 결과적으로 생성된 표현은 제곱평균제곱근 크기가 약 1인 특성을 가지지만, 평균이 반드시 0이거나 분산이 반드시 1인 것은 아니다.

RMSNorm은 일반적으로 학습 가능한 특징별 스케일링 매개변수(Learnable Feature-wise Scaling Parameter)를 포함하며, 이를 통해 신경망은 정규화된 개별 특징의 크기를 조정할 수 있다. 일반적인 계층 정규화와 달리 표준 RMSNorm(Standard RMSNorm)은 일반적으로 학습 가능한 가산 이동 매개변수(Learnable Additive Shifting Parameter)를 포함하지 않는다. 이러한 설계는 통계적 변환과 관련 매개변수화(Parameterization)를 단순화하면서도 상당한 표현 유연성을 유지한다.

RMSNorm과 계층 정규화 사이의 수학적 차이(Mathematical Distinction)는 특히 중요하다. 계층 정규화는 평균을 제거하고 분산에 따라 크기를 조정하므로 정규화된 표현이 공통적인 가산 이동(Common Additive Shift)에 영향을 받지 않도록 한다. RMSNorm은 평균이 제곱평균제곱근 크기에 기여하기 때문에 동일한 이동 불변성(Shift Invariance)을 제공하지 않는다. 두 방법 모두 적절한 수치적 조건(Numerical Condition)에서 공통적인 양의 스케일링(Common Positive Scaling)에 대한 근사적 불변성(Approximate Invariance)을 제공한다.

RMSNorm의 계산적 장점(Computational Advantage)은 주로 명시적인 평균 차감(Explicit Mean Subtraction)을 제거하고 통계적 축약 연산(Statistical Reduction)을 단순화하는 데서 발생한다. 이론적 계산 복잡도(Theoretical Computational Complexity)는 정규화 대상 특징 수에 대해 여전히 선형적(Linear)으로 유지되지만, 연산 수의 감소는 실행 시간(Execution Time)과 메모리 트래픽(Memory Traffic)을 줄일 수 있다. 실제 성능 향상(Performance Improvement)은 하드웨어 특성(Hardware Characteristic), 텐서 차원(Tensor Dimension), 수치적 정밀도(Numerical Precision), 커널 구현(Kernel Implementation)에 따라 달라진다.

RMSNorm은 트랜스포머 아키텍처(Transformer Architecture)와 대규모 언어 모델(Large Language Model, LLM)에서 널리 채택되고 있다. 이러한 시스템은 다수의 어텐션 블록(Attention Block)과 순방향 블록(Feedforward Block)에 걸쳐 고차원 토큰 표현(High-dimensional Token Representation)을 반복적으로 정규화한다. 정규화 오버헤드(Normalization Overhead)의 상대적으로 작은 감소도 여러 계층(Layer), 토큰(Token), 학습 반복(Training Iteration)에 걸쳐 누적되면 상당한 의미를 가질 수 있으며, 특히 대규모 계산 환경(Large-scale Computational Environment)에서 중요하다.

트랜스포머 응용(Transformer Application)에서 RMSNorm은 일반적으로 각 토큰의 은닉 특징 차원(Hidden Feature Dimension)에 걸쳐 독립적으로 적용된다. 이러한 설정은 정규화 과정에서 서로 다른 샘플과 시퀀스 위치(Sequence Position) 사이의 독립성을 보존한다. 잔차 연결(Residual Connection) 및 적절한 아키텍처 내 배치 위치(Architectural Placement)와 결합하면 RMSNorm은 상대적으로 단순하고 계산 효율적인 정규화 메커니즘(Computationally Efficient Normalization Mechanism)을 유지하면서 안정적인 최적화(Stable Optimization)를 지원할 수 있다.

다른 정규화 방법과 마찬가지로 RMSNorm은 신중한 수치적 정밀도 관리(Numerical Precision Management)를 필요로 한다. 큰 활성화값을 제곱하면 제한된 정밀도의 산술 연산(Limited-precision Arithmetic)에서 오버플로(Overflow)가 발생할 수 있으며, 극도로 작은 크기는 나눗셈 과정에서 수치적 불안정성(Numerical Instability)을 발생시킬 수 있다. 따라서 구현 과정에서는 신뢰할 수 있는 계산 동작(Computational Behavior)을 유지하기 위해 통계적 계산에 더 높은 정밀도의 누적 연산(Higher-precision Accumulation)을 사용하고 엡실론 값(Epsilon Value)을 신중하게 선택할 수 있다.

현대 딥러닝 프레임워크(Modern Deep Learning Framework)는 이러한 정규화 기법을 위한 전용 구현(Dedicated Implementation)을 제공한다. PyTorch는 InstanceNorm1d, InstanceNorm2d, InstanceNorm3d, GroupNorm, RMSNorm 모듈(Module)을 제공한다. TensorFlow, Keras, JAX 기반 프레임워크(JAX-based Framework)는 핵심 라이브러리(Core Library) 또는 확장 기능(Extension)을 통해 이에 상응하는 구현을 제공한다. 올바른 설정을 위해서는 텐서 배치 구조(Tensor Layout), 정규화 축(Normalization Axis), 아핀 매개변수(Affine Parameter), 수치적 안정성 설정(Numerical Stability Setting)에 주의를 기울여야 한다.

인스턴스 정규화, 그룹 정규화, RMSNorm 사이의 선택은 의도된 신경망의 구조(Structure)와 요구사항(Requirement)을 반영해야 한다. 인스턴스 정규화는 인스턴스별 외관 통계량(Instance-specific Appearance Statistics)을 억제해야 하는 경우 특히 적합하다. 그룹 정규화는 작은 배치(Small Batch)로 동작하는 공간적 아키텍처(Spatial Architecture)에 유용한 반면, RMSNorm은 고차원 순차적 표현(High-dimensional Sequential Representation)과 높은 계산 자원을 요구하는 트랜스포머 모델(Computationally Demanding Transformer Model)에 특히 매력적인 선택이다.

궁극적으로 이러한 정규화 기법은 효과적인 통계적 조절을 위해 모든 신경망 아키텍처에 동일한 보편적 변환(Universal Transformation)을 적용할 필요가 없음을 보여준다. 각 기법의 차이는 정규화 차원 선택(Normalization Dimension Selection), 정보 보존(Information Preservation), 계산 효율성(Computational Efficiency)과 최적화 안정성(Optimization Stability) 사이의 균형을 형성하기 위한 대안적인 접근 방식을 반영한다. 성공적인 적용을 위해서는 통제 실험(Controlled Experiment), 적절한 구현(Appropriate Implementation), 결과적인 모델 동작(Model Behavior)에 대한 신중한 평가(Evaluation)가 필요하다.

## 08.05 Normalization vs Regularization

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

정규화(Normalization)와 규제(Regularization)는 서로 다르지만 밀접하게 관련된 문제를 해결하는 신경망 엔지니어링(Neural Network Engineering)의 핵심 기법(Fundamental Technique)이다. 정규화는 주로 입력 데이터(Input Data)와 중간 표현(Intermediate Representation)의 수치적 특성(Numerical Property)을 조절하여 최적화 조건(Optimization Condition)을 개선한다. 규제는 주로 모델의 학습 동작(Learning Behavior)을 제어하여 과적합(Overfitting)을 감소시키고 이전에 관측하지 못한 데이터에 대한 일반화(Generalization) 능력을 향상시킨다.

정규화와 규제는 모두 신경망 성능(Neural Network Performance)을 향상시킬 수 있기 때문에 함께 논의되는 경우가 있지만, 두 기법의 기본 메커니즘(Underlying Mechanism)은 상당히 다르다. 정규화는 수치적 표현(Numerical Representation)의 통계적 특성(Statistical Property)을 변환하는 반면, 규제는 학습 데이터셋(Training Dataset)에 대한 과도한 적응(Excessive Adaptation)을 억제하기 위해 제약조건(Constraint), 페널티(Penalty), 교란(Perturbation) 또는 기타 학습 메커니즘(Learning Mechanism)을 도입한다.

정규화의 주요 도입 목적은 신경망 학습(Neural Network Training)과 관련된 수치적 문제(Numerical Challenge)에서 비롯된다. 수치적 크기가 상당히 다른 특징(Feature), 불안정한 활성화 분포(Unstable Activation Distribution), 조건화가 불량한 최적화 문제(Poorly Conditioned Optimization Problem)는 효율적인 기울기 전파(Gradient Propagation)를 방해할 수 있다. 정규화는 전체 계산 아키텍처(Computational Architecture)에 걸쳐 관리하기 쉬운 수치적 규모(Numerical Scale)와 통계적 조건(Statistical Condition)을 형성함으로써 이러한 문제를 해결한다.

입력 표준화(Input Standardization)는 정규화의 기본적인 사례(Fundamental Example)에 해당한다. 학습 데이터(Training Data)에서 추정된 특징 평균(Feature Mean)을 빼고 표준편차(Standard Deviation)로 나눔으로써 입력 표준화는 임의적인 수치적 규모 차이(Arbitrary Numerical Scale Difference)를 감소시킨다. 이러한 변환(Transformation)은 모델 복잡성(Model Complexity)에 직접적인 페널티를 부과하거나 신경망에서 사용할 수 있는 매개변수(Parameter)의 수를 제한하지 않으면서 최적화 효율성(Optimization Efficiency)을 향상시킬 수 있다.

활성화 정규화 방법(Activation Normalization Method)은 이러한 원리를 신경망의 중간 표현으로 확장한다. 배치 정규화(Batch Normalization), 계층 정규화(Layer Normalization), 인스턴스 정규화(Instance Normalization), 그룹 정규화(Group Normalization), 제곱평균제곱근 정규화(Root Mean Square Normalization, RMSNorm)는 서로 다른 통계적 변환(Statistical Transformation)을 통해 활성화값(Activation Value)을 조절한다. 이러한 방법의 주요 목적은 특정 응용 분야의 아키텍처 요구사항(Architectural Requirement)과 통계적 요구사항(Statistical Requirement)을 충족하면서 유리한 계산 조건(Computational Condition)을 형성하는 것이다.

규제는 신경망이 학습 관측값(Training Observation)에 지나치게 특화된 패턴(Pattern)을 학습하는 경향을 해결한다. 상당한 표현 용량(Representational Capacity)을 가진 모델은 전이 가능한 관계(Transferable Relationship)를 학습하는 대신 잡음(Noise), 관련성이 낮은 상관관계(Irrelevant Correlation), 비정상적인 사례(Unusual Example)를 암기(Memorization)할 수 있다. 규제는 학습 목표(Training Objective), 학습 절차(Training Procedure), 모델이 활용할 수 있는 유효 가설 공간(Effective Hypothesis Space)을 변경함으로써 이러한 동작을 억제한다.

가장 널리 사용되는 규제 방법(Regularization Method) 중 하나는 L2 규제(L2 Regularization)이며, 이는 모델 매개변수의 제곱합(Sum of Squared Model Parameters)에 비례하는 페널티를 학습 목표에 추가한다. 이러한 페널티는 지나치게 큰 매개변수 값(Parameter Value)을 억제하고 더욱 부드럽거나 민감도가 낮은 예측 함수(Predictive Function)를 선호하도록 유도할 수 있다. 그 효과는 규제 계수(Regularization Coefficient), 모델 아키텍처(Model Architecture), 최적화 알고리즘(Optimization Algorithm), 기반 데이터셋(Underlying Dataset)의 특성에 따라 달라진다.

L1 규제(L1 Regularization)는 매개변수 절댓값의 합(Sum of Absolute Parameter Values)에 비례하는 페널티를 도입한다. 일반적으로 더 작은 매개변수 크기(Parameter Magnitude)를 유도하는 L2 규제와 달리, L1 규제는 선택된 매개변수를 0에 가깝게 유도함으로써 매개변수 희소성(Parameter Sparsity)을 촉진할 수 있다. 이러한 방법은 입력 특징(Input Feature)이나 중간 활성화값(Intermediate Activation)의 통계적 분포(Statistical Distribution)를 직접 변환하는 대신 최적화 목적함수(Optimization Objective)에 명시적으로 영향을 미친다.

드롭아웃(Dropout)은 학습 과정에서 선택된 신경망 유닛(Neural Network Unit)을 무작위로 비활성화하는 또 다른 중요한 규제 기법(Regularization Technique)이다. 이러한 확률적 연산(Stochastic Operation)은 특정 활성화 경로(Activation Pathway)에 대한 과도한 의존성(Excessive Dependency)을 억제하고 특징 간의 바람직하지 않은 공동 적응(Co-adaptation)을 감소시킬 수 있다. 일반적인 추론(Inference) 과정에서는 드롭아웃이 비활성화되며, 적절한 활성화 스케일링 규약(Activation Scaling Convention)을 통해 학습 시점의 기대 표현(Expected Training-time Representation)과 일관성을 유지한다.

데이터 증강(Data Augmentation)은 의미 있는 변환(Meaningful Transformation)을 통해 학습 관측값의 다양성(Diversity)을 증가시키는 방식으로 규제를 수행한다. 이미지 회전(Image Rotation), 잘라내기(Cropping), 밝기 조정(Brightness Adjustment), 기타 도메인에 적합한 변환(Domain-appropriate Transformation)은 신경망이 불변 관계(Invariant Relationship) 또는 등변 관계(Equivariant Relationship)를 학습하도록 유도할 수 있다. 활성화 정규화와 달리 데이터 증강은 내부 표현(Internal Representation)의 통계적 특성을 직접 조절하기보다는 주로 학습 데이터 분포(Training Data Distribution)를 변경한다.

조기 종료(Early Stopping)는 모델이 학습 데이터셋에 지나치게 적응하기 전에 학습을 종료함으로써 추가적인 규제 메커니즘(Regularization Mechanism)을 제공한다. 최적화 과정 전반에 걸쳐 검증 성능(Validation Performance)을 모니터링(Monitoring)하고 사전에 정의된 기준(Predefined Criterion)에 따라 학습을 종료한다. 이러한 접근 방식은 아키텍처를 명시적으로 변경하거나 손실 함수(Loss Function)에 매개변수 페널티(Parameter Penalty)를 추가하지 않으면서 매개변수 최적화(Parameter Optimization)의 실질적인 진행 범위를 제한한다.

정규화와 규제 사이의 수학적 차이(Mathematical Distinction)는 각각의 연산(Operation)을 통해 설명할 수 있다. 정규화는 일반적으로 활성화값 x를 (x − μ) / √(σ² + ε)와 같은 통계적으로 조정된 표현(Statistically Adjusted Representation)으로 변환한다. 반면 명시적 규제(Explicit Regularization)는 J(θ) = L(θ) + λR(θ)와 같은 표현을 통해 목적함수(Objective Function)를 변경하며, 여기서 R은 규제 페널티(Regularization Penalty)를 나타내고 λ는 규제 강도(Regularization Strength)를 결정한다.

이러한 개념적 차이(Conceptual Difference)에도 불구하고 정규화는 때때로 부수적인 규제 효과(Secondary Regularization Effect)를 발생시킬 수 있다. 배치 정규화는 통계적 추정값(Statistical Estimate)이 각 미니배치(Mini-batch)의 구성에 의존하기 때문에 특히 중요한 사례에 해당한다. 배치 평균(Batch Mean)과 배치 분산(Batch Variance)의 변화는 중간 활성화값에 확률적 변동(Stochastic Fluctuation)을 도입하며, 이는 특정 표현에 대한 과도한 의존성을 억제하고 일반화 성능(Generalization Performance)을 향상시킬 가능성이 있다.

배치 정규화의 암묵적 규제 효과(Implicit Regularization Effect)는 배치 크기(Batch Size), 샘플 다양성(Sample Diversity), 활성화 분포, 아키텍처 특성(Architectural Characteristic)을 포함한 여러 요인에 의존한다. 일반적으로 작은 배치는 잡음이 더 많은 통계적 추정값(Noisy Statistical Estimate)을 생성하는 반면, 큰 배치는 통계적 변동(Statistical Fluctuation)을 감소시키는 경향이 있다. 그러나 과도한 잡음을 포함하는 정규화 통계량(Normalization Statistics)은 유익한 규제 효과(Beneficial Regularization Effect)를 제공하기보다는 최적화 안정성(Optimization Stability)을 저해할 수 있다.

계층 정규화, 그룹 정규화, RMSNorm은 변화하는 미니배치 통계량(Mini-batch Statistics)을 통해 동일한 형태의 확률적 특성(Stochasticity)을 도입하지 않는다. 이러한 방법의 정규화 매개변수(Normalization Parameter)는 배치에 포함된 다른 샘플이 아니라 개별 표현(Individual Representation)이나 특징 그룹(Feature Group)으로부터 계산된다. 그럼에도 불구하고 이러한 방법은 최적화 기하 구조(Optimization Geometry), 표현 민감도(Representation Sensitivity), 학습 과정에서 도달하는 매개변수 해(Parameter Solution)를 변경함으로써 일반화에 간접적으로 영향을 미칠 수 있다.

따라서 정규화 방법을 평가할 때 명시적 규제와 암묵적 규제(Implicit Regularization)를 구분하는 것이 중요하다. 명시적 규제는 모델 동작(Model Behavior)을 제어하기 위해 의도적으로 페널티 또는 기타 제약조건을 도입한다. 암묵적 규제는 목적함수에 별도의 규제 페널티가 포함되지 않더라도 최적화 알고리즘의 특성, 아키텍처 매개변수화(Architectural Parameterization), 확률적 학습 절차(Stochastic Training Procedure), 정규화 연산(Normalization Operation)으로부터 발생한다.

정규화는 매개변수 규모 불변성(Parameter Scale Invariance)을 통해 규제와 상호작용(Interaction)할 수도 있다. 정규화 계층(Normalization Layer)을 포함하는 특정 아키텍처에서는 앞선 변환(Preceding Transformation)의 가중치(Weight) 크기를 조정하더라도 정규화된 출력(Normalized Output)에 거의 영향을 미치지 않을 수 있다. 결과적으로 이러한 매개변수에 L2 규제 또는 가중치 감쇠(Weight Decay)를 적용하면 표현된 함수(Represented Function)의 크기를 단순히 감소시키는 것보다 최적화 동역학(Optimization Dynamics)과 유효 학습률(Effective Learning Rate)에 영향을 미칠 수 있다.

적응형 최적화 알고리즘(Adaptive Optimization Algorithm)을 사용할 때는 가중치 감쇠와 L2 규제도 구분해야 한다. 적절한 계수(Coefficient)를 사용하는 일반적인 확률적 기울기 하강법(Stochastic Gradient Descent, SGD)에서는 두 방법이 동등할 수 있지만, 많은 적응형 최적화 알고리즘에서는 서로 다른 동작을 나타낸다. AdamW에서 구현되는 분리형 가중치 감쇠(Decoupled Weight Decay)는 매개변수 축소(Parameter Shrinkage)를 기울기 기반 손실 최적화(Gradient-based Loss Optimization)로부터 분리함으로써 감쇠 메커니즘(Decay Mechanism)에 대한 더욱 직접적인 제어를 제공한다.

정규화와 드롭아웃 사이의 상호작용은 신중하게 고려해야 한다. 배치 정규화 이전에 드롭아웃을 적용하면 학습 과정에서 활성화 통계량(Activation Statistics)이 변경될 수 있으며, 추론 과정에서 드롭아웃을 비활성화하면 서로 다른 활성화 분포가 생성될 수 있다. 이러한 차이는 누적 정규화 통계량(Accumulated Normalization Statistics)과 실제 추론 표현(Inference Representation) 사이의 불일치(Mismatch)를 발생시킬 수 있다. 적절한 아키텍처 내 배치 위치(Architectural Placement)는 이러한 의도하지 않은 상호작용(Unintended Interaction)을 감소시키는 데 도움이 된다.

정규화와 규제는 신경망 학습 문제(Neural Network Training Problem)에 대해 상호 교환 가능한 해결책(Interchangeable Solution)으로 간주해서는 안 된다. 불안정한 기울기(Unstable Gradient)나 적절하게 스케일링되지 않은 활성화값(Poorly Scaled Activation)을 나타내는 모델은 반드시 더 강한 규제(Stronger Regularization)를 필요로 하지 않더라도 정규화의 이점을 얻을 수 있다. 반대로 우수한 학습 성능(Training Performance)을 달성하지만 검증 성능이 낮은 모델은 수치적 최적화 동작(Numerical Optimization Behavior)이 안정적이더라도 추가적인 규제(Additional Regularization)를 필요로 할 수 있다.

따라서 적절한 기법의 선택은 학습 동작에 대한 체계적인 진단(Systematic Diagnosis)에서 시작해야 한다. 학습 손실(Training Loss), 검증 손실(Validation Loss), 기울기 크기(Gradient Magnitude), 활성화 분포, 일반화 격차(Generalization Gap)는 상호 보완적인 정보(Complementary Information)를 제공한다. 빠르게 변동하는 손실(Rapidly Fluctuating Loss)은 최적화의 어려움(Optimization Difficulty)을 나타낼 수 있는 반면, 학습 성능과 검증 성능 사이의 지속적인 격차(Persistent Divergence)는 과적합 또는 데이터 분포(Data Distribution) 간의 차이를 나타낼 수 있다.

실제 신경망 아키텍처(Practical Neural Network Architecture)에서는 정규화와 규제를 결합하여 사용하는 경우가 많다. 합성곱 신경망(Convolutional Neural Network, CNN)은 배치 정규화를 가중치 감쇠 및 데이터 증강과 함께 사용할 수 있으며, 트랜스포머 아키텍처(Transformer Architecture)는 계층 정규화 또는 RMSNorm을 드롭아웃 및 분리형 가중치 감쇠와 결합할 수 있다. 이러한 조합(Combination)은 수치적 안정성(Numerical Stability), 최적화 효율성, 일반화와 관련된 상호 보완적인 문제(Complementary Challenge)를 해결한다.

규제 강도는 정규화 전략(Normalization Strategy)과 전체 학습 설정(Overall Training Configuration)을 고려하여 조정해야 한다. 과도한 규제(Excessive Regularization)는 모델이 의미 있는 관계(Meaningful Relationship)를 학습하지 못하도록 하여 과소적합(Underfitting)을 발생시킬 수 있으며, 불충분한 규제(Insufficient Regularization)는 학습 데이터에 대한 과도한 적응을 허용할 수 있다. 마찬가지로 부적절한 정규화(Inappropriate Normalization)는 유용한 통계 정보(Useful Statistical Information)를 제거하거나 중간 표현 내부에 바람직하지 않은 의존성(Unfavorable Dependency)을 도입할 수 있다.

통제 실험(Controlled Experiment)은 정규화와 규제의 기여도(Contribution)를 구분하기 위한 효과적인 메커니즘(Effective Mechanism)을 제공한다. 기준 설정(Baseline Configuration)을 정규화만 적용한 설정(Normalization-only Configuration), 규제만 적용한 설정(Regularization-only Configuration), 두 기법을 결합한 설정(Combined Configuration)과 비교하면 각각의 독립적인 효과(Individual Effect)와 상호작용 효과(Interactive Effect)를 확인할 수 있다. 평가(Evaluation)는 일관된 실험 조건(Consistent Experimental Condition)에서 수렴 속도(Convergence Speed), 학습 안정성(Training Stability), 검증 성능, 강건성(Robustness), 계산 오버헤드(Computational Overhead)를 고려해야 한다.

궁극적으로 정규화와 규제는 효과적인 신경망 엔지니어링을 구성하는 상호 보완적인 구성요소(Complementary Component)에 해당한다. 정규화는 주로 학습에 유리한 수치적 조건과 통계적 조건을 형성하는 반면, 규제는 주로 일반화 가능한 모델 동작(Generalizable Model Behavior)을 유도한다. 두 기법의 서로 다른 메커니즘(Distinct Mechanism), 부수적인 효과(Secondary Effect), 상호작용에 대한 이해는 실무자가 더욱 안정적이고 효율적이며 신뢰할 수 있는 신경망 시스템(Neural Network System)을 설계할 수 있도록 한다.

## 08.06 Normalization in CNN RNN Transformer

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

정규화(Normalization)는 중간 표현(Intermediate Representation)의 수치적 특성(Numerical Property)을 조절함으로써 합성곱 신경망(Convolutional Neural Network, CNN), 순환 신경망(Recurrent Neural Network, RNN), 트랜스포머 아키텍처(Transformer Architecture)에서 중요한 역할을 수행한다. 이러한 아키텍처는 공통적인 최적화 문제(Optimization Challenge)를 가지고 있지만, 계산 구조(Computational Structure)와 정보 처리 메커니즘(Information Processing Mechanism)은 상당히 다르다. 따라서 정규화 전략(Normalization Strategy)은 각 아키텍처의 특성에 따라 선택되어야 한다.

합성곱 신경망은 특징 맵(Feature Map)을 생성하는 합성곱 필터(Convolutional Filter)를 통해 공간적으로 구성된 정보(Spatially Organized Information)를 처리한다. 이러한 표현이 연속적인 계층(Successive Layer)을 통해 전파됨에 따라 활성화 크기(Activation Magnitude)와 통계적 분포(Statistical Distribution)가 상당히 변화할 수 있다. 정규화는 합성곱 단계(Convolutional Stage) 전반에 걸쳐 관리 가능한 수치적 조건(Numerical Condition)을 형성하고, 시각 인식 작업(Visual Perception Task)에 필요한 공간적 구조(Spatial Organization)를 보존하면서 효율적인 최적화(Optimization)를 지원한다.

배치 정규화(Batch Normalization)는 전통적으로 합성곱 아키텍처(Convolutional Architecture)에서 가장 널리 채택된 정규화 기법(Normalization Technique) 중 하나이다. N × C × H × W 차원을 가진 특징 텐서(Feature Tensor)의 경우 정규화 통계량(Normalization Statistics)은 일반적으로 배치 차원(Batch Dimension)과 공간 차원(Spatial Dimension)에 걸쳐 각 채널(Channel)에 대해 독립적으로 계산된다. 이러한 접근 방식은 모든 공간적 위치(Spatial Location)를 개별적으로 정규화하지 않으면서 채널별 활성화 분포(Channel-specific Activation Distribution)를 조절한다.

일반적인 합성곱 블록(Convolutional Block)은 합성곱 변환(Convolutional Transformation), 배치 정규화, 정류 선형 유닛(Rectified Linear Unit, ReLU)과 같은 비선형 활성화 함수(Nonlinear Activation Function)의 순서로 구성되는 경우가 많다. 정규화는 비선형 처리(Nonlinear Processing)가 수행되기 전에 합성곱 연산(Convolutional Operation)의 출력을 조절한다. 그러나 대안적인 구성 방식(Alternative Arrangement)도 사용되며, 특히 잔차 아키텍처(Residual Architecture)에서는 정규화 배치 위치(Normalization Placement)가 정보 전파(Information Propagation)와 기울기 안정성(Gradient Stability)에 영향을 미칠 수 있다.

잔차 신경망(Residual Neural Network)은 정보가 선택된 계산 계층(Computational Layer)을 우회할 수 있도록 하는 지름길 연결(Shortcut Connection)과 합성곱 변환을 결합한다. 잔차 블록(Residual Block) 내부의 정규화는 변환된 특징(Transformed Feature)이 지름길 표현(Shortcut Representation)과 상호작용하기 전에 그 크기를 조절하는 데 도움이 된다. 적절한 배치 위치(Appropriate Placement)는 최적화 동작(Optimization Behavior)을 개선할 수 있지만, 특정 구성 방식의 효과는 아키텍처 깊이(Architectural Depth), 초기화(Initialization), 잔차 분기 설계(Residual Branch Design)에 따라 달라진다.

합성곱 신경망에서 배치 정규화의 효과는 부분적으로 통계적 추정값(Statistical Estimate)의 신뢰성(Reliability)에 의존한다. 고해상도 이미지 분할(High-resolution Image Segmentation), 객체 검출(Object Detection), 3차원 인식(Three-dimensional Perception)과 같은 응용 분야는 메모리 제약(Memory Constraint)으로 인해 작은 미니배치(Small Mini-batch)를 사용하는 경우가 많다. 이러한 조건에서 그룹 정규화(Group Normalization)는 각 샘플 내부에서 독립적으로 통계량을 계산함으로써 실용적인 대안(Practical Alternative)을 제공할 수 있다.

인스턴스 정규화(Instance Normalization)는 이미지 생성(Image Generation), 이미지 변환(Image Translation), 신경망 스타일 전이(Neural Style Transfer)를 위해 설계된 합성곱 아키텍처에서 특히 중요하다. 개별 샘플 내부에서 각 특징 채널(Feature Channel)을 독립적으로 정규화함으로써 외관과 관련된 특정 통계적 특성(Appearance-related Statistical Characteristic)을 억제할 수 있다. 그러나 절대 강도(Absolute Intensity)와 대비 정보(Contrast Information)를 제거하는 것은 정량적 영상 분석(Quantitative Imaging), 산업 검사(Industrial Inspection), 기타 측정 중심 응용 분야(Measurement-oriented Application)에서 바람직하지 않을 수 있다.

계층 정규화(Layer Normalization)와 관련 기법들도 현대 합성곱 아키텍처(Modern Convolutional Architecture)에서 사용된다. 각 공간적 위치에서 수행되는 채널별 계층 정규화(Channel-wise Layer Normalization)는 전체 공간 특징 텐서(Spatial Feature Tensor)에 걸쳐 수행되는 정규화와 다르다. 이러한 설정(Configuration)은 서로 다른 통계적 관계(Statistical Relationship)를 조절하므로 정규화 축(Normalization Axis)의 선택은 보편적으로 상호 교환 가능한 구현 세부사항(Implementation Detail)이 아니라 중요한 아키텍처 설계 결정(Architectural Decision)에 해당한다.

순환 신경망은 은닉 상태(Hidden State)의 반복적인 변환(Repeated Transformation)을 통해 순차적 정보(Sequential Information)를 처리한다. 합성곱 신경망과 달리 순환 아키텍처(Recurrent Architecture)는 시간적 처리 단계(Temporal Processing Step)에 걸쳐 매개변수(Parameter)를 재사용함으로써 연속적인 표현 사이에 의존성(Dependency)을 형성한다. 제어되지 않은 활성화 크기(Uncontrolled Activation Magnitude)는 시간에 따라 누적될 수 있으며, 이는 불안정한 상태 전이(Unstable State Transition), 활성화 포화(Activation Saturation), 긴 시퀀스(Extended Sequence)에 걸친 기울기 전파(Gradient Propagation)의 어려움을 발생시킬 수 있다.

일반적인 배치 정규화를 순환 신경망에 적용하면 활성화 분포가 시간적 위치(Temporal Position)와 시퀀스 길이(Sequence Length)에 따라 달라질 수 있기 때문에 여러 문제가 발생한다. 특정 처리 단계에서 서로 다른 샘플에 걸쳐 계산된 통계량은 시퀀스가 가변 길이(Variable Length)를 가지거나 패딩(Padding)을 필요로 할 때 신뢰성이 낮아질 수 있다. 특수한 순환 배치 정규화 공식(Specialized Recurrent Batch Normalization Formulation)은 이러한 문제를 해결할 수 있지만, 추가적인 구현 복잡성(Implementation Complexity)을 발생시킨다.

계층 정규화는 각 표현의 은닉 특징 차원(Hidden Feature Dimension)에 걸쳐 통계량을 계산하기 때문에 순환 아키텍처에 적합한 대안(Natural Alternative)을 제공한다. 모든 시간적 처리 단계에서 은닉 표현(Hidden Representation)은 미니배치에 포함된 다른 시퀀스와 독립적으로 정규화될 수 있다. 이러한 독립성(Independence)은 서로 다른 배치 크기(Batch Size)와 가변 길이 순차 입력(Variable-length Sequential Input)에 걸쳐 일관된 계산 동작(Consistent Computational Behavior)을 지원한다.

장단기 기억 신경망(Long Short-Term Memory Network, LSTM)에서는 입력 게이트(Input Gate), 망각 게이트(Forget Gate), 출력 게이트(Output Gate), 후보 셀 상태(Candidate Cell State)와 관련된 선택적 변환(Selected Transformation)에 정규화를 적용할 수 있다. 이러한 중간 활성화값(Intermediate Activation)을 조절하면 시그모이드 함수(Sigmoid Function)와 쌍곡탄젠트 함수(Hyperbolic Tangent Function)에서 바람직하지 않은 포화(Undesirable Saturation)를 감소시킬 수 있다. 그럼에도 불구하고 순환 메모리 상태(Recurrent Memory State)와 관련된 정보 유지 메커니즘(Information Retention Mechanism)을 방해하지 않도록 정규화의 배치 위치를 신중하게 결정해야 한다.

게이트 순환 유닛(Gated Recurrent Unit, GRU)도 리셋 게이트(Reset Gate), 갱신 게이트(Update Gate), 후보 은닉 상태(Candidate Hidden State)와 관련된 내부 변환(Internal Transformation)에 정규화를 적용함으로써 유사한 이점을 얻을 수 있다. 활성화 크기를 조절함으로써 정규화는 순환 상태 전이(Recurrent Transition)를 지배하는 수치적 조건을 개선할 수 있다. 그 효과는 순환 가중치 초기화(Recurrent Weight Initialization), 기울기 클리핑(Gradient Clipping), 학습률 선택(Learning Rate Selection), 시퀀스 길이 특성(Sequence Length Characteristic)과 함께 평가되어야 한다.

정규화만으로 순환 신경망과 관련된 모든 최적화 문제를 해결할 수 있는 것은 아니다. 장거리 기울기 전파(Long-range Gradient Propagation)는 여전히 순환 가중치 행렬(Recurrent Weight Matrix), 게이팅 메커니즘(Gating Mechanism), 시간적 의존성(Temporal Dependency), 아키텍처 설계(Architectural Design)의 영향을 받는다. 따라서 정규화는 순환 최적화 문제(Recurrent Optimization Problem)에 대한 완전한 해결책(Complete Solution)이 아니라 순차 학습(Sequential Learning)을 개선하기 위한 광범위한 전략(Broader Strategy)의 구성요소로 이해해야 한다.

트랜스포머 아키텍처는 일반적인 순환 상태 전이(Recurrent State Transition) 대신 어텐션 메커니즘(Attention Mechanism)과 순방향 신경망(Feedforward Neural Network)을 통해 순차적 표현(Sequential Representation)을 처리한다. 각 계산 블록(Computational Block)은 고차원 토큰 표현(High-dimensional Token Representation)을 반복적으로 변환하고 잔차 연결(Residual Connection)을 통해 결합한다. 정규화는 이러한 표현의 수치적 규모(Numerical Scale)를 조절하여 잠재적으로 수백 개의 계산 계층에 걸쳐 안정적인 최적화(Stable Optimization)를 지원한다.

트랜스포머에서 계층 정규화는 일반적으로 각 토큰 표현(Token Representation)에 독립적으로 적용된다. B × T × H 차원을 가진 입력 텐서(Input Tensor)에서 B는 배치 크기, T는 시퀀스 길이, H는 은닉 차원성(Hidden Dimensionality)을 나타내며, 정규화 통계량은 일반적으로 H 차원에 걸쳐 계산된다. 이러한 설정은 정규화 과정에서 서로 다른 토큰(Token)과 샘플(Sample) 사이에 직접적인 통계적 의존성(Statistical Dependency)이 발생하는 것을 방지한다.

최초의 트랜스포머 아키텍처(Original Transformer Architecture)는 후행 정규화(Post-Normalization)를 사용하였으며, 이는 어텐션 또는 순방향 하위 계층(Feedforward Sublayer)의 출력과 잔차 연결을 결합한 이후 계층 정규화를 적용하는 방식이다. 이러한 구성은 결합된 표현(Combined Representation)을 조절한다. 그러나 매우 깊은 후행 정규화 아키텍처(Very Deep Post-Normalization Architecture)는 까다로운 기울기 동작(Challenging Gradient Behavior)을 나타낼 수 있으며, 신중하게 설계된 초기화와 학습률 스케줄(Learning Rate Schedule)을 필요로 할 수 있다.

선행 정규화(Pre-Normalization)는 각 어텐션 또는 순방향 하위 계층 이전에 정규화 연산(Normalization Operation)을 배치한다. 이후 변환된 출력(Transformed Output)은 잔차 표현(Residual Representation)에 더해지며, 이를 통해 연속적인 계산 블록에 걸쳐 더욱 직접적인 전달 경로(Direct Pathway)를 보존한다. 이러한 구성은 심층 트랜스포머(Deep Transformer)의 기울기 전파와 학습 안정성(Training Stability)을 개선하는 경우가 많지만, 그 장점은 전체 아키텍처와 최적화 설정(Optimization Configuration)에 따라 달라진다.

제곱평균제곱근 정규화(Root Mean Square Normalization, RMSNorm)는 트랜스포머 기반 언어 모델(Transformer-based Language Model)에서 계층 정규화를 대체하는 주요 대안(Prominent Alternative)으로 자리 잡았다. 특징 평균(Feature Mean)을 빼고 분산(Variance)에 따라 스케일링하는 대신, RMSNorm은 은닉 활성화값(Hidden Activation)의 제곱평균제곱근(Root Mean Square)을 사용하여 표현의 크기(Representation Magnitude)를 조절한다. 이러한 단순화된 변환(Simplified Transformation)은 대규모 순차 모델링(Large-scale Sequential Modeling)에 유리한 수치적 조건을 유지하면서 정규화 오버헤드(Normalization Overhead)를 감소시킬 수 있다.

어텐션 메커니즘은 어텐션 점수(Attention Score)가 쿼리 표현(Query Representation)과 키 표현(Key Representation) 사이의 상호작용(Interaction)에 의존하기 때문에 추가적인 고려사항(Additional Consideration)을 발생시킨다. 어텐션 하위 계층(Attention Sublayer)의 입력을 정규화하면 후속 투영 연산(Subsequent Projection)의 수치적 조건을 조절하는 데 도움이 된다. 일부 아키텍처는 추가적으로 쿼리 벡터(Query Vector)와 키 벡터(Key Vector)를 직접 정규화하지만, 이는 잔차 표현에 적용되는 일반적인 계층 정규화 또는 RMSNorm과는 구별되는 아키텍처 메커니즘(Architectural Mechanism)에 해당한다.

잔차 연결을 기준으로 한 정규화 배치 위치는 심층 트랜스포머 아키텍처에서 특히 중요하다. 반복적인 잔차 덧셈(Residual Addition)은 개별 계산 하위 계층(Computational Sublayer)이 정규화된 입력(Normalized Input)을 받더라도 표현의 크기가 누적되도록 할 수 있다. 따라서 매우 깊은 신경망(Very Deep Neural Network) 전체에 걸쳐 유리한 신호 전파(Signal Propagation)를 유지하기 위해 잔차 스케일링(Residual Scaling), 적절한 초기화(Appropriate Initialization), 추가적인 정규화 전략(Additional Normalization Strategy)을 사용할 수 있다.

정규화는 추론(Inference) 과정에서 서로 다른 아키텍처의 계산 효율성(Computational Efficiency)에도 영향을 미친다. 합성곱 신경망의 배치 정규화는 고정된 누적 통계량(Fixed Running Statistics)을 사용하는 경우 앞선 합성곱 가중치(Convolutional Weight)와 편향(Bias)에 통합(Folding)될 수 있는 경우가 많다. 반면 계층 정규화, 그룹 정규화, RMSNorm은 일반적으로 추론 과정에서 입력 의존적 통계 계산(Input-dependent Statistical Computation)을 필요로 하므로 동일한 방식의 정적 매개변수 통합(Static Parameter Folding)을 적용할 수 있는 기회가 제한된다.

혼합 정밀도 계산(Mixed-precision Computation)은 합성곱, 순환, 트랜스포머 아키텍처 전반에 걸쳐 수치적 고려사항(Numerical Consideration)을 발생시킨다. 통계적 축약 연산(Statistical Reduction), 분산 추정(Variance Estimation), 활성화값 제곱 계산(Squared Activation Computation)은 제한된 부동소수점 정밀도(Limited Floating-point Precision)에 민감할 수 있다. 더 높은 정밀도의 누적 연산(Higher-precision Accumulation)과 최적화된 정규화 커널(Optimized Normalization Kernel)은 저정밀도 행렬 곱셈(Reduced-precision Matrix Multiplication)과 합성곱 연산의 계산적 장점(Computational Advantage)을 유지하면서 수치적 신뢰성(Numerical Reliability)을 향상시킬 수 있다.

정규화와 분산 학습(Distributed Training) 사이의 상호작용도 아키텍처에 따라 달라진다. 배치 정규화를 사용하는 합성곱 신경망은 로컬 배치(Local Batch)가 작은 경우 계산 장치(Computing Device) 사이의 통계량 동기화(Statistical Synchronization)를 필요로 할 수 있다. 계층 정규화와 RMSNorm은 일반적으로 배치 통계량 동기화(Batch-statistic Synchronization)를 필요로 하지 않지만, 텐서 병렬화(Tensor Parallelism)를 통해 정규화 대상 특징 차원이 여러 장치에 걸쳐 분할되는 경우에는 추가적인 통신(Additional Communication)이 필요할 수 있다.

적절한 정규화 전략을 선택하기 위해서는 텐서 구조(Tensor Structure), 배치 크기, 시퀀스 길이, 아키텍처 깊이, 배포 요구사항(Deployment Requirement)을 고려해야 한다. 배치 정규화는 많은 합성곱 응용 분야(Convolutional Application)에서 여전히 효과적이며, 그룹 정규화는 작은 배치 조건(Small-batch Condition)에서 대안을 제공한다. 계층 정규화는 순환 표현(Recurrent Representation)과 트랜스포머 표현(Transformer Representation)에 적합하며, RMSNorm은 많은 대규모 순차 아키텍처(Large-scale Sequential Architecture)에서 계산적 장점을 제공한다.

궁극적으로 정규화는 모든 신경망에서 동일한 효과를 나타내는 보편적 연산(Universal Operation)이 아니라 아키텍처 의존적 엔지니어링 메커니즘(Architecture-dependent Engineering Mechanism)으로 이해되어야 한다. 성공적인 적용을 위해서는 적절한 통계적 차원(Statistical Dimension)의 선택, 정규화 배치 위치의 결정, 작업 관련 정보(Task-relevant Information)의 보존, 다른 아키텍처 구성요소(Architectural Component)와의 상호작용 평가(Evaluation)가 필요하다. 이러한 고려사항은 안정적이고 효율적이며 신뢰할 수 있는 신경망 학습과 배포(Neural Network Training and Deployment)를 위한 기반(Foundation)을 형성한다.

## 08.07 Practical Normalization Guide

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

실용적인 정규화 전략(Practical Normalization Strategy)은 입력 데이터(Input Data)의 수치적 특성(Numerical Characteristic), 신경망(Neural Network)의 구조, 의도된 응용 분야(Application)의 요구사항(Requirement)을 이해하는 것에서 시작한다. 앞서 다룬 입력 표준화(Input Standardization), 활성화 정규화(Activation Normalization), 아키텍처별 정규화(Architecture-specific Normalization)를 기반으로, 본 가이드는 정규화 기법(Normalization Technique)의 선택, 설정(Configuration), 검증(Validation), 배포(Deployment)를 위한 실용적인 엔지니어링 원칙(Engineering Principle)을 제시한다.

첫 번째 고려사항은 정규화(Normalization)가 입력 수준(Input Level), 신경망의 중간 계층(Intermediate Layer), 또는 두 위치 모두에서 필요한지를 판단하는 것이다. 입력 정규화(Input Normalization)는 데이터가 모델에 입력되기 전에 일관된 수치적 조건(Numerical Condition)을 형성하는 반면, 활성화 정규화는 순전파(Forward Propagation) 과정에서 생성되는 표현(Representation)을 조절한다. 이러한 연산(Operation)은 상호 보완적인 문제(Complementary Problem)를 해결하며, 자동으로 서로를 대체할 수 있는 방법으로 간주해서는 안 된다.

입력 표준화는 일반적으로 수치적 규모(Numerical Scale)가 상당히 다른 연속형 수치 특징(Continuous Numerical Feature)을 처리하기 위한 적절한 출발점이다. 특징 평균(Feature Mean)과 표준편차(Standard Deviation)는 반드시 학습 데이터셋(Training Dataset)에서만 추정해야 하며, 이후 검증(Validation), 테스트(Test), 추론(Inference) 과정에서 동일하게 재사용해야 한다. 평가 데이터셋(Evaluation Dataset)에서 이러한 통계량(Statistics)을 독립적으로 계산하면 데이터 누출(Data Leakage)이 발생하거나 개발 환경(Development Environment)과 배포 환경(Deployment Environment) 사이에 불일치(Inconsistency)가 발생할 수 있다.

전처리 전략(Preprocessing Strategy)은 각 입력 특징(Input Feature)의 통계적 특성(Statistical Characteristic)과 물리적 의미(Physical Meaning)를 반영해야 한다. 표준화(Standardization)는 많은 연속형 변수(Continuous Variable)에 적합한 반면, 극단적인 이상치(Extreme Outlier)를 포함하는 분포(Distribution)에는 강건 스케일링(Robust Scaling)이 더 적합할 수 있다. 제한된 수치적 범위(Bounded Numerical Range)가 필요한 경우 최소-최대 스케일링(Min-max Scaling)이 유용할 수 있다. 범주형 변수(Categorical Variable), 이진 지표(Binary Indicator), 물리적으로 교정된 측정값(Physically Calibrated Measurement)은 무분별한 정규화 대신 별도의 고려가 필요하다.

이미지 데이터(Image Data)를 처리할 때 정규화는 픽셀 강도 범위(Pixel Intensity Range), 색상 채널 통계량(Color Channel Statistics), 선택된 아키텍처의 전처리 요구사항(Preprocessing Requirement)을 고려해야 한다. 사전 학습된 컴퓨터 비전 모델(Pretrained Computer Vision Model)은 특정 입력 스케일링(Input Scaling)과 채널별 정규화 매개변수(Channel-wise Normalization Parameter)를 요구하는 경우가 많다. 적절한 적응(Adaptation) 없이 이러한 규약(Convention)을 벗어나면 전이된 표현(Transferred Representation)의 효과가 감소하고 예측 성능(Predictive Performance)이 저하될 수 있다.

충분한 대표성을 가진 미니배치(Representative Mini-batch)로 동작하는 일반적인 합성곱 신경망(Convolutional Neural Network, CNN)의 경우 배치 정규화(Batch Normalization)는 합리적인 초기 선택(Initial Choice)을 제공한다. 일반적인 설정에서는 합성곱 변환(Convolutional Transformation)과 비선형 활성화 함수(Nonlinear Activation Function) 사이에 정규화를 배치한다. 그럼에도 불구하고 잔차 아키텍처(Residual Architecture)와 특수한 합성곱 블록(Specialized Convolutional Block)은 효과적인 정보 전파(Information Propagation)와 기울기 안정성(Gradient Stability)을 보존하기 위해 대안적인 구성 방식(Alternative Arrangement)을 필요로 할 수 있다.

GPU 메모리(GPU Memory) 또는 입력 해상도(Input Resolution)로 인해 사용 가능한 배치 크기(Batch Size)가 제한되는 경우, 배치 정규화의 대안으로 그룹 정규화(Group Normalization)를 고려해야 한다. 그룹 정규화는 개별 샘플(Individual Sample) 내부에서 독립적으로 통계량을 계산하므로 미니배치 구성(Mini-batch Composition)에 대한 의존성(Dependency)을 제거한다. 이러한 특성은 객체 검출(Object Detection), 의미론적 분할(Semantic Segmentation), 3차원 인식(Three-dimensional Perception), 메모리 집약적 생성 모델링(Memory-intensive Generative Modeling)에서 특히 유용하다.

그룹 정규화에서 그룹 수(Number of Groups)는 사용 가능한 채널 차원(Channel Dimension)과 아키텍처 요구사항(Architectural Requirement)에 따라 선택해야 한다. 채널 수(Number of Channels)가 허용하는 경우 32개의 그룹을 사용하는 설정은 일반적으로 활용되는 출발점이지만, 모든 상황에서 최적의 설정(Optimal Configuration)은 아니다. 각 그룹은 의미 있는 통계적 계산(Statistical Computation)을 수행하기에 충분한 요소(Element)를 포함해야 하며, 일반적으로 채널 수는 그룹 수로 나누어떨어져야 한다.

인스턴스별 외관 통계량(Instance-specific Appearance Statistics)을 억제하는 것이 학습 목표(Learning Objective)에 기여하는 경우 인스턴스 정규화(Instance Normalization)를 고려해야 한다. 신경망 스타일 전이(Neural Style Transfer)와 특정 이미지 생성 작업(Image Generation Task)은 이러한 특성의 이점을 얻을 수 있다. 그러나 밝기 측정(Brightness Measurement), 표면 검사(Surface Inspection), 재료 식별(Material Identification), 정량적 이미지 분석(Quantitative Image Analysis)과 관련된 응용 분야에서는 정규화가 통계적으로 의미 있는 정보(Statistically Meaningful Information)를 제거할 수 있으므로 신중한 평가(Evaluation)가 필요하다.

순환 신경망(Recurrent Neural Network, RNN)의 경우 계층 정규화(Layer Normalization)는 미니배치 내부의 다른 시퀀스(Sequence)와 독립적으로 동작하기 때문에 일반적인 배치 정규화보다 적합한 경우가 많다. 은닉 특징 차원(Hidden Feature Dimension)에 걸친 정규화는 샘플 간에 공유되는 통계량(Shared Statistics)을 요구하지 않으면서 순환 변환(Recurrent Transformation)을 조절할 수 있다. 순환 셀(Recurrent Cell) 내부의 정규화 배치 위치(Normalization Placement)는 게이팅 메커니즘(Gating Mechanism)과 장기 기억 표현(Long-term Memory Representation)의 기능을 보존해야 한다.

트랜스포머 아키텍처(Transformer Architecture)는 일반적으로 개별 토큰(Individual Token)의 은닉 특징 차원에 걸쳐 계층 정규화 또는 제곱평균제곱근 정규화(Root Mean Square Normalization, RMSNorm)를 사용한다. 계층 정규화는 평균 중심화(Mean Centering)와 분산 스케일링(Variance Scaling)을 모두 제공하는 반면, RMSNorm은 명시적인 평균 차감(Explicit Mean Subtraction) 없이 표현의 크기(Representation Magnitude)를 조절한다. 기법의 선택은 아키텍처 호환성(Architectural Compatibility), 계산 효율성(Computational Efficiency), 학습 안정성(Training Stability), 기존 사전 학습 모델 설정(Pretrained Model Configuration)의 요구사항을 고려해야 한다.

잔차 연결(Residual Connection)이 존재하는 경우 정규화의 배치 위치는 특히 중요하다. 선행 정규화(Pre-Normalization)는 상대적으로 직접적인 잔차 경로(Residual Pathway)를 유지함으로써 심층 트랜스포머 아키텍처(Deep Transformer Architecture)에서 유리한 기울기 전파(Gradient Propagation)를 제공하는 경우가 많다. 후행 정규화(Post-Normalization)는 결합된 잔차 표현(Combined Residual Representation)을 조절하지만, 더욱 신중한 최적화(Optimization)를 필요로 할 수 있다. 두 설정 모두 초기화(Initialization), 잔차 스케일링(Residual Scaling), 아키텍처 깊이(Architectural Depth)와 독립적으로 선택해서는 안 된다.

정규화 축(Normalization Axis)을 올바르게 식별하는 것은 신뢰할 수 있는 구현(Reliable Implementation)을 위해 필수적이다. 합성곱 신경망의 배치 정규화는 일반적으로 각 채널에 대해 배치 차원(Batch Dimension)과 공간 차원(Spatial Dimension)에 걸쳐 통계량을 집계한다. 인스턴스 정규화는 각 샘플과 채널 내부의 공간 차원에 걸쳐 동작하는 반면, 계층 정규화와 RMSNorm은 일반적으로 개별 표현의 선택된 특징 차원(Feature Dimension)에 걸쳐 동작한다.

정규화 계층(Normalization Layer)을 구현하기 전에 텐서 배치 규약(Tensor Layout Convention)을 검증해야 한다. 서로 다른 프레임워크(Framework)와 계산 아키텍처(Computational Architecture)는 합성곱 특징(Convolutional Feature)을 NCHW 또는 NHWC 배치 구조(Layout)를 사용하여 표현할 수 있으며, 순차 모델(Sequential Model)은 일반적으로 배치 차원, 시퀀스 차원(Sequence Dimension), 은닉 차원(Hidden Dimension)을 사용한다. 의도하지 않은 축(Unintended Axis)에 정규화를 적용하면 수학적으로 유효한 계산(Mathematically Valid Computation)이 수행되더라도 모델의 의도된 통계적 동작(Statistical Behavior)을 위반할 수 있다.

학습 가능한 아핀 매개변수(Learnable Affine Parameter) 역시 의도적으로 설정해야 한다. 스케일링 매개변수(Scaling Parameter)는 일반적으로 1로 초기화하며, 가산 이동 매개변수(Additive Shifting Parameter)는 일반적으로 0으로 초기화한다. 이러한 초기값(Initial Value)은 정규화된 표현(Normalized Representation)이 불필요한 추가 스케일링(Additional Scaling)이나 이동(Displacement) 없이 후속 변환(Subsequent Transformation)에 입력될 수 있도록 한다. 특수한 잔차 초기화 전략(Specialized Residual Initialization Strategy)은 잔차 분기(Residual Branch)의 초기 기여도(Initial Contribution)를 조절하기 위해 의도적으로 다른 값을 사용할 수 있다.

일반적으로 엡실론(Epsilon)으로 표현되는 수치적 안정성 상수(Numerical Stability Constant)는 0으로 나누는 연산(Division by Zero)을 방지하고 활성화 분산(Activation Variance) 또는 제곱평균제곱근 크기(Root Mean Square Magnitude)가 극도로 작아질 때 발생하는 불안정성(Instability)을 제한한다. 정규화 방법과 프레임워크에 따라 10⁻⁵ 또는 10⁻⁶과 같은 값이 자주 사용된다. 엡실론은 수치적 정밀도(Numerical Precision), 활성화 크기(Activation Magnitude), 구현별 동작(Implementation-specific Behavior)을 고려하여 선택해야 한다.

혼합 정밀도 학습(Mixed-precision Training)은 분산 추정(Variance Estimation)과 활성화값 제곱 계산(Squared Activation Computation)이 감소된 수치적 정밀도(Reduced Numerical Precision)에 민감할 수 있으므로 정규화 통계량에 대한 특별한 주의를 요구한다. 더 높은 정밀도의 산술 연산(Higher-precision Arithmetic)을 사용하여 통계적 축약 연산(Statistical Reduction)을 누적하면 오버플로(Overflow), 언더플로(Underflow), 반올림 오차(Rounding Error)를 감소시킬 수 있다. 프레임워크에서 제공하는 정규화 구현(Framework-provided Normalization Implementation)과 최적화된 계산 커널(Optimized Computational Kernel)은 일반적으로 검증되지 않은 사용자 정의 구현(Unverified Custom Implementation)보다 신뢰할 수 있는 동작을 제공한다.

배치 정규화는 학습 모드(Training Mode)와 평가 모드(Evaluation Mode)에 대한 명시적인 관리(Explicit Management)를 필요로 한다. 학습 과정에서 정규화는 일반적으로 현재 미니배치 통계량(Current Mini-batch Statistics)을 사용하고 누적 추정값(Running Estimate)을 갱신한다. 일반적인 추론 과정에서는 축적된 누적 통계량(Accumulated Running Statistics)이 사용된다. 모델을 평가 모드로 전환하지 않으면 예측값(Prediction)이 예상치 못하게 배치 구성에 의존하고 배포 결과(Deployment Result)에 불일치가 발생할 수 있다.

배치 정규화에서 사용되는 유효 배치 크기(Effective Batch Size)는 기울기 누적(Gradient Accumulation)을 통해 달성되는 유효 배치 크기와 구분해야 한다. 여러 순전파 단계(Forward Pass)에 걸쳐 기울기(Gradient)를 누적하더라도 각 단계의 정규화 통계량이 자동으로 결합되는 것은 아니다. 결과적으로 작은 물리적 미니배치(Small Physical Mini-batch)를 사용하는 모델은 누적된 최적화 배치(Accumulated Optimization Batch)가 상대적으로 크더라도 여전히 신뢰성이 낮은 배치 정규화 추정값(Batch Normalization Estimate)을 경험할 수 있다.

분산 학습(Distributed Training)은 여러 계산 장치(Computing Device)에서 배치 정규화가 독립적으로 적용되는 경우 추가적인 고려사항(Additional Consideration)을 발생시킨다. 로컬 배치(Local Batch)는 신뢰할 수 있는 통계량(Reliable Statistics)을 생성하기에 충분한 대표성을 가진 관측값(Representative Observation)을 포함하지 못할 수 있다. 동기화 배치 정규화(Synchronized Batch Normalization, SyncBN)는 여러 장치에 걸쳐 통계량을 집계하여 잠재적으로 신뢰성(Reliability)을 향상시킬 수 있지만, 추가적인 통신(Additional Communication)은 계산 오버헤드(Computational Overhead)를 발생시키고 학습 처리량(Training Throughput)을 감소시킬 수 있다.

전이 학습(Transfer Learning)은 사전 학습 모델(Pretrained Model)에서 상속된 정규화 계층에 대한 신중한 처리를 필요로 한다. 대상 데이터셋(Target Dataset)이 작거나 원래 학습 분포(Original Training Distribution)와 상당히 다른 경우, 배치 정규화 통계량을 갱신하는 것은 적응 성능(Adaptation Performance)을 향상시키거나 이전에 학습된 표현(Previously Learned Representation)을 불안정하게 만들 수 있다. 누적 통계량 고정(Freezing Running Statistics), 아핀 매개변수 갱신(Updating Affine Parameters), 통계량 재교정(Recalibrating Statistics)은 실험적으로 평가해야 하는 대안적인 전략(Alternative Strategy)에 해당한다.

정규화는 독립적인 아키텍처 구성요소(Isolated Architectural Component)로 취급하기보다는 최적화 하이퍼파라미터(Optimization Hyperparameter)와 함께 설정해야 한다. 정규화 계층을 도입하거나 교체하면 기울기 크기(Gradient Magnitude), 매개변수 민감도(Parameter Sensitivity), 유효 학습률(Effective Learning Rate)이 변경될 수 있다. 따라서 정규화 전략이 크게 변경된 이후에는 학습률 스케줄(Learning Rate Schedule), 초기화 방법(Initialization Method), 기울기 클리핑 임계값(Gradient Clipping Threshold), 최적화 알고리즘 설정(Optimizer Setting)을 조정해야 할 수 있다.

실제 모델 개발(Practical Model Development) 과정에서는 정규화와 규제(Regularization) 사이의 관계도 고려해야 한다. 배치 정규화는 미니배치 통계량의 변화를 통해 암묵적 규제(Implicit Regularization)를 도입할 수 있지만, 이러한 효과가 충분한 일반화(Generalization)를 보장하는 것은 아니다. 가중치 감쇠(Weight Decay), 드롭아웃(Dropout), 데이터 증강(Data Augmentation), 조기 종료(Early Stopping)는 불필요하다고 가정하기보다는 관측된 학습 동작(Training Behavior)과 검증 동작(Validation Behavior)에 따라 설정해야 한다.

진단 모니터링(Diagnostic Monitoring)은 정규화의 효과(Effectiveness)에 대한 유용한 정보를 제공한다. 활성화 평균(Activation Mean), 표준편차, 제곱평균제곱근 크기, 기울기 노름(Gradient Norm), 매개변수 분포(Parameter Distribution)는 대표적인 신경망 계층(Representative Network Layer)에서 기록할 수 있다. 지속적으로 나타나는 극단적인 수치값(Persistent Numerical Extreme), 비유한값(Nonfinite Value), 특징 분산 붕괴(Collapsed Feature Variance), 계층 간 과도한 차이(Excessive Inter-layer Difference)는 부적절한 정규화 설정(Inappropriate Normalization Setting)이나 더 광범위한 아키텍처 문제(Architectural Problem)를 나타낼 수 있다.

학습이 불안정해지는 경우 정규화 관련 문제(Normalization-related Problem)를 체계적으로 조사해야 한다. 잘못된 텐서 차원(Incorrect Tensor Dimension), 부적절한 정규화 축(Inappropriate Normalization Axis), 불충분한 통계적 샘플(Insufficient Statistical Sample), 불안정한 누적 추정값(Unstable Running Estimate), 부적합한 엡실론 값(Unsuitable Epsilon Value)은 일반적인 문제 발생 원인(Common Source of Difficulty)에 해당한다. 중간 활성화값(Intermediate Activation)을 검사하고 학습 모드 출력(Training-mode Output)과 평가 모드 출력(Evaluation-mode Output)을 비교하면 예상치 못한 모델 동작(Unexpected Model Behavior)의 근본 원인(Underlying Cause)을 식별하는 데 도움이 된다.

통제된 제거 실험(Controlled Ablation Experiment)은 특정 정규화 기법이 측정 가능한 이점(Measurable Benefit)을 제공하는지 판단하는 데 유용하다. 대안적인 설정(Alternative Configuration)은 일관된 데이터셋(Consistent Dataset), 초기화 절차(Initialization Procedure), 최적화 예산(Optimization Budget), 평가 프로토콜(Evaluation Protocol)을 사용하여 비교해야 한다. 관련 측정 지표(Measurement Metric)에는 수렴 속도(Convergence Speed), 검증 정확도(Validation Accuracy), 기울기 안정성, 강건성(Robustness), 메모리 사용량(Memory Consumption), 학습 처리량, 추론 지연시간(Inference Latency)이 포함된다.

배포 요구사항(Deployment Requirement)은 모델 개발의 초기 단계부터 정규화 기법의 선택에 영향을 미쳐야 한다. 고정된 누적 통계량(Fixed Running Statistics)을 사용하는 배치 정규화는 앞선 합성곱 변환 또는 선형 변환(Linear Transformation)에 통합(Folding)될 수 있는 경우가 많으며, 이를 통해 추론 오버헤드(Inference Overhead)를 감소시킬 수 있다. 계층 정규화, 그룹 정규화, 입력 통계량(Input Statistics)을 사용하는 인스턴스 정규화, RMSNorm은 일반적으로 입력 의존적 계산(Input-dependent Computation)을 필요로 하므로 동일한 방식의 정적 매개변수 통합(Static Parameter Folding)을 통해 제거할 수 없다.

모델 내보내기(Model Export)와 하드웨어 가속(Hardware Acceleration)은 추가적인 구현 요구사항(Implementation Requirement)을 발생시킨다. 모델이 학습 프레임워크(Training Framework), 추론 엔진(Inference Engine), 배포 플랫폼(Deployment Platform) 사이에서 변환될 때 정규화 연산은 수치적 일관성(Numerical Consistency)을 유지해야 한다. 연산자 지원(Operator Support), 텐서 배치 변환(Tensor Layout Transformation), 양자화 동작(Quantization Behavior), 커널 가용성(Kernel Availability)은 대표 입력(Representative Input)을 사용하고 원본 모델 출력(Original Model Output)과 비교함으로써 검증해야 한다.

재현성(Reproducibility)을 확보하기 위해서는 정규화 설정을 전체 모델 명세(Complete Model Specification)의 일부로 문서화해야 한다. 기록되는 정보에는 전처리 통계량(Preprocessing Statistics), 정규화 유형(Normalization Type), 정규화 대상 차원(Normalized Dimension), 엡실론 값(Epsilon Value), 아핀 매개변수 설정(Affine Parameter Setting), 그룹 수, 누적 통계량 설정(Running-statistic Configuration), 계층 배치 위치(Layer Placement)가 포함되어야 한다. 이러한 세부사항을 모델 체크포인트(Model Checkpoint)와 함께 저장하면 재학습(Retraining), 평가, 배포 과정에서 발생할 수 있는 불일치를 방지하는 데 도움이 된다.

궁극적으로 효과적인 정규화(Effective Normalization)는 작업 관련 정보(Task-relevant Information)를 불필요하게 제거하거나 계산 복잡성(Computational Complexity)을 증가시키지 않으면서 최적화를 개선하는 통계적 변환(Statistical Transformation)을 선택하는 데 달려 있다. 실용적인 엔지니어링 워크플로(Practical Engineering Workflow)는 아키텍처를 고려한 선택(Architecture-aware Selection), 올바른 구현(Correct Implementation), 체계적인 진단(Systematic Diagnostics), 통제 실험(Controlled Experimentation), 배포 검증(Deployment Verification)을 결합한다. 정규화는 전체 신경망 시스템(Complete Neural Network System)에서 명확한 목적을 가지고 설계된 구성요소(Intentionally Designed Component)로 유지되어야 한다.
