**Volume 18. Neural Networks**

# 07. Initialization

## 07.00 Why Initialization Matters

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

초기화(Initialization)는 학습이 시작되기 전에 학습 가능한 매개변수(Trainable Parameters)의 초기값을 결정하는 신경망 설계(Neural Network Design)의 기본적인 과정이다. 이러한 매개변수는 주로 가중치(Weights)와 편향(Biases)을 포함하며, 입력 정보가 신경망 전체에서 어떻게 변환되는지에 영향을 미친다. 최적화 알고리즘(Optimization Algorithm)이 이후 이러한 매개변수를 갱신하지만, 초기 구성(Initial Configuration)은 학습 안정성(Training Stability), 수렴 속도(Convergence Speed), 달성 가능한 모델 성능(Model Performance)에 상당한 영향을 미친다.

신경망(Neural Network)은 아키텍처(Architecture)가 구성되었다고 해서 자동으로 의미 있는 표현(Representation)을 획득하지 않는다. 학습이 시작되기 전에 매개변수는 정보 전파(Information Propagation)와 기울기 계산(Gradient Computation)에 적합한 수치적 조건(Numerical Conditions)을 형성해야 한다. 초기화는 이러한 시작 조건을 제공함으로써 초기의 학습되지 않은 계산 구조(Computational Structure)를 데이터로부터 복잡한 관계를 학습할 수 있는 시스템으로 점진적으로 변환하도록 한다.

초기화의 중요성은 신경망의 최적화 지형(Optimization Landscape)을 고려할 때 특히 명확해진다. 많은 전통적인 최적화 문제(Classical Optimization Problem)와 달리 딥러닝 목적함수(Deep Learning Objective)는 일반적으로 비볼록(Nonconvex)이며, 수많은 안장점(Saddle Point), 평탄 영역(Flat Region), 지역 최솟값(Local Minimum)을 포함한다. 아키텍처, 데이터셋(Dataset), 손실함수(Loss Function), 최적화 알고리즘이 동일하더라도 서로 다른 초기 매개변수 구성은 상이한 최적화 경로(Optimization Trajectory)를 형성할 수 있다.

가중치 초기화(Weight Initialization)의 주요 목적 중 하나는 대칭성 파괴(Symmetry Breaking)이다. 은닉층(Hidden Layer)의 모든 뉴런(Neuron)이 동일한 초기 가중치와 편향을 가지면 동일한 출력을 생성하고 역전파(Backpropagation) 과정에서 동일한 기울기(Gradient)를 전달받을 수 있다. 결과적으로 이러한 뉴런은 학습 과정 전체에서 기능적으로 동일한 상태를 유지하여 신경망의 표현 능력(Representational Capacity)을 충분히 활용하지 못하게 된다. 무작위 초기화(Random Initialization)는 뉴런 사이에 차이를 도입하여 다양한 특징 학습(Feature Learning)을 촉진한다.

따라서 모든 가중치를 0으로 초기화하는 것은 일반적으로 다층 신경망(Multilayer Neural Network)에 적합하지 않다. 영 초기화(Zero Initialization)는 특정 선형 모델(Linear Model)이나 편향 매개변수(Bias Parameter)에 적합할 수 있지만, 이를 은닉층의 가중치에 무분별하게 적용하면 효과적인 대칭성 파괴가 이루어지지 않고 기울기 전파(Gradient Propagation)가 방해받을 수 있다. 각 뉴런은 충분히 구별되는 매개변수로 시작해야 하며, 이를 통해 서로 다른 계산 단위(Computational Unit)가 학습 과정에서 특화된 표현(Specialized Representation)을 형성할 수 있다.

그러나 무작위 초기화만으로 성공적인 학습이 보장되는 것은 아니다. 초기 가중치 분포(Initial Weight Distribution)의 통계적 특성(Statistical Properties)은 신중하게 제어되어야 한다. 가중치가 지나치게 작으면 신호가 연속적인 계층을 통과하면서 점진적으로 감소할 수 있다. 반대로 가중치가 지나치게 크면 신호가 증폭되어 불안정한 활성화(Activation)가 발생할 수 있다. 두 상황 모두 기울기 기반 최적화(Gradient-Based Optimization)의 효과를 상당히 저하시킬 수 있다.

순전파(Forward Propagation)는 가중합(Weighted Sum), 편향 추가(Bias Addition), 비선형 활성화 함수(Nonlinear Activation Function)를 포함하는 반복적인 변환 과정에 의존한다. 심층 신경망(Deep Neural Network)에서는 개별 변환의 통계적 크기(Statistical Scale)에 존재하는 비교적 작은 차이도 여러 계층에 걸쳐 누적될 수 있다. 적절한 초기화 전략(Initialization Strategy)은 신경망 전체에서 합리적인 활성화 크기(Activation Magnitude)를 유지하여 입력 정보의 의미 있는 변화가 더 깊은 계층의 표현에서도 구별될 수 있도록 한다.

역전파(Backward Propagation)는 연쇄법칙(Chain Rule)을 사용하여 연속적인 계층을 통해 기울기를 전달하기 때문에 이와 밀접하게 관련된 문제를 발생시킨다. 반복적으로 곱해지는 미분값(Derivative)의 크기가 지속적으로 1보다 작으면 기울기가 점진적으로 사라질 수 있다. 반대로 이러한 크기가 지나치게 크면 기울기가 제어할 수 없는 수준으로 증가할 수 있다. 이러한 현상은 각각 기울기 소실 문제(Vanishing Gradient Problem)와 기울기 폭주 문제(Exploding Gradient Problem)라고 한다.

기울기 소실(Vanishing Gradient)은 앞쪽 계층이 충분한 정보를 포함하는 매개변수 갱신(Parameter Update)을 수행하지 못하도록 한다. 결과적으로 더 깊은 계층은 계속 학습하는 반면, 입력에 가까운 계층은 거의 변화하지 않을 수 있다. 이러한 동작은 계층적 특징 추출(Hierarchical Feature Extraction)을 제한하며, 심층 아키텍처가 훨씬 얕은 모델(Shallow Model)과 유사한 성능을 나타내도록 만들 수 있다. 적절한 초기화는 유용한 기울기 크기(Gradient Magnitude)를 유지하고 신경망 전체에서 학습이 이루어지도록 지원한다.

기울기 폭주(Exploding Gradient)는 또 다른 형태의 학습 불안정성(Training Instability)을 발생시킨다. 지나치게 큰 기울기는 급격한 매개변수 갱신, 손실값의 진동(Loss Oscillation), 수치적 오버플로(Numerical Overflow), 비유한 계산 결과(Nonfinite Computational Result)를 초래할 수 있다. 기울기 클리핑(Gradient Clipping)과 같은 기법이 이러한 증상을 완화할 수 있지만, 반드시 근본적인 원인까지 제거하는 것은 아니다. 적절한 초기화는 학습 시작 단계부터 불안정한 기울기 증폭(Gradient Amplification)이 발생할 가능성을 감소시킨다.

초기화와 활성화 함수(Activation Function) 사이의 관계는 특히 중요하다. 시그모이드 함수(Sigmoid Function)와 쌍곡탄젠트 함수(Hyperbolic Tangent Function)는 입력값의 크기가 지나치게 클 경우 포화 영역(Saturation Region)에 진입할 수 있다. 이러한 영역에서는 미분값이 매우 작아지므로 기울기 전파가 어려워진다. 따라서 초기화는 활성화 이전 값(Preactivation Value)이 비선형 함수에서 충분한 정보를 포함하는 미분값을 제공할 수 있는 범위 내에 유지되도록 해야 한다.

정류 선형 단위(Rectified Linear Unit, ReLU) 활성화 함수는 다른 통계적 고려사항(Statistical Considerations)을 도입한다. ReLU는 음수 입력값을 억제하기 때문에 계층을 통과하는 신호의 분포(Distribution)와 이차 모멘트(Second Moment)를 변화시킨다. 근사적으로 대칭적인 활성화 함수(Symmetric Activation Function)를 위해 설계된 초기화 방법은 이러한 동작을 충분히 보상하지 못할 수 있다. 따라서 안정적인 정보 전파를 유지하기 위해 활성화 함수별 초기화 전략(Activation-Specific Initialization Strategy)이 필요한 경우가 많다.

뉴런으로 들어오고 나가는 연결의 개수 역시 적절한 초기화 크기(Initialization Scale)에 영향을 미친다. 이러한 수량은 일반적으로 입력 연결 수(Fan-in)와 출력 연결 수(Fan-out)라고 한다. 많은 독립적인 입력을 전달받는 뉴런은 상대적으로 적은 입력을 전달받는 뉴런보다 더 큰 활성화 분산(Activation Variance)을 누적할 수 있다. 연결 개수에 따라 초기 가중치의 크기를 조정하면 서로 다른 차원(Dimension)을 가진 계층 사이에서도 비교적 일관된 수치적 동작(Numerical Behavior)을 유지할 수 있다.

분산 보존(Variance Preservation)은 널리 사용되는 여러 초기화 방법의 이론적 기반(Theoretical Foundation)을 제공한다. 입력 분포(Input Distribution), 가중치 독립성(Weight Independence), 활성화 동작(Activation Behavior)에 관한 단순화된 가정하에서 계층 출력의 분산(Variance) 또는 이차 모멘트는 해당 입력의 통계적 특성으로부터 추정할 수 있다. 초기화 방법은 이러한 관계를 활용하여 체계적인 신호 감쇠(Signal Attenuation) 또는 신호 증폭(Signal Amplification)을 감소시키는 가중치 분포를 선택한다.

글로럿 초기화(Glorot Initialization)라고도 알려진 자비에 초기화(Xavier Initialization)는 초기 가중치 크기를 결정할 때 입력 연결 수와 출력 연결 수를 모두 고려함으로써 이러한 문제를 해결한다. 특히 근사적으로 대칭적인 활성화 함수를 사용하는 신경망에서 순방향 활성화 전파(Forward Activation Propagation)와 역방향 기울기 전파(Backward Gradient Propagation) 사이의 균형을 유지하는 것을 목표로 한다. 이러한 접근법은 고정된 분산을 가진 임의의 무작위 값을 할당하는 방식보다 체계적인 대안을 제공한다.

카이밍 초기화(Kaiming Initialization)라고도 알려진 헤 초기화(He Initialization)는 분산 보존 원리(Variance-Preserving Principle)를 정류 활성화 함수(Rectified Activation Function)를 사용하는 신경망으로 확장한다. ReLU 및 관련 비선형 함수(Nonlinear Function)의 통계적 영향을 고려함으로써 연속적인 계층에서 적절한 신호 크기를 유지하도록 지원한다. 이러한 초기화 방법의 발전은 초기화가 보편적인 단일 절차로 취급되기보다는 신경망의 수학적 특성(Mathematical Characteristics)에 따라 선택되어야 하는 이유를 보여준다.

더 발전된 초기화 접근법(Advanced Initialization Approach)은 개별 가중치의 분산을 넘어 구조적 특성(Structural Properties)을 고려한다. 직교 초기화(Orthogonal Initialization)는 직교 또는 준직교 특성(Orthogonal or Semi-Orthogonal Properties)을 가진 가중치 행렬(Weight Matrix)을 구성하여 서로 다른 방향에서 발생하는 신호 증폭을 제어하도록 지원한다. 계층별 순차 단위 분산 초기화(Layer-Sequential Unit-Variance Initialization, LSUV)는 대표적인 입력 데이터(Representative Input Data)를 사용하여 계층의 가중치를 추가로 조정함으로써 학습 전에 근사적으로 단위 분산(Unit Variance)을 갖는 활성화를 형성한다.

편향 초기화(Bias Initialization)는 뉴런 변환(Neuronal Transformation)의 초기 오프셋(Initial Offset)을 결정함으로써 보완적인 역할을 수행한다. 무작위로 초기화된 가중치가 이미 대칭성 파괴를 제공하는 경우 편향에는 영 초기화가 적합한 경우가 많다. 그러나 특정 아키텍처와 예측 작업(Prediction Task)에서는 예상 출력 분포(Expected Output Distribution), 활성화 동작 또는 특정 계산 구성요소(Computational Component)의 원하는 초기 동작 조건(Initial Operating Condition)을 반영하는 특수한 편향값을 사용함으로써 이점을 얻을 수 있다.

초기화는 최적화 알고리즘, 학습률(Learning Rate), 정규화 기법(Normalization Technique), 아키텍처 패턴(Architectural Pattern)과도 상호작용한다. 적응형 최적화 알고리즘(Adaptive Optimizer)은 매개변수별 갱신 크기(Update Magnitude)를 조정할 수 있으며, 정규화 계층(Normalization Layer)은 학습 과정에서 활성화 분포(Activation Distribution)를 조절할 수 있다. 그럼에도 불구하고 이러한 메커니즘이 초기 조건에 대한 민감도(Sensitivity to Initial Conditions)를 완전히 제거하는 것은 아니다. 이러한 기법의 효과는 학습 시작 단계부터 수치적으로 적절한 신호와 기울기를 전달받는 것에 의존하는 경우가 많다.

공학적 관점(Engineering Perspective)에서 초기화는 모델 구성(Model Configuration)과 실험 재현성(Experimental Reproducibility)의 명시적인 구성요소로 취급되어야 한다. 초기화 방법, 분포 매개변수(Distribution Parameter), 난수 시드(Random Seed), 프레임워크 설정(Framework Configuration)을 기록하면 서로 다른 학습 실행(Training Run) 사이에서 의미 있는 비교를 수행할 수 있다. 초기 활성화 통계(Initial Activation Statistics), 기울기 노름(Gradient Norm), 초기 손실 동작(Early Loss Behavior)을 모니터링하면 상당한 계산 자원(Computational Resource)이 소비되기 전에 구성상의 문제를 발견할 수도 있다.

궁극적으로 효과적인 초기화는 신경망 학습(Neural Network Learning)이 이루어지는 수치적 기반(Numerical Foundation)을 확립한다. 초기화는 대칭성 파괴를 촉진하고, 정보 흐름(Information Flow)을 보존하며, 안정적인 기울기 전파를 지원하고, 최적화 조건(Optimization Conditions)을 개선한다. 어떠한 초기화 방법도 성공적인 수렴(Convergence)이나 일반화(Generalization)를 보장하지는 않지만, 아키텍처와 활성화 함수에 적합한 접근법을 선택하는 것은 신뢰할 수 있는 딥러닝 개발(Deep Learning Development)을 위한 필수적인 요소이다.

## 07.01 Random Normal and Uniform Init [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

무작위 정규 초기화(Random Normal Initialization)와 무작위 균등 초기화(Random Uniform Initialization)는 신경망(Neural Network)의 학습 가능한 매개변수(Trainable Parameters)에 초기값을 할당하는 기본적인 기법이다. 모든 가중치(Weights)를 동일한 상수로 설정하는 대신, 이러한 방법은 사전에 정의된 확률분포(Probability Distribution)로부터 값을 생성한다. 주요 목적은 뉴런(Neuron) 사이의 대칭성(Symmetry)을 파괴하면서 순전파(Forward Propagation), 역전파(Backward Propagation), 후속 최적화(Optimization)에 적합한 수치적 조건(Numerical Conditions)을 확립하는 것이다.

무작위 초기화(Random Initialization)는 동일한 계층(Layer) 내의 개별 뉴런이 서로 다른 매개변수 구성(Parameter Configuration)으로 시작할 수 있도록 한다. 뉴런이 동일한 입력 데이터(Input Data)를 전달받더라도 서로 다른 초기 가중치는 상이한 가중합(Weighted Sum)과 활성화 값(Activation Value)을 생성한다. 역전파 과정에서 이러한 차이는 일반적으로 서로 다른 기울기(Gradient)와 매개변수 갱신(Parameter Update)으로 이어지며, 개별 뉴런이 특화된 표현(Specialized Representation)을 형성하고 신경망의 전체 학습 능력(Learning Capacity)에 기여하도록 한다.

무작위 정규 초기화는 일반적으로 가우시안 분포(Gaussian Distribution)라고도 하는 정규분포(Normal Distribution)에서 표본을 추출하여 가중치 값을 생성한다. 이러한 분포는 평균(Mean)과 표준편차(Standard Deviation)로 특징지어진다. 평균은 표본값의 중심 위치(Central Location)를 결정하고, 표준편차는 값의 산포(Dispersion)를 제어한다. 신경망 초기화에서는 초기 가중 변환(Weighted Transformation)에 체계적인 양수 또는 음수 방향의 편향이 도입되는 것을 방지하기 위해 일반적으로 평균을 0으로 설정한다.

정규분포는 대부분의 표본값(Sampled Value)을 평균 주변에 집중시키면서 상대적으로 큰 양수와 음수가 점차 감소하는 확률로 발생하도록 한다. 표준편차가 작으면 대부분의 초기 가중치(Initial Weight)가 0에 가까운 값을 유지한다. 표준편차를 증가시키면 더 넓은 범위의 초기값(Initial Value)이 생성된다. 따라서 적절한 표준편차를 선택하는 것은 신경망을 통해 전달되는 신호 크기(Signal Magnitude)를 제어하는 데 필수적이다.

무작위 균등 초기화는 지정된 구간(Interval)에서 정의되는 연속 균등분포(Continuous Uniform Distribution)로부터 가중치 값을 생성한다. 선택된 범위 내에서 동일한 길이를 가진 모든 부분 구간(Subinterval)은 표본값을 포함할 확률이 동일하다. 평균 주변에 확률이 집중되는 정규분포와 달리, 균등분포(Uniform Distribution)는 유한한 구간 전체에서 일정한 확률밀도(Probability Density)를 유지하며 지정된 경계(Boundary) 외부의 값은 생성하지 않는다.

균등 초기화(Uniform Initialization)는 일반적으로 음수 a에서 양수 a까지 확장되는 대칭 구간(Symmetric Interval)을 사용하며, 여기서 a는 가중치의 최대 절댓값(Maximum Absolute Value)을 나타낸다. 이러한 구성은 기댓값(Expected Value)이 0이고 분산(Variance)이 a의 제곱을 3으로 나눈 값이 되도록 한다. 개발자는 구간의 경계를 조정함으로써 무한한 분포 꼬리(Unbounded Distribution Tail)를 도입하지 않고 초기 가중치의 통계적 산포(Statistical Dispersion)와 최대 크기(Maximum Magnitude)를 직접 제어할 수 있다.

정규 초기화(Normal Initialization)와 균등 초기화의 차이는 주로 확률분포의 형태(Distribution Shape)와 통계적 특성(Statistical Characteristics)에 있다. 정규 초기화는 중심 주변에서 더 많은 값을 생성하고 때때로 상대적으로 큰 값을 생성하는 반면, 균등 초기화는 유한 구간(Finite Interval) 전체에 걸쳐 값을 균등하게 분포시킨다. 두 방법 모두 효과적인 대칭성 파괴(Symmetry Breaking)를 제공할 수 있지만, 그 효과는 선택된 분포 매개변수(Distribution Parameter)에 크게 의존한다.

정규 초기화와 균등 초기화 사이의 의미 있는 비교(Meaningful Comparison)를 수행하려면 통계적 크기(Statistical Scale)를 제어해야 한다. 평균이 0이고 표준편차가 시그마(Sigma)인 정규분포는 시그마의 제곱과 동일한 분산을 가진다. 음수 및 양수 방향으로 3의 제곱근에 시그마를 곱한 값을 경계로 설정한 대칭 균등분포(Symmetric Uniform Distribution)는 동일한 이론적 분산(Theoretical Variance)을 가진다. 이러한 분산을 일치시키면 전체 가중치 크기(Weight Magnitude)의 차이보다 분포 형태 자체의 영향을 분리하여 분석할 수 있다.

초기 가중치 크기(Initial Weight Scale)는 순전파의 통계적 동작(Statistical Behavior)에 직접적인 영향을 미친다. 각 뉴런은 활성화 함수(Activation Function)를 적용하기 전에 입력값의 가중 결합(Weighted Combination)을 계산한다. 적절한 독립성 조건(Independence Condition)을 가정하고 평균이 0인 분포에서 가중치를 독립적으로 표본 추출하면, 결과적으로 생성되는 가중합의 분산은 일반적으로 입력 연결 수(Number of Input Connections)와 가중치 분산(Weight Variance)이 증가함에 따라 증가한다.

초기 가중치가 지나치게 작으면 정보가 연속적인 계층(Successive Layer)을 통과하면서 활성화 크기(Activation Magnitude)가 점진적으로 감소할 수 있다. 충분히 깊은 신경망에서는 이러한 신호 감쇠(Signal Attenuation)로 인해 내부 표현(Internal Representation)을 서로 구별하기 어려워질 수 있다. 역전파되는 기울기(Backpropagated Gradient) 역시 극도로 작아질 수 있으며, 이는 앞쪽 계층이 의미 있는 매개변수 갱신을 수행하지 못하게 하고 학습 과정(Learning Process)을 상당히 느리게 만든다.

지나치게 큰 초기 가중치는 순전파 과정에서 신호를 증폭함으로써 반대의 문제를 발생시킨다. 큰 활성화 이전 값(Preactivation Value)은 시그모이드 함수(Sigmoid Function)와 쌍곡탄젠트 함수(Hyperbolic Tangent Function)를 미분값(Derivative)이 0에 가까워지는 포화 영역(Saturation Region)으로 이동시킬 수 있다. 다른 아키텍처(Architecture)에서는 제어되지 않은 신호 증폭(Signal Amplification)이 지나치게 큰 활성화와 기울기를 생성하여 불안정한 최적화(Unstable Optimization), 수치적 오버플로(Numerical Overflow), 학습 발산(Training Divergence)을 초래할 수 있다.

이러한 한계는 임의의 고정된 크기(Fixed Scale)를 사용하여 무작위 값을 할당하는 방식이 심층 신경망(Deep Neural Network)에 충분하지 않은 경우가 많은 이유를 보여준다. 얕은 아키텍처(Shallow Architecture)에서 적절하게 동작하는 표준편차 또는 균등분포 구간이 많은 계층을 포함하는 신경망에서는 부적합할 수 있다. 따라서 초기화 크기(Initialization Scale)는 신경망 깊이(Network Depth), 계층 차원(Layer Dimension), 활성화 함수, 입력 데이터의 통계적 특성을 고려해야 한다.

일반적으로 입력 연결 수(Fan-in)라고 하는 뉴런의 입력 연결 개수는 초기 가중치 분산(Initial Weight Variance)을 선택하는 데 유용한 기준을 제공한다. 단순화된 가정(Simplified Assumption)하에서 가중치 분산을 입력 연결 수의 역수(Reciprocal)에 근사하도록 선택하면 선형 변환(Linear Transformation)의 분산을 보존하는 데 도움이 될 수 있다. 이러한 원리는 기본적인 무작위 초기화와 더욱 체계적인 분산 보존 초기화 기법(Variance-Preserving Initialization Technique) 사이의 연결 관계를 확립한다.

출력 연결 수(Fan-out)라고 하는 출력 연결의 개수 역시 역전파 과정에서 기울기의 통계적 동작에 영향을 미치기 때문에 중요하다. 입력 연결 수와 출력 연결 수를 모두 고려하는 초기화 전략(Initialization Strategy)은 순방향 신호 보존(Forward Signal Preservation)과 역방향 기울기 보존(Backward Gradient Preservation) 사이의 균형을 유지하고자 한다. 이러한 고려사항은 자비에 초기화(Xavier Initialization)의 이론적 기반(Theoretical Foundation)을 형성하며, 헤 초기화(He Initialization)는 정류 활성화 함수(Rectified Activation Function)를 위한 추가적인 크기 조정(Scaling)을 도입한다.

따라서 정규분포와 균등분포는 그 자체로 완전한 초기화 전략이라기보다는 표본 추출 메커니즘(Sampling Mechanism)으로 이해해야 한다. 자비에 정규 초기화(Xavier Normal Initialization), 자비에 균등 초기화(Xavier Uniform Initialization), 헤 정규 초기화(He Normal Initialization), 헤 균등 초기화(He Uniform Initialization)는 모두 이러한 기본적인 확률분포를 사용하면서 특정 수학적 원리(Mathematical Principle)에 따라 분포 매개변수를 선택한다. 확률분포는 개별 값이 표본 추출되는 방식을 결정하는 반면, 크기 조정 규칙(Scaling Rule)은 의도된 통계적 동작을 결정한다.

실제 구현(Practical Implementation)에서 수치 계산 라이브러리(Numerical Computing Library)는 두 가지 확률분포를 위한 난수 생성 함수(Random Number Generation Function)를 제공한다. 넘파이(NumPy)는 정규분포 생성기(Normal Distribution Generator)를 통한 정규 표본 추출(Normal Sampling)과 균등분포 생성기(Uniform Distribution Generator)를 통한 균등 표본 추출(Uniform Sampling)을 지원한다. 개발자는 가중치 행렬(Weight Matrix)의 형태(Shape)와 함께 원하는 평균, 표준편차 또는 구간 경계를 지정함으로써 초기화를 신경망 구성(Network Construction)에 직접 통합할 수 있다.

파이토치(PyTorch), 텐서플로(TensorFlow), 잭스(JAX)와 같은 딥러닝 프레임워크(Deep Learning Framework)는 매개변수 텐서(Parameter Tensor)에 대해 동작하는 전용 초기화 유틸리티(Initialization Utility)를 제공한다. 이러한 유틸리티는 다양한 텐서 차원(Tensor Dimension), 수치 데이터 유형(Numerical Data Type), 계산 장치(Computational Device)를 지원하면서 무작위 초기화의 구현을 단순화한다. 그럼에도 불구하고 서로 다른 계층 구현(Layer Implementation)이 상이한 분포 유형(Distribution Type)과 크기 조정 규칙을 자동으로 적용할 수 있으므로 개발자는 프레임워크 기본 설정(Framework Default)을 확인해야 한다.

편향 매개변수(Bias Parameter)는 일반적으로 가중치 매개변수(Weight Parameter)와 별도로 초기화된다. 무작위로 초기화된 가중치가 이미 충분한 대칭성 파괴를 확립하는 경우, 편향을 0으로 설정하는 것이 적절한 경우가 많다. 특별한 근거 없이 편향을 무작위로 초기화하면 활성화 분포(Activation Distribution)에 불필요한 오프셋(Offset)이 도입될 수 있다. 그러나 특정 출력 분포(Output Distribution) 또는 초기 활성화 조건(Initial Activation Condition)이 필요한 경우에는 특수한 편향 초기화(Bias Initialization)가 유용할 수 있다.

재현성(Reproducibility)은 무작위 초기화를 적용할 때 고려해야 하는 또 다른 중요한 요소이다. 표본 추출된 매개변수 값은 의사난수 생성기(Pseudorandom Number Generator)의 상태에 의존하기 때문에 반복적인 학습 실행(Training Run)은 서로 다른 초기 구성(Initial Configuration)에서 시작할 수 있다. 난수 시드(Random Seed)를 설정하고 기록하면 초기화 조건(Initialization Condition)을 재현하는 데 도움이 된다. 다만 하드웨어 실행(Hardware Execution)과 프레임워크 연산(Framework Operation)에서 발생하는 추가적인 비결정성(Nondeterminism)은 최종 학습 결과(Training Result)에 여전히 영향을 미칠 수 있다.

무작위 초기화의 효과는 활성화 분포, 기울기 노름(Gradient Norm), 초기 손실값(Initial Loss Value), 초기 수렴 동작(Early Convergence Behavior)을 조사함으로써 평가할 수 있다. 여러 난수 시드에 걸쳐 정규 초기화와 균등 초기화를 비교하면 단일 학습 실행을 관찰하는 것보다 더욱 신뢰할 수 있는 평가(Reliable Assessment)를 수행할 수 있다. 이러한 실험에서는 초기화의 영향을 분리하기 위해 일관된 아키텍처, 데이터셋(Dataset), 최적화 알고리즘(Optimization Algorithm), 학습률(Learning Rate), 평가 절차(Evaluation Procedure)를 유지해야 한다.

무작위 정규 초기화와 균등 초기화는 현대 신경망 학습(Modern Neural Network Training)의 필수적인 기본 구성요소(Building Block)로 자리 잡고 있다. 이러한 방법의 효과는 단순히 다양한 매개변수 값을 생성하는 것뿐만 아니라 통계적으로 적절한 확률분포와 크기를 선택하는 것에 의존한다. 이러한 수학적 특성(Mathematical Property)을 이해하는 것은 고급 초기화 방법(Advanced Initialization Method), 안정적인 정보 전파(Stable Information Propagation), 신뢰할 수 있는 기울기 기반 최적화(Gradient-Based Optimization), 재현 가능한 딥러닝 실험(Reproducible Deep Learning Experimentation)을 위한 기반을 제공한다.

## 07.02 Xavier Glorot Initialization [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

글로럿 초기화(Glorot Initialization)라고도 알려진 자비에 초기화(Xavier Initialization)는 신경망 학습(Neural Network Training)의 안정성(Stability)과 효율성(Efficiency)을 향상하기 위해 설계된 가중치 초기화 기법(Weight Initialization Technique)이다. 2010년 자비에 글로럿(Xavier Glorot)과 요슈아 벤지오(Yoshua Bengio)에 의해 제안된 이 방법은 개별 계층(Layer)의 차원(Dimension)에 따라 초기 가중치(Initial Weight)의 통계적 크기(Statistical Scale)를 결정한다. 근본적인 목적은 순방향 계산(Forward Computation)과 역방향 계산(Backward Computation) 모두에서 균형 잡힌 신호 전파(Signal Propagation)를 유지하는 것이다.

체계적인 초기화 기법(Systematic Initialization Technique)이 도입되기 이전에는 신경망의 가중치(Weight)를 임의로 선택된 매개변수(Parameter)를 가진 무작위 분포(Random Distribution)를 사용하여 초기화하는 경우가 많았다. 이러한 방법은 뉴런(Neuron) 사이의 대칭성(Symmetry)을 성공적으로 파괴했지만, 여러 계층에 걸쳐 적절한 활성화 크기(Activation Magnitude)와 기울기 크기(Gradient Magnitude)를 보존하지 못하는 경우가 많았다. 자비에 초기화는 가중치 분산(Weight Variance)과 신경망 연결성(Network Connectivity) 사이의 수학적 관계(Mathematical Relationship)를 확립함으로써 이러한 한계를 해결한다.

자비에 초기화의 이론적 동기(Theoretical Motivation)는 반복적인 선형 변환(Linear Transformation)과 비선형 변환(Nonlinear Transformation)이 정보의 통계적 특성(Statistical Property)을 점진적으로 왜곡할 수 있다는 관찰에서 비롯된다. 각 계층이 체계적으로 신호 분산(Signal Variance)을 감소시키면 더 깊은 계층의 표현(Representation)이 지나치게 작아질 수 있다. 반대로 각 계층이 신호 분산을 증가시키면 활성화 크기가 제어할 수 없는 수준으로 증가하여 학습 과정에서 불안정한 수치적 동작(Unstable Numerical Behavior)을 초래할 수 있다.

활성화 함수(Activation Function)를 적용하기 전에 입력값의 가중합(Weighted Sum)을 계산하는 완전 연결 신경망 계층(Fully Connected Neural Network Layer)을 고려할 수 있다. 입력값과 가중치가 서로 독립적이며 가중치의 평균(Mean)이 0이라는 단순화된 가정(Simplified Assumption)하에서 가중합의 분산(Variance)은 입력 연결 수(Number of Input Connections), 가중치 분산, 입력값의 통계적 크기에 의존한다. 이러한 관계는 분산 보존 초기화(Variance-Preserving Initialization)의 기반을 제공한다.

뉴런과 관련된 입력 연결의 개수는 일반적으로 입력 연결 수(Fan-in)라고 하며, 입력 단위(Input Unit)와 관련된 출력 연결의 개수는 출력 연결 수(Fan-out)라고 한다. 이러한 수량은 신경망 계층의 연결성(Connectivity)을 특징짓는다. 256개의 입력 특징(Input Feature)과 128개의 출력 뉴런(Output Neuron)을 포함하는 완전 연결 계층(Fully Connected Layer)의 경우, 해당 입력 연결 수와 출력 연결 수는 각각 256과 128이다.

순전파(Forward Propagation) 과정에서 신호 분산을 보존하기 위해서는 초기 가중치 분산(Initial Weight Variance)이 입력 연결 수의 역수(Reciprocal)와 근사적으로 동일해야 한다. 적절한 가정하에서 이러한 관계는 여러 가중 입력값(Weighted Input Value)의 누적(Accumulation)을 보상한다. 입력 연결 수가 증가함에 따라 개별 가중치에 할당되는 분산은 감소하며, 이를 통해 서로 다른 차원을 가진 계층 사이에서 일관된 통계적 크기를 유지하도록 지원한다.

역전파(Backward Propagation)는 기울기(Gradient)가 가중치 행렬(Weight Matrix)과 활성화 함수의 미분값(Activation Derivative)을 통해 전달되기 때문에 보완적인 요구사항(Complementary Requirement)을 도입한다. 유사한 단순화된 가정하에서 기울기 분산(Gradient Variance)을 보존하려면 초기 가중치 분산이 출력 연결 수의 역수와 근사적으로 동일해야 한다. 이러한 조건은 학습 신호(Learning Signal)가 신경망의 앞쪽 계층으로 전달될 때 체계적인 기울기 감쇠(Gradient Attenuation) 또는 기울기 증폭(Gradient Amplification)이 발생하는 것을 방지하도록 지원한다.

입력 연결 수와 출력 연결 수가 서로 다르면 두 가지 분산 보존 조건(Variance-Preservation Condition)을 동시에 충족하기 어려워진다. 자비에 초기화는 가중치 분산을 2에서 입력 연결 수와 출력 연결 수의 합을 나눈 값으로 설정하는 절충안(Compromise)을 채택함으로써 이러한 문제를 해결한다. 이러한 공식화(Formulation)는 하나의 계산 방향(Computational Direction)만을 우선시하는 대신 순방향 활성화 전파(Forward Activation Propagation)와 역방향 기울기 전파(Backward Gradient Propagation)의 요구사항 사이에서 균형을 유지한다.

자비에 초기화는 정규분포(Normal Distribution) 또는 균등분포(Uniform Distribution)를 사용하여 구현할 수 있다. 자비에 정규 초기화(Xavier Normal Initialization)는 평균이 0이고 분산이 2를 입력 연결 수와 출력 연결 수의 합으로 나눈 값과 동일한 가우시안 분포(Gaussian Distribution)에서 가중치를 표본 추출(Sampling)한다. 이에 해당하는 표준편차(Standard Deviation)는 해당 분산의 제곱근(Square Root)이다. 이러한 접근법은 원하는 이론적 통계 크기(Theoretical Statistical Scale)를 유지하면서 대부분의 초기 가중치 값을 0 주변에 집중시킨다.

자비에 균등 초기화(Xavier Uniform Initialization)는 0을 중심으로 하는 대칭 균등분포(Symmetric Uniform Distribution)에서 가중치를 표본 추출한다. 양수 및 음수 방향의 경계(Boundary)는 6을 입력 연결 수와 출력 연결 수의 합으로 나눈 전체 값의 제곱근을 통해 결정된다. 대칭 균등분포의 분산은 경계 크기(Boundary Magnitude)의 제곱을 3으로 나눈 값과 동일하므로, 이러한 공식화는 자비에 정규 초기화와 동일한 이론적 분산(Theoretical Variance)을 생성한다.

자비에 정규 초기화와 자비에 균등 초기화는 동일한 이론적 평균(Theoretical Mean)과 분산을 공유하지만, 분포 형태(Distribution Shape)는 서로 다르다. 정규 초기화(Normal Initialization)는 상대적으로 큰 표본값(Sampled Value)이 감소하는 확률로 발생하도록 허용하는 반면, 균등 초기화(Uniform Initialization)는 모든 값을 유한 구간(Finite Interval)으로 제한한다. 두 접근법 모두 광범위하게 적용할 수 있으며, 상대적인 효과(Relative Effectiveness)는 아키텍처(Architecture), 활성화 함수, 최적화 구성(Optimization Configuration), 학습 데이터(Training Data)의 특성에 의존한다.

예를 들어 입력 연결 수가 256이고 출력 연결 수가 128인 완전 연결 계층을 고려할 수 있다. 자비에 초기화는 약 0.005208의 이론적 가중치 분산(Theoretical Weight Variance)을 할당한다. 따라서 자비에 정규 초기화는 약 0.07217의 표준편차를 사용하며, 자비에 균등 초기화는 약 -0.125에서 +0.125 사이의 값을 표본 추출한다. 이러한 값은 계층 차원(Layer Dimension)이 초기화 크기(Initialization Scale)를 어떻게 직접적으로 결정하는지를 보여준다.

자비에 초기화는 특히 쌍곡탄젠트 함수(Hyperbolic Tangent Function)와 같이 0 주변에서 근사적으로 선형적인 동작(Approximately Linear Behavior)을 나타내는 활성화 함수와 밀접하게 관련되어 있다. 적절한 활성화 이전 값의 크기(Preactivation Magnitude)를 유지하면 활성화 함수의 미분값이 극도로 작아지는 포화 영역(Saturation Region)에 뉴런이 진입할 가능성을 감소시키는 데 도움이 된다. 이러한 동작은 더욱 효과적인 기울기 전파(Gradient Propagation)를 지원하고 앞쪽 계층이 학습 과정(Learning Process)에 의미 있게 참여할 수 있도록 한다.

그러나 자비에 초기화가 포화 활성화 함수(Saturating Activation Function)의 한계를 완전히 제거하는 것은 아니다. 예를 들어 표준 시그모이드 함수(Standard Sigmoid Function)는 0을 중심으로 하지 않는 출력(Non-Zero-Centered Output)을 생성하며 상대적으로 작은 미분값을 가진다. 이러한 특성은 심층 아키텍처(Deep Architecture)에서 여전히 기울기 감쇠를 발생시키는 요인으로 작용할 수 있다. 자비에 초기화는 초기 수치적 조건(Initial Numerical Condition)을 개선하지만, 그 효과는 선택된 활성화 함수의 수학적 특성(Mathematical Property)에 계속 의존한다.

정류 선형 단위(Rectified Linear Unit, ReLU) 활성화 함수는 음수 입력값(Negative Input Value)을 억제하기 때문에 서로 다른 통계적 요구사항(Statistical Requirement)을 도입한다. 대칭적인 입력 분포(Symmetric Input Distribution)를 가정하면 이러한 연산은 입력 신호의 이차 모멘트(Second Moment)를 약 절반으로 감소시킨다. 결과적으로 표준 자비에 초기화는 심층 ReLU 기반 신경망(Deep ReLU-Based Neural Network)에서 불충분한 활성화 크기를 생성할 수 있다. 헤 초기화(He Initialization)는 활성화 함수별 분산 크기 조정(Activation-Specific Variance Scaling)을 통해 이러한 한계를 해결하기 위해 개발되었다.

일부 구현(Implementation)은 표준편차 또는 균등분포 경계를 조정하는 이득 계수(Gain Factor)를 도입함으로써 자비에 초기화를 확장한다. 이러한 계수는 초기화 크기가 특정 활성화 함수의 특성을 반영할 수 있도록 한다. 그럼에도 불구하고 가중치 크기를 증가시키는 것이 안정적인 전파(Stable Propagation)를 자동으로 보장하는 것은 아니므로 이득 조정 초기화(Gain-Adjusted Initialization)는 신중하게 선택되어야 한다. 특히 상당한 깊이(Network Depth) 또는 복잡한 연결성(Complex Connectivity)을 가진 아키텍처에서는 이러한 고려사항이 더욱 중요하다.

합성곱 신경망(Convolutional Neural Network, CNN)에서 자비에 초기화는 합성곱 커널 차원(Convolutional Kernel Dimension)과 채널 연결성(Channel Connectivity)을 고려하면서 동일한 통계적 원리(Statistical Principle)를 따른다. 표준 비그룹 합성곱(Standard Ungrouped Convolution)의 경우, 입력 연결 수는 입력 채널 수(Number of Input Channels)에 공간 커널 크기(Spatial Kernel Size)를 곱하여 계산하며, 출력 연결 수는 출력 채널 수(Number of Output Channels)에 동일한 공간 커널 크기를 곱하여 계산한다. 이러한 계산은 초기화 크기를 합성곱 가중치 텐서(Convolutional Weight Tensor)에 적합하도록 조정한다.

현대 딥러닝 프레임워크(Deep Learning Framework)는 자비에 초기화를 적용하기 위한 전용 유틸리티(Dedicated Utility)를 제공한다. 파이토치(PyTorch)는 자비에 정규 초기화 함수(Xavier Normal Initialization Function)와 자비에 균등 초기화 함수(Xavier Uniform Initialization Function)를 제공하며, 텐서플로(TensorFlow)와 케라스(Keras)는 이에 해당하는 GlorotNormal 및 GlorotUniform 초기화 도구(Initializer)를 제공한다. 잭스(JAX) 역시 신경망 초기화 유틸리티(Neural Network Initialization Utility)를 통해 글로럿 초기화를 지원한다. 이러한 구현은 기본적인 수학적 관계를 보존하면서 매개변수 초기화(Parameter Initialization)를 단순화한다.

자비에 초기화는 주로 가중치 분산과 연결성에 관련되므로 편향 매개변수(Bias Parameter)는 일반적으로 별도로 초기화된다. 무작위로 초기화된 가중치가 이미 충분한 대칭성 파괴(Symmetry Breaking)를 제공하는 경우, 편향(Bias)을 0으로 설정하는 것이 일반적으로 적절하다. 특수한 아키텍처 또는 예측 작업(Prediction Task)에서는 기본적인 가중치 초기화 원리(Weight Initialization Principle)를 변경하지 않으면서 원하는 초기 출력 확률(Initial Output Probability), 활성화 오프셋(Activation Offset), 동작 조건(Operating Condition)을 확립하기 위해 대안적인 편향값(Alternative Bias Value)을 선택할 수 있다.

자비에 초기화의 실질적인 효과(Practical Effectiveness)는 여러 계층에 걸쳐 활성화 분포(Activation Distribution), 기울기 노름(Gradient Norm), 초기 손실값(Initial Loss Value), 수렴 동작(Convergence Behavior)을 모니터링함으로써 평가할 수 있다. 통제된 실험(Controlled Experiment)에서는 일관된 신경망 아키텍처, 데이터셋(Dataset), 학습률(Learning Rate), 최적화 알고리즘(Optimization Algorithm)을 유지하면서 자비에 초기화를 대안적인 초기화 방법과 비교해야 한다. 서로 다른 난수 시드(Random Seed)를 사용하여 실험을 반복하면 체계적인 개선(Systematic Improvement)과 무작위 변동(Random Variation)을 구별하는 데 도움이 된다.

궁극적으로 자비에 초기화는 임의적인 무작위 매개변수 할당(Random Parameter Assignment)에서 수학적 원리에 기반한 신경망 초기화(Mathematically Informed Neural Network Initialization)로 전환하는 중요한 발전을 나타낸다. 입력 연결 수와 출력 연결 수 사이의 균형을 유지함으로써 정보 흐름(Information Flow)과 기울기 기반 최적화(Gradient-Based Optimization)에 유리한 초기 조건(Initial Condition)을 확립한다. 자비에 초기화가 수렴(Convergence)이나 일반화(Generalization)를 보장하는 것은 아니지만, 그 분산 보존 원리(Variance-Preserving Principle)는 현대 딥러닝(Modern Deep Learning)과 더욱 발전된 초기화 전략(Advanced Initialization Strategy)의 개발을 위한 핵심적인 기반으로 유지되고 있다.

## 07.03 He Kaiming Initialization [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

카이밍 초기화(Kaiming Initialization)라고도 알려진 헤 초기화(He Initialization)는 정류 활성화 함수(Rectified Activation Function)를 사용하는 신경망(Neural Network)을 위해 특별히 개발된 가중치 초기화 기법(Weight Initialization Technique)이다. 2015년 카이밍 헤(Kaiming He)와 그의 동료들에 의해 제안된 이 방법은 비선형 정류(Nonlinear Rectification)에 의해 발생하는 통계적 변화(Statistical Change)를 해결한다. 주요 목적은 심층 신경망(Deep Neural Network) 전체에서 적절한 신호 크기(Signal Magnitude)를 유지하고 기울기 기반 최적화(Gradient-Based Optimization)에 유리한 조건을 확립하는 것이다.

헤 초기화의 개발은 점차 깊어지는 신경망에 기존 초기화 기법(Conventional Initialization Technique)을 적용할 때 발생하는 한계에서 비롯되었다. 자비에 초기화(Xavier Initialization)는 근사적으로 선형적이거나 대칭적인 활성화 함수(Activation Function)에 대해 효과적인 분산 제어(Variance Control)를 제공하지만, 그 기반이 되는 가정(Underlying Assumption)은 정류 선형 단위(Rectified Linear Unit) 활성화 함수의 동작을 충분히 고려하지 못한다. 이러한 차이는 신경망 깊이(Network Depth)가 증가함에 따라 더욱 중요해진다.

일반적으로 ReLU로 약칭되는 정류 선형 단위(Rectified Linear Unit)는 음수 입력값(Negative Input Value)을 0으로 변환하면서 양수 입력값(Positive Input Value)은 그대로 유지한다. 이러한 연산은 계산의 단순성(Computational Simplicity)과 효과적인 비선형 표현 학습(Nonlinear Representation Learning)을 제공하지만, 신경망을 통과하는 신호의 통계적 특성(Statistical Characteristics)을 변화시킨다. 대칭적인 입력 분포(Symmetric Input Distribution)를 가정하면 활성화 이전 값(Preactivation Value)의 약 절반이 억제되어 결과적으로 생성되는 활성화의 이차 모멘트(Second Moment)가 감소한다.

기존 초기화 방법이 이러한 감소를 보상하지 못하면 연속적인 계층(Successive Layer)에 걸쳐 활성화 크기(Activation Magnitude)가 점진적으로 감소할 수 있다. 충분히 깊은 신경망에서는 반복적인 신호 감쇠(Signal Attenuation)가 내부 표현(Internal Representation)을 약화시키고 기울기 전파(Gradient Propagation)의 효과를 감소시킬 수 있다. 헤 초기화는 정류 활성화 함수의 통계적 동작(Statistical Behavior)에 따라 초기 가중치 분산(Initial Weight Variance)을 증가시킴으로써 이러한 문제를 해결한다.

헤 초기화의 수학적 기반(Mathematical Foundation)은 입력값의 가중합(Weighted Sum)을 계산하는 신경망 계층(Neural Network Layer)의 분석에서 시작된다. 가중치가 평균(Mean)이 0인 독립적인 분포(Independent Distribution)를 따르며 가중치와 입력값 사이에 적절한 독립성(Independence)이 존재한다고 가정하면, 활성화 이전 값의 이차 모멘트는 입력 연결 수(Number of Input Connections), 가중치 분산(Weight Variance), 입력 활성화(Input Activation)의 이차 모멘트에 의존한다.

ReLU는 대칭적인 활성화 이전 값의 분포(Symmetric Preactivation Distribution)에서 양수 부분만을 보존하므로 출력의 이차 모멘트(Output Second Moment)는 해당 입력의 이차 모멘트(Input Second Moment)의 약 절반이 된다. 이러한 감소를 보상하기 위해 헤 초기화는 초기 가중치 분산을 2를 입력 연결 수로 나눈 값으로 설정한다. 이러한 추가적인 계수 2(Factor of Two)는 헤 초기화의 순방향 보존 공식(Forward-Preserving Formulation)을 선형 변환(Linear Transformation)을 위한 기존 입력 연결 수 기반 초기화(Fan-in Initialization)와 구별한다.

뉴런(Neuron)과 관련된 입력 연결의 개수는 일반적으로 입력 연결 수(Fan-in)라고 한다. 완전 연결 계층(Fully Connected Layer)에서 입력 연결 수는 각 출력 뉴런(Output Neuron)이 전달받는 입력 특징(Input Feature)의 개수에 해당한다. 입력 연결 수가 증가하면 개별 가중치에 할당되는 분산(Variance)은 감소하는 반면, 계수 2는 정류(Rectification)의 통계적 영향을 보상한다. 이러한 조정은 연속적인 신경망 계층에서 일관된 활성화 크기(Activation Scale)를 유지하도록 지원한다.

헤 초기화는 정규분포(Normal Distribution) 또는 균등분포(Uniform Distribution)를 사용하여 구현할 수 있다. 헤 정규 초기화(He Normal Initialization)는 평균이 0이고 분산이 2를 입력 연결 수로 나눈 값과 동일한 가우시안 분포(Gaussian Distribution)에서 가중치 값을 표본 추출(Sampling)한다. 이에 해당하는 표준편차(Standard Deviation)는 2를 입력 연결 수로 나눈 전체 값의 제곱근(Square Root)이다. 이러한 공식화(Formulation)는 ReLU 활성화 함수를 사용하는 심층 신경망에서 널리 활용된다.

헤 균등 초기화(He Uniform Initialization)는 0을 중심으로 하는 대칭 균등분포(Symmetric Uniform Distribution)를 사용하여 동일한 이론적 분산(Theoretical Variance)을 달성한다. 양수 및 음수 방향의 경계(Boundary)는 6을 입력 연결 수로 나눈 전체 값의 제곱근을 통해 결정된다. 대칭 균등분포의 분산은 경계 크기(Boundary Magnitude)의 제곱을 3으로 나눈 값과 동일하므로, 이러한 공식화는 의도된 가중치 분산(Intended Weight Variance)을 보존한다.

헤 정규 초기화와 헤 균등 초기화는 동일한 이론적 평균(Theoretical Mean)과 분산을 공유하지만, 확률분포(Probability Distribution)는 서로 다른 특성을 나타낸다. 정규 초기화(Normal Initialization)는 대부분의 값을 0 주변에 집중시키면서 상대적으로 큰 값이 감소하는 확률로 발생하도록 허용한다. 균등 초기화(Uniform Initialization)는 제한된 구간(Bounded Interval) 전체에 걸쳐 값을 균등하게 분포시킨다. 두 접근법 모두 통계적 크기(Statistical Scale)가 아키텍처(Architecture)에 적절하게 부합할 때 효과적인 학습을 지원할 수 있다.

예를 들어 256개의 입력 특징을 전달받는 완전 연결 신경망 계층(Fully Connected Neural Network Layer)을 고려할 수 있다. 헤 초기화는 약 0.0078125의 이론적 가중치 분산(Theoretical Weight Variance)을 할당한다. 따라서 헤 정규 초기화는 약 0.08839의 표준편차를 사용하며, 헤 균등 초기화는 약 -0.15309에서 +0.15309 사이의 값을 표본 추출한다. 이러한 값은 초기화 매개변수(Initialization Parameter)가 계층 연결성(Layer Connectivity)으로부터 어떻게 직접적으로 결정되는지를 보여준다.

헤 초기화는 역전파(Backward Propagation)의 요구사항도 고려한다. 기울기(Gradient)는 가중치 행렬(Weight Matrix)과 활성화 함수의 미분값(Activation Derivative)을 통해 전달되므로, 정류 활성화 함수는 역방향 학습 신호(Backward Learning Signal)의 상당 부분을 억제할 수 있다. 따라서 역방향 보존 공식(Backward-Preserving Formulation)은 가중치 분산을 2를 출력 연결 수(Fan-out)로 나눈 값으로 설정하며, 여기서 출력 연결 수는 하나의 입력 단위(Input Unit)와 관련된 출력 연결의 개수를 나타낸다.

입력 연결 수 모드(Fan-in Mode)와 출력 연결 수 모드(Fan-out Mode)의 차이는 분산 보존 초기화(Variance-Preserving Initialization)에서 서로 다른 우선순위(Priority)를 반영한다. 입력 연결 수 모드는 주로 순전파(Forward Propagation) 과정에서 활성화 크기를 유지하는 것을 목표로 하는 반면, 출력 연결 수 모드는 주로 역전파 과정에서 기울기 크기(Gradient Magnitude)를 유지하는 것을 목표로 한다. 입력 차원(Input Dimension)과 출력 차원(Output Dimension)이 크게 다르면 초기화 모드(Initialization Mode)의 선택이 초기 학습(Early Training) 과정에서 신경망의 통계적 동작에 영향을 미칠 수 있다.

헤 초기화의 원리는 누설 정류 선형 단위(Leaky ReLU) 및 매개변수화 정류 선형 단위(Parametric ReLU)와 같은 활성화 함수로 확장할 수도 있다. 표준 ReLU(Standard ReLU)와 달리 이러한 함수는 0이 아닌 기울기(Nonzero Slope)를 통해 음수 입력값을 보존한다. 음수 영역의 기울기(Negative Slope)를 a로 나타내면, 해당 통계적 가정(Statistical Assumption)하에서 적절한 순방향 보존 가중치 분산(Forward-Preserving Weight Variance)은 2를 입력 연결 수와 1에 a의 제곱을 더한 값의 곱으로 나눈 값이 된다.

이러한 일반화된 공식(Generalized Formulation)은 초기화가 선택된 활성화 함수의 수학적 특성(Mathematical Property)을 고려해야 한다는 것을 보여준다. 음수 영역의 기울기가 0에 가까워지면 분산 공식(Variance Expression)은 표준 헤 초기화(Standard He Initialization)와 동일해진다. 기울기가 1에 가까워지면 활성화 함수는 점차 선형 변환과 유사하게 동작하며, 필요한 가중치 분산은 입력 연결 수의 역수(Reciprocal of Fan-in)의 두 배가 아니라 입력 연결 수의 역수 자체에 가까워진다.

헤 초기화는 여러 합성곱 계층(Convolutional Layer)이 공간 특징 표현(Spatial Feature Representation)을 반복적으로 변환하는 합성곱 신경망(Convolutional Neural Network, CNN)에서 특히 중요하다. 표준 비그룹 합성곱(Standard Ungrouped Convolution)의 경우, 입력 연결 수는 입력 채널 수(Number of Input Channels)에 공간 커널 크기(Spatial Kernel Size)를 곱하여 계산한다. 따라서 64개의 입력 채널과 3×3 커널(Kernel)을 가진 합성곱 계층의 입력 연결 수는 576이며, 이 값은 해당 계층의 적절한 초기 가중치 크기(Initial Weight Scale)를 결정한다.

현대 딥러닝 프레임워크(Deep Learning Framework)는 헤 초기화를 구현하기 위한 전용 유틸리티(Dedicated Utility)를 제공한다. 파이토치(PyTorch)는 설정 가능한 연결 수 모드(Fan Mode)와 활성화 관련 매개변수(Activation-Related Parameter)를 포함하는 카이밍 정규 초기화 함수(Kaiming Normal Initialization Function)와 카이밍 균등 초기화 함수(Kaiming Uniform Initialization Function)를 제공한다. 텐서플로(TensorFlow)와 케라스(Keras)는 HeNormal 및 HeUniform 초기화 도구(Initializer)를 제공하며, 잭스(JAX)는 신경망 초기화 유틸리티(Neural Network Initialization Utility)를 통해 이에 상응하는 공식화를 지원한다. 이러한 방법을 수동으로 적용하기 전에 텐서 차원(Tensor Dimension)에 관한 프레임워크 규약(Framework Convention)을 확인해야 한다.

편향 매개변수(Bias Parameter)는 일반적으로 헤 초기화가 적용된 가중치(He-Initialized Weight)와 독립적으로 초기화된다. 무작위로 표본 추출된 가중치가 이미 뉴런 사이의 대칭성 파괴(Symmetry Breaking)를 확립하므로 영 편향 초기화(Zero Bias Initialization)가 일반적으로 적절하다. 초기 ReLU 활성화(Initial ReLU Activation)를 촉진하기 위해 작은 양수 편향(Small Positive Bias)이 사용되기도 하지만, 이러한 편향은 의도된 활성화 통계(Activation Statistics)를 변화시킬 수 있으며 학습 과정 전체에서 뉴런이 활성 상태를 유지하도록 보장하지 않는다. 따라서 특수한 편향값(Specialized Bias Value)은 아키텍처 요구사항(Architectural Requirement)에 근거하여 선택해야 한다.

헤 초기화는 정규화 계층(Normalization Layer), 잔차 연결(Residual Connection), 학습률 스케줄(Learning Rate Schedule), 적응형 최적화 알고리즘(Adaptive Optimization Algorithm)을 포함하여 학습 안정성(Training Stability)을 향상하기 위해 설계된 다른 메커니즘과 상호작용한다. 이러한 메커니즘은 초기 매개변수 크기(Initial Parameter Scale)에 대한 민감도(Sensitivity)를 감소시킬 수 있지만, 초기화의 중요성을 제거하지는 않는다. 예를 들어 매우 깊은 잔차 아키텍처(Deep Residual Architecture)에서는 표준 헤 초기화의 가정 범위를 넘어서는 누적 신호 증폭(Cumulative Signal Amplification)을 방지하기 위해 잔차 분기(Residual Branch)에 대한 추가적인 크기 조정(Additional Scaling)이 필요할 수 있다.

헤 초기화의 실질적인 효과(Practical Effectiveness)는 계층별 활성화 통계(Layer-Wise Activation Statistics), 기울기 노름(Gradient Norm), 초기 손실값(Initial Loss Value), 수렴 동작(Convergence Behavior)을 모니터링함으로써 평가할 수 있다. 자비에 초기화 및 기존 무작위 초기화(Conventional Random Initialization)와의 통제된 비교 실험(Controlled Comparison)에서는 일관된 아키텍처, 데이터셋(Dataset), 최적화 설정(Optimization Setting)을 유지해야 한다. 여러 난수 시드(Random Seed)에 걸쳐 실험을 반복하면 관찰된 개선이 특정 초기 매개변수 표본(Initial Parameter Sample)의 결과가 아니라 체계적인 개선(Systematic Improvement)인지를 판단하는 데 도움이 된다.

궁극적으로 헤 초기화는 심층 신경망 학습(Deep Neural Network Training)을 위한 안정적인 수치적 조건(Stable Numerical Condition)을 확립하는 활성화 함수 인식 접근법(Activation-Aware Approach)을 나타낸다. 정류의 통계적 영향(Statistical Effect of Rectification)을 보상함으로써 ReLU 기반 아키텍처(ReLU-Based Architecture)에서 효과적인 정보 전파(Information Propagation), 기울기 보존(Gradient Preservation), 최적화(Optimization)를 지원한다. 헤 초기화의 이론적 가정(Theoretical Assumption)이 모든 실제 환경에서 정확하게 성립하는 것은 아니지만, 그 기반이 되는 원리(Underlying Principle)는 신뢰할 수 있는 신경망 초기화(Neural Network Initialization)와 현대 딥러닝 공학(Modern Deep Learning Engineering)을 위한 필수적인 요소로 유지되고 있다.

## 07.04 Orthogonal and LSUV Init [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

직교 초기화(Orthogonal Initialization)와 일반적으로 LSUV로 약칭되는 계층 순차 단위 분산 초기화(Layer-Sequential Unit-Variance Initialization)는 심층 신경망(Deep Neural Network)에서 신호 전파(Signal Propagation)와 학습 안정성(Training Stability)을 향상하기 위해 설계된 고급 가중치 초기화 기법(Advanced Weight Initialization Technique)이다. 주로 개별 가중치의 통계적 크기(Statistical Scale)를 제어하는 기존 무작위 초기화 방법(Conventional Random Initialization Method)과 달리, 이러한 접근법은 매개변수 사이의 구조적 관계(Structural Relationship) 또는 관측된 신경망 활성화(Network Activation)의 통계적 동작(Statistical Behavior)을 고려한다.

직교 초기화는 행렬의 차원(Dimension)에 따라 행(Row) 또는 열(Column)이 서로 직교하는 초기 가중치 행렬(Initial Weight Matrix)을 구성한다. 이러한 구조적 특성(Structural Property)은 정규분포(Normal Distribution) 또는 균등분포(Uniform Distribution)에서 개별 가중치 값을 독립적으로 표본 추출(Sampling)하는 초기화 방법과 구별된다. 직교 초기화는 가중치 사이에 제어된 관계(Controlled Relationship)를 도입함으로써 연속적인 선형 변환(Linear Transformation) 과정에서 발생하는 바람직하지 않은 신호 증폭(Signal Amplification)과 신호 감쇠(Signal Attenuation)를 감소시킬 수 있다.

직교 초기화의 수학적 기반(Mathematical Foundation)은 선형대수학(Linear Algebra)에서 비롯된다. 정방행렬(Square Matrix)은 자신의 전치행렬(Transpose Matrix)과 원래 행렬의 곱이 단위행렬(Identity Matrix)과 동일할 때 직교행렬(Orthogonal Matrix)이 된다. 이러한 행렬은 선형 변환 과정에서 입력 벡터(Input Vector)의 유클리드 노름(Euclidean Norm)을 보존한다. 결과적으로 순수한 선형 신경망(Linear Neural Network)에서 직교행렬을 반복적으로 곱하더라도 벡터 크기(Vector Magnitude)가 체계적으로 증가하거나 감소하지 않는다.

직사각형 가중치 행렬(Rectangular Weight Matrix)의 경우, 일반적으로 행과 열 전체에서 완전한 직교성(Complete Orthogonality)을 동시에 확립할 수 없다. 대신 행렬의 차원에 따라 정규직교 행(Orthonormal Row) 또는 정규직교 열(Orthonormal Column)을 가진 준직교행렬(Semi-Orthogonal Matrix)을 구성한다. 이러한 행렬은 적절한 부분공간(Subspace) 내에서 벡터 노름(Vector Norm)을 보존하지만, 차원 축소(Dimensionality Reduction)는 정보를 손실시킬 수 있으며 임의의 입력 벡터에 대한 완전한 노름 보존(Complete Norm Preservation)을 방해할 수 있다.

직교 초기화는 일반적으로 무작위 행렬(Random Matrix)을 생성한 후 행렬 분해 기법(Matrix Decomposition Technique)을 적용하여 구현한다. QR 분해(QR Decomposition)는 행렬을 직교 또는 준직교 성분(Orthogonal or Semi-Orthogonal Component)과 상삼각 성분(Upper Triangular Component)으로 분리한다. 특잇값 분해(Singular Value Decomposition, SVD)는 원래 행렬과 관련된 정규직교 기저(Orthonormal Basis)를 식별하는 또 다른 접근법을 제공한다. 결과적으로 생성된 직교 성분(Orthogonal Component)은 초기 가중치 텐서(Initial Weight Tensor)를 구성하는 데 사용된다.

직교행렬의 중요한 특성 중 하나는 모든 특잇값(Singular Value)이 1과 동일하다는 것이다. 이러한 특성은 정방 직교 변환(Square Orthogonal Transformation)이 서로 다른 입력 방향(Input Direction)에 걸쳐 일관되게 신호 크기(Signal Magnitude)를 보존한다는 것을 의미한다. 반면 독립적으로 표본 추출된 무작위 가중치 행렬(Random Weight Matrix)은 더욱 넓은 특잇값 분포(Singular Value Distribution)를 나타낼 수 있으며, 이로 인해 특정 신호 성분(Signal Component)은 증폭되고 다른 성분은 점진적으로 감쇠될 수 있다.

특잇값과 기울기 전파(Gradient Propagation) 사이의 관계는 심층 신경망에서 특히 중요해진다. 역전파(Backward Propagation) 과정에서 기울기(Gradient)는 가중치 행렬과 활성화 함수의 미분값(Activation Derivative)에 반복적으로 곱해진다. 연속적인 변환(Successive Transformation)의 특잇값이 1에서 크게 벗어나면 기울기 크기(Gradient Magnitude)가 점차 불안정해질 수 있다. 직교 초기화는 이러한 동작에 대한 가중치 행렬의 영향을 제어하는 데 도움이 된다.

그러나 직교 가중치 행렬(Orthogonal Weight Matrix)만으로 비선형 신경망(Nonlinear Neural Network)에서 완전한 신호 보존(Complete Signal Preservation)을 보장할 수는 없다. 활성화 함수(Activation Function)는 벡터 크기와 통계적 분포(Statistical Distribution)를 변화시킬 수 있는 추가적인 변환(Additional Transformation)을 도입한다. 예를 들어 정류 선형 단위(Rectified Linear Unit, ReLU)는 음수 활성화 값(Negative Activation Value)을 억제하며, 시그모이드 함수(Sigmoid Function)와 쌍곡탄젠트 함수(Hyperbolic Tangent Function)는 포화 영역(Saturation Region)에 진입할 수 있다. 적절한 초기화 크기(Initialization Scale)를 선택할 때 이러한 비선형 효과(Nonlinear Effect)를 고려해야 한다.

활성화 함수별 요구사항(Activation-Specific Requirement)을 수용하기 위해 직교 초기화는 종종 곱셈형 이득 계수(Multiplicative Gain Factor)를 도입한다. 이득(Gain)이 1이면 정방 직교행렬의 노름 보존 특성(Norm-Preserving Property)이 유지되는 반면, 더 큰 이득은 활성화 함수에 의해 발생하는 신호 감쇠(Activation-Induced Signal Attenuation)를 통계적으로 보상할 수 있다. ReLU 기반 아키텍처(ReLU-Based Architecture)에서는 일반적으로 2의 제곱근(Square Root of Two)과 동일한 이득을 사용하며, 이는 헤 초기화(He Initialization)의 기반이 되는 원리와 유사하다.

직교 초기화는 순환 신경망(Recurrent Neural Network, RNN)에서 특히 중요하다. 순환 가중치 행렬(Recurrent Weight Matrix)이 연속적인 시간 단계(Sequential Time Step)에 걸쳐 반복적으로 적용되기 때문이다. 제어되지 않은 신호 증폭 또는 감쇠는 장기 의존성(Long-Term Dependency)의 학습을 어렵게 만들 수 있다. 직교행렬을 사용하여 순환 변환(Recurrent Transformation)을 초기화하면 시간적 기울기 전파(Temporal Gradient Propagation)를 위한 초기 조건(Initial Condition)을 개선할 수 있지만, 비선형 활성화 함수(Nonlinear Activation Function)와 순환 게이팅 메커니즘(Recurrent Gating Mechanism)은 전체적인 안정성(Overall Stability)에 지속적으로 영향을 미친다.

합성곱 신경망(Convolutional Neural Network, CNN)에서 직교 초기화는 일반적으로 다차원 합성곱 커널(Multidimensional Convolutional Kernel)을 이차원 행렬(Two-Dimensional Matrix)로 형태 변환(Reshaping)하여 구현한다. 이러한 행렬 내부에 직교 또는 준직교 구조(Orthogonal or Semi-Orthogonal Structure)를 확립한 후 원래의 텐서 차원(Tensor Dimension)으로 복원한다. 이러한 절차는 평탄화된 커널 표현(Flattened Kernel Representation) 사이에 직교성(Orthogonality)을 도입하지만, 전체 공간 합성곱 연산(Spatial Convolution Operation)이 반드시 직교하도록 만드는 것은 아니다.

계층 순차 단위 분산 초기화(Layer-Sequential Unit-Variance Initialization, LSUV)는 데이터 의존적 초기화 절차(Data-Dependent Initialization Procedure)를 통해 이러한 원리를 확장한다. 드미트로 미슈킨(Dmytro Mishkin)과 이르지 마타스(Jiri Matas)에 의해 제안된 LSUV는 초기 직교 가중치 구성(Initial Orthogonal Weight Configuration)과 측정된 활성화 분산(Activation Variance)에 기반한 순차적 조정(Sequential Adjustment)을 결합한다. 그 목적은 기존의 기울기 기반 학습(Gradient-Based Training)이 시작되기 전에 신경망 계층 전체에서 근사적인 단위 분산 출력(Unit-Variance Output)을 확립하는 것이다.

주로 계층 차원(Layer Dimension)과 활성화 함수에 관한 이론적 가정(Theoretical Assumption)을 기반으로 가중치 크기(Weight Scale)를 계산하는 자비에 초기화(Xavier Initialization) 및 헤 초기화와 달리, LSUV는 구성된 신경망의 동작을 직접 관찰한다. 대표성을 가진 입력 데이터(Input Data)의 미니배치(Mini-Batch)를 신경망에 통과시키고 개별 계층의 경험적 활성화 분산(Empirical Activation Variance)을 측정한다. 이러한 측정값(Measurement)은 초기 가중치 크기에 대한 후속 조정(Subsequent Adjustment)의 기준을 제공한다.

LSUV 절차(LSUV Procedure)는 일반적으로 직교 초기화를 사용하여 합성곱 계층(Convolutional Layer)과 완전 연결 계층(Fully Connected Layer)의 학습 가능한 가중치 행렬(Trainable Weight Matrix)을 초기화하는 것에서 시작된다. 아키텍처에서 대안적인 값(Alternative Value)을 요구하지 않는 한 편향 매개변수(Bias Parameter)는 일반적으로 0으로 초기화된다. 이러한 예비 구성(Preliminary Configuration)은 구조화된 시작점(Structured Starting Point)을 제공하며, 데이터 의존적 분산 조정(Data-Dependent Variance Adjustment)을 수행하기 전에 조건이 불량한 선형 변환(Poorly Conditioned Linear Transformation)이 발생할 가능성을 감소시킨다.

예비 초기화(Preliminary Initialization) 이후 LSUV는 입력에 가장 가까운 계층부터 시작하여 신경망 계층을 순차적으로 처리한다. 대표성을 가진 미니배치를 사용하여 순방향 연산(Forward Pass)을 수행하고 현재 계층(Current Layer)의 출력 분산(Output Variance)을 계산한다. 측정된 분산(Measured Variance)이 목표값(Target Value)인 1과 상당한 차이를 나타내면, 관측된 통계적 불일치(Statistical Discrepancy)에 따라 해당 계층의 가중치 크기를 재조정(Rescaling)한다.

기본적인 크기 재조정 연산(Rescaling Operation)은 현재 가중치 값을 측정된 활성화 분산의 제곱근으로 나누는 것이다. 예를 들어 특정 계층이 4의 활성화 분산을 생성하면 해당 계층의 가중치를 2로 나누어 출력 분산을 1에 가깝게 감소시킬 수 있다. 비선형 활성화 함수는 가중치 크기 조정(Weight Scaling)에 비례하여 반응하지 않을 수 있으므로 추가적인 순방향 연산(Additional Forward Pass)과 반복적인 조정(Repeated Adjustment)이 필요할 수 있다.

각 계층은 측정된 출력 분산이 목표값에 대한 사전 정의된 허용오차(Predefined Tolerance) 범위에 포함되거나 최대 조정 반복 횟수(Maximum Number of Adjustment Iterations)에 도달할 때까지 조정된다. 현재 계층의 보정(Calibration)이 완료되면 해당 절차는 다음 계층으로 진행된다. 앞쪽 계층(Earlier Layer)을 수정하면 후속 계층(Subsequent Layer)이 전달받는 입력값의 통계적 특성이 변화하기 때문에 순차적 처리(Sequential Processing)는 중요하다.

LSUV의 효과(Effectiveness)는 부분적으로 초기화 과정에서 사용되는 미니배치의 대표성(Representativeness)에 의존한다. 선택된 표본(Sample)이 비정상적인 통계적 특성(Unusual Statistical Property)을 나타내면 결과적으로 생성되는 가중치 크기가 전체 학습 데이터 분포(Training Distribution)를 정확하게 반영하지 못할 수 있다. 따라서 대표성을 가진 입력 표본(Representative Input Sample), 일관된 전처리(Consistent Preprocessing), 적절한 배치 크기(Batch Size)는 초기 활성화 분산(Initial Activation Variance)을 더욱 신뢰성 있게 추정하는 데 기여한다.

LSUV는 분산 조정 과정에서 수치적 불안정성(Numerical Instability)을 방지하기 위한 보호 메커니즘(Safeguard)도 필요로 한다. 측정된 활성화 분산이 극도로 작거나 0인 경우, 가중치를 해당 분산의 제곱근으로 직접 나누면 지나치게 큰 값 또는 정의되지 않은 수치적 결과(Undefined Numerical Result)가 생성될 수 있다. 실제 구현(Practical Implementation)에서는 제어되지 않은 매개변수 크기 조정(Uncontrolled Parameter Scaling)을 방지하기 위해 최소 분산 임계값(Minimum Variance Threshold), 수치 안정화 상수(Numerical Stabilization Constant), 유한값 검사(Finite-Value Check), 반복 횟수 제한(Iteration Limit)을 도입해야 한다.

LSUV는 배치 정규화(Batch Normalization)와 같은 정규화 기법(Normalization Technique)과 일부 목적을 공유하지만, 두 접근법은 신경망 계산(Neural Network Computation)의 서로 다른 단계에서 동작한다. LSUV는 학습 이전에 초기 매개변수 값(Initial Parameter Value)을 수정하는 반면, 배치 정규화는 학습 과정에서 중간 활성화(Intermediate Activation)를 반복적으로 정규화한다. 따라서 LSUV는 초기화가 완료된 이후 지속적인 정규화 연산(Persistent Normalization Operation)이나 추가적인 추론 시점의 계산 요구사항(Inference-Time Computational Requirement)을 도입하지 않는다.

직교 초기화와 LSUV는 수치 계산 라이브러리(Numerical Computing Library)와 현대 딥러닝 프레임워크(Deep Learning Framework)를 사용하여 구현할 수 있다. 파이토치(PyTorch)는 직교 초기화 유틸리티(Orthogonal Initialization Utility)를 제공하며, 텐서플로(TensorFlow), 케라스(Keras), 잭스(JAX) 역시 이에 상응하는 방법을 지원한다. LSUV는 일반적으로 중간 활성화 수집(Intermediate Activation Capturing), 경험적 분산 계산(Empirical Variance Calculation), 반복적인 순방향 연산을 통한 가중치 텐서의 순차적 크기 재조정(Sequential Weight Tensor Rescaling)을 위한 추가적인 구현 로직(Implementation Logic)을 필요로 한다.

이러한 기법의 계산 비용(Computational Cost)은 일반적으로 기존 무작위 초기화보다 높다. 직교 초기화는 행렬 분해 연산(Matrix Decomposition Operation)을 필요로 하며, 대규모 가중치 행렬(Large Weight Matrix)에서는 상당한 계산 비용이 발생할 수 있다. LSUV는 추가적으로 대표성을 가진 입력 데이터와 여러 번의 순방향 연산(Multiple Forward Passes)을 필요로 한다. 이러한 초기화 비용(Initialization Cost)은 수렴 속도(Convergence Speed), 수치적 안정성(Numerical Stability), 전체 학습 효율성(Overall Training Efficiency)의 잠재적인 개선 효과와 함께 평가되어야 한다.

궁극적으로 직교 초기화와 LSUV는 심층 신경망을 위한 유리한 초기 조건(Favorable Initial Condition)을 확립하는 상호 보완적인 접근법(Complementary Approach)을 나타낸다. 직교 초기화는 가중치 변환(Weight Transformation)의 구조적 특성과 수치적 조건성(Conditioning)을 강조하는 반면, LSUV는 경험적 활성화 통계(Empirical Activation Statistics)를 매개변수 크기 조정(Parameter Scaling)에 통합한다. 두 방법 모두 성공적인 수렴(Successful Convergence)을 보장하지는 않지만, 안정적인 정보 전파(Stable Information Propagation)와 체계적인 신경망 공학(Systematic Neural Network Engineering)을 위한 중요한 기반을 제공한다.

## 07.05 Bias Initialization

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

편향 초기화(Bias Initialization)는 신경망 학습(Neural Network Training)이 시작되기 전에 뉴런(Neuron)의 편향 매개변수(Bias Parameter)에 초기값을 할당하는 과정이다. 가중치 초기화(Weight Initialization)는 신호 전파(Signal Propagation)와 기울기 안정성(Gradient Stability)에 미치는 영향으로 인해 더 많은 관심을 받지만, 편향 초기화 역시 신경망의 초기 동작(Initial Behavior)에 영향을 미친다. 적절한 편향값(Bias Value)은 적합한 활성화 조건(Activation Condition), 출력 분포(Output Distribution), 최적화 시작점(Optimization Starting Point)을 확립하는 데 도움이 된다.

뉴런은 일반적으로 입력값의 가중 결합(Weighted Combination)을 계산하고 활성화 함수(Activation Function)를 적용하기 전에 편향 항(Bias Term)을 더한다. 가중치(Weight)는 개별 입력 특징(Input Feature)이 결과적인 변환(Transformation)에 어떻게 기여하는지를 결정하는 반면, 편향은 독립적인 가산 오프셋(Independent Additive Offset)을 제공한다. 이러한 오프셋은 입력 특징이나 관련 가중치에 상응하는 변경을 요구하지 않으면서 뉴런의 활성화 임계값(Activation Threshold)을 이동시킬 수 있도록 한다.

수학적 관점(Mathematical Perspective)에서 편향 매개변수는 순수한 선형 매핑(Linear Mapping)을 아핀 변환(Affine Transformation)으로 변환한다. 편향 항이 없으면 선형 변환(Linear Transformation)은 반드시 영 입력 벡터(Zero Input Vector)를 영 출력 벡터(Zero Output Vector)로 매핑한다. 편향을 도입하면 이러한 제약조건(Constraint)이 제거되고 신경망의 표현 유연성(Representational Flexibility)이 증가한다. 결과적으로 편향 매개변수는 뉴런이 원점(Origin)을 반드시 통과해야 한다는 제약을 받지 않는 결정 경계(Decision Boundary)와 함수적 관계(Functional Relationship)를 학습할 수 있도록 한다.

영 초기화(Zero Initialization)는 현대 신경망에서 편향 매개변수를 초기화하는 가장 일반적인 접근법이다. 뉴런 사이의 대칭성 파괴(Symmetry Breaking)를 위해 일반적으로 다양한 초기값을 요구하는 가중치 행렬(Weight Matrix)과 달리, 편향은 효과적인 학습을 방해하지 않으면서 동일한 값으로 시작할 수 있다. 무작위로 초기화된 가중치(Randomly Initialized Weight)는 이미 서로 다른 뉴런 응답(Neuron Response)과 기울기(Gradient)를 생성하므로, 초기에 동일했던 편향이 후속 최적화(Subsequent Optimization) 과정에서 서로 다른 값으로 발전할 수 있도록 한다.

편향을 0으로 초기화하면 활성화 이전 값(Preactivation Value)의 통계적 분포(Statistical Distribution)에 불필요한 오프셋이 도입되는 것도 방지할 수 있다. 자비에 초기화(Xavier Initialization) 또는 헤 초기화(He Initialization)와 같은 가중치 초기화 방법이 적절한 신호 크기(Signal Scale)를 확립하면 영 편향(Zero Bias)은 의도된 초기 통계적 조건(Initial Statistical Condition)을 보존하는 데 도움이 된다. 이러한 접근법은 많은 완전 연결 신경망(Fully Connected Neural Network)과 합성곱 신경망(Convolutional Neural Network, CNN) 아키텍처에 적합한 단순하고 계산 효율적인 시작점(Computationally Efficient Starting Point)을 제공한다.

편향 초기화와 대칭성 파괴 사이의 관계는 신중하게 해석해야 한다. 가중치와 편향이 모두 뉴런 사이에서 동일하게 초기화되면 해당 뉴런은 동일한 출력(Identical Output)을 생성하고 동일한 기울기(Identical Gradient)를 전달받을 수 있다. 그러나 가중치가 독립적으로 초기화되거나 적절한 구조화된 방법(Structured Method)을 통해 초기화되면 동일한 영 편향은 일반적으로 이러한 문제를 발생시키지 않는다. 따라서 편향 초기화는 가중치 초기화에서 사용되는 무작위성(Randomness)을 동일하게 재현할 필요가 없다.

무작위 편향 초기화(Random Bias Initialization)는 정규분포(Normal Distribution) 또는 균등분포(Uniform Distribution)에서 편향값을 표본 추출(Sampling)하는 또 다른 접근법이다. 이러한 기법은 초기 뉴런 응답(Initial Neuron Response)에 추가적인 다양성(Additional Diversity)을 도입할 수 있지만, 가중치 초기화가 이미 충분한 대칭성 파괴를 제공하는 경우에는 일반적으로 불필요하다. 지나치게 큰 무작위 편향(Random Bias)은 활성화 분포(Activation Distribution)를 왜곡하거나 포화(Saturation)를 증가시키고 분산 보존 초기화 전략(Variance-Preserving Initialization Strategy)을 방해할 수도 있다.

상수 편향 초기화(Constant Bias Initialization)는 모든 편향 매개변수 또는 선택된 편향 매개변수에 사전 정의된 0이 아닌 값(Predefined Nonzero Value)을 할당한다. 이러한 방법은 아키텍처(Architecture)가 특정한 초기 활성화 조건(Initial Activation Condition) 또는 출력 특성(Output Characteristic)을 요구할 때 유용할 수 있다. 임의적인 무작위 초기화(Arbitrary Random Initialization)와 달리 상수 초기화(Constant Initialization)는 학습 데이터(Training Data)로부터 학습을 시작하기 전에 뉴런, 계층(Layer), 예측 헤드(Prediction Head)의 동작에 관한 의도적인 초기 가정(Deliberate Starting Assumption)을 반영할 수 있도록 한다.

편향 초기화는 활성화 함수의 수학적 특성(Mathematical Property)과 밀접하게 관련되어 있다. 시그모이드 함수(Sigmoid Function)와 쌍곡탄젠트 함수(Hyperbolic Tangent Function)의 경우, 큰 양수 또는 음수 편향(Large Positive or Negative Bias)은 활성화 이전 값을 미분값(Derivative)이 극도로 작아지는 포화 영역(Saturation Region)으로 이동시킬 수 있다. 편향을 0 또는 적절하게 선택된 작은 값으로 초기화하면 더 많은 뉴런을 반응성이 높은 활성화 영역(Responsive Activation Region) 내에 유지하는 데 도움이 되며, 초기 학습(Early Training) 과정에서 효과적인 기울기 전파(Gradient Propagation)를 지원한다.

정류 선형 단위(Rectified Linear Unit, ReLU) 활성화 함수를 사용하는 신경망에서는 뉴런이 초기에 양수 출력(Positive Output)을 생성할 확률을 증가시키기 위해 작은 양수 편향값(Small Positive Bias Value)이 사용되기도 한다. ReLU는 음수 활성화 이전 값(Negative Preactivation Value)을 억제하므로 양수 오프셋(Positive Offset)은 초기 뉴런 활성화(Initial Neuron Activity)를 촉진할 수 있다. 그러나 이러한 접근법은 활성화 통계(Activation Statistics)를 변화시키며, 후속 최적화 과정에서 뉴런이 영구적으로 비활성화되는 것을 방지한다고 보장할 수는 없다.

일반적으로 죽은 ReLU 현상(Dying ReLU)이라고 알려진 현상은 뉴런이 지속적으로 음수 활성화 이전 값을 전달받아 결과적으로 영 출력(Zero Output)과 영 국소 기울기(Zero Local Gradient)를 생성할 때 발생한다. 편향 초기화는 이러한 동작이 초기에 발생할 확률에 영향을 미칠 수 있지만, 가중치 크기(Weight Magnitude), 학습률(Learning Rate), 입력 분포(Input Distribution), 매개변수 갱신(Parameter Update)과 같은 다른 요소도 중요하다. 따라서 적절한 초기화는 더욱 광범위한 학습 안정성 확보 방안(Training Stability Measure)과 결합되어야 한다.

편향 초기화는 분류 신경망(Classification Network)의 출력 계층(Output Layer)에서 특히 중요해진다. 이진 분류(Binary Classification)에서는 시그모이드 출력(Sigmoid Output)이 스칼라 로짓(Scalar Logit)을 예측 확률(Predicted Probability)로 변환한다. 나머지 로짓 기여분(Logit Contribution)이 0일 때 초기 출력 편향(Initial Output Bias)을 0으로 설정하면 0.5의 확률이 생성된다. 이러한 초기 조건(Starting Condition)은 균형 데이터셋(Balanced Dataset)에서는 합리적일 수 있지만, 양성 클래스(Positive Class)와 음성 클래스(Negative Class)의 발생 빈도가 크게 다른 경우에는 부적절할 수 있다.

불균형 이진 분류(Imbalanced Binary Classification)의 경우, 학습 데이터셋에서 관측된 양성 클래스 확률(Observed Positive Class Probability)을 사용하여 출력 편향을 초기화할 수 있다. 적절한 값은 양성 클래스 확률과 그 여확률(Complementary Probability) 사이의 비율에 자연로그(Natural Logarithm)를 적용한 값이다. 이러한 로그 오즈 초기화(Log-Odds Initialization)는 다른 로짓 기여분이 무시할 수 있을 정도로 작을 때 관측된 클래스 분포(Observed Class Distribution)와 일치하는 초기 예측 확률(Initial Predicted Probability)을 확립한다.

예를 들어 양성 표본(Positive Sample)이 학습 데이터셋의 1%를 차지하면 이에 해당하는 초기 출력 편향은 약 -4.595이다. 이 값에 시그모이드 함수를 적용하면 약 0.01의 확률이 생성된다. 이러한 초기화는 초기 예측(Initial Prediction)과 관측된 클래스 빈도(Observed Class Frequency) 사이의 불일치(Discrepancy)를 감소시킬 수 있으며, 잠재적으로 초기 최적화 동작(Early Optimization Behavior)을 개선하고 불필요하게 큰 초기 예측 오차(Initial Prediction Error)를 감소시킬 수 있다.

소프트맥스 함수(Softmax Function)를 사용하는 다중 클래스 분류 신경망(Multiclass Classification Network)에도 이와 관련된 원리를 적용할 수 있다. 초기 출력 편향은 관측된 클래스 확률(Observed Class Probability)의 자연로그에 따라 할당할 수 있다. 나머지 로짓 기여분이 0이면 소프트맥스 함수는 이러한 값을 해당 클래스 확률분포(Class Probability Distribution)로 변환한다. 관측 빈도(Observed Frequency)가 0인 클래스에서 정의되지 않은 로그값(Undefined Logarithm)이 발생하는 것을 방지하기 위해 평활화(Smoothing)가 필요할 수 있다.

회귀 신경망(Regression Network)에서 출력 편향 초기화(Output Bias Initialization)는 목표 변수(Target Variable)의 통계적 특성(Statistical Characteristic)에 관한 사전 지식(Prior Knowledge)을 반영할 수 있다. 출력 계층이 항등 활성화 함수(Identity Activation Function)를 사용하고 초기 가중 기여분(Initial Weighted Contribution)이 무시할 수 있을 정도로 작으면, 편향을 목표값의 평균(Mean Target Value)으로 초기화하여 상수 기준 예측(Constant Baseline Prediction)을 확립할 수 있다. 평균 제곱 오차 목적함수(Mean Squared Error Objective)의 경우, 이러한 기준 예측은 상수 예측(Constant Prediction) 중에서 경험적 손실(Empirical Loss)을 최소화한다.

특수 편향 초기화(Specialized Bias Initialization)는 순환 신경망 아키텍처(Recurrent Neural Network Architecture)에서도 중요하다. 장단기 기억 신경망(Long Short-Term Memory Network, LSTM)은 학습 초기 단계에서 정보 유지(Information Retention)를 촉진하기 위해 양수 망각 게이트 편향(Positive Forget Gate Bias)을 자주 사용한다. 예를 들어 다른 기여분이 0일 때 망각 게이트 편향(Forget Gate Bias)을 1로 설정하면 약 0.731의 시그모이드 활성화(Sigmoid Activation)가 생성되며, 이전 기억 상태(Previous Memory State)의 상당 부분을 유지할 수 있도록 한다.

순환 게이트 편향 초기화(Recurrent Gate Bias Initialization)의 효과는 시퀀스 특성(Sequence Characteristic), 아키텍처 규약(Architectural Convention), 원하는 시간적 동작(Temporal Behavior)에 의존한다. 지나치게 큰 양수 망각 게이트 편향은 빠른 적응(Rapid Adaptation)이 필요한 상황에서도 지속적인 기억 유지(Persistent Memory Retention)를 촉진할 수 있다. 따라서 개발자는 모든 순환 매개변수(Recurrent Parameter)에 동일한 0이 아닌 값을 무분별하게 적용하기보다는 게이트별 편향 초기화(Gate-Specific Bias Initialization)를 아키텍처 설계 결정(Architectural Design Decision)으로 다루어야 한다.

편향 초기화는 정규화 계층(Normalization Layer)과도 상호작용한다. 아핀 변환 직후에 배치 정규화(Batch Normalization)가 적용되면 학습 과정에서 정규화가 채널별 평균(Channel-Wise Mean)을 차감하기 때문에 해당 변환의 편향은 종종 중복 매개변수(Redundant Parameter)가 된다. 따라서 많은 아키텍처는 이러한 계층의 편향을 비활성화하고 정규화 연산(Normalization Operation)의 학습 가능한 이동 매개변수(Learnable Shift Parameter)에 의존한다. 이러한 단순화(Simplification)는 표현 유연성을 보존하면서 불필요한 매개변수(Unnecessary Parameter)를 감소시킨다.

현대 딥러닝 프레임워크(Deep Learning Framework)는 영 편향 초기화(Zero Bias Initialization), 상수 편향 초기화, 정규 편향 초기화(Normal Bias Initialization), 균등 편향 초기화(Uniform Bias Initialization)를 위한 전용 유틸리티(Dedicated Utility)를 제공한다. 파이토치(PyTorch), 텐서플로(TensorFlow), 케라스(Keras), 잭스(JAX)는 개발자가 가중치 텐서(Weight Tensor)와 독립적으로 편향 매개변수를 구성할 수 있도록 한다. 그러나 일부 계층은 영 편향을 사용하고 다른 계층은 무작위 초기화를 사용하며 특수한 순환 아키텍처는 게이트별 초기화 규칙(Gate-Specific Initialization Rule)을 적용할 수 있으므로 프레임워크 기본 설정(Framework Default)을 신중하게 검토해야 한다.

편향 초기화의 실질적인 효과(Practical Effectiveness)는 활성화 이전 값의 분포(Preactivation Distribution), 뉴런 활성도(Neuron Activity), 초기 예측 확률, 손실값(Loss Value), 초기 수렴 동작(Early Convergence Behavior)을 모니터링함으로써 평가할 수 있다. 통제된 실험(Controlled Experiment)에서는 일관된 가중치 초기화, 아키텍처, 데이터셋(Dataset), 최적화 설정(Optimization Setting)을 유지해야 한다. 이러한 접근법은 편향값의 영향을 분리하고 특수 초기화(Specialized Initialization)가 기존 영 초기화(Conventional Zero Initialization)보다 측정 가능한 개선(Measurable Improvement)을 제공하는지를 판단하는 데 도움이 된다.

궁극적으로 편향 초기화는 적절한 가중치 초기화를 대체하는 방법이라기보다는 신경망 초기화(Neural Network Initialization)의 상호 보완적인 구성요소(Complementary Component)를 나타낸다. 영 초기화는 신뢰할 수 있는 범용 선택(General-Purpose Choice)으로 유지되는 반면, 특수 편향값(Specialized Bias Value)은 클래스 분포(Class Distribution), 목표값 통계(Target Statistics), 활성화 요구사항(Activation Requirement), 시간적 정보 유지에 관한 선호 조건(Temporal Retention Preference)을 반영할 수 있다. 이러한 관계를 이해하는 것은 더욱 신중한 아키텍처 설계(Architectural Design), 안정적인 최적화(Stable Optimization), 체계적인 딥러닝 공학(Systematic Deep Learning Engineering)을 지원한다.

## 07.06 Initialization for Deep Networks

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

심층 신경망 초기화(Initialization for Deep Neural Networks)는 다수의 계산 계층(Computational Layer)에 걸쳐 안정적인 정보 전파(Stable Information Propagation)와 효과적인 최적화(Effective Optimization)를 지원하는 매개변수 구성(Parameter Configuration)을 확립하는 과정이다. 신경망 깊이(Network Depth)가 증가함에 따라 개별 변환(Individual Transformation)에서 발생하는 작은 통계적 불균형(Statistical Imbalance)이 누적되어 상당한 수치적 문제(Numerical Problem)를 발생시킬 수 있다. 따라서 적절한 초기화는 각 계층을 독립적인 계산 단위(Isolated Computational Unit)로 취급하기보다는 아키텍처(Architecture)의 전체적인 동작(Collective Behavior)을 고려해야 한다.

심층 신경망(Deep Neural Network)은 입력 표현(Input Representation)에 선형 변환(Linear Transformation), 비선형 활성화 함수(Nonlinear Activation Function), 기타 계산 연산(Computational Operation)을 반복적으로 적용한다. 순전파(Forward Propagation) 과정에서 각 변환은 입력 신호(Incoming Signal)의 통계적 특성(Statistical Characteristic)을 변화시킨다. 연속적인 계층(Successive Layer)이 이러한 신호를 지속적으로 증폭하거나 감쇠시키면 출력 계층(Output Layer)에 도달하기 전에 활성화 크기(Activation Magnitude)가 지나치게 커지거나 작아질 수 있으며, 이는 표현 학습(Representation Learning)의 효과를 감소시킨다.

역전파(Backward Propagation) 과정에서도 기울기(Gradient)가 일련의 가중치 행렬(Weight Matrix)과 활성화 함수의 미분값(Activation Derivative)을 통해 전달되기 때문에 유사한 문제가 발생한다. 1보다 작은 계수(Factor)를 반복적으로 곱하면 기울기 소실(Vanishing Gradient)이 발생할 수 있으며, 1보다 큰 계수를 반복적으로 곱하면 기울기 폭주(Exploding Gradient)가 발생할 수 있다. 이러한 현상은 앞쪽 계층(Early Layer)이 많은 중간 변환(Intermediate Transformation)을 통해 전달되는 학습 신호(Learning Signal)에 의존하기 때문에 심층 아키텍처(Deep Architecture)에서 더욱 심각한 문제가 된다.

분산 보존 초기화(Variance-Preserving Initialization)는 이러한 문제를 제어하기 위한 기본적인 접근법을 제공한다. 계층 차원(Layer Dimension)과 활성화 특성(Activation Characteristic)에 따라 초기 가중치 분포(Initial Weight Distribution)를 선택함으로써 개발자는 신경망 전체에서 일관된 통계적 크기(Statistical Scale)를 유지하고자 한다. 자비에 초기화(Xavier Initialization)는 순방향 및 역방향 분산 요구사항(Forward and Backward Variance Requirement)의 균형을 유지하는 반면, 헤 초기화(He Initialization)는 정류 활성화 함수(Rectified Activation Function)에 의해 발생하는 신호의 이차 모멘트(Signal Second Moment) 감소를 보상한다.

그러나 평균적인 활성화 분산(Average Activation Variance)을 보존하는 것이 모든 입력 방향(Input Direction)에서 안정적인 전파(Stable Propagation)를 반드시 보장하는 것은 아니다. 특잇값(Singular Value)이 넓게 분포된 가중치 행렬은 특정 신호 성분(Signal Component)을 증폭시키는 동시에 다른 성분을 억제할 수 있다. 이러한 변환이 심층 신경망 전체에 걸쳐 누적되면 평균적인 통계적 크기가 허용 가능한 범위(Acceptable Range) 내에 유지되더라도 표현의 수치적 조건성(Conditioning)이 악화될 수 있다. 따라서 초기화는 통계적 크기와 변환 구조(Transformation Structure)를 모두 고려해야 한다.

직교 초기화(Orthogonal Initialization)는 제어된 특잇값 특성(Controlled Singular Value Property)을 가진 가중치 행렬을 구성함으로써 대안적인 접근법을 제공한다. 정방 직교행렬(Square Orthogonal Matrix)은 선형 변환 과정에서 벡터 노름(Vector Norm)을 보존하며, 방향별 신호 증폭(Directional Signal Amplification)과 감쇠(Attenuation)를 감소시키는 데 도움이 된다. 적절한 활성화 함수 의존적 이득 계수(Activation-Dependent Gain Factor)와 결합하면 직교 초기화는 심층 정보 전파(Deep Information Propagation)에 유리한 조건을 확립할 수 있지만, 비선형 연산(Nonlinear Operation)은 신경망 전체에서 정확한 노름 보존(Exact Norm Preservation)이 이루어지는 것을 방해한다.

동적 등거리성(Dynamical Isometry)의 개념은 신경망의 전체 입력-출력 야코비안(Input-Output Jacobian)의 특잇값을 분석함으로써 이러한 고려사항을 확장한다. 이러한 특잇값이 1에 가깝게 유지되면 섭동(Perturbation)과 기울기가 계층 전체에서 더욱 일관되게 전파될 수 있다. 근사적인 동적 등거리성(Approximate Dynamical Isometry)을 달성하려면 가중치 분산(Weight Variance)만을 고려하는 것이 아니라 초기화, 활성화 함수, 신경망 차원(Network Dimension), 아키텍처 연결성(Architectural Connectivity)에 관한 조율된 선택(Coordinated Choice)이 필요하다.

데이터 의존적 초기화 기법(Data-Dependent Initialization Technique)은 순수하게 이론적인 초기화 규칙(Theoretical Initialization Rule)의 한계를 해결하기 위한 또 다른 메커니즘을 제공한다. 계층 순차 단위 분산 초기화(Layer-Sequential Unit-Variance Initialization, LSUV)는 대표성을 가진 입력 표본(Representative Input Sample)을 사용하여 실제 활성화 통계(Actual Activation Statistics)를 측정하고 계층의 가중치를 순차적으로 조정한다. 이러한 절차는 이론적 가정(Theoretical Assumption)과 관측된 신경망 동작(Observed Network Behavior) 사이의 불일치(Discrepancy)를 보상할 수 있으며, 특히 입력 분포(Input Distribution) 또는 아키텍처 구성요소(Architectural Component)가 복잡한 통계적 특성을 나타내는 경우에 유용하다.

활성화 함수(Activation Function)는 심층 신경망에 적합한 초기화 전략(Initialization Strategy)을 결정하는 데 핵심적인 역할을 수행한다. 쌍곡탄젠트 함수(Hyperbolic Tangent Function)는 일반적으로 포화(Saturation)를 감소시키는 적절한 초기 활성화 이전 값의 크기(Initial Preactivation Magnitude)로부터 이점을 얻는 반면, 정류 선형 단위(Rectified Linear Unit, ReLU) 기반 함수는 음수 입력값(Negative Input Value)을 억제하는 특성에 대한 보상이 필요하다. 가우시안 오차 선형 단위(Gaussian Error Linear Unit, GELU)와 시그모이드 가중 선형 단위(Sigmoid Linear Unit, SiLU)를 포함하는 더욱 복잡한 활성화 함수는 통계적 동작이 단순화된 정류 가정(Simplified Rectification Assumption)과 다르므로 경험적 검증(Empirical Validation)이 필요할 수 있다.

정규화 계층(Normalization Layer)은 초기화와 학습 안정성(Training Stability) 사이의 관계에 상당한 영향을 미친다. 배치 정규화(Batch Normalization), 계층 정규화(Layer Normalization), 관련 기법은 중간 활성화 통계(Intermediate Activation Statistics)를 조절하여 특정 초기 가중치 크기(Initial Weight Scale)에 대한 민감도(Sensitivity)를 감소시킨다. 그럼에도 불구하고 정규화는 모든 초기화 관련 문제(Initialization-Related Problem)를 제거하지는 않으며, 특히 기울기 전파(Gradient Propagation), 잔차 분기 누적(Residual Branch Accumulation), 어텐션 메커니즘(Attention Mechanism), 수치 정밀도 제한(Numerical Precision Limitation)과 관련된 문제는 여전히 존재한다.

잔차 연결(Residual Connection)은 변환된 표현(Transformed Representation)을 항등 지름길 경로(Identity Shortcut Pathway) 또는 투영 지름길 경로(Projected Shortcut Pathway)와 결합하기 때문에 추가적인 고려사항을 도입한다. 이러한 연결은 더욱 직접적인 계산 경로(Computational Route)를 제공함으로써 기울기 전파를 개선하지만, 잔차 변환(Residual Transformation)을 반복적으로 더하면 활성화 크기가 증가할 수 있다. 따라서 표준 계층별 초기화(Standard Layer-Wise Initialization)는 다수의 잔차 블록(Residual Block)에 의해 발생하는 누적 통계적 영향(Cumulative Statistical Effect)을 고려하도록 수정되어야 할 수 있다.

잔차 분기 크기 조정(Residual Branch Scaling)은 개별 잔차 변환의 초기 기여도(Initial Contribution)를 감소시킴으로써 이러한 문제를 해결한다. 아키텍처에 따라 가중치 크기(Weight Scale)는 잔차 블록의 개수 또는 각 분기(Branch) 내부의 변환 개수를 기준으로 조정될 수 있다. 이러한 접근법은 심층 잔차 신경망(Deep Residual Network)이 항등 매핑(Identity Mapping)에 더욱 가까운 상태에서 학습을 시작하도록 지원하면서 최적화(Optimization)를 통해 점차 복잡한 변환이 형성될 수 있도록 한다.

일부 잔차 아키텍처(Residual Architecture)는 잔차 분기 내부의 마지막 변환(Final Transformation) 또는 정규화 크기 계수(Normalization Scale)를 0으로 초기화한다. 이러한 구성(Configuration)은 초기에 잔차 기여도(Residual Contribution)를 억제하여 해당 블록이 지름길 경로(Shortcut Pathway)와 근사적으로 동일하게 동작하도록 한다. 학습이 진행됨에 따라 잔차 분기는 점진적으로 의미 있는 변환(Meaningful Transformation)을 형성한다. 이러한 접근법의 효과는 세부적인 아키텍처 특성(Architectural Detail)과 초기에 억제된 매개변수(Initially Suppressed Parameter)를 활성화할 수 있는 기울기의 능력에 의존한다.

트랜스포머 아키텍처(Transformer Architecture)는 어텐션 메커니즘, 순방향 신경망 변환(Feedforward Transformation), 정규화 계층, 잔차 연결을 결합하기 때문에 추가적인 초기화 요구사항(Initialization Requirement)을 도입한다. 이러한 구성요소 사이의 통계적 상호작용(Statistical Interaction)은 모델 깊이(Model Depth)와 은닉 차원(Hidden Dimension)이 증가함에 따라 더욱 중요해진다. 초기화는 질의(Query), 키(Key), 값(Value), 어텐션 출력(Attention Output), 순방향 신경망 투영 행렬(Feedforward Projection Matrix)에 적절한 크기를 확립하는 동시에 잔차 신호 누적(Residual Signal Accumulation)을 제어해야 한다.

어텐션 메커니즘에서 지나치게 큰 질의 및 키 투영(Query and Key Projection)은 큰 어텐션 로짓(Attention Logit)을 생성하여 소프트맥스 분포(Softmax Distribution)가 과도하게 집중되도록 할 수 있다. 반대로 지나치게 작은 투영은 거의 균등한 어텐션 분포(Uniform Attention Distribution)를 생성할 수 있다. 크기 조정 내적 어텐션(Scaled Dot-Product Attention)은 헤드 차원(Head Dimensionality)에 따른 영향을 보상하지만, 적절한 투영 초기화(Projection Initialization)는 초기 학습(Early Training) 과정에서 유용한 어텐션 동작(Attention Behavior)과 안정적인 기울기(Stable Gradient)를 확립하는 데 여전히 중요하다.

순환 신경망(Recurrent Neural Network, RNN)은 순환 변환(Recurrent Transformation)이 시간적 시퀀스(Temporal Sequence)에 걸쳐 반복적으로 적용되기 때문에 이와 관련된 문제에 직면한다. 직교 순환 가중치 초기화(Orthogonal Recurrent Weight Initialization)는 시간적 신호(Temporal Signal)의 초기 전파를 개선할 수 있으며, 게이트별 편향 초기화(Gate-Specific Bias Initialization)는 정보 유지(Information Retention)를 조절할 수 있다. 이러한 기법은 초기화가 명시적으로 정의된 계층의 개수뿐만 아니라 반복적인 연산(Repeated Operation)으로부터 발생하는 유효 계산 깊이(Effective Computational Depth)도 고려해야 한다는 것을 보여준다.

편향 초기화(Bias Initialization) 역시 심층 아키텍처에서 가중치 초기화(Weight Initialization)와 조율되어야 한다. 가중치가 이미 충분한 대칭성 파괴(Symmetry Breaking)와 적절한 통계적 크기를 제공하는 경우에는 영 편향(Zero Bias)이 일반적으로 적절하다. 특수 출력 편향(Specialized Output Bias) 또는 순환 게이트 편향(Recurrent Gate Bias)은 유용한 사전 정보(Prior Information)를 반영할 수 있지만, 무분별한 비영 편향 초기화(Indiscriminate Nonzero Bias Initialization)는 연속적인 계층에 걸쳐 누적되는 체계적인 활성화 이동(Systematic Activation Shift)을 도입하고 분산 보존 가정(Variance-Preserving Assumption)을 약화시킬 수 있다.

수치 정밀도(Numerical Precision)는 대규모 딥러닝(Large-Scale Deep Learning)에서 고려해야 하는 또 다른 중요한 요소이다. 혼합 정밀도 학습(Mixed-Precision Training)은 계산 효율성(Computational Efficiency)과 메모리 활용도(Memory Utilization)를 향상하기 위해 낮은 정밀도의 수치 형식(Reduced-Precision Numerical Format)을 사용한다. 크기가 부적절하게 설정된 초기 매개변수(Initial Parameter)는 표현 가능한 수치 범위(Representable Numerical Range)를 초과하거나 정확하게 표현하기에는 지나치게 작은 활성화 또는 기울기를 생성할 수 있다. 따라서 적절한 초기화는 수치 안정화 기법(Numerical Stabilization Technique)과 정밀도 인식 학습 구성(Precision-Aware Training Configuration)을 보완해야 한다.

초기 매개변수 크기(Initial Parameter Scale)는 학습률(Learning Rate), 모멘텀(Momentum), 가중치 감쇠(Weight Decay), 적응형 갱신 규칙(Adaptive Update Rule)의 효과에 영향을 미치므로 초기화와 최적화 사이의 관계도 고려해야 한다. 안정적인 순전파를 생성하는 초기화 전략이라도 지나치게 공격적인 매개변수 갱신(Excessively Aggressive Parameter Update)에서는 낮은 성능을 나타낼 수 있다. 학습률 예열(Learning Rate Warmup), 기울기 클리핑(Gradient Clipping), 신중하게 선택된 최적화 설정(Optimization Setting)은 초기 학습 과정에서 유리한 초기 조건(Favorable Initial Condition)을 보존하는 데 도움이 될 수 있다.

초기화의 실질적인 검증(Practical Validation)은 계층별 활성화 평균(Layer-Wise Activation Mean), 분산(Variance), 기울기 노름(Gradient Norm), 매개변수 노름(Parameter Norm), 초기 손실값(Initial Loss Value)에 대한 측정을 포함해야 한다. 이러한 측정은 체계적인 신호 감쇠(Systematic Signal Attenuation), 과도한 증폭(Excessive Amplification), 비활성 뉴런(Inactive Neuron), 수치적 조건이 불량한 변환(Poorly Conditioned Transformation)을 식별하는 데 도움이 된다. 일관된 실험 조건(Consistent Experimental Condition)에서 여러 초기화 전략을 비교하면 이론적 가정이나 개별 학습 결과(Individual Training Outcome)에만 의존하는 것보다 더욱 강력한 근거를 확보할 수 있다.

초기 매개변수의 작은 차이가 후속 최적화 궤적(Subsequent Optimization Trajectory)에 영향을 미칠 수 있으므로 심층 신경망에서 초기화를 평가할 때 재현성(Reproducibility)은 특히 중요해진다. 난수 시드(Random Seed), 초기화 방법(Initialization Method), 이득 계수(Gain Factor), 아키텍처 구성(Architectural Configuration), 프레임워크 규약(Framework Convention)을 기록하면 더욱 체계적인 비교(Systematic Comparison)가 가능해진다. 여러 난수 시드에 걸친 실험(Experiment)은 신뢰할 수 있는 초기화 개선(Reliable Initialization Improvement)과 우연히 유리하게 형성된 매개변수 구성(Accidental Parameter Configuration)을 구별하는 데 도움이 된다.

궁극적으로 심층 신경망 초기화는 통계적 원리(Statistical Principle), 행렬 특성(Matrix Property), 활성화 특성, 최적화 요구사항(Optimization Requirement)을 통합하는 아키텍처 인식 공학 프로세스(Architecture-Aware Engineering Process)로 이해해야 한다. 어떠한 단일 초기화 방법도 모든 아키텍처에서 안정적인 학습(Stable Training)을 보장하지는 않는다. 이론적 원리에 기반한 초기화(Theoretically Informed Initialization)를 경험적 진단(Empirical Diagnostics) 및 아키텍처별 조정(Architecture-Specific Adjustment)과 결합하면 신뢰할 수 있는 수렴(Reliable Convergence), 확장 가능한 모델 개발(Scalable Model Development), 효과적인 딥러닝 공학(Effective Deep Learning Engineering)을 위한 더욱 견고한 기반을 제공할 수 있다.

## 07.07 Practical Init Checklist

![](images/image10.png){width="7.268055555555556in" height="7.268055555555556in"}

실용적인 초기화 점검표(Practical Initialization Checklist)는 신경망(Neural Network)의 초기 매개변수(Initial Parameter)를 선택하고 구현하며 검증하기 위한 체계적인 접근법(Systematic Approach)을 제공한다. 개발자는 프레임워크 기본 설정(Framework Default)이나 기존 초기화 규칙(Conventional Initialization Rule)에만 의존하기보다는 본격적인 학습(Full-Scale Training)에 계산 자원(Computational Resource)을 투입하기 전에 초기 매개변수 구성(Parameter Configuration)이 신경망 아키텍처(Network Architecture), 활성화 함수(Activation Function), 입력 분포(Input Distribution), 최적화 요구사항(Optimization Requirement)과 어떻게 상호작용하는지를 평가해야 한다.

첫 번째 고려사항은 신경망의 아키텍처 특성(Architectural Characteristic)을 식별하는 것이다. 완전 연결 신경망(Fully Connected Neural Network), 합성곱 신경망(Convolutional Neural Network, CNN), 순환 신경망(Recurrent Neural Network, RNN), 잔차 아키텍처(Residual Architecture), 트랜스포머(Transformer)는 정보 전파(Information Propagation)에 서로 다른 요구사항을 부과한다. 기존 초기화 방법(Conventional Initialization Method)이 충분한지 또는 특수한 초기화 전략(Specialized Initialization Strategy)이 필요한지를 판단하기 위해 신경망 깊이(Network Depth), 계층 차원(Layer Dimension), 연결 패턴(Connectivity Pattern), 반복적인 계산 연산(Repeated Computational Operation)을 검토해야 한다.

가중치 초기화 방법(Weight Initialization Method)을 선택하기 전에 활성화 함수를 검토해야 한다. 자비에 초기화(Xavier Initialization)는 일반적으로 쌍곡탄젠트 함수(Hyperbolic Tangent Function)와 같이 근사적으로 선형적이거나 대칭적인 활성화 함수에 합리적인 시작점(Starting Point)을 제공한다. 헤 초기화(He Initialization)는 정류 선형 단위(Rectified Linear Unit, ReLU) 기반 아키텍처에 일반적으로 적합하며, 직교 초기화(Orthogonal Initialization)는 순환 변환(Recurrent Transformation) 또는 특히 깊은 변환 구조(Deep Transformation)에 유용할 수 있다. 더욱 복잡한 활성화 함수는 적절한 초기화 크기(Initialization Scale)에 대한 경험적 평가(Empirical Evaluation)가 필요할 수 있다.

선택된 가중치 분포(Weight Distribution)의 통계적 특성(Statistical Property)은 명시적으로 정의되어야 한다. 무작위 정규 초기화(Random Normal Initialization)는 적절한 평균(Mean)과 표준편차(Standard Deviation)를 요구하는 반면, 무작위 균등 초기화(Random Uniform Initialization)는 적합한 하한 경계(Lower Boundary)와 상한 경계(Upper Boundary)를 요구한다. 서로 다른 확률분포(Probability Distribution)를 비교할 때는 분포 형태(Distribution Shape)의 영향과 전체 매개변수 크기(Overall Parameter Magnitude)의 차이를 구별하기 위해 가능한 한 이론적 분산(Theoretical Variance)을 일치시켜야 한다.

분산 보존 초기화 방법(Variance-Preserving Initialization Method)을 적용할 때는 계층 연결성(Layer Connectivity)을 정확하게 계산해야 한다. 입력 연결 수(Fan-in)는 유효 입력 연결(Effective Input Connection)의 개수를 나타내며, 출력 연결 수(Fan-out)는 유효 출력 연결(Effective Output Connection)의 개수를 나타낸다. 가중치 텐서 차원(Weight Tensor Dimension), 합성곱 커널 크기(Convolutional Kernel Size), 그룹 연결성(Grouped Connectivity), 행렬 방향(Matrix Orientation)을 잘못 해석하면 기반이 되는 수학적 공식(Mathematical Formula)이 정확하게 구현되더라도 부적절한 초기화 크기가 생성될 수 있다.

편향 초기화(Bias Initialization)는 가중치 초기화와 독립적으로 고려해야 한다. 적절하게 초기화된 가중치가 이미 대칭성 파괴(Symmetry Breaking)를 확립하기 때문에 영 편향(Zero Bias)은 많은 은닉 계층(Hidden Layer)에 신뢰할 수 있는 시작점을 제공한다. 특수 편향값(Specialized Bias Value)은 불균형 분류(Imbalanced Classification), 회귀 기준값(Regression Baseline), 순환 게이팅 메커니즘(Recurrent Gating Mechanism)에 유용할 수 있다. 이러한 값은 학습 동작 개선(Improved Learning Behavior)에 관한 임의적인 가정(Arbitrary Assumption)이 아니라 명시적인 통계적 요구사항(Statistical Requirement) 또는 아키텍처 요구사항(Architectural Requirement)을 반영해야 한다.

사용자 정의 초기화 절차(Custom Initialization Procedure)를 구현하기 전에 프레임워크별 초기화 규약(Framework-Specific Initialization Convention)을 확인해야 한다. 파이토치(PyTorch), 텐서플로(TensorFlow), 케라스(Keras), 잭스(JAX)는 기본 분포(Default Distribution), 텐서 배치 구조(Tensor Layout), 분산 크기 조정 규칙(Variance Scaling Rule), 난수 생성 메커니즘(Random Number Generation Mechanism)에서 차이를 나타낼 수 있다. 개발자는 동일한 이름의 초기화 방법이 서로 다른 프레임워크에서 반드시 동일한 매개변수 분포(Parameter Distribution)를 생성한다고 가정하기보다는 관련된 각 계층의 실제 초기화 동작(Actual Initialization Behavior)을 검토해야 한다.

특수 아키텍처(Specialized Architecture)는 기존 계층별 크기 조정(Conventional Layer-Wise Scaling)을 넘어서는 추가적인 초기화 점검(Additional Initialization Check)을 요구한다. 잔차 신경망(Residual Network)은 잔차 분기 크기 조정(Residual Branch Scaling) 또는 영 초기화된 잔차 기여분(Zero-Initialized Residual Contribution)으로부터 이점을 얻을 수 있으며, 트랜스포머는 어텐션 투영(Attention Projection)과 순방향 신경망 변환(Feedforward Transformation)에 대한 조율된 초기화(Coordinated Initialization)를 요구할 수 있다. 순환 신경망은 적절한 시간적 정보 전파(Temporal Information Propagation)와 정보 유지(Information Retention)를 지원하는 직교 순환 가중치(Orthogonal Recurrent Weight) 및 게이트별 편향(Gate-Specific Bias)으로부터 이점을 얻을 수 있다.

정규화 계층(Normalization Layer) 역시 초기화 검토(Initialization Review)에 포함되어야 한다. 배치 정규화(Batch Normalization)와 계층 정규화(Layer Normalization)는 특정 매개변수 크기(Parameter Scale)에 대한 민감도(Sensitivity)를 감소시키지만, 적절한 초기화의 필요성을 제거하지는 않는다. 학습 가능한 정규화 크기 계수(Learnable Normalization Scale)와 이동 매개변수(Shift Parameter)는 아키텍처 요구사항에 부합하도록 구성되어야 하며, 특히 정규화 매개변수(Normalization Parameter)가 잔차 분기(Residual Branch) 또는 기타 특수 계산 경로(Specialized Computational Pathway)의 초기 기여도(Initial Contribution)를 결정하는 경우에는 더욱 중요하다.

초기화 가정(Initialization Assumption)은 입력 특징(Input Feature)의 통계적 특성에 의존하는 경우가 많으므로 데이터 전처리(Data Preprocessing)를 검증해야 한다. 예상하지 못한 입력 크기(Unexpected Input Magnitude), 일관되지 않은 정규화(Inconsistent Normalization), 극단적인 이상값(Extreme Outlier), 잘못된 데이터 변환(Incorrect Data Transformation)은 다른 측면에서는 적절하게 설계된 초기화 전략을 약화시킬 수 있다. 따라서 대표성을 가진 학습 표본(Representative Training Sample)을 조사하여 해당 표본의 수치적 특성(Numerical Characteristic)이 의도된 활성화 분포(Activation Distribution) 및 가중치 분포와 호환되는지 확인해야 한다.

매개변수 초기화(Parameter Initialization) 이후에는 학습이 시작되기 전에 실제 가중치 텐서(Actual Weight Tensor)를 검사해야 한다. 중요한 측정 항목(Measurement Item)에는 경험적 평균(Empirical Mean), 표준편차, 최솟값(Minimum Value)과 최댓값(Maximum Value), 비유한 수치값(Nonfinite Numerical Value)의 존재 여부가 포함된다. 유한한 매개변수 표본(Finite Parameter Sample)은 자연스럽게 이론적 기댓값(Theoretical Expectation)에서 통계적 편차(Statistical Deviation)를 나타낸다는 점을 고려하면서 이러한 측정값을 의도된 초기화 분포(Intended Initialization Distribution)와 비교해야 한다.

대표성을 가진 학습 표본을 사용한 예비 순방향 연산(Preliminary Forward Pass)은 필수적인 진단 절차(Diagnostic Procedure)를 제공한다. 체계적인 신호 증폭(Systematic Signal Amplification) 또는 신호 감쇠(Signal Attenuation)를 식별하기 위해 연속적인 계층(Successive Layer)에 걸쳐 활성화 평균(Activation Mean), 분산(Variance), 크기(Magnitude)를 측정해야 한다. 개발자는 활성화 포화(Activation Saturation), 비활성 ReLU 뉴런의 비율(Proportion of Inactive ReLU Neurons), 예상하지 못한 출력 분포(Unexpected Output Distribution)도 조사해야 한다. 이러한 관찰 결과(Observation)는 초기 매개변수가 아키텍처 전체에서 의미 있는 정보 전파를 지원하는지를 판단하는 데 도움이 된다.

이후 기울기 전파(Gradient Propagation)의 초기 동작(Initial Behavior)을 평가하기 위해 예비 역방향 연산(Preliminary Backward Pass)을 수행해야 한다. 앞쪽 계층(Early Layer)과 깊은 계산 분기(Deep Computational Branch)에 특별한 주의를 기울이면서 계층 전체의 기울기 노름(Gradient Norm)과 통계적 분포(Statistical Distribution)를 조사해야 한다. 극도로 작은 기울기(Extremely Small Gradient), 지나치게 큰 기울기(Excessively Large Gradient), 비유한 기울기 값(Nonfinite Gradient Value)은 초기화 문제(Initialization Problem)를 나타낼 수 있지만, 손실 구성(Loss Configuration), 데이터 품질(Data Quality), 아키텍처 구현(Architectural Implementation) 역시 함께 조사해야 한다.

초기 손실값(Initial Loss Value)과 예측 분포(Prediction Distribution)는 초기화 품질(Initialization Quality)에 관한 추가적인 정보를 제공한다. 분류 신경망(Classification Network)은 의도된 초기 출력 가정(Initial Output Assumption)과 일치하는 예측을 생성해야 하며, 회귀 신경망(Regression Network)은 수치적으로 합리적인 범위(Numerically Reasonable Range) 내에서 출력을 생성해야 한다. 예상보다 큰 손실(Unexpectedly Large Loss)은 부적절한 매개변수 크기, 잘못된 출력 편향값(Output Bias Value), 일치하지 않는 활성화 함수(Mismatched Activation Function), 모델 출력(Model Output)과 목표 표현(Target Representation) 사이의 불일치(Inconsistency)를 나타낼 수 있다.

기존 초기화가 만족스럽지 않은 활성화 통계(Unsatisfactory Activation Statistics)를 생성하는 경우에는 계층 순차 단위 분산 초기화(Layer-Sequential Unit-Variance Initialization, LSUV)와 같은 데이터 의존적 초기화 기법(Data-Dependent Initialization Technique)을 고려할 수 있다. 이러한 방법은 이론적 가정(Theoretical Assumption)에 전적으로 의존하는 대신 측정된 신경망 동작(Measured Network Behavior)에 따라 초기 매개변수 크기를 조정한다. 초기화 절차가 제어 가능하고 재현 가능한 상태를 유지하도록 대표성을 가진 보정 표본(Representative Calibration Sample), 수치 안정화 임계값(Numerical Stabilization Threshold), 수렴 허용오차(Convergence Tolerance), 최대 조정 반복 횟수(Maximum Adjustment Iteration)를 설정해야 한다.

초기화는 선택된 최적화 구성(Optimization Configuration)과 함께 평가되어야 한다. 학습률(Learning Rate), 모멘텀 계수(Momentum Coefficient), 적응형 최적화 알고리즘(Adaptive Optimization Algorithm), 가중치 감쇠(Weight Decay), 기울기 클리핑(Gradient Clipping)은 학습 과정에서 초기 매개변수 구성이 어떻게 변화하는지에 영향을 미친다. 이론적으로 적절한 초기화 전략이라도 지나치게 공격적인 최적화 설정(Excessively Aggressive Optimization Setting)과 결합되면 불안정한 동작(Unstable Behavior)을 발생시킬 수 있다. 짧은 예비 학습 실행(Preliminary Training Run)은 본격적인 실험(Full-Scale Experimentation) 이전에 이러한 상호작용(Interaction)을 식별하는 데 도움이 된다.

FP16 또는 BF16과 같은 낮은 정밀도의 수치 형식(Reduced-Precision Format)을 사용하여 학습할 때는 수치 정밀도(Numerical Precision)를 고려해야 한다. 초기 활성화와 기울기 크기(Gradient Magnitude)는 선택된 수치 형식의 수치적 특성(Numerical Characteristic)과 호환되는 범위 내에 유지되어야 한다. 오버플로(Overflow), 언더플로(Underflow), 비유한 값(Nonfinite Value), 손실 크기 조정 동작(Loss Scaling Behavior)을 모니터링하면 전체 정밀도 테스트(Full-Precision Testing)에서는 나타나지 않을 수 있는 정밀도 관련 문제(Precision-Related Problem)를 식별하는 데 도움이 된다. 따라서 초기화와 수치 안정화 메커니즘(Numerical Stabilization Mechanism)은 함께 평가되어야 한다.

재현성(Reproducibility)을 확보하려면 분포 유형(Distribution Type), 크기 조정 공식(Scaling Formula), 이득 계수(Gain Factor), 편향값(Bias Value), 난수 시드(Random Seed), 프레임워크 버전(Framework Version)을 포함한 모든 관련 초기화 설정(Initialization Setting)을 기록해야 한다. 사용자 정의 초기화 함수(Custom Initialization Function)와 아키텍처별 조정(Architecture-Specific Adjustment)은 모델 구성 파일(Model Configuration File)과 함께 보존되어야 한다. 이러한 기록(Record)은 개발자가 실험 조건(Experimental Condition)을 재구성하고 예상하지 못한 학습 동작(Unexpected Training Behavior)을 조사하며 제어되지 않은 차이(Uncontrolled Difference)를 도입하지 않고 대안적인 초기화 전략(Alternative Initialization Strategy)을 비교할 수 있도록 한다.

통제된 실험(Controlled Experiment)은 일관된 데이터셋(Dataset), 아키텍처, 최적화 설정(Optimization Setting), 평가 절차(Evaluation Procedure)를 사용하여 초기화 방법을 비교해야 한다. 학습 손실(Training Loss), 검증 성능(Validation Performance), 수렴 속도(Convergence Speed), 기울기 안정성(Gradient Stability), 계산 비용(Computational Cost)을 함께 조사해야 한다. 여러 난수 시드에 걸쳐 실험을 반복하는 것은 단일 학습 실행(Single Training Run)에서 가장 좋은 결과를 생성하는 방법을 선택하는 것보다 초기화 효과(Initialization Effectiveness)에 대한 더욱 신뢰할 수 있는 평가(Reliable Assessment)를 제공한다.

초기화 절차는 새롭게 구성된 모델(Newly Constructed Model)과 사전 학습된 아키텍처(Pretrained Architecture) 또는 부분적으로 전이된 아키텍처(Partially Transferred Architecture)를 구별해야 한다. 사전 학습된 신경망(Pretrained Network)에 전역 초기화 함수(Global Initialization Function)를 적용하면 가치 있는 학습된 매개변수(Learned Parameter)를 의도하지 않게 덮어쓸 수 있다. 전이 학습(Transfer Learning) 또는 미세 조정(Fine-Tuning)을 수행할 때는 일반적으로 초기화를 새롭게 도입된 계층(Newly Introduced Layer)이나 의도적으로 재설정할 구성요소(Deliberately Reset Component)로 제한해야 하며, 기존 사전 학습 매개변수(Pretrained Parameter)는 의도된 학습 전략(Training Strategy)에 따라 보존해야 한다.

궁극적으로 실용적인 초기화 점검표는 경직된 범용 규칙(Universal Rule)의 집합이라기보다는 반복 가능한 공학적 작업 흐름(Repeatable Engineering Workflow)으로 기능해야 한다. 적절한 초기화는 아키텍처 분석(Architectural Analysis)에서 시작하여 통계적 매개변수 선택(Statistical Parameter Selection)과 구현 검증(Implementation Verification)을 거치며, 순전파(Forward Propagation), 기울기 동작(Gradient Behavior), 초기 최적화(Early Optimization)에 대한 경험적 검증(Empirical Validation)으로 마무리된다. 이러한 활동을 결합하면 방지할 수 있는 학습 실패(Avoidable Training Failure)를 감소시키고 재현 가능하며 확장 가능하고 효과적인 신경망 개발(Neural Network Development)을 위한 신뢰할 수 있는 기반(Reliable Foundation)을 확립할 수 있다.
