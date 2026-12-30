**Volume 18. Neural Networks**

# 03. Activation Functions

## 03.00 Why Activation Functions Are Needed

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

활성화 함수(Activation Function)는 개별 뉴런(Neuron)이 입력을 출력으로 변환하는 방식을 결정하는 신경망(Neural Network)의 핵심 구성 요소이다. 뉴런은 먼저 입력값의 가중합(Weighted Sum)을 계산하고 편향(Bias) 항을 더한다. 이후 활성화 함수는 이러한 중간 결과를 출력 신호(Output Signal)로 변환한다. 이러한 변환을 통해 신경망은 선형 수학 연산(Linear Mathematical Operation)만으로는 표현할 수 없는 복잡한 관계를 표현할 수 있다.

활성화 함수가 없다면 신경망은 연속적인 선형 변환(Linear Transformation) 또는 아핀 변환(Affine Transformation)으로만 구성된다. 여러 계층(Layer)이 서로 다른 가중치(Weight)와 편향(Bias)을 포함하더라도 이들을 결합한 수학적 연산은 단일 아핀 변환과 동일하다. 결과적으로 계층의 수를 증가시키더라도 신경망의 표현 능력(Expressive Capability)을 근본적으로 향상하거나 본질적으로 비선형적인 문제를 해결할 수 없다.

비선형 활성화 함수(Nonlinear Activation Function)가 없는 여러 완전 연결 계층(Fully Connected Layer)으로 구성된 신경망을 고려해 보자. 각 계층은 입력에 가중치 행렬(Weight Matrix)을 곱하고 편향 벡터(Bias Vector)를 더한다. 연속적인 행렬 곱셈(Matrix Multiplication)과 덧셈은 하나의 행렬 곱셈과 편향 덧셈으로 통합할 수 있으므로 전체 신경망은 하나의 등가 계층(Equivalent Layer)으로 단순화될 수 있다. 따라서 신경망의 깊이(Network Depth)만으로는 선형 모델링(Linear Modeling)의 한계를 극복할 수 없다.

비선형 활성화 함수(Nonlinear Activation Function)는 일반적으로 단일 가중치 행렬로 통합할 수 없는 변환을 도입함으로써 이러한 한계를 극복한다. 연속적인 계층 사이에 비선형 연산(Nonlinear Operation)이 삽입되면 각 계층은 이전 계층에서 생성된 표현(Representation)을 근본적으로 다른 방식으로 변환할 수 있다. 이러한 메커니즘(Mechanism)을 통해 신경망은 입력과 출력 사이에서 점차 복잡하고 정교한 수학적 관계를 구성할 수 있다.

비선형성(Nonlinearity)의 중요성은 배타적 논리합(Exclusive OR, XOR) 문제를 살펴볼 때 특히 명확하게 나타난다. XOR은 두 이진 입력(Binary Input)이 서로 다를 때 양성 출력(Positive Output)을 생성하고, 동일할 때 음성 출력(Negative Output)을 생성한다. 이러한 출력 범주(Category)는 하나의 직선 결정 경계(Decision Boundary)를 사용하여 분리할 수 없다. 비선형 은닉 계층 활성화(Nonlinear Hidden Activation)를 사용하는 다층 신경망(Multilayer Neural Network)은 입력 공간(Input Space)을 변환하여 각 범주를 분리할 수 있는 표현을 구성한다.

활성화 함수는 신경망 내부에서 정보가 전파되는 방식(Information Propagation)을 제어하는 메커니즘도 제공한다. 선택된 함수의 수학적 특성(Mathematical Property)에 따라 뉴런은 특정 입력 신호를 증폭(Amplification), 억제(Suppression), 유지(Preservation)하거나 완전히 제거(Elimination)할 수 있다. 이러한 동작을 통해 신경망은 정보성이 높은 특징(Informative Feature)을 강조하고 관련성이 낮은 신호의 영향을 줄일 수 있다. 다만 실제 유용성은 학습된 매개변수(Learned Parameter)에 따라 달라진다.

활성화(Activation)의 개념은 입력 신호에 따라 전기적 반응(Electrical Response)을 생성하는 생물학적 뉴런(Biological Neuron)의 단순화된 설명에서 영감을 얻었다. 초기 인공 뉴런(Artificial Neuron)은 이러한 동작을 모방하기 위해 임계값 함수(Threshold Function)를 사용하였다. 그러나 현대의 활성화 함수는 생물학적 신경 처리 과정(Biological Neural Process)을 정확하게 재현하기보다는 효과적인 표현 학습(Representation Learning)과 수치 최적화(Numerical Optimization)를 지원하도록 설계된 수학적·계산적 메커니즘이다.

초기의 대표적인 활성화 함수 중 하나는 이진 계단 함수(Binary Step Function)로, 입력값이 사전에 정의된 임계값(Threshold)을 초과하는지에 따라 이산 출력(Discrete Output)을 생성한다. 이러한 함수는 기본적인 뉴런 동작과 이진 의사결정(Binary Decision-Making)을 설명하는 데 유용하지만, 도함수(Derivative)가 거의 모든 지점에서 0이고 임계값에서는 정의되지 않는다. 이러한 특성으로 인해 다층 신경망의 일반적인 경사 기반 학습(Gradient-Based Training)에는 적합하지 않다.

미분 가능한 활성화 함수(Differentiable Activation Function)와 거의 모든 지점에서 미분 가능한 활성화 함수(Almost-Everywhere Differentiable Activation Function)는 역전파(Backpropagation) 과정에서 사용할 수 있는 기울기(Gradient)를 제공함으로써 이러한 문제를 해결한다. 기울기는 뉴런의 입력 변화가 출력에 어떠한 영향을 미치는지를 나타낸다. 이러한 도함수를 연속적인 계층을 통해 역방향으로 전파함으로써 학습 알고리즘(Learning Algorithm)은 전체 예측 오차(Prediction Error)를 줄이기 위해 개별 가중치와 편향을 어떻게 조정해야 하는지 결정한다.

활성화 함수와 기울기 전파(Gradient Propagation) 사이의 관계는 심층 신경망(Deep Neural Network)에서 특히 중요하다. 역전파 과정에서 기울기는 가중치 행렬과 활성화 함수의 도함수에 반복적으로 곱해진다. 이러한 요소들이 지속적으로 기울기의 크기를 감소시키면 초기 계층은 충분한 학습 신호(Learning Signal)를 전달받지 못할 수 있다. 반대로 반복적인 증폭은 지나치게 큰 기울기와 불안정한 매개변수 갱신(Parameter Update)을 발생시킬 수 있다.

시그모이드 함수(Sigmoid Function)는 임의의 실수 입력(Real-Valued Input)을 0과 1 사이의 값으로 변환하는 고전적인 비선형 활성화 방식이다. 부드럽고 제한된 출력 범위(Bounded Output Range)는 이진 분류(Binary Classification)에서 확률(Probability)을 표현하는 데 유용하다. 그러나 입력값이 매우 큰 양수 또는 음수일 때 시그모이드 함수의 도함수는 매우 작아지므로 심층 신경망의 은닉 계층 전반에 사용하면 포화(Saturation)와 기울기 소실(Vanishing Gradient) 문제가 발생할 수 있다.

하이퍼볼릭 탄젠트 함수(Hyperbolic Tangent Function)는 일반적으로 Tanh라고 불리며, -1과 1 사이의 출력을 생성하는 또 다른 부드러운 비선형 변환(Smooth Nonlinear Transformation)을 제공한다. 출력이 0을 중심으로 분포하는 영 중심 출력(Zero-Centered Output) 특성은 특정 신경망 아키텍처(Neural Network Architecture)에서 시그모이드 활성화보다 유리할 수 있다. 그러나 Tanh 역시 극단적인 입력값에서 포화 현상이 발생하므로 충분히 깊은 신경망에서는 기울기 전파를 제한하고 학습 효율성(Learning Efficiency)을 감소시킬 수 있다.

정류 선형 유닛(Rectified Linear Unit, ReLU)은 양수 입력을 그대로 반환하고 음수 입력을 0으로 대체하는 계산 효율적인 대안을 도입하였다. ReLU는 두 개의 선형 영역(Linear Region)으로 구성되지만, 이러한 영역의 결합은 비선형 함수(Nonlinear Function)를 형성한다. 양수 영역에서 일정한 도함수를 유지하는 특성은 활성화된 뉴런(Active Neuron)의 기울기 신호(Gradient Signal)를 보존하는 데 도움이 되므로 다양한 심층 학습 아키텍처(Deep Learning Architecture)에서 특히 유용하다.

ReLU는 음수 입력을 받는 뉴런이 0을 출력하므로 희소 활성화 패턴(Sparse Activation Pattern)을 형성할 가능성도 제공한다. 따라서 서로 다른 입력 샘플(Input Sample)은 서로 다른 뉴런의 부분집합(Subset)을 활성화할 수 있으며, 이를 통해 신경망은 입력 의존적 표현(Input-Dependent Representation)을 구성할 수 있다. 그러나 지속적으로 음수 영역에 머무르는 뉴런은 유효한 기울기를 전달받지 못하게 될 수 있으며, 이러한 학습 문제를 일반적으로 죽은 ReLU 문제(Dying ReLU Problem)라고 한다.

누설 정류 선형 유닛(Leaky Rectified Linear Unit, Leaky ReLU), 지수 선형 유닛(Exponential Linear Unit, ELU), 스케일 조정 지수 선형 유닛(Scaled Exponential Linear Unit, SELU)과 같은 대안적 활성화 함수(Alternative Activation Function)는 음수 입력 영역에서 뉴런의 동작을 변경한다. 이러한 접근 방식은 기존 ReLU의 한계를 해결하거나 활성화 분포(Activation Distribution)를 개선하고, 적절한 아키텍처 조건에서 보다 안정적인 학습을 지원하는 것을 목표로 한다. 이러한 함수의 효과는 초기화(Initialization), 신경망 깊이(Network Depth), 학습 구성(Training Configuration) 등의 요소에 따라 달라진다.

가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU)과 시그모이드 선형 유닛(Sigmoid Linear Unit, SiLU)과 같은 현대적인 활성화 함수는 억제되는 신호와 유지되는 신호 사이에서 더욱 부드러운 전환(Smooth Transition)을 제공한다. 이러한 함수는 양수 입력과 음수 입력 사이에 엄격한 경계를 적용하는 대신 개별 입력값의 기여도(Contribution)를 연속적으로 조정한다. 이러한 특성으로 인해 트랜스포머(Transformer)와 고급 컴퓨터 비전 모델(Advanced Computer Vision Model)을 포함한 현대적인 아키텍처에서 널리 활용되고 있다.

활성화 함수는 비선형성을 도입하는 것뿐만 아니라 신경망이 계층적 특징 표현(Hierarchical Feature Representation)을 형성하도록 지원한다. 초기 계층(Early Layer)은 상대적으로 단순한 패턴(Pattern)에 반응하고, 후속 계층(Subsequent Layer)은 이러한 반응을 결합하여 더욱 추상적인 구조(Abstract Structure)를 구성할 수 있다. 예를 들어 영상 인식(Image Recognition)에서는 연속적인 비선형 변환을 통해 각 계층의 특징을 수동으로 정의하지 않고도 경계선(Edge), 질감(Texture), 객체 구성 요소(Object Component), 완전한 객체(Complete Object)를 표현할 수 있다.

활성화 함수는 신경망이 구성하는 결정 경계(Decision Boundary)의 기하학적 구조(Geometric Structure)에도 영향을 미친다. 선형 모델(Linear Model)은 일반적으로 초평면(Hyperplane)을 사용하여 특징 공간(Feature Space)을 분할하지만, 비선형 은닉 계층 활성화를 사용하는 신경망은 곡선형(Curved), 불규칙형(Irregular) 또는 구간별 선형(Piecewise Linear) 결정 경계를 구성할 수 있다. 다수의 비선형 뉴런(Nonlinear Neuron)을 결합함으로써 신경망은 입력 변수(Input Variable) 사이의 복잡한 관계를 표현하고 분포가 상당 부분 중첩되는 범주를 구분할 수 있다.

비선형 활성화 함수의 이론적 중요성은 보편 근사 정리(Universal Approximation Theorem)를 통해서도 확인할 수 있다. 적절한 수학적 조건에서 충분히 넓은 은닉 계층(Hidden Layer)과 적합한 비선형 활성화 함수를 포함하는 신경망은 콤팩트 정의역(Compact Domain)에서 연속 함수(Continuous Function)를 근사할 수 있다. 그러나 이러한 이론적 능력(Theoretical Capability)이 효율적인 학습, 실용적인 모델 크기(Model Size), 정확한 일반화(Generalization) 또는 성공적인 최적화(Optimization)를 보장하는 것은 아니다.

활성화 함수는 개별 신경망 계층의 역할에 따라 선택되어야 한다. 은닉 계층은 주로 특징 추출(Feature Extraction)과 기울기 전파를 지원하는 비선형 변환을 필요로 한다. 반면 출력 계층(Output Layer)은 목표 문제(Target Problem)의 특성에 부합하는 값을 생성해야 한다. 회귀 문제(Regression Task)에서는 항등 함수(Identity Function)를 출력에 사용할 수 있으며, 이진 분류에서는 시그모이드 확률(Sigmoid Probability), 상호 배타적 다중 클래스 분류(Mutually Exclusive Multiclass Classification)에서는 일반적으로 소프트맥스 확률(Softmax Probability)을 사용한다.

소프트맥스(Softmax)는 여러 출력 점수(Output Score)를 정규화된 확률 분포(Normalized Probability Distribution)로 변환한다는 점에서 일반적인 원소별 활성화 함수(Element-Wise Activation Function)와 차이가 있다. 생성된 각각의 확률은 해당 출력 벡터(Output Vector)에 포함된 모든 점수에 의존한다. 로그 소프트맥스(LogSoftmax)는 이러한 확률의 로그 표현(Logarithmic Representation)을 제공하며 수치적으로 안정적인 분류 작업 흐름(Numerically Stable Classification Workflow)을 지원한다. 이러한 함수는 활성화 메커니즘이 여러 출력 뉴런(Output Neuron) 사이의 관계도 형성할 수 있음을 보여준다.

궁극적으로 활성화 함수의 선택(Activation Function Selection)은 표현 능력(Expressive Capability), 기울기 안정성(Gradient Stability), 계산 효율성(Computational Efficiency), 수치 정밀도(Numerical Precision), 전체 아키텍처와의 호환성(Architectural Compatibility) 사이의 균형을 고려하는 과정이다. 활성화 함수는 가중치 초기화(Weight Initialization), 정규화(Normalization), 최적화 알고리즘(Optimization Algorithm), 손실 함수(Loss Function)와 밀접하게 상호작용한다. 이러한 상호작용을 이해하는 것은 개별 활성화 함수를 비교하고 실질적인 신경망 개발(Practical Neural Network Development)에 적합한 비선형 변환을 선택하기 위한 기초가 된다.

## 03.01 Sigmoid and Tanh [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

시그모이드 함수(Sigmoid Function)와 하이퍼볼릭 탄젠트 함수(Hyperbolic Tangent Function)는 인공 신경망(Artificial Neural Network)의 발전에 중요한 역할을 수행해 온 고전적인 비선형 활성화 함수(Nonlinear Activation Function)이다. 두 함수는 부드럽고 연속적인 수학적 연산(Mathematical Operation)을 통해 실수 입력(Real-Valued Input)을 제한된 출력 범위(Bounded Output Range)로 변환한다. 이러한 미분 가능 특성(Differentiable Property)은 경사 기반 학습(Gradient-Based Learning)을 가능하게 하며, 비선형 변환(Nonlinear Transformation)과 신경망 최적화(Neural Network Optimization) 사이의 관계를 이해하는 기초를 제공한다.

로지스틱 함수(Logistic Function)라고도 알려진 시그모이드 함수(Sigmoid Function)는 수학적으로 sigmoid(x) = 1 / (1 + exp(-x))로 정의되며, 여기서 x는 뉴런(Neuron)이 전달받는 입력값(Input Value)을 나타낸다. 이 함수는 모든 유한한 실수 입력을 0과 1 사이의 출력값으로 변환한다. 큰 양수 입력(Positive Input)은 1에 가까운 출력을 생성하고, 큰 음수 입력(Negative Input)은 0에 가까운 출력을 생성한다. 입력값이 0이면 정확히 0.5의 출력값을 생성한다.

시그모이드 함수의 특징적인 S자형 곡선(S-Shaped Curve)은 출력의 하한(Lower Bound)과 상한(Upper Bound) 사이에서 부드러운 전환(Smooth Transition)을 제공한다. 사전에 정의된 임계값(Threshold)에서 급격한 변화를 발생시키는 이진 계단 함수(Binary Step Function)와 달리 시그모이드 함수는 입력값의 크기(Input Magnitude)에 따라 출력을 점진적으로 변화시킨다. 이러한 연속적 동작(Continuous Behavior)을 통해 신경망은 개별 뉴런을 이진 상태(Binary State)로 제한하지 않고 중간 활성화 수준(Intermediate Activation Level)을 표현할 수 있다.

시그모이드 함수의 가장 중요한 수학적 특성(Mathematical Property) 중 하나는 전체 실수 정의역(Real Number Domain)에서 미분 가능성(Differentiability)을 갖는다는 것이다. 시그모이드 함수의 도함수(Derivative)는 sigmoid\'(x) = sigmoid(x) × (1 - sigmoid(x))로 표현할 수 있다. 도함수를 활성화 출력(Activation Output)으로부터 직접 계산할 수 있으므로 역전파(Backpropagation) 과정에서 비교적 간단하게 연산할 수 있다. 도함수의 최댓값(Maximum Derivative)은 0.25이며 입력값이 0일 때 발생한다.

시그모이드 함수는 입력값의 절댓값이 충분히 커지면 활성화 포화(Activation Saturation)라고 알려진 현상을 나타낸다. 이러한 영역에서는 입력값이 크게 변화하더라도 출력값은 매우 작게 변화한다. 활성화 출력이 0 또는 1에 가까워질수록 도함수는 0에 가까워진다. 결과적으로 포화 영역(Saturated Region)에서 동작하는 뉴런은 약한 기울기 신호(Gradient Signal)를 전달받게 되므로 가중치(Weight)와 편향(Bias)을 효과적으로 갱신하기 어려워진다.

시그모이드 함수가 여러 은닉 계층(Hidden Layer)에 걸쳐 반복적으로 적용되면 상대적으로 작은 도함수로 인해 기울기 소실 문제(Vanishing Gradient Problem)가 발생할 수 있다. 역전파 과정에서 기울기(Gradient)는 연속적인 계층의 활성화 함수 도함수 및 가중치 행렬(Weight Matrix)과 반복적으로 곱해진다. 다른 요소들이 이러한 감소를 보완하지 못하면 초기 계층(Early Layer)에 도달하는 기울기가 극도로 작아질 수 있으며, 결과적으로 학습 속도(Learning Speed)가 느려지고 특징 추출(Feature Extraction)의 효과가 감소한다.

시그모이드 함수의 또 다른 특징은 출력 분포(Output Distribution)가 0을 중심으로 형성되지 않는다는 것이다. 모든 유한한 입력에 대한 출력값이 양수이므로 후속 계층(Subsequent Layer)은 양의 평균(Positive Mean)을 갖는 활성화 값을 전달받는다. 특정 조건에서 이러한 특성은 상관된 매개변수 갱신(Correlated Parameter Update)과 비효율적인 최적화 경로(Optimization Trajectory)를 유발할 수 있다. 정규화 기법(Normalization Technique)을 통해 이러한 영향을 줄일 수 있지만, 일반적으로 시그모이드는 심층 은닉 계층(Deep Hidden Layer)의 기본 활성화 함수로서 상대적으로 매력도가 낮다.

이러한 한계에도 불구하고 시그모이드 함수는 이진 분류(Binary Classification) 문제에서 여전히 매우 중요한 역할을 수행한다. 신경망은 시그모이드 출력을 사용하여 일반적으로 로짓(Logit)이라고 불리는 제한되지 않은 예측 점수(Prediction Score)를 양성 클래스(Positive Class)의 추정 확률(Estimated Probability)로 해석할 수 있는 값으로 변환한다. 생성된 확률은 결정 임계값(Decision Threshold)과 비교하여 이진 예측(Binary Prediction)을 생성하는 데 사용할 수 있다. 다만 확률 보정(Probability Calibration)은 별도로 평가되어야 한다.

시그모이드 함수는 하나의 입력이 여러 범주에 동시에 속할 수 있는 다중 레이블 분류(Multi-Label Classification)에서도 널리 사용된다. 각 출력 뉴런(Output Neuron)은 자신의 로짓을 0과 1 사이의 확률로 독립적으로 변환한다. 소프트맥스(Softmax)와 달리 시그모이드 함수는 모든 범주의 확률 합계가 1이 되도록 요구하지 않는다. 이러한 특성은 중첩 레이블(Overlapping Label), 동시 속성(Simultaneous Attribute), 다중 검출 조건(Multiple Detected Conditions)을 포함하는 응용 분야에 적합하다.

일반적으로 Tanh라고 약칭되는 하이퍼볼릭 탄젠트 함수(Hyperbolic Tangent Function)는 또 다른 고전적인 비선형 활성화 함수이다. 수학적으로 tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))로 정의된다. 이 함수는 유한한 실수 입력을 -1과 1 사이의 출력값으로 변환한다. 음수 입력은 음수 출력을 생성하고, 양수 입력은 양수 출력을 생성하며, 입력값이 0이면 출력값도 0이 된다.

Tanh는 시그모이드와 유사한 S자형 곡선(S-Shaped Curve)을 나타내지만 출력 범위(Output Range)가 0을 중심으로 대칭적(Symmetric)이라는 특징을 갖는다. 두 함수 사이의 관계는 tanh(x) = 2 × sigmoid(2x) - 1로 표현할 수 있다. 이러한 수학적 관계(Mathematical Relationship)는 Tanh가 시그모이드 함수의 스케일을 조정하고 이동시킨 형태(Scaled and Shifted Version)로 이해될 수 있음을 보여준다. 또한 더 넓은 출력 범위와 원점(Origin) 주변에서 더욱 가파른 전환 특성을 제공한다.

Tanh 함수의 도함수는 tanh\'(x) = 1 - tanh²(x)로 표현할 수 있다. 도함수의 최댓값은 1이며 입력값이 0일 때 발생한다. 따라서 Tanh는 시그모이드 함수와 비교하여 원점에 가까운 입력값에 대해 더욱 강한 기울기 신호(Stronger Gradient Signal)를 제공할 수 있다. 이러한 특성은 특정 신경망 구성(Neural Network Configuration)에서 기울기 전파(Gradient Propagation)를 개선할 수 있으며, 특히 활성화 값이 중앙의 비포화 영역(Nonsaturated Region)에 유지될 때 효과적이다.

Tanh의 영 중심 출력(Zero-Centered Output) 특성은 은닉 계층 응용(Hidden-Layer Application)에서 시그모이드 함수보다 중요한 장점을 제공한다. 입력 분포(Input Distribution)와 학습된 매개변수(Learned Parameter)가 적절하게 균형을 이루면 Tanh는 평균이 0에 가까운 양수 및 음수 활성화 값을 생성할 수 있다. 이러한 표현(Representation)은 더욱 균형 잡힌 매개변수 갱신(Balanced Parameter Update)을 지원하고 최적화 효율성(Optimization Efficiency)을 개선할 수 있다. 그러나 영 중심 출력만으로 안정적인 학습(Stable Training)이 보장되는 것은 아니다.

시그모이드 함수와 마찬가지로 Tanh는 입력값이 지나치게 큰 양수 또는 음수가 될 때 포화 현상(Saturation Phenomenon)을 나타낸다. 출력값이 1 또는 -1에 가까워질수록 도함수는 0에 가까워진다. 결과적으로 Tanh 기반 신경망(Tanh-Based Neural Network)에서도 여러 포화 계층(Saturated Layer)이 결합되면 기울기 소실(Vanishing Gradient)이 발생할 수 있다. 원점 주변에서 개선된 도함수 특성은 시그모이드 함수의 일부 한계를 완화하지만 근본적인 포화 문제(Saturation Problem)를 제거하지는 못한다.

시그모이드와 Tanh 사이의 실질적인 차이는 순환 신경망(Recurrent Neural Network, RNN)에서 특히 중요하다. 장단기 기억 신경망(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU)과 같은 아키텍처는 일반적으로 게이팅 메커니즘(Gating Mechanism)을 통해 정보 흐름(Information Flow)을 제어하기 위해 시그모이드 함수를 사용한다. Tanh 함수는 후보 은닉 상태(Candidate Hidden State) 또는 기억 표현(Memory Representation)을 생성하는 데 자주 사용되며, 내부 정보가 양수와 음수 값을 모두 포함할 수 있도록 한다.

게이팅 메커니즘에서 시그모이드 출력은 얼마나 많은 정보를 유지(Retention), 전달(Transmission) 또는 억제(Suppression)할 것인지를 결정하는 연속 제어 계수(Continuous Control Coefficient)로 해석할 수 있다. 0에 가까운 값은 신호의 기여도(Signal Contribution)를 감소시키고, 1에 가까운 값은 신호의 기여도 대부분을 보존한다. Tanh는 기존 내부 상태(Internal State)와 선택적으로 결합할 수 있는 제한된 부호 있는 표현(Bounded Signed Representation)을 생성함으로써 이러한 동작을 보완한다.

계산 관점(Computational Perspective)에서 시그모이드와 Tanh는 모두 ReLU와 같은 단순한 구간별 선형 활성화 함수(Piecewise Linear Activation Function)보다 일반적으로 복잡한 지수 연산(Exponential Operation)을 포함한다. 현대의 심층 학습 프레임워크(Deep Learning Framework)와 하드웨어 가속기(Hardware Accelerator)는 이러한 계산 오버헤드(Computational Overhead)를 줄이기 위한 최적화된 구현(Optimized Implementation)을 제공한다. 그럼에도 불구하고 자원 제약 환경(Resource-Constrained Environment), 대규모 추론 시스템(Large-Scale Inference System), 실시간 엣지 컴퓨팅(Real-Time Edge Computing) 응용에서는 활성화 함수의 연산 비용이 중요한 고려 사항이 될 수 있다.

수치 안정성(Numerical Stability)은 시그모이드와 Tanh를 구현할 때 고려해야 하는 또 다른 중요한 요소이다. 지수 표현식(Exponential Expression)을 직접 계산하면 입력값의 절댓값이 지나치게 클 때 오버플로(Overflow) 또는 언더플로(Underflow)가 발생할 수 있으며, 특히 저정밀도 연산(Reduced-Precision Arithmetic)에서 이러한 문제가 두드러진다. 검증된 수치 연산 라이브러리(Numerical Library)와 심층 학습 프레임워크는 일반적으로 불필요한 수치 오차(Numerical Error)를 방지하고 신뢰성 높은 자동 미분(Automatic Differentiation)을 지원하는 안정적인 구현을 제공한다.

이진 분류에서 시그모이드 함수와 이진 교차 엔트로피(Binary Cross-Entropy)를 결합할 때는 수치 안정성에 특별한 주의를 기울여야 한다. 확률을 먼저 계산하고 이후 로그 연산(Logarithmic Operation)을 적용하면 예측 확률(Predicted Probability)이 0 또는 1에 가까워질 때 수치적 문제가 발생할 수 있다. 따라서 현대적인 프레임워크는 로짓에 직접 적용되는 결합 손실 함수(Combined Loss Function)를 제공하여 기본적인 수학적 목적 함수(Mathematical Objective)를 변경하지 않고도 수치 안정성을 개선한다.

가중치 초기화(Weight Initialization) 역시 시그모이드와 Tanh 활성화 함수의 효과에 영향을 미친다. 지나치게 큰 초기 가중치(Initial Weight)는 뉴런을 즉시 포화 영역에 위치시키는 입력값을 생성할 수 있다. 자비에 초기화(Xavier Initialization) 또는 글로럿 초기화(Glorot Initialization)와 같은 적절한 초기화 전략(Initialization Strategy)은 활성화 분산(Activation Variance)을 제어하고 여러 계층에 걸쳐 유효한 기울기 신호를 유지하는 데 도움이 된다. 입력 표준화(Input Standardization)와 정규화(Normalization)는 조기 포화(Premature Saturation)의 발생 가능성을 추가적으로 감소시킬 수 있다.

시그모이드와 Tanh의 동작은 활성화 분포(Activation Distribution), 기울기 크기(Gradient Magnitude), 수렴 속도(Convergence Speed), 최종 모델 성능(Final Model Performance)을 통해 평가되어야 한다. 학습 과정에서 이러한 특성을 모니터링(Monitoring)하면 뉴런이 효과적인 동작 영역(Effective Operating Region)에 유지되는지 또는 지나치게 포화되는지를 식별하는 데 도움이 된다. 동일한 아키텍처와 학습 구성(Training Configuration)을 사용하는 통제 실험(Controlled Experiment)은 두 함수의 장점과 한계를 비교하기 위한 실질적인 기반을 제공한다.

현대의 심층 신경망은 은닉 계층 변환(Hidden-Layer Transformation)에 정류 선형 유닛(Rectified Linear Unit, ReLU), 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU), 시그모이드 선형 유닛(Sigmoid Linear Unit, SiLU)을 자주 사용하지만, 시그모이드와 Tanh는 특수 목적 아키텍처(Specialized Architecture)와 출력 메커니즘(Output Mechanism)에서 여전히 필수적인 구성 요소이다. 제한된 출력 범위(Bounded Range), 부드러운 도함수(Smooth Derivative), 서로 다른 출력 특성(Output Characteristic)은 출력 범위가 제한되지 않은 활성화 함수(Unbounded Activation Function)로 항상 대체할 수 없는 유용한 기능을 제공한다. 이러한 함수의 적합성은 각 신경망 구성 요소의 수학적 요구사항(Mathematical Requirement)과 운영 목적(Operational Objective)에 따라 달라진다.

시그모이드와 Tanh를 이해하는 것은 활성화 함수 설계(Activation Function Design), 비선형 표현 학습(Nonlinear Representation Learning), 기울기 전파(Gradient Propagation), 수치 최적화(Numerical Optimization) 사이의 근본적인 연결 관계를 확립하는 데 도움이 된다. 시그모이드 함수는 확률 추정(Probability Estimation)과 정보 게이팅(Information Gating)에 특히 적합하며, Tanh는 내부 상태 변환(Internal State Transformation)을 위한 제한된 부호 있는 표현을 제공한다. 이러한 함수의 장점과 한계는 심층 신경망 학습(Deep Neural Network Training)을 개선하기 위해 설계된 대안적 활성화 함수(Alternative Activation Function)의 발전 배경을 설명하는 데에도 중요한 역할을 수행한다.

## 03.02 ReLU and Leaky ReLU [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

정류 선형 유닛(Rectified Linear Unit, ReLU)은 현대 심층 학습(Deep Learning)에서 가장 영향력 있는 활성화 함수(Activation Function) 중 하나이다. ReLU의 도입과 광범위한 활용은 기존 시그모이드 함수(Sigmoid Function)와 하이퍼볼릭 탄젠트 함수(Hyperbolic Tangent Function)에 관련된 여러 최적화 문제(Optimization Problem)를 해결하는 데 기여하였다. ReLU는 계산적으로 단순한 비선형 변환(Nonlinear Transformation)을 제공하여 효율적인 기울기 전파(Gradient Propagation)를 지원하고, 훨씬 더 깊은 신경망(Neural Network)의 실질적인 학습을 가능하게 한다.

ReLU 함수는 수학적으로 ReLU(x) = max(0, x)로 정의되며, 여기서 x는 뉴런(Neuron)이 전달받는 입력값(Input Value)을 나타낸다. 입력값이 양수이면 함수는 원래 입력값을 변경하지 않고 그대로 반환한다. 입력값이 음수이거나 0이면 함수는 0을 반환한다. 이러한 단순한 수학적 연산(Mathematical Operation)은 원점(Origin)의 전환점(Transition Point)을 기준으로 구분되는 두 개의 서로 다른 선형 영역(Linear Region)으로 구성된 비선형 변환을 형성한다.

ReLU는 개별 영역에서 선형 연산(Linear Operation)으로 구성되지만, 입력값의 부호(Sign)에 따라 동작이 달라지므로 전체 함수는 비선형적(Nonlinear)이다. 여러 ReLU 뉴런이 연속적인 계층(Successive Layer)에 걸쳐 결합되면 신경망은 복잡한 구간별 선형 함수(Piecewise Linear Function)를 구성할 수 있다. 이러한 함수는 계산 비용이 높은 비선형 연산(Nonlinear Operation)을 사용하지 않고도 입력 특징(Input Feature)과 출력 예측(Output Prediction) 사이의 정교한 관계를 표현할 수 있도록 한다.

ReLU의 도함수(Derivative)는 심층 신경망 학습(Deep Neural Network Training)에서의 효과를 이해하는 데 특히 중요하다. 양수 입력(Positive Input)에 대한 도함수는 1이고, 음수 입력(Negative Input)에 대한 도함수는 0이다. 입력값이 정확히 0인 지점에서는 두 영역의 기울기(Slope)가 서로 다르기 때문에 수학적 도함수가 정의되지 않는다. 대부분의 자동 미분 프레임워크(Automatic Differentiation Framework)는 이 지점에 사전에 정의된 도함수 값을 할당하며, 일반적으로 0을 사용한다.

시그모이드와 Tanh와 달리 ReLU는 양수 입력 영역(Positive Input Region)에서 포화(Saturation) 현상을 나타내지 않는다. 결과적으로 활성화된 뉴런(Active Neuron)은 활성화 함수를 통과하는 기울기 신호(Gradient Signal)의 크기를 감소시키지 않고 전파할 수 있다. 이러한 특성은 작은 활성화 함수 도함수가 반복적으로 곱해지면서 발생하는 기울기 소실 문제(Vanishing Gradient Problem)를 완화하는 데 도움이 된다. 그러나 기울기 안정성(Gradient Stability)은 여전히 가중치 행렬(Weight Matrix), 신경망 아키텍처(Neural Network Architecture), 기타 학습 조건(Training Condition)에 따라 달라진다.

ReLU의 계산 효율성(Computational Efficiency)은 또 다른 중요한 장점이다. ReLU를 구현하려면 입력값과 0을 비교하는 연산만 필요하므로 지수 연산(Exponential Operation)과 나눗셈 연산(Division Operation)을 피할 수 있다. 이러한 단순성은 ReLU를 대규모 신경망(Large-Scale Neural Network), 하드웨어 가속기(Hardware Accelerator), 자원 제약 컴퓨팅 환경(Resource-Constrained Computing Environment)에 특히 적합하게 만든다. 효율적인 구현(Efficient Implementation)은 학습(Training)과 추론(Inference) 과정에서 실행 오버헤드(Execution Overhead)를 추가적으로 줄일 수 있다.

ReLU는 신경망 내부에서 희소 활성화 패턴(Sparse Activation Pattern)을 형성하도록 유도한다. 음수 입력이 0으로 변환되므로 특정 입력 샘플(Input Sample)에 대해 일부 뉴런의 부분집합(Subset)만이 0이 아닌 출력(Nonzero Output)을 생성할 수 있다. 이러한 입력 의존적 희소성(Input-Dependent Sparsity)은 서로 다른 뉴런이 서로 다른 특징 패턴(Feature Pattern)에 특화될 수 있도록 한다. 그러나 기반 하드웨어와 소프트웨어가 이러한 희소성(Sparsity)을 활용할 수 없다면 희소 활성화가 자동으로 계산 비용(Computational Cost)을 감소시키는 것은 아니다.

합성곱 신경망(Convolutional Neural Network, CNN)에서 ReLU는 비선형 특징 변환(Nonlinear Feature Transformation)을 도입하기 위해 합성곱 연산(Convolutional Operation) 이후에 자주 적용된다. 합성곱 필터(Convolutional Filter)는 공간적 패턴(Spatial Pattern)에 대한 반응을 생성하고, ReLU는 음수 반응(Negative Response)을 억제하면서 양수 반응(Positive Response)을 유지한다. 연속적인 합성곱 계층(Convolutional Layer)과 활성화 계층(Activation Layer)을 통해 신경망은 경계선(Edge), 질감(Texture), 객체 구성 요소(Object Component), 점차 복잡해지는 시각적 구조(Visual Structure)에 대한 계층적 표현(Hierarchical Representation)을 구성할 수 있다.

이러한 장점에도 불구하고 ReLU는 일반적으로 죽은 ReLU 문제(Dying ReLU Problem)라고 불리는 중요한 한계를 갖는다. 뉴런이 지속적으로 음수의 활성화 이전 값(Preactivation Value)을 전달받으면 출력은 계속 0으로 유지되며 활성화 함수의 도함수도 0이 된다. 결과적으로 경사 기반 학습(Gradient-Based Learning)은 해당 뉴런과 관련된 매개변수(Parameter)를 더 이상 효과적으로 갱신하지 못할 수 있으며, 잠재적으로 전체 학습 데이터셋(Training Dataset)에 걸쳐 해당 뉴런이 비활성 상태(Inactive State)가 될 수 있다.

죽은 ReLU 문제는 지나치게 높은 학습률(Learning Rate), 부적절한 가중치 초기화(Weight Initialization), 불리한 편향값(Bias Value), 적절하게 스케일링되지 않은 입력 분포(Input Distribution) 등 여러 요소의 상호작용으로 인해 발생할 수 있다. 큰 폭의 매개변수 갱신(Parameter Update)은 대부분 또는 모든 학습 샘플에 대한 뉴런의 활성화 이전 값을 음수 영역(Negative Region)으로 이동시킬 수 있다. 이러한 상황이 발생하면 국소 기울기(Local Gradient)가 존재하지 않아 복구가 어려워질 수 있으며, 특히 이전 계층의 표현이 변화하지 않을 때 이러한 문제가 심화된다.

누설 정류 선형 유닛(Leaky Rectified Linear Unit, Leaky ReLU)은 음수 입력 영역에서 기울기가 존재하지 않는 문제를 해결하기 위해 기존 ReLU 함수를 수정한 형태로 도입되었다. 모든 음수 입력을 0으로 대체하는 대신 Leaky ReLU는 원래 음수 입력값의 일부를 유지한다. 이러한 수정은 ReLU의 계산적 단순성(Computational Simplicity)을 유지하면서 음수 입력이 순방향 정보 전파(Forward Information Propagation)와 역방향 기울기 계산(Backward Gradient Calculation)에 모두 기여할 수 있도록 한다.

Leaky ReLU 함수는 수학적으로 LeakyReLU(x) = max(x, alpha × x)로 정의되며, 누설 계수(Leakage Coefficient)인 alpha는 0과 1 사이의 값을 갖는다. 양수 입력은 변경되지 않고 유지되며, 음수 입력에는 alpha가 곱해진다. 일반적으로 사용되는 누설 계수는 0.01이지만, 아키텍처(Architecture), 학습 데이터셋(Training Dataset), 최적화 전략(Optimization Strategy)의 특성에 따라 다른 값을 선택할 수도 있다.

Leaky ReLU의 도함수는 양수 입력에 대해 1이고 음수 입력에 대해 alpha이다. alpha가 1과 다르면 원점에서 수학적 도함수는 여전히 정의되지 않으며, 소프트웨어 구현(Software Implementation)은 사전에 정의된 규칙(Predefined Convention)을 적용한다. 음수 영역의 도함수가 0이 아니므로 음수 입력을 전달받는 뉴런도 기울기 신호를 지속적으로 전파할 수 있다. 이를 통해 활성화 함수의 도함수가 0이 되는 현상으로 인한 영구적 비활성화(Permanent Inactivity)의 가능성을 줄일 수 있다.

누설 계수(Leakage Coefficient)는 Leaky ReLU의 동작에 직접적인 영향을 미친다. 매우 작은 누설 계수는 기존 ReLU와 유사한 동작을 생성하면서 음수 영역에서 제한적인 기울기 전파를 유지한다. 더 큰 누설 계수는 음수 입력의 기여도(Contribution)를 증가시키지만 두 선형 영역 사이의 차이를 감소시킨다. 누설 계수가 1이 되면 함수는 항등 변환(Identity Transformation)이 되며 더 이상 비선형성(Nonlinearity)을 도입하지 않는다.

Leaky ReLU는 양수와 음수 출력값을 모두 허용함으로써 활성화 분포(Activation Distribution)에도 영향을 미칠 수 있다. 음수가 아닌 출력(Nonnegative Output)만을 생성하는 기존 ReLU와 달리 Leaky ReLU는 음수의 활성화 이전 값과 관련된 정보의 일부를 유지한다. 이러한 특성은 정보 보존(Information Preservation)을 개선하고 특정 최적화 문제를 완화할 수 있다. 그러나 영 중심 활성화 분포(Zero-Centered Activation Distribution) 또는 우수한 일반화 성능(Generalization Performance)을 보장하는 것은 아니다.

여러 관련 활성화 함수는 음수 영역의 기울기 보존(Negative-Region Gradient Preservation) 개념을 확장한다. 일반적으로 PReLU라고 약칭되는 매개변수형 정류 선형 유닛(Parametric Rectified Linear Unit)은 누설 계수를 학습 과정에서 최적화할 수 있는 학습 가능 매개변수(Trainable Parameter)로 취급한다. 무작위 정류 선형 유닛(Randomized Rectified Linear Unit, RReLU)은 학습 중 음수 영역의 기울기에 무작위성(Randomness)을 도입한다. 이러한 접근 방식은 추가적인 유연성(Flexibility)을 제공하지만 매개변수 관리(Parameter Management), 규제(Regularization), 재현성(Reproducibility)과 관련된 설계 고려 사항도 추가한다.

가중치 초기화(Weight Initialization)는 ReLU와 Leaky ReLU를 사용하는 신경망에서 중요한 역할을 수행한다. He 초기화(He Initialization) 또는 Kaiming 초기화(Kaiming Initialization)는 정류 함수 기반 신경망(Rectifier-Based Neural Network)에서 활성화 분산(Activation Variance)을 유지하도록 특별히 개발되었다. Leaky ReLU의 경우 음수 영역 기울기 계수(Negative Slope Coefficient)에 따라 초기화 스케일(Initialization Scale)을 조정할 수 있다. 적절한 초기화는 정보가 연속적인 계층을 통해 전파될 때 신호가 지나치게 약해지거나 강해질 가능성을 감소시킨다.

정규화 기법(Normalization Technique)은 정류 함수 기반 신경망의 학습 동작을 추가적으로 개선할 수 있다. 배치 정규화(Batch Normalization), 계층 정규화(Layer Normalization) 및 관련 방법은 중간 표현(Intermediate Representation)의 분포를 조절하여 활성화 크기(Activation Magnitude)가 제어되지 않은 상태로 변화하는 것을 방지하는 데 도움이 된다. 적절한 초기화와 학습률을 함께 사용하면 정규화는 지속적인 뉴런 비활성화(Persistent Neuron Inactivity)의 가능성을 줄이고 전체적인 최적화 안정성(Optimization Stability)을 개선할 수 있다.

수치 연산 관점(Numerical Perspective)에서 ReLU와 Leaky ReLU는 표준 텐서 연산(Standard Tensor Operation)을 사용하여 비교적 간단하게 구현할 수 있다. 이러한 단순한 산술 연산(Arithmetic Operation)은 자동 미분(Automatic Differentiation), 혼합 정밀도 학습(Mixed-Precision Training), 최적화된 추론 프레임워크(Optimized Inference Framework)와 호환된다. 그러나 양수 출력 범위(Positive Output Range)에 상한이 없으므로 지나치게 큰 활성화 이전 값은 불리한 학습 조건에서 여전히 수치 불안정성(Numerical Instability)을 발생시키거나 기울기 폭발(Exploding Gradient)에 기여할 수 있다.

ReLU와 Leaky ReLU 사이의 실질적인 선택은 어느 하나의 함수가 보편적으로 우수하다고 가정하기보다는 통제된 실험(Controlled Experiment)을 기반으로 이루어져야 한다. 관련 평가 기준(Evaluation Criteria)에는 수렴 속도(Convergence Speed), 검증 성능(Validation Performance), 기울기 분포(Gradient Distribution), 활성화 희소성(Activation Sparsity), 비활성 뉴런 비율(Inactive Neuron Ratio), 추론 지연시간(Inference Latency), 계산 자원 소비량(Computational Resource Consumption)이 포함된다. 가능한 경우 비교 실험에서는 일관된 아키텍처, 데이터셋, 학습 구성(Training Configuration)을 유지해야 한다.

ReLU는 단순성(Simplicity), 효율성(Efficiency), 확립된 학습 방법(Established Training Practice)으로 인해 다층 퍼셉트론(Multilayer Perceptron, MLP), 합성곱 신경망(Convolutional Neural Network, CNN), 다양한 산업용 심층 학습 응용(Industrial Deep Learning Application)에서 여전히 강력한 기준 모델용 활성화 함수(Baseline Activation Function)로 활용된다. Leaky ReLU는 지속적인 뉴런 비활성화 또는 음수 정보(Negative Information)의 과도한 억제가 문제가 되는 경우 유용한 대안을 제공한다. 이러한 장점은 누설 계수의 도입으로 추가되는 설계 선택(Design Choice)과 함께 평가되어야 한다.

ReLU와 Leaky ReLU를 이해하는 것은 현대적인 활성화 함수 설계(Activation Function Design)를 위한 중요한 기초를 확립한다. ReLU는 단순한 구간별 선형 변환(Piecewise Linear Transformation)이 어떻게 비선형 표현 학습(Nonlinear Representation Learning)과 효과적인 기울기 전파를 지원할 수 있는지를 보여준다. 반면 Leaky ReLU는 음수 영역의 동작(Negative-Region Behavior)을 수정함으로써 특정 최적화 한계(Optimization Limitation)를 어떻게 해결할 수 있는지를 설명한다. 이러한 원리는 지수 선형 유닛(ELU), 스케일 조정 지수 선형 유닛(SELU), 가우시안 오차 선형 유닛(GELU), 시그모이드 선형 유닛(SiLU)과 같은 더욱 발전된 활성화 함수(Advanced Activation Function)를 이해하기 위한 개념적 연결 고리(Conceptual Bridge)도 제공한다.

## 03.03 ELU SELU GELU SiLU [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

고급 활성화 함수(Advanced Activation Function)는 기존 시그모이드 함수(Sigmoid Function), 하이퍼볼릭 탄젠트 함수(Hyperbolic Tangent Function), 정류 선형 유닛(Rectified Linear Unit, ReLU)의 특정 한계를 극복하고 심층 신경망(Deep Neural Network)의 최적화 동작(Optimization Behavior)을 개선하기 위해 개발되었다. 지수 선형 유닛(Exponential Linear Unit, ELU), 스케일 조정 지수 선형 유닛(Scaled Exponential Linear Unit, SELU), 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU), 시그모이드 선형 유닛(Sigmoid Linear Unit, SiLU)은 활성화 함수 설계(Activation Function Design)의 중요한 발전을 나타내며, 정보 보존(Information Preservation), 기울기 전파(Gradient Propagation), 학습 안정성(Training Stability)에 대해 서로 다른 접근 방식을 제공한다.

일반적으로 ELU라고 약칭되는 지수 선형 유닛(Exponential Linear Unit)은 음수 입력에 지수 변환(Exponential Transformation)을 도입함으로써 기존 ReLU 함수를 확장한다. 양수 입력(Positive Input)에 대해 ELU는 원래 입력값을 변경하지 않고 그대로 반환한다. 음수 입력(Negative Input)에 대해서는 사전에 정의된 하한(Lower Bound)에 점진적으로 접근하는 음수 출력을 생성한다. 이러한 설계는 양수 값에 대한 선형 동작(Linear Behavior)을 유지하면서 음수 입력 영역(Negative Input Region)의 정보를 보존한다.

ELU 함수는 수학적으로 x가 양수 또는 0일 때 ELU(x) = x이고, x가 음수일 때 ELU(x) = alpha × (exp(x) - 1)로 정의된다. 매개변수(Parameter) alpha는 음수 포화 경계(Negative Saturation Boundary)의 크기를 결정하는 양의 계수(Positive Coefficient)이다. 일반적으로 사용되는 값은 alpha = 1이다. 음수 입력을 완전히 억제하는 ReLU와 달리 ELU는 입력값의 크기(Input Magnitude)에 따라 달라지는 연속적인 음수 반응(Continuous Negative Response)을 생성한다.

ELU의 도함수(Derivative)는 양수 입력에 대해 1이고, 음수 입력에 대해 alpha × exp(x)이다. alpha가 1이면 양수 영역과 음수 영역의 도함수가 원점(Origin)에서 일치하므로 함수는 연속 미분 가능성(Continuous Differentiability)을 갖는다. 이러한 부드러운 전환(Smooth Transition)은 원점에서 기울기(Slope)가 급격하게 변화하고 해당 지점에서 사전에 정의된 미분 규칙(Differentiation Convention)이 필요한 기존 ReLU 및 Leaky ReLU와 ELU를 구분하는 특징이다.

ELU의 중요한 개발 동기 중 하나는 양수와 음수 활성화 값(Activation Value)을 모두 생성할 수 있다는 것이다. 음수 출력(Negative Output)은 일반적으로 ReLU 활성화 분포(Activation Distribution)에서 나타나는 양의 편향(Positive Bias)을 감소시켜 평균값(Mean)을 0에 더욱 가깝게 만들 수 있다. 이러한 동작은 적절한 조건에서 최적화 효율성(Optimization Efficiency)을 개선할 수 있다. 그러나 활성화 분포는 입력 통계(Input Statistics)와 학습된 매개변수(Learned Parameter)에도 의존하므로 ELU가 자동으로 영 중심 활성화 분포(Zero-Centered Activation Distribution)를 보장하는 것은 아니다.

ELU는 전체 음수 입력 영역에서 수학적으로 0이 아닌 도함수(Nonzero Derivative)를 유지하므로 기존 ReLU와 관련된 영구적 뉴런 비활성화(Permanent Neuron Inactivity)의 위험을 감소시킨다. 그러나 지수 변환으로 인해 음수 포화(Negative Saturation)가 발생한다. 입력값이 극단적으로 작은 음수가 되면 도함수는 0에 가까워지며, 잠재적으로 기울기 전파가 약화될 수 있다. 따라서 ELU는 ReLU의 특정 한계를 완화하지만 포화 관련 최적화 문제(Saturation-Related Optimization Difficulty)를 완전히 제거하지는 못한다.

일반적으로 SELU라고 알려진 스케일 조정 지수 선형 유닛(Scaled Exponential Linear Unit)은 신중하게 선택된 스케일링 매개변수(Scaling Parameter)를 도입하여 ELU의 개념을 확장한다. SELU는 연속적인 계층(Successive Layer)에 걸쳐 안정적인 활성화 통계(Activation Statistics)를 유지하고자 하는 자기 정규화 신경망(Self-Normalizing Neural Network)의 핵심 구성 요소로 개발되었다. 이러한 설계는 특정 아키텍처 및 통계적 가정(Architectural and Statistical Assumption)하에서 활성화 함수 자체의 수학적 특성을 통해 활성화 평균(Activation Mean)과 분산(Variance)을 제어하는 데 중점을 둔다.

SELU는 수학적으로 음수가 아닌 입력에 대해 SELU(x) = lambda × x이고, 음수 입력에 대해 SELU(x) = lambda × alpha × (exp(x) - 1)로 정의된다. 표준 매개변수 값(Standard Parameter Value)은 대략 alpha = 1.67326과 lambda = 1.05070이다. 이러한 상수(Constant)는 활성화 분포가 평균 0과 분산 1에 가까운 안정적인 통계적 동작점(Stable Statistical Operating Point)으로 수렴(Convergence)하도록 지원하기 위해 도출되었다.

SELU의 자기 정규화 동작(Self-Normalizing Behavior)은 양수 스케일링 영역(Positive Scaling Region)과 음수 포화 영역(Negative Saturation Region) 사이의 상호작용(Interaction)에서 발생한다. 양수 스케일링 계수(Positive Scaling Factor)는 신호가 지나치게 약해질 때 활성화 분산을 증가시킬 수 있으며, 음수 포화는 신호가 지나치게 강해질 때 분산 증가(Variance Growth)를 제한하는 데 도움이 된다. 적절한 가정하에서 반복적인 변환은 활성화 통계가 지속적으로 발산(Divergence)하는 대신 안정적인 고정점(Stable Fixed Point)으로 이동하도록 유도한다.

SELU를 성공적으로 적용하려면 신경망 아키텍처(Neural Network Architecture)와 초기화(Initialization)를 신중하게 고려해야 한다. 자기 정규화 신경망은 일반적으로 적절하게 표준화된 입력(Standardized Input), 르쿤 정규 초기화(LeCun Normal Initialization), 충분히 넓은 완전 연결 계층(Fully Connected Layer)을 사용한다. SELU의 이론적 특성(Theoretical Property)은 가중치 분포(Weight Distribution)와 활성화 통계에 관한 가정에 의존한다. 기존 활성화 함수를 임의로 SELU로 대체한다고 해서 반드시 자기 정규화 동작이 발생하는 것은 아니다.

SELU 기반 신경망(SELU-Based Neural Network)을 구성할 때는 규제 기법(Regularization Technique)도 신중하게 선택해야 한다. 기존 드롭아웃(Dropout)은 선택된 활성화 값을 무작위로 0으로 대체하므로 자기 정규화(Self-Normalization)에 필요한 통계적 특성(Statistical Property)을 방해할 수 있다. 알파 드롭아웃(Alpha Dropout)은 선택된 활성화 값을 음수 포화값(Negative Saturation Value)으로 대체하고 적절한 아핀 변환(Affine Transformation)을 적용함으로써 활성화 평균과 분산을 더욱 효과적으로 보존하도록 특별히 개발되었다.

일반적으로 GELU라고 약칭되는 가우시안 오차 선형 유닛(Gaussian Error Linear Unit)은 확률적 가중치 부여(Probabilistic Weighting)를 기반으로 하는 비선형 활성화 설계(Nonlinear Activation Design)의 또 다른 접근 방식이다. GELU는 입력을 유지할지 또는 억제할지를 결정하기 위해 엄격한 임계값(Threshold)을 적용하는 대신 표준 정규 분포(Standard Normal Distribution)의 누적 분포 함수(Cumulative Distribution Function, CDF)에 따라 입력의 기여도(Contribution)를 연속적으로 조정한다. 이를 통해 부드러운 입력 의존적 변환(Input-Dependent Transformation)을 생성한다.

정확한 GELU 함수는 수학적으로 GELU(x) = x × Phi(x)로 정의되며, 여기서 Phi(x)는 표준 정규 분포의 누적 분포 함수를 나타낸다. 큰 양수 입력은 거의 완전하게 보존되지만, 절댓값이 매우 큰 음수 입력은 음수 방향에서 0에 가까워지는 출력을 생성한다. 중간 범위의 입력값(Intermediate Value)은 해당 가우시안 누적 확률(Gaussian Cumulative Probability)에 따라 변환되며, 이를 통해 억제(Suppression)와 보존(Preservation) 사이에서 점진적인 전환(Gradual Transition)이 형성된다.

GELU는 입력값의 크기에 따라 결정되는 확률로 입력을 유지하는 확률적 게이팅 메커니즘(Stochastic Gating Mechanism)의 기대 출력(Expected Output)으로 해석할 수 있다. 그러나 표준 GELU 함수 자체는 결정론적(Deterministic)이며 학습(Training)이나 추론(Inference) 과정에서 무작위 샘플링(Random Sampling)을 필요로 하지 않는다. 이러한 확률적 해석(Probabilistic Interpretation)은 GELU가 고정된 이진 활성화 임계값(Binary Activation Threshold)에 의존하지 않고 정보에 연속적으로 가중치를 부여하는 방식을 개념적으로 설명한다.

GELU의 도함수는 GELU\'(x) = Phi(x) + x × phi(x)로 표현할 수 있으며, 여기서 phi(x)는 표준 정규 분포의 확률 밀도 함수(Probability Density Function, PDF)를 나타낸다. 기존 ReLU와 달리 GELU는 전체 정의역(Domain)에 걸쳐 부드러운 도함수(Smooth Derivative)를 제공한다. 특정 음수 입력 영역에서는 도함수가 작은 음수 값을 가질 수 있으며, 이는 GELU가 더욱 복잡한 기울기 동작(Gradient Behavior)을 갖는 비단조 활성화 함수(Nonmonotonic Activation Function)임을 보여준다.

정확한 GELU 수식(Exact GELU Formulation)은 가우시안 누적 분포 함수를 포함하므로 실제 구현(Practical Implementation)에서는 계산적 근사(Computational Approximation)를 자주 사용한다. 널리 사용되는 근사식은 GELU(x) ≈ 0.5 × x × (1 + tanh(sqrt(2 / pi) × (x + 0.044715 × x³)))이다. 현대의 심층 학습 프레임워크(Deep Learning Framework)는 일반적으로 효율적인 수치 연산(Numerical Computation)을 지원하기 위해 정확한 GELU와 근사 GELU 변형(Approximate GELU Variant)에 대한 최적화된 구현(Optimized Implementation)을 제공한다.

GELU는 트랜스포머 아키텍처(Transformer Architecture)에서 특히 중요한 역할을 수행하며, 순방향 신경망 모듈(Feedforward Neural Network Module) 내부에서 자주 사용된다. 부드러운 입력 의존적 가중치 부여 동작(Input-Dependent Weighting Behavior)을 통해 기존 ReLU와 관련된 급격한 억제(Abrupt Suppression) 없이 중간 표현(Intermediate Representation)을 변환할 수 있다. GELU는 현대적인 컴퓨터 비전 아키텍처(Computer Vision Architecture), 언어 모델(Language Model), 표현력이 높은 비선형 특징 변환(Nonlinear Feature Transformation)이 필요한 기타 시스템에서도 채택되고 있다.

일반적으로 SiLU라고 약칭되는 시그모이드 선형 유닛(Sigmoid Linear Unit)은 원래 입력값과 시그모이드 기반 게이팅 메커니즘(Sigmoid-Based Gating Mechanism)을 결합한다. 수학적으로 SiLU(x) = x × sigmoid(x)로 정의되며, 여기서 sigmoid(x) = 1 / (1 + exp(-x))이다. 이러한 수식은 각 입력값이 0과 1 사이의 연속적인 가중 계수(Continuous Weighting Factor)를 통해 자신의 기여도를 조절할 수 있도록 하며, 양수와 음수 출력을 모두 포함하는 부드러운 비선형 변환(Smooth Nonlinear Transformation)을 생성한다.

SiLU는 일반적으로 Swish(x) = x × sigmoid(beta × x)로 표현되는 스위시 활성화 함수(Swish Activation Function)와 밀접하게 관련되어 있다. beta가 1이면 Swish는 SiLU와 동일해진다. 일반화된 Swish 수식(Generalized Swish Formulation)에서 매개변수 beta는 고정되거나 학습될 수 있으며, 이를 통해 음수 입력 억제(Negative Input Suppression)와 양수 입력 보존(Positive Input Preservation) 사이의 전환을 추가적으로 제어할 수 있다. 표준 SiLU는 별도의 학습 가능 매개변수(Trainable Parameter)를 필요로 하지 않는다.

SiLU의 도함수는 SiLU\'(x) = sigmoid(x) + x × sigmoid(x) × (1 - sigmoid(x))로 표현할 수 있다. 이러한 도함수는 전체 실수 정의역(Real Number Domain)에 걸쳐 연속적(Continuous)이며 특정 음수 입력에 대해서는 음수 값을 가질 수 있다. GELU와 마찬가지로 SiLU는 비단조 동작(Nonmonotonic Behavior)을 나타내며, 작은 음수 활성화 값을 보존하면서 절댓값이 큰 음수 입력을 점진적으로 0에 가깝게 억제한다.

SiLU는 현대적인 합성곱 신경망(Convolutional Neural Network, CNN), 객체 검출 아키텍처(Object Detection Architecture), 고급 특징 추출 모델(Advanced Feature Extraction Model)에서 널리 채택되고 있다. 부드러운 자기 게이팅 메커니즘(Self-Gating Mechanism)은 ReLU의 급격한 활성화 동작(Abrupt Activation Behavior)에 대한 대안을 제공한다. SiLU는 스위시 게이트 선형 유닛(Swish Gated Linear Unit, SwiGLU)과 같은 게이트 기반 순방향 아키텍처(Gated Feedforward Architecture)에서도 사용되며, 비선형 변환과 곱셈적 상호작용(Multiplicative Interaction)을 결합하여 현대적인 언어 모델의 표현 학습(Representation Learning)을 개선한다.

계산 관점(Computational Perspective)에서 ELU, SELU, GELU, SiLU는 일반적으로 ReLU 또는 Leaky ReLU보다 복잡한 수학적 연산(Mathematical Operation)을 필요로 한다. ELU와 SELU는 지수 변환을 포함하고, GELU는 가우시안 누적 분포 계산 또는 근사 연산을 필요로 하며, SiLU는 시그모이드 연산(Sigmoid Operation)을 포함한다. 이러한 함수의 실제 계산 비용(Computational Cost)은 하드웨어 가속(Hardware Acceleration), 수치 정밀도(Numerical Precision), 연산자 융합(Operator Fusion), 선택된 추론 프레임워크(Inference Framework)의 최적화 능력(Optimization Capability)에 따라 달라진다.

고급 활성화 함수를 선택할 때는 가중치 초기화(Weight Initialization), 정규화(Normalization), 신경망 깊이(Network Depth), 최적화 알고리즘(Optimization Algorithm)과의 상호작용을 고려해야 한다. ELU는 제한된 음수 반응(Bounded Negative Response)을 제공하고, SELU는 특정 조건에서 자기 정규화를 목표로 하며, GELU는 가우시안 기반 정보 가중치 부여(Gaussian-Based Information Weighting)를 도입하고, SiLU는 부드러운 자기 게이팅(Smooth Self-Gating)을 구현한다. 이러한 함수 중 어느 것도 모든 신경망 아키텍처에서 향상된 정확도(Accuracy), 빠른 수렴(Convergence), 높은 수치 안정성(Numerical Stability)을 보편적으로 보장하지는 않는다.

실질적인 평가(Practical Evaluation)에서는 일관된 데이터셋(Dataset), 모델 아키텍처(Model Architecture), 실험 조건(Experimental Condition)을 사용하여 활성화 함수를 비교해야 한다. 관련 측정 항목(Measurement Metric)에는 학습 손실(Training Loss), 검증 정확도(Validation Accuracy), 수렴 속도(Convergence Speed), 활성화 분포(Activation Distribution), 기울기 크기(Gradient Magnitude), 추론 지연시간(Inference Latency), 계산 자원 소비량(Computational Resource Consumption)이 포함된다. ELU, SELU, GELU, SiLU의 서로 다른 수학적 특성(Mathematical Characteristic)과 운영 특성(Operational Characteristic)을 이해하는 것은 현대적인 심층 학습 시스템(Deep Learning System)의 요구사항을 충족하는 활성화 함수를 선택하기 위한 기초를 제공한다.

## 03.04 Softmax and LogSoftmax [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

소프트맥스(Softmax)와 로그 소프트맥스(LogSoftmax)는 신경망 출력(Neural Network Output)을 확률 분포(Probability Distribution)와 로그 확률 표현(Logarithmic Probability Representation)으로 변환하는 데 사용되는 기본적인 활성화 함수(Activation Function)이다. 시그모이드(Sigmoid), 하이퍼볼릭 탄젠트(Tanh), 정류 선형 유닛(ReLU)과 같은 원소별 활성화 함수(Element-Wise Activation Function)와 달리 이러한 함수는 입력값의 집합에 대해 집단적으로 연산을 수행한다. 이러한 수학적 특성(Mathematical Property)은 다중 클래스 분류(Multiclass Classification), 확률적 모델링(Probabilistic Modeling), 어텐션 메커니즘(Attention Mechanism), 언어 생성 시스템(Language Generation System)에서 특히 중요한 역할을 한다.

소프트맥스에 전달되는 입력값은 일반적으로 로짓(Logit)이라고 불리며, 신경망에서 생성되는 제한되지 않은 수치 점수(Unrestricted Numerical Score)를 나타낸다. 이러한 점수는 양수, 음수 또는 0을 포함할 수 있으며 확률 분포의 수학적 요구사항(Mathematical Requirement)을 반드시 충족하는 것은 아니다. 소프트맥스는 이러한 임의의 점수(Arbitrary Score)를 합계가 1인 음수가 아닌 값(Nonnegative Value)으로 변환하여 상호 배타적 범주(Mutually Exclusive Category)에 대한 확률적 해석(Probabilistic Interpretation)을 가능하게 한다.

K개의 로짓을 포함하는 입력 벡터(Input Vector)에 대해 소프트맥스 함수는 수학적으로 Softmax(z_i) = exp(z_i) / sum(exp(z_j))로 정의되며, 분모(Denominator)는 K개의 모든 원소를 포함한다. 각 입력값은 지수 연산(Exponential Operation)을 통해 변환된 후 모든 변환된 값의 합계로 나누어진다. 이러한 정규화 과정(Normalization Process)은 모든 출력값이 0과 1 사이에 위치하고 전체 출력 분포(Output Distribution)의 합계가 1이 되도록 보장한다.

지수 변환(Exponential Transformation)은 입력 로짓 사이의 상대적 순서(Relative Ordering)를 유지하면서 입력값 사이의 차이를 강조한다. 더 큰 로짓과 관련된 범주는 더 작은 로짓과 관련된 범주보다 높은 확률을 부여받는다. 모든 로짓이 동일한 값을 가지면 소프트맥스는 각 범주에 1/K의 확률을 부여하는 균등 확률 분포(Uniform Probability Distribution)를 생성한다. 일반적으로 로짓 사이의 차이가 증가하면 더욱 집중된 확률 분포(Concentrated Probability Distribution)가 생성된다.

소프트맥스와 시그모이드 사이의 중요한 차이점은 출력값 사이의 의존성(Dependency)에 있다. 시그모이드는 각 입력값을 독립적으로 0과 1 사이의 값으로 변환하는 반면, 소프트맥스는 다른 모든 입력값과의 상대적 관계(Relative Relationship)를 기반으로 각 출력값을 계산한다. 결과적으로 특정 범주의 로짓이 증가하면 해당 범주의 확률은 일반적으로 증가하고, 경쟁 범주(Competing Category)의 원래 로짓이 변경되지 않더라도 해당 범주에 할당된 확률은 감소한다.

이러한 경쟁 관계(Competitive Relationship)는 각 입력 샘플(Input Sample)이 정확히 하나의 범주에 속한다고 가정하는 단일 레이블 다중 클래스 분류(Single-Label Multiclass Classification)에 소프트맥스를 특히 적합하게 만든다. 관련 응용 분야(Application)에는 이미지 분류(Image Classification), 문서 분류(Document Categorization), 음성 인식(Speech Recognition), 객체 범주 예측(Object Category Prediction)이 포함된다. 여러 범주가 동일한 입력에 동시에 적용될 수 있는 다중 레이블 분류(Multi-Label Classification)에서는 일반적으로 독립적인 시그모이드 출력(Independent Sigmoid Output)이 더욱 적합하다.

소프트맥스는 모든 입력 로짓에 동일한 상수(Common Constant)를 더하는 연산에 대해 불변성(Invariance)을 갖는다. 모든 원소에 동일한 수치값을 더하거나 빼더라도 정규화 과정에서 해당 지수 스케일링 계수(Exponential Scaling Factor)가 상쇄되므로 결과 확률 분포는 변경되지 않는다. 이러한 수학적 특성은 계산 과정에서 불필요한 오버플로(Overflow)와 언더플로(Underflow)를 방지하는 수치적으로 안정적인 구현(Numerically Stable Implementation)을 개발하는 데 특히 중요하다.

소프트맥스를 직접 구현(Direct Implementation)하면 입력 로짓에 지나치게 큰 양수 또는 음수 값이 포함될 때 수치 불안정성(Numerical Instability)이 발생할 수 있다. 지수 연산의 결과가 선택된 부동소수점 형식(Floating-Point Format)에서 표현 가능한 수치 범위(Representable Numerical Range)를 초과할 수 있기 때문이다. 일반적인 안정화 기법(Stabilization Technique)은 지수 변환을 적용하기 전에 모든 입력값에서 최댓값 로짓(Maximum Logit)을 빼는 것이다. 이를 통해 출력 분포를 변경하지 않으면서 가장 큰 지수 연산 결과가 1이 되도록 보장할 수 있다.

소프트맥스의 도함수(Derivative)는 각 출력값이 모든 입력 로짓에 의존하기 때문에 원소별 활성화 함수의 도함수와 다르다. 소프트맥스의 편미분(Partial Derivative)은 dp_i/dz_j = p_i × (delta_ij - p_j)로 표현할 수 있다. 여기서 p는 소프트맥스 출력을 나타내며, delta_ij는 i와 j가 동일할 때 1이고 서로 다를 때 0이다. 이러한 관계는 경쟁 출력 범주 사이의 상호작용(Interaction)을 설명하는 야코비안 행렬(Jacobian Matrix)을 구성한다.

소프트맥스는 지도 신경망 학습(Supervised Neural Network Training) 과정에서 범주형 교차 엔트로피 손실(Categorical Cross-Entropy Loss)과 자주 결합된다. 교차 엔트로피(Cross-Entropy)는 예측 확률 분포(Predicted Probability Distribution)와 목표 분포(Target Distribution) 사이의 불일치(Discrepancy)를 측정한다. 원-핫 인코딩된 목표값(One-Hot Encoded Target)의 경우 손실은 정답 범주(Correct Category)에 할당된 확률의 음의 로그(Negative Logarithm)로 단순화된다. 이러한 손실을 최소화하면 신경망은 정답 범주의 상대적 점수(Relative Score)를 증가시키도록 학습된다.

소프트맥스와 범주형 교차 엔트로피가 결합되면 각 입력 로짓에 대한 기울기(Gradient)는 예측 확률과 해당 목표값(Target Value) 사이의 차이로 단순화된다. 개별 샘플에 대해 이러한 관계는 dL/dz_i = p_i - y_i로 표현할 수 있다. 이렇게 단순화된 기울기(Simplified Gradient)는 전체 소프트맥스 야코비안 행렬(Softmax Jacobian Matrix)을 명시적으로 구성하지 않고도 분류 오차(Classification Error)를 신경망의 역방향으로 전파하기 위한 효율적인 메커니즘(Efficient Mechanism)을 제공한다.

로그 소프트맥스(LogSoftmax)는 정규화된 각 확률의 자연로그(Natural Logarithm)를 반환함으로써 소프트맥스 변환(Softmax Transformation)을 확장한다. 수학적으로 LogSoftmax(z_i) = z_i - log(sum(exp(z_j)))로 정의된다. 로그 소프트맥스는 확률을 먼저 계산하고 이후 로그 연산(Logarithmic Operation)을 적용하는 대신 로그 확률(Logarithmic Probability)을 직접 계산한다. 이러한 수식은 가능도 함수(Likelihood Function)와 확률적 목적 함수(Probabilistic Objective)를 포함하는 최적화 문제(Optimization Problem)에서 특히 유용하다.

로그 소프트맥스에서 생성되는 출력값은 0과 1 사이의 확률에 대한 로그가 0 이하이므로 양수가 아닌 값(Nonpositive Value)을 갖는다. 높은 확률과 관련된 범주는 0에 가까운 로그값(Logarithmic Value)을 생성하는 반면, 낮은 확률과 관련된 범주는 절댓값이 점차 커지는 음수 값을 생성한다. 로그 소프트맥스 출력에 지수 함수(Exponential Function)를 적용하면 해당 소프트맥스 확률 분포(Softmax Probability Distribution)를 복원할 수 있다.

로그 소프트맥스의 주요 장점은 소프트맥스를 독립적으로 적용한 후 로그 변환(Logarithmic Transformation)을 수행하는 방식보다 향상된 수치 안정성(Numerical Stability)을 제공한다는 것이다. 극도로 작은 확률값은 유한 정밀도 연산(Finite-Precision Arithmetic)에서 0이 될 수 있으며, 이로 인해 후속 로그 계산에서 음의 무한대(Negative Infinity)가 발생할 수 있다. 로그 소프트맥스의 직접 계산(Direct Computation)은 이러한 불필요한 중간 확률 표현(Intermediate Probability Representation)을 피하고 학습 과정에서 수치 오차(Numerical Error)가 발생할 가능성을 감소시킨다.

로그 소프트맥스의 수치적으로 안정적인 구현은 일반적으로 로그 합 지수 연산(LogSumExp Operation)에 의존한다. 입력 벡터 z에 대해 LogSumExp(z)는 m + log(sum(exp(z_j - m)))으로 표현할 수 있으며, 여기서 m은 입력값의 최댓값(Maximum Input Value)을 나타낸다. 이러한 변환은 원래의 수학적 결과(Mathematical Result)를 유지하면서 지수 계산의 크기를 제어한다. 따라서 안정적인 확률 연산(Stable Probabilistic Computation)을 위한 필수적인 기법으로 활용된다.

로그 소프트맥스는 분류 모델(Classification Model)을 학습하기 위해 음의 로그 가능도 손실(Negative Log-Likelihood Loss, NLL Loss)과 일반적으로 결합된다. 현대의 심층 학습 프레임워크(Deep Learning Framework)는 로그 소프트맥스와 음의 로그 가능도를 원시 로짓(Raw Logit)을 직접 입력받는 단일 교차 엔트로피 손실 연산(Cross-Entropy Loss Operation)으로 통합하는 경우가 많다. 이러한 결합 손실 함수(Combined Loss Function) 이전에 소프트맥스를 적용하는 것은 일반적으로 불필요하며, 추가적인 정규화 연산(Normalization Operation)을 도입함으로써 의도된 최적화 목적(Optimization Objective)을 왜곡할 수 있다.

온도 스케일링(Temperature Scaling)은 소프트맥스 확률 분포의 집중도(Concentration)를 제어하기 위한 메커니즘을 제공한다. 정규화 이전에 각 로짓을 양의 온도 매개변수(Positive Temperature Parameter)로 나누면 확률 분포를 더욱 뚜렷하거나 부드럽게 만들 수 있다. 낮은 온도(Low Temperature)는 경쟁 로짓 사이의 차이를 강조하는 반면, 높은 온도(High Temperature)는 더욱 균등한 분포를 생성한다. 이러한 기법은 지식 증류(Knowledge Distillation), 확률 보정(Probability Calibration), 생성 모델 샘플링(Generative Model Sampling)에서 유용하게 활용된다.

소프트맥스는 어텐션 메커니즘(Attention Mechanism), 특히 트랜스포머 아키텍처(Transformer Architecture)에서도 핵심적인 역할을 수행한다. 어텐션 점수(Attention Score)는 관련 입력 위치(Input Position)에 걸쳐 정규화되어 합계가 1인 어텐션 가중치(Attention Weight)를 생성한다. 이러한 가중치는 결과 표현(Resulting Representation)에 대한 해당 값 벡터(Value Vector)의 상대적 기여도(Relative Contribution)를 결정한다. 마스킹(Masking)을 통해 유효하지 않은 위치(Invalid Position)를 추가적으로 제외할 수 있으며, 점수 스케일링(Score Scaling)은 어텐션 분포(Attention Distribution)의 과도한 집중을 제어하는 데 도움이 된다.

소프트맥스 출력은 범주형 확률 분포(Categorical Probability Distribution)의 수학적 요구사항을 충족하지만, 반드시 정확하게 보정된 예측 신뢰도(Calibrated Prediction Confidence)를 나타내는 것은 아니다. 신경망은 특히 익숙하지 않은 입력 분포(Unfamiliar Input Distribution)를 접할 때 잘못된 예측(Incorrect Prediction)에 지나치게 높은 확률을 할당할 수 있다. 따라서 확률적 출력(Probabilistic Output)이 중요한 의사결정(Consequential Decision)에 영향을 미치는 경우 보정 기법(Calibration Technique)과 평가 지표(Evaluation Metric)가 중요하다.

소프트맥스와 로그 소프트맥스 사이의 실질적인 선택은 주로 의도된 후속 연산(Downstream Operation)에 따라 결정된다. 소프트맥스는 해석(Interpretation), 샘플링(Sampling), 가중 집계(Weighted Aggregation)를 위해 명시적 확률(Explicit Probability)이 필요한 경우에 적합한 반면, 로그 소프트맥스는 로그 가능도 계산(Logarithmic Likelihood Calculation)에 더욱 적합하다. 두 함수의 수학적 관계(Mathematical Relationship), 수치 안정성(Numerical Stability), 기울기 동작(Gradient Behavior), 손실 함수(Loss Function)와의 상호작용을 이해하는 것은 신뢰성 높은 신경망 설계(Reliable Neural Network Design)를 위한 필수적인 기초를 제공한다.

## 03.05 Activation Function Comparison [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

활성화 함수 비교(Activation Function Comparison)는 서로 다른 비선형 변환(Nonlinear Transformation)이 표현 학습(Representation Learning), 기울기 전파(Gradient Propagation), 수치 안정성(Numerical Stability), 계산 효율성(Computational Efficiency)에 영향을 미치기 때문에 신경망 설계(Neural Network Design)의 필수적인 부분이다. 활성화 함수는 비선형성(Nonlinearity)을 도입한다는 근본적인 목적을 공유하지만, 수학적 특성(Mathematical Property)과 운영 특성(Operational Characteristic)은 상당히 다르다. 이러한 차이점을 이해하면 특정 아키텍처 및 응용 분야의 요구사항(Architectural and Application Requirement)에 따라 적절한 활성화 함수를 선택할 수 있다.

활성화 함수의 출력 범위(Output Range)는 비교를 위한 중요한 출발점을 제공한다. 시그모이드(Sigmoid)는 0과 1 사이의 출력을 생성하고, 하이퍼볼릭 탄젠트(Tanh)는 -1과 1 사이의 출력을 생성한다. 정류 선형 유닛(Rectified Linear Unit, ReLU)은 상한(Upper Bound)이 없는 음수가 아닌 출력(Nonnegative Output)을 생성하는 반면, 누설 정류 선형 유닛(Leaky ReLU)은 양수와 음수 값을 모두 허용한다. ELU, SELU, GELU, SiLU는 제한된 음수 반응(Bounded Negative Response)과 제한되지 않은 양수 출력(Unbounded Positive Output)의 서로 다른 조합을 제공한다.

활성화 함수의 형태(Shape)는 서로 다른 수치 영역(Numerical Region)에서 입력 정보(Input Information)가 어떻게 변환되는지를 결정한다. 시그모이드와 Tanh는 양쪽 극단에서 포화(Saturation)가 발생하는 부드러운 S자형 곡선(S-Shaped Curve)을 나타낸다. ReLU와 Leaky ReLU는 원점(Origin)에서 기울기가 급격하게 변화하는 구간별 선형 변환(Piecewise Linear Transformation)을 사용한다. ELU와 SELU는 음수 영역에서 지수적 동작(Exponential Behavior)을 도입하는 반면, GELU와 SiLU는 부드러운 입력 의존적 가중치 부여 메커니즘(Input-Dependent Weighting Mechanism)을 제공한다.

기울기 동작(Gradient Behavior)은 활성화 함수를 비교하기 위한 가장 중요한 기준 중 하나이다. 시그모이드의 최대 도함수(Maximum Derivative)는 0.25인 반면, Tanh의 최대 도함수는 1이다. ReLU는 전체 양수 영역(Positive Region)에서 도함수 1을 유지하지만 음수 입력에 대해서는 0의 기울기를 생성한다. Leaky ReLU는 음수 영역에서 작은 기울기(Negative-Region Gradient)를 유지하는 반면, ELU, SELU, GELU, SiLU는 더욱 복잡한 도함수 특성(Derivative Characteristic)을 나타낸다.

활성화 포화(Activation Saturation)는 역전파(Backpropagation)를 통한 신경망의 학습 능력(Learning Capability)에 직접적인 영향을 미친다. 시그모이드와 Tanh는 입력값의 절댓값이 지나치게 커지면 포화 상태(Saturated State)가 되어 여러 계층에 걸쳐 기울기 신호(Gradient Signal)를 약화시킬 수 있다. ReLU는 양수 영역의 포화(Positive-Region Saturation)를 방지하지만 음수 입력을 완전히 억제한다. ELU와 SELU는 음수 포화(Negative Saturation)를 나타내는 반면, GELU와 SiLU는 급격한 활성화 임계값(Activation Threshold)을 적용하지 않고 절댓값이 큰 음수 입력을 점진적으로 억제한다.

죽은 ReLU 문제(Dying ReLU Problem)는 음수 영역 동작(Negative-Region Behavior)을 비교하는 것이 중요하다는 점을 보여준다. 기존 ReLU 뉴런(Neuron)은 전체 학습 데이터셋(Training Dataset)에 걸쳐 활성화 이전 값(Preactivation Value)이 음수로 유지되면 지속적인 비활성 상태(Persistent Inactive State)가 될 수 있다. Leaky ReLU는 0이 아닌 음수 영역 기울기(Nonzero Negative Slope)를 유지함으로써 이러한 위험을 감소시킨다. ELU, GELU, SiLU 역시 음수 영역의 일부에서 기울기 전파를 허용하지만, 지나치게 작은 기울기는 여전히 효과적인 학습(Effective Learning)을 제한할 수 있다.

활성화 함수의 매끄러움(Smoothness)은 신경망 변환(Neural Network Transformation)과 도함수의 연속성(Continuity)에 영향을 미친다. 시그모이드, Tanh, GELU, SiLU는 전체 수학적 정의역(Mathematical Domain)에 걸쳐 매끄러운 특성을 갖는다. ELU는 매개변수 alpha가 1일 때 원점에서 연속 미분 가능성(Continuous Differentiability)을 갖는 반면, 표준 SELU, ReLU, Leaky ReLU는 해당 지점에서 기울기 불연속성(Slope Discontinuity)을 나타낸다. 매끄러움은 특정 최적화 작업(Optimization Task)에 도움이 될 수 있지만, 그 자체만으로 우수한 성능(Superior Performance)을 보장하지는 않는다.

단조성(Monotonicity)은 활성화 함수 사이의 또 다른 수학적 차이점(Mathematical Distinction)을 제공한다. 시그모이드, Tanh, ReLU, Leaky ReLU, ELU, SELU는 일반적인 매개변수 설정(Conventional Parameter Setting)에서 단조 비감소 함수(Monotonically Nondecreasing Function)의 특성을 갖는다. GELU와 SiLU는 음수 입력 영역의 일부에서 비단조 동작(Nonmonotonic Behavior)을 나타낸다. 이러한 특성은 더욱 유연한 입력 의존적 변환(Input-Dependent Transformation)을 가능하게 하며, 현대적인 심층 학습 아키텍처(Deep Learning Architecture)에서 표현력이 높은 특징 표현(Expressive Feature Representation)을 지원할 수 있다.

활성화 분포(Activation Distribution)는 연속적인 신경망 계층(Successive Neural Network Layer)에 걸친 최적화 동작(Optimization Behavior)에도 영향을 미친다. 시그모이드는 항상 양수인 출력을 생성하는 반면, ReLU는 정확히 0인 값을 자주 포함하는 음수가 아닌 출력을 생성한다. Tanh는 대칭적인 출력 경계(Symmetric Output Boundary)를 제공하며, Leaky ReLU, ELU, GELU, SiLU는 서로 다른 수준의 음수 정보(Negative Information)를 유지한다. 이러한 차이는 활성화 평균(Activation Mean), 분산(Variance), 희소성(Sparsity), 후속 정규화 연산(Normalization Operation)과의 상호작용(Interaction)에 영향을 미친다.

SELU는 명시적인 자기 정규화 목적(Self-Normalization Objective)을 갖는다는 점에서 다른 활성화 함수와 구분된다. 적절한 아키텍처 및 통계적 조건(Architectural and Statistical Condition)에서 SELU는 연속적인 계층에 걸쳐 활성화 평균과 분산이 안정적인 값으로 수렴(Convergence)하도록 유도한다. 그러나 이러한 동작은 적절한 초기화(Initialization), 입력 표준화(Input Standardization), 호환 가능한 규제 방법(Compatible Regularization Method)에 의존한다. 따라서 SELU는 ReLU를 단순히 대체하는 독립적인 함수가 아니라 상호 조정된 신경망 설계(Coordinated Network Design)의 일부로 평가되어야 한다.

계산 복잡도(Computational Complexity)는 대규모 학습(Large-Scale Training)과 자원 제약 추론(Resource-Constrained Inference)을 위한 활성화 함수를 비교할 때 특히 중요하다. ReLU는 단순한 최댓값 연산(Maximum Operation)을 필요로 하는 반면, Leaky ReLU는 음수 입력에 대해 곱셈 연산(Multiplication Operation)을 추가한다. 시그모이드, Tanh, ELU, SELU, GELU, SiLU는 지수 연산(Exponential Operation) 또는 관련 수학적 연산을 포함한다. 실제 실행 비용(Execution Cost)은 하드웨어 가속(Hardware Acceleration), 연산자 융합(Operator Fusion), 수치 정밀도(Numerical Precision), 프레임워크 구현(Framework Implementation)에 따라 달라진다.

활성화 희소성(Activation Sparsity)은 계산 효율성과 특징 표현(Feature Representation)을 위한 추가적인 고려 사항이다. ReLU는 정확히 0인 출력을 자주 생성함으로써 입력 의존적 희소 활성화 패턴(Input-Dependent Sparse Activation Pattern)을 형성할 수 있다. Leaky ReLU와 매끄러운 활성화 함수(Smooth Activation Function)는 일반적으로 음수 입력에 대해 0이 아닌 값을 유지하므로 더욱 밀집된 표현(Dense Representation)을 생성한다. 희소성은 특수 가속 기법(Specialized Acceleration)을 지원할 수 있지만, 기존의 밀집 연산 하드웨어(Dense Computing Hardware)가 반드시 그에 비례하는 실행시간(Execution Time) 감소를 달성하는 것은 아니다.

서로 다른 비선형 변환은 신호 분산(Signal Variance)을 서로 다른 방식으로 변화시키므로 활성화 함수 선택(Activation Function Selection)과 함께 가중치 초기화(Weight Initialization)를 고려해야 한다. 자비에 초기화(Xavier Initialization)는 일반적으로 시그모이드 및 Tanh 기반 신경망과 관련되며, He 초기화(He Initialization)는 ReLU 및 Leaky ReLU와 함께 자주 사용된다. SELU 기반 신경망(SELU-Based Neural Network)은 일반적으로 르쿤 정규 초기화(LeCun Normal Initialization)를 사용한다. 적절한 초기화는 효과적인 신호 전파(Signal Propagation)를 유지하고 조기 포화(Premature Saturation)를 감소시키는 데 도움이 된다.

활성화 함수의 적합성(Suitability)은 신경망 내부에서 해당 계층이 위치하는 지점(Layer Position)에 따라서도 달라진다. ReLU, Leaky ReLU, GELU, SiLU는 비선형 특징 추출(Nonlinear Feature Extraction)을 위한 은닉 계층(Hidden Layer)에서 일반적으로 사용된다. 시그모이드는 이진 분류(Binary Classification) 및 다중 레이블 분류(Multi-Label Classification)의 출력에 적합하며, 소프트맥스(Softmax)는 정규화된 범주형 확률 분포(Normalized Categorical Probability Distribution)를 생성한다. 로그 소프트맥스(LogSoftmax)는 후속 연산(Downstream Operation)에서 로그 확률(Logarithmic Probability)이 필요한 경우 특히 유용하다.

서로 다른 신경망 아키텍처는 구조적 및 운영적 특성(Structural and Operational Characteristic)을 기반으로 확립된 활성화 함수 선호 경향(Activation Function Preference)을 갖는다. 기존 합성곱 신경망(Convolutional Neural Network, CNN)은 ReLU를 자주 사용하며, 현대적인 객체 검출 아키텍처(Object Detection Architecture)는 SiLU를 사용하는 경우가 많다. 트랜스포머 순방향 모듈(Transformer Feedforward Module)은 일반적으로 GELU 또는 SiLU 기반 게이팅 메커니즘(SiLU-Based Gating Mechanism)을 사용한다. 장단기 기억 신경망(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU)과 같은 순환 아키텍처(Recurrent Architecture)는 정보 게이팅(Information Gating)과 내부 상태 변환(Internal State Transformation)을 위해 여전히 시그모이드와 Tanh에 의존한다.

실험적 비교(Experimental Comparison)에서는 일관된 데이터셋(Dataset), 신경망 아키텍처, 최적화 알고리즘(Optimization Algorithm), 학습 예산(Training Budget), 평가 절차(Evaluation Procedure)를 유지해야 한다. 초기 실험(Initial Experiment)에서는 활성화 연산(Activation Operation)만 변경함으로써 활성화 함수의 효과를 독립적으로 분석할 수 있다. 후속 실험(Subsequent Experiment)에서는 각 함수의 특성을 반영하기 위해 초기화 및 기타 하이퍼파라미터(Hyperparameter)를 조정할 수 있다. 여러 무작위 시드(Random Seed)를 사용하면 일관된 성능 차이(Performance Difference)와 통계적 변동(Statistical Variation)을 구분하는 데 도움이 된다.

정량적 평가(Quantitative Evaluation)에서는 학습 손실(Training Loss), 검증 정확도(Validation Accuracy), 수렴 속도(Convergence Speed), 기울기 크기(Gradient Magnitude), 활성화 분포(Activation Distribution), 추론 지연시간(Inference Latency), 메모리 소비량(Memory Consumption)을 고려해야 한다. 비활성 뉴런 비율(Inactive Neuron Ratio)을 모니터링하면 ReLU와 관련된 한계를 파악할 수 있으며, 포화 수준(Saturation Level)을 분석하면 시그모이드와 Tanh에서 발생하는 문제를 식별할 수 있다. 측정 항목(Measurement Metric)은 예측 성능(Predictive Performance)과 목표 배포 환경(Target Deployment Environment)의 운영 요구사항(Operational Requirement)을 모두 반영해야 한다.

모든 신경망 아키텍처와 응용 영역(Application Domain)에 걸쳐 보편적으로 최적인 활성화 함수(Universally Optimal Activation Function)는 존재하지 않는다. ReLU는 효율적인 기준 함수(Efficient Baseline)를 제공하고, Leaky ReLU는 음수 영역의 기울기를 보존하며, ELU와 SELU는 활성화 통계(Activation Statistics)와 관련된 문제를 다루고, GELU와 SiLU는 부드러운 정보 변환(Smooth Information Transformation)을 제공한다. 시그모이드, Tanh, 소프트맥스, 로그 소프트맥스는 특수 목적 연산(Specialized Operation)에서 여전히 필수적인 역할을 수행한다. 효과적인 활성화 함수 선택은 수학적 특성, 실험적 성능(Empirical Performance), 학습 안정성(Training Stability), 배포 제약사항(Deployment Constraint) 사이의 균형을 요구한다.

## 03.06 Vanishing and Exploding Gradients

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

기울기 소실(Vanishing Gradient)과 기울기 폭발(Exploding Gradient)은 심층 신경망(Deep Neural Network)의 학습 과정에서 발생하는 근본적인 최적화 문제(Optimization Problem)이다. 두 현상은 기울기 신호(Gradient Signal)가 연속적인 계층을 통해 역방향으로 전파되는 과정에서 그 크기가 과도하게 변화할 때 발생한다. 기울기 소실은 매개변수 갱신(Parameter Update)의 크기를 극도로 작게 만드는 반면, 기울기 폭발은 지나치게 큰 갱신을 발생시킨다. 이러한 문제는 학습 안정성(Training Stability), 수렴 효율성(Convergence Efficiency), 복잡한 표현(Complex Representation)을 학습하는 신경망의 능력을 크게 저하시킬 수 있다.

신경망에서의 기울기 전파(Gradient Propagation)는 미적분학(Calculus)의 연쇄 법칙(Chain Rule)에 의해 지배되며, 이를 통해 개별 신경망 매개변수에 대한 손실 함수의 도함수(Loss Derivative)를 계산할 수 있다. 역전파(Backpropagation) 과정에서 기울기는 가중치 행렬(Weight Matrix) 및 활성화 함수의 도함수(Activation Function Derivative)와 반복적으로 곱해진다. 신경망 깊이(Network Depth)가 증가함에 따라 이러한 곱셈의 누적 효과(Cumulative Effect)는 기울기 크기(Gradient Magnitude)를 크게 변화시킬 수 있으며, 특히 연속적인 변환이 전파되는 신호를 지속적으로 감소시키거나 증폭할 때 이러한 현상이 두드러진다.

신경망 계층(Neural Network Layer)의 역방향 기울기(Backward Gradient)는 후속 계층(Subsequent Layer)에서 전달받은 기울기, 해당 가중치 행렬, 국소 활성화 함수 도함수(Local Activation Function Derivative)에 의존한다. 이러한 관계를 반복적으로 적용하면 일련의 야코비안 행렬 곱셈(Jacobian Matrix Multiplication)이 형성된다. 이러한 변환이 기울기 벡터(Gradient Vector)를 수축시키면 신경망 깊이에 따라 기울기 크기가 지수적으로 감소할 수 있다. 반대로 반복적인 증폭(Amplification)은 기울기 크기를 급격하게 증가시킬 수 있다.

기울기 소실 문제(Vanishing Gradient Problem)는 신경망의 초기 계층(Early Layer)이 자신의 매개변수를 효과적으로 갱신하기에 충분한 기울기 정보(Gradient Information)를 전달받지 못할 때 특히 심각해진다. 후반 계층(Later Layer)은 학습을 계속할 수 있지만 초기 계층은 초기 매개변수 값(Initial Parameter Value)에 가까운 상태로 유지될 수 있다. 이러한 학습 불균형(Learning Imbalance)은 기초 표현(Foundational Representation)이 전체 학습 목적(Overall Training Objective)에 따라 충분히 최적화되지 못하게 하므로 계층적 특징 학습(Hierarchical Feature Learning)을 제한한다.

시그모이드 활성화 함수(Sigmoid Activation Function)는 도함수의 최댓값이 0.25를 초과하지 않기 때문에 기울기 소실에 특히 취약하다. 시그모이드 활성화 함수가 여러 계층에 걸쳐 반복적으로 적용되면 다른 변환에 의해 보완되지 않는 한 도함수는 기울기 크기를 상당히 감소시킬 수 있다. 뉴런(Neuron)이 포화 영역(Saturated Region)에서 동작하면 활성화 함수의 도함수가 0에 가까워지므로 문제가 더욱 심각해지며, 의미 있는 매개변수 갱신(Meaningful Parameter Update)이 점차 어려워진다.

하이퍼볼릭 탄젠트 활성화 함수(Hyperbolic Tangent Activation Function, Tanh)는 원점(Origin) 주변에서 더욱 강한 도함수를 제공하며, 최대 도함수(Maximum Derivative)는 1이다. 그러나 Tanh 역시 충분히 큰 양수 및 음수 입력에 대해 포화(Saturation) 현상을 나타낸다. 활성화 값(Activation Value)이 출력 경계(Output Boundary)에 가까워지면 해당 도함수는 극도로 작아진다. 결과적으로 Tanh를 사용하는 심층 신경망에서도 기울기 소실이 발생할 수 있으며, 특히 부적절한 초기화(Initialization) 또는 적절하게 스케일링되지 않은 입력(Poorly Scaled Input)으로 인해 광범위한 활성화 포화(Activation Saturation)가 발생할 때 문제가 심화된다.

정류 선형 유닛(Rectified Linear Unit, ReLU)은 전체 양수 입력 영역(Positive Input Region)에서 도함수 1을 유지함으로써 활성화 함수로 인한 기울기 소실(Activation-Induced Vanishing Gradient)을 완화하는 데 도움이 된다. 따라서 활성화된 뉴런(Active Neuron)은 활성화 함수 자체에 의한 감쇠(Attenuation) 없이 기울기를 전달할 수 있다. 그러나 ReLU는 음수 입력에 대해 0의 도함수를 생성하므로 비활성 경로(Inactive Pathway)를 따라 기울기 전파가 중단될 수 있다. 학습 샘플(Training Sample)에 걸쳐 지속적인 비활성화(Persistent Inactivity)가 발생하면 죽은 ReLU 문제(Dying ReLU Problem)로 이어질 수 있다.

누설 정류 선형 유닛(Leaky Rectified Linear Unit, Leaky ReLU)은 음수 입력 영역(Negative Input Region)에 작은 양의 도함수(Positive Derivative)를 도입함으로써 기존 ReLU의 영 기울기 한계(Zero-Gradient Limitation)를 해결한다. 이러한 수정은 뉴런이 음수 입력을 전달받더라도 기울기가 지속적으로 전파될 수 있도록 한다. 그러나 음수 영역의 작은 기울기(Negative-Region Slope)가 반복적으로 곱해지면 여전히 기울기 신호가 약화될 수 있다. 따라서 Leaky ReLU는 기울기 소멸(Gradient Disappearance)의 특정 원인을 감소시키지만 임의의 깊이를 갖는 신경망 전체에서 안정적인 기울기 전파(Stable Gradient Propagation)를 보장하지는 않는다.

지수 선형 유닛(Exponential Linear Unit, ELU), 스케일 조정 지수 선형 유닛(Scaled Exponential Linear Unit, SELU), 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU), 시그모이드 선형 유닛(Sigmoid Linear Unit, SiLU)과 같은 고급 활성화 함수(Advanced Activation Function)는 대안적인 기울기 특성(Gradient Characteristic)을 제공한다. ELU와 SELU는 음수 입력에 대해 수학적으로 0이 아닌 도함수(Nonzero Derivative)를 유지하지만 입력값이 절댓값이 큰 음수가 되면 포화 현상을 나타낸다. GELU와 SiLU는 부드러운 도함수(Smooth Derivative)와 점진적인 입력 억제(Gradual Input Suppression)를 제공한다. 이러한 함수의 실질적인 효과는 활성화 분포(Activation Distribution), 가중치 초기화(Weight Initialization), 아키텍처 설계(Architectural Design), 중간 표현(Intermediate Representation)의 통계적 특성(Statistical Property)에 따라 달라진다.

기울기 폭발 문제(Exploding Gradient Problem)는 역방향 변환(Backward Transformation)이 기울기 크기를 반복적으로 증폭할 때 발생한다. 지나치게 큰 기울기는 모델을 최적화 공간(Optimization Landscape)의 유용한 영역에서 벗어나게 하는 큰 폭의 매개변수 갱신을 발생시킬 수 있다. 학습 손실(Training Loss)은 급격하게 변동할 수 있으며, 수치값(Numerical Value)이 불안정해지고, 모델 매개변수(Model Parameter)가 결국 무한대(Infinity) 또는 정의되지 않은 값(Undefined Value)을 포함할 수 있다. 이러한 영향은 성공적인 수렴(Convergence)을 방해할 수 있다.

기울기 폭발은 도함수가 1을 초과하는 활성화 함수에만 관련된 현상이 아니다. 가중치 행렬, 잔차 변환(Residual Transformation), 순환 연결(Recurrent Connection), 신경망 구성 요소(Network Component) 사이의 상호작용(Interaction) 역시 기울기 신호를 증폭할 수 있다. 활성화 함수의 도함수가 제한된 범위(Bounded Range)에 유지되더라도 큰 특이값(Singular Value)을 갖는 가중치 행렬이 반복적으로 곱해지면 상당한 기울기 증가(Gradient Growth)가 발생할 수 있다. 따라서 기울기 안정성(Gradient Stability)은 신경망 전체 수준(Network Level)에서 평가되어야 한다.

순환 신경망(Recurrent Neural Network, RNN)은 동일한 순환 변환(Recurrent Transformation)이 연속적인 시간 단계(Sequential Time Step)에 걸쳐 반복적으로 적용되기 때문에 기울기 소실과 기울기 폭발에 특히 취약하다. 시간 역전파(Backpropagation Through Time, BPTT) 과정에서 기울기는 잠재적으로 긴 순환 연산(Recurrent Operation)의 시퀀스를 통과한다. 기울기 소실은 장기 의존성(Long-Term Dependency)을 학습하는 능력을 제한하는 반면, 기울기 폭발은 순환 변환이 오차 신호(Error Signal)를 반복적으로 증폭할 때 최적화를 불안정하게 만들 수 있다.

장단기 기억 신경망(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU)은 장기 기울기 전파(Long-Term Gradient Propagation)와 관련된 문제를 부분적으로 해결하기 위해 개발되었다. 이러한 아키텍처의 게이팅 메커니즘(Gating Mechanism)은 내부 상태(Internal State)를 통한 정보 유지(Information Retention), 수정(Modification), 전달(Transmission)을 제어한다. 신중하게 설계된 가산적 상태 갱신 경로(Additive State-Update Pathway)는 기존 순환 변환을 반복적으로 적용하는 방식보다 기울기 정보를 더욱 효과적으로 보존할 수 있다. 그러나 이러한 아키텍처가 기울기 불안정성(Gradient Instability)을 완전히 제거하는 것은 아니다.

가중치 초기화(Weight Initialization)는 학습이 시작되기 전에 기울기 크기를 제어하는 데 핵심적인 역할을 수행한다. 지나치게 작은 초기 가중치(Initial Weight)는 연속적인 계층에 걸쳐 신호를 약화시킬 수 있는 반면, 지나치게 큰 가중치는 신호를 증폭하거나 활성화 함수를 포화 영역으로 이동시킬 수 있다. 적절한 초기화 전략(Initialization Strategy)은 적합한 활성화 통계(Activation Statistics)와 기울기 통계(Gradient Statistics)를 유지함으로써 학습 초기 단계(Early Training Stage)에서 효과적인 최적화를 위한 유리한 조건을 확립하고자 한다.

자비에 초기화(Xavier Initialization) 또는 글로럿 초기화(Glorot Initialization)는 일반적으로 시그모이드와 Tanh 활성화 함수에 사용되는 반면, He 초기화(He Initialization) 또는 Kaiming 초기화(Kaiming Initialization)는 ReLU 기반 아키텍처(ReLU-Based Architecture)에 특히 적합하다. 르쿤 정규 초기화(LeCun Normal Initialization)는 SELU 기반 자기 정규화 신경망(Self-Normalizing Neural Network)과 관련된다. 이러한 방법은 계층 차원(Layer Dimension)과 활성화 특성(Activation Characteristic)에 따라 초기 가중치 스케일(Initial Weight Scale)을 결정함으로써 연속적인 변환에 걸친 체계적인 신호 수축(Signal Contraction) 또는 증폭(Signal Amplification)을 감소시키는 데 도움이 된다.

정규화 기법(Normalization Technique)은 기울기 안정성을 개선하기 위한 추가적인 메커니즘을 제공한다. 배치 정규화(Batch Normalization)와 계층 정규화(Layer Normalization)는 중간 활성화 통계(Intermediate Activation Statistics)를 조절하여 신호 크기(Signal Magnitude)가 제어되지 않은 상태로 변화하는 것을 감소시킨다. 더욱 적절한 활성화 분포를 유지함으로써 정규화는 조기 포화(Premature Saturation)와 과도한 증폭(Excessive Amplification)이 발생할 가능성을 줄일 수 있다. 그러나 정규화만으로 모든 아키텍처 및 최적화 구성(Architectural and Optimization Configuration)에서 안정적인 기울기를 보장할 수는 없다.

잔차 연결(Residual Connection)은 기울기 전파를 개선하기 위한 또 다른 중요한 아키텍처 접근 방식(Architectural Approach)이다. 모든 계층이 완전한 변환(Complete Transformation)을 학습하도록 요구하는 대신 잔차 아키텍처(Residual Architecture)는 학습된 변환(Learned Transformation)을 항등 경로(Identity Pathway) 또는 지름길 경로(Shortcut Pathway)와 결합한다. 역전파 과정에서 이러한 경로는 기울기 전달(Gradient Transmission)을 위한 더욱 직접적인 경로를 제공하여 긴 곱셈적 변환 시퀀스(Multiplicative Transformation Sequence)에 대한 의존성을 감소시키고 훨씬 더 깊은 신경망의 학습을 지원한다.

기울기 클리핑(Gradient Clipping)은 기울기 폭발을 제어하기 위해 널리 사용되는 기법이다. 전역 노름 클리핑(Global Norm Clipping)은 매개변수 기울기(Parameter Gradient)의 전체 크기를 계산하고 해당 노름(Norm)이 사전에 정의된 임계값(Predefined Threshold)을 초과하면 기울기의 스케일을 재조정한다. 이러한 연산은 기울기 벡터의 전체적인 방향(Overall Direction)을 유지하면서 크기를 제한한다. 기울기 클리핑은 순환 신경망, 언어 모델(Language Model), 간헐적으로 지나치게 큰 기울기를 생성하는 기타 아키텍처에서 특히 유용하다.

기울기 클리핑은 기울기에 의해 발생하는 지나치게 큰 매개변수 갱신을 방지할 수 있지만, 기울기 소실을 직접적으로 해결하거나 기울기 증폭의 근본적인 원인(Underlying Cause)을 제거하지는 못한다. 지나치게 강한 클리핑(Excessively Aggressive Clipping)은 유용한 학습 신호(Learning Signal)를 억제하고 수렴 속도(Convergence Speed)를 저하시킬 수 있다. 따라서 학습률 선택(Learning Rate Selection), 적절한 초기화, 정규화, 아키텍처 개선(Architectural Improvement)은 학습 안정성을 유지하기 위한 유일한 메커니즘으로 클리핑에 의존하기보다는 이를 보완하는 방식으로 적용되어야 한다.

실질적인 진단(Practical Diagnosis)을 위해서는 개별 계층과 전체 학습 과정에 걸쳐 기울기 크기를 모니터링(Monitoring)해야 한다. 초기 계층에서 지속적으로 작은 기울기가 관찰되면 기울기 소실을 나타낼 수 있으며, 기울기 노름(Gradient Norm)이 갑작스럽게 증가하면 기울기 폭발을 나타낼 수 있다. 활성화 분포, 매개변수 갱신 크기(Parameter Update Magnitude), 학습 손실 변화 경로(Training Loss Trajectory), 수치 오버플로 지표(Numerical Overflow Indicator)는 불안정한 최적화(Unstable Optimization)의 근본적인 원인을 식별하기 위한 추가적인 증거를 제공한다.

기울기 소실과 기울기 폭발을 효과적으로 관리하려면 활성화 함수 선택(Activation Function Selection), 가중치 초기화, 정규화, 아키텍처 설계, 최적화 전략(Optimization Strategy)을 포함하는 통합적인 접근 방식(Coordinated Approach)이 필요하다. 어떠한 개별 활성화 함수도 모든 신경망 구성(Network Configuration)에 걸쳐 안정적인 기울기 전파를 독립적으로 보장할 수는 없다. 국소 활성화 함수 도함수(Local Activation Function Derivative)와 누적 신경망 변환(Cumulative Network Transformation) 사이의 상호작용을 이해하는 것은 신뢰성(Reliability), 확장성(Scalability), 계산 효율성(Computational Efficiency)을 갖춘 심층 학습 시스템(Deep Learning System)을 개발하는 데 필수적이다.

## 03.07 Choosing Activations in Practice

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

적절한 활성화 함수(Activation Function)를 선택하는 것은 표현 학습(Representation Learning), 최적화 안정성(Optimization Stability), 계산 효율성(Computational Efficiency), 배포 성능(Deployment Performance)에 직접적인 영향을 미치기 때문에 신경망 개발(Neural Network Development)에서 중요한 실무적 의사결정(Practical Decision)이다. 다양한 활성화 함수를 사용할 수 있지만, 각 함수의 적합성은 목표 문제(Target Problem), 신경망 아키텍처(Network Architecture), 학습 환경(Training Environment), 운영 제약사항(Operational Constraint)의 특성에 따라 달라진다. 효과적인 선택을 위해서는 이론적 특성(Theoretical Property)과 실험적 증거(Empirical Evidence) 사이의 균형이 필요하다.

활성화 함수를 선택할 때 가장 먼저 고려해야 하는 사항은 해당 신경망 계층(Neural Network Layer)의 기능적 역할(Functional Role)이다. 은닉 계층(Hidden Layer)은 일반적으로 효과적인 특징 추출(Feature Extraction)과 기울기 전파(Gradient Propagation)를 지원하는 비선형 변환(Nonlinear Transformation)을 필요로 한다. 출력 계층(Output Layer)은 예측 작업(Prediction Task)의 수학적 요구사항(Mathematical Requirement)을 충족하는 값을 생성해야 한다. 따라서 하나의 신경망은 개별 구성 요소(Component)의 역할에 따라 여러 종류의 활성화 함수를 사용할 수 있다.

정류 선형 유닛(Rectified Linear Unit, ReLU)은 수학적 단순성(Mathematical Simplicity), 계산 효율성, 검증된 최적화 특성(Optimization Characteristic)으로 인해 많은 기존 신경망 아키텍처에서 실용적인 출발점을 제공한다. 양수 영역의 도함수(Positive-Region Derivative)는 활성화 함수 자체에 의한 감쇠(Activation-Induced Attenuation) 없이 기울기 전파를 지원한다. 다층 퍼셉트론(Multilayer Perceptron, MLP)과 기존 합성곱 신경망(Convolutional Neural Network, CNN)에서 ReLU는 더욱 발전된 활성화 함수를 평가하기 위한 유용한 기준 함수(Baseline Function)로 활용된다.

지속적인 뉴런 비활성화(Persistent Neuron Inactivity)가 문제가 되는 경우, 누설 정류 선형 유닛(Leaky Rectified Linear Unit, Leaky ReLU)은 기존 ReLU에 대한 간단한 대안을 제공한다. 음수 영역의 작은 기울기(Negative-Region Slope)는 음수 입력을 전달받는 뉴런을 통해서도 기울기 정보(Gradient Information)가 전파될 수 있도록 한다. 이러한 수정은 상당한 비율의 뉴런이 비활성 상태(Inactive State)가 될 때 학습 성능을 개선할 수 있다. 그러나 음수 영역 기울기 계수(Negative Slope Coefficient)의 최적값은 신경망 아키텍처와 학습 조건(Training Condition)에 따라 달라지므로 실험적으로 선택해야 한다.

지수 선형 유닛(Exponential Linear Unit, ELU)은 음수 활성화 정보(Negative Activation Information)를 보존하고 양의 활성화 평균(Positive Activation Mean)을 감소시키는 것이 중요한 목표일 때 고려할 수 있다. ELU의 지수적 음수 영역(Exponential Negative Region)은 제한된 반응(Bounded Response)을 제공하여 더욱 균형 잡힌 활성화 분포(Balanced Activation Distribution)를 지원할 수 있다. 그러나 ELU는 추가적인 계산 연산(Computational Operation)을 도입하며 음수 영역 포화(Negative-Region Saturation)가 발생할 수 있다. 따라서 ELU의 실질적인 장점은 수학적 특성만으로 가정하기보다는 더욱 단순한 대안과 비교하여 평가해야 한다.

스케일 조정 지수 선형 유닛(Scaled Exponential Linear Unit, SELU)은 신경망이 자기 정규화 원리(Self-Normalization Principle)를 중심으로 의도적으로 설계된 경우에 가장 적합하다. SELU의 효과는 호환 가능한 가중치 초기화(Weight Initialization), 표준화된 입력(Standardized Input), 적절한 계층 구성(Layer Configuration), 알파 드롭아웃(Alpha Dropout)과 같은 규제 방법(Regularization Method)에 의존한다. 이미 정규화 계층(Normalization Layer)이나 잔차 연결(Residual Connection)을 광범위하게 사용하는 아키텍처에서는 기존 활성화 함수를 SELU로 대체하더라도 의도된 자기 정규화 동작(Self-Normalizing Behavior)이 나타나지 않을 수 있다.

가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU)은 트랜스포머 기반 아키텍처(Transformer-Based Architecture)와 부드러운 비선형 특징 변환(Smooth Nonlinear Feature Transformation)이 필요한 기타 모델에서 널리 확립된 선택이다. 가우시안 기반 가중치 부여 메커니즘(Gaussian-Based Weighting Mechanism)은 급격한 임계값(Abrupt Threshold)을 적용하는 대신 입력값의 기여도(Contribution)를 점진적으로 조정한다. 확립된 트랜스포머 아키텍처를 기반으로 모델을 개발할 때 기존 GELU 구성(GELU Configuration)을 유지하는 것은 학습(Training)과 미세 조정(Fine-Tuning)을 위한 신뢰성 높은 출발점을 제공하는 경우가 많다.

시그모이드 선형 유닛(Sigmoid Linear Unit, SiLU)은 현대적인 심층 학습 아키텍처(Deep Learning Architecture), 특히 합성곱 신경망, 객체 검출 모델(Object Detection Model), 고급 특징 추출 시스템(Advanced Feature Extraction System)을 위한 또 다른 실용적인 선택이다. 시그모이드 기반 자기 게이팅 메커니즘(Sigmoid-Based Self-Gating Mechanism)은 일부 음수 정보를 보존하면서 부드러운 입력 의존적 변환(Input-Dependent Transformation)을 제공한다. SiLU는 유리한 최적화 및 표현 특성(Optimization and Representation Characteristic)을 제공할 수 있지만, 계산 요구사항(Computational Requirement)은 목표 배포 하드웨어(Target Deployment Hardware)에서 평가해야 한다.

순환 신경망(Recurrent Neural Network, RNN)의 활성화 함수 선택에서는 시간적 정보 처리(Temporal Information Processing)와 내부 상태 관리(Internal State Management)를 고려해야 한다. 시그모이드(Sigmoid)는 제한된 출력 범위(Bounded Output Range)를 통해 정보 유지(Information Retention)와 전달(Transmission)을 연속적으로 제어할 수 있으므로 게이팅 메커니즘(Gating Mechanism)에 여전히 적합하다. 하이퍼볼릭 탄젠트(Tanh)는 대칭적인 출력 범위(Symmetric Output Range)를 통해 양수 및 음수 내부 정보를 모두 지원하므로 후보 상태 표현(Candidate State Representation)에 자주 사용된다.

출력 활성화 함수(Output Activation Function)는 예측 작업의 수학적 구조(Mathematical Structure)에 따라 선택해야 한다. 이진 분류(Binary Classification)는 일반적으로 시그모이드 기반 확률 추정(Sigmoid-Based Probability Estimation)을 필요로 하며, 다중 레이블 분류(Multi-Label Classification)는 개별 범주에 대해 독립적인 시그모이드 출력(Independent Sigmoid Output)을 사용한다. 단일 레이블 다중 클래스 분류(Single-Label Multiclass Classification)는 일반적으로 정규화된 범주형 확률(Normalized Categorical Probability)을 생성하기 위해 소프트맥스(Softmax)를 사용한다. 로그 소프트맥스(LogSoftmax)는 후속 계산(Subsequent Calculation)에서 로그 확률 표현(Logarithmic Probability Representation)이 필요한 경우 유용하다.

회귀 작업(Regression Task)은 일반적으로 예측값의 허용 범위(Permitted Range)에 따라 서로 다른 출력 활성화 전략(Output Activation Strategy)을 필요로 한다. 예측값이 제한되지 않은 실수(Unrestricted Real Value)를 가질 수 있는 경우 항등 변환(Identity Transformation)이 일반적으로 사용된다. 시그모이드는 적절한 스케일링(Scaling)을 통해 출력을 사전에 정의된 제한 구간(Predefined Bounded Interval)으로 제약할 수 있으며, 소프트플러스(Softplus)는 양수 예측값(Positive Prediction)을 생성할 수 있다. 출력 제약사항(Output Constraint)은 모델의 표현 능력(Expressive Capacity)을 불필요하게 제한하기보다는 목표 변수(Target Variable)의 실제 특성을 반영해야 한다.

출력 활성화 함수와 손실 함수(Loss Function) 사이의 관계는 구현 과정(Implementation Process)에서 특별한 주의를 필요로 한다. 현대적인 심층 학습 프레임워크(Deep Learning Framework)는 원시 로짓(Raw Logit)을 입력받아 내부적으로 수치적으로 안정적인 변환(Numerically Stable Transformation)을 수행하는 결합 손실 연산(Combined Loss Operation)을 자주 제공한다. 로짓 기반 이진 교차 엔트로피(Binary Cross-Entropy with Logits)는 시그모이드 관련 계산을 포함하며, 범주형 교차 엔트로피(Categorical Cross-Entropy)는 일반적으로 로그 소프트맥스를 통합한다. 이러한 연산 이전에 추가적인 출력 활성화 함수를 적용하면 잘못된 변환(Incorrect Transformation)이 발생할 수 있다.

신경망 계층 전체에서 적절한 신호 크기(Signal Magnitude)를 유지하기 위해서는 가중치 초기화와 선택된 활성화 함수가 상호 조정되어야 한다. 자비에 초기화(Xavier Initialization)는 일반적으로 시그모이드 및 Tanh와 관련되며, He 초기화(He Initialization)는 ReLU 및 Leaky ReLU와 함께 자주 사용된다. SELU는 일반적으로 르쿤 정규 초기화(LeCun Normal Initialization)를 필요로 한다. 호환되지 않는 초기화(Incompatible Initialization)는 다른 측면에서 적절하게 선택된 활성화 함수의 잠재적 장점(Potential Benefit)을 약화시킬 수 있다.

정규화 방법(Normalization Method) 역시 실질적인 활성화 함수 선택에 영향을 미친다. 배치 정규화(Batch Normalization), 계층 정규화(Layer Normalization) 및 관련 기법은 중간 활성화 통계(Intermediate Activation Statistics)를 조절하며 특정 활성화 특성(Activation Property)에 대한 민감도(Sensitivity)를 감소시킬 수 있다. 정규화 연산과 활성화 연산(Activation Operation) 사이의 상호작용(Interaction)은 연산 순서(Operation Ordering)와 아키텍처 맥락(Architectural Context)에 따라 달라진다. 통제된 실험(Controlled Experiment)을 통해 변경의 의미 있는 장점이 입증되지 않는 한 기존에 확립된 신경망 구성(Network Configuration)을 유지하는 것이 일반적으로 바람직하다.

사전 학습 모델(Pretrained Model)을 사용할 때는 기존 활성화 함수를 유지하는 것이 일반적으로 가장 안전한 초기 접근 방식(Initial Approach)이다. 사전 학습된 매개변수(Pretrained Parameter)는 특정 비선형 변환에 따라 최적화되었으며, 이러한 함수를 대체하면 중간 특징 분포(Intermediate Feature Distribution)와 예측 동작(Prediction Behavior)이 변화할 수 있다. 활성화 함수 변경(Activation Modification) 이후 성능을 복원하기 위해 추가적인 미세 조정이나 전체 재학습(Complete Retraining)이 필요할 수 있다. 따라서 아키텍처를 변경하기 전에 기존 체크포인트(Checkpoint)와의 호환성(Compatibility)을 고려해야 한다.

실험적 평가(Experimental Evaluation)는 명확하게 정의된 기준 모델(Baseline Model)과 일관된 비교 방법론(Comparison Methodology)으로 시작해야 한다. 후보 활성화 함수(Candidate Activation Function)는 초기 단계에서 동일한 데이터셋(Dataset), 신경망 구조(Network Structure), 학습 예산(Training Budget), 최적화 설정(Optimization Setting)을 사용하여 평가해야 한다. 후속 실험에서는 각 후보 함수에 맞추어 초기화와 하이퍼파라미터(Hyperparameter)를 조정할 수 있다. 서로 다른 무작위 시드(Random Seed)를 사용한 반복 실험(Repeated Trial)은 관찰된 개선 효과가 일관된 결과인지 단순한 통계적 변동(Statistical Fluctuation)인지를 판단하는 데 도움이 된다.

활성화 분포 모니터링(Activation Distribution Monitoring)은 선택된 활성화 함수가 유용한 수치 영역(Numerical Region)에서 동작하는지에 대한 중요한 정보를 제공한다. 과도한 포화(Excessive Saturation), 지속적인 뉴런 비활성화, 비정상적으로 큰 활성화 값(Unusually Large Activation Value), 지나치게 집중된 출력 분포(Highly Concentrated Output Distribution)는 잠재적인 최적화 문제(Optimization Difficulty)를 나타낼 수 있다. 계층별 활성화 통계(Layer-Specific Activation Statistics)는 전체 학습 손실(Training Loss)이나 검증 정확도(Validation Accuracy) 측정만으로는 즉시 파악하기 어려운 문제를 드러낼 수 있다.

실질적인 신경망 개발 과정에서는 기울기 모니터링(Gradient Monitoring)이 활성화 분석(Activation Analysis)을 보완해야 한다. 초기 계층(Early Layer)에서 지속적으로 약한 기울기가 관찰되면 기울기 소실 문제(Vanishing Gradient Problem)를 나타낼 수 있으며, 기울기 노름(Gradient Norm)이 갑작스럽게 증가하면 기울기 폭발(Exploding Gradient)이 발생하고 있음을 보여줄 수 있다. 활성화 통계를 기울기 크기(Gradient Magnitude), 매개변수 갱신 크기(Parameter Update Size), 수렴 동작(Convergence Behavior)과 함께 평가하면 예측 정확도(Predictive Accuracy)만을 분석하는 것보다 학습 안정성을 더욱 종합적으로 이해할 수 있다.

배포 요구사항(Deployment Requirement)은 최종적인 활성화 함수 선택에 상당한 영향을 미칠 수 있다. ReLU와 Leaky ReLU는 계산적으로 단순하며 하드웨어 가속기(Hardware Accelerator)에서 광범위하게 지원된다. GELU, SiLU, ELU, SELU는 더욱 복잡한 수학적 연산(Mathematical Operation)을 포함하지만, 최적화된 커널(Optimized Kernel)과 연산자 융합(Operator Fusion)을 통해 실행 비용(Execution Cost)을 감소시킬 수 있다. 실제 추론 지연시간(Inference Latency)은 수학적 복잡도(Mathematical Complexity)만을 기반으로 추정하기보다는 목표 하드웨어(Target Hardware)에서 직접 측정해야 한다.

양자화(Quantization)는 엣지 컴퓨팅(Edge Computing)과 임베디드 시스템(Embedded System)을 위한 활성화 함수를 선택할 때 추가적인 고려 사항을 도입한다. 활성화 범위(Activation Range), 분포 특성(Distribution Characteristic), 하드웨어 연산자 지원(Hardware Operator Support)은 저정밀도 추론(Reduced-Precision Inference)의 정확도와 효율성에 영향을 미친다. ReLU는 구현이 용이한 특성(Implementation Characteristic)을 제공하는 경우가 많지만, 부드러운 활성화 함수(Smooth Activation Function)는 특수 근사 기법(Specialized Approximation)이나 최적화된 커널을 필요로 할 수 있다. 양자화된 모델(Quantized Model)은 수치 정확도(Numerical Accuracy)와 운영 성능(Operational Performance)을 모두 평가해야 한다.

실시간 산업 및 로봇 응용 분야(Real-Time Industrial and Robotic Application)에서 활성화 함수 선택은 추론 지연시간, 처리량(Throughput), 전력 소비량(Power Consumption), 열적 제약사항(Thermal Constraint), 예측 신뢰성(Prediction Reliability)을 고려해야 한다. 계산 비용이 높은 활성화 함수(Computationally Expensive Activation Function)는 작업 성능(Task Performance)을 의미 있게 개선하는 경우 정당화될 수 있지만, 미미한 정확도 향상(Marginal Accuracy Gain)은 증가한 실행 비용을 상쇄하지 못할 수 있다. 따라서 평가는 개별 모델 벤치마크(Isolated Model Benchmark)가 아니라 전체 응용 시스템의 요구사항(Complete Application Requirement)을 반영해야 한다.

활성화 함수의 최종 선택(Final Selection)은 선택 근거(Selection Rationale), 실험 결과(Experimental Result), 초기화 설정(Initialization Setting), 배포 측정 결과(Deployment Measurement)를 포함하여 신경망 개발 과정의 일부로 문서화(Documentation)해야 한다. 모든 아키텍처와 응용 분야에 걸쳐 보편적으로 최적인 활성화 함수(Universally Optimal Activation Function)는 존재하지 않는다. 신뢰성 높은 실무 전략(Practical Strategy)은 확립된 아키텍처 관례(Architectural Convention), 통제된 실험, 수치 분석(Numerical Analysis), 하드웨어 인식 평가(Hardware-Aware Evaluation)를 결합하여 예측 성능(Predictive Performance), 학습 안정성(Training Stability), 계산 효율성(Computational Efficiency) 사이에서 적절한 균형을 달성하는 것이다.
