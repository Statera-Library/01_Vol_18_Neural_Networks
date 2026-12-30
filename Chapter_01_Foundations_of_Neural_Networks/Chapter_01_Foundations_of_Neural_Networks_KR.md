**Volume 18. Neural Networks**

# 01. Foundations of Neural Networks

## 01.00 What is a Neural Network

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

신경망(Neural Network)은 상호 연결된 처리 단위(Processing Unit)를 통해 관계를 학습하고, 패턴을 인식하며, 입력 데이터(Input Data)를 의미 있는 출력(Output)으로 변환하도록 설계된 계산 모델(Computational Model)이다. 일반적으로 인공 뉴런(Artificial Neuron)이라고 불리는 이러한 처리 단위는 수학적 연산을 수행하며, 집합적으로 복잡한 함수(Function)를 근사할 수 있도록 한다. 신경망은 현대 인공지능(Artificial Intelligence)과 딥러닝(Deep Learning) 시스템을 구성하는 핵심적인 기본 요소이다.

신경망의 기본 원리는 명시적으로 프로그래밍된 규칙에만 의존하지 않고 학습(Learning)을 통해 계산 능력(Computational Capability)을 획득하는 것이다. 전통적인 소프트웨어(Traditional Software)는 일반적으로 사전에 정의된 명령에 따라 특정 결과를 생성하지만, 신경망은 데이터와 학습 목표(Learning Objective)를 기반으로 내부의 수치적 매개변수(Numerical Parameter)를 조정한다. 이러한 접근 방식은 기저 관계(Underlying Relationship)를 수작업으로 정의하기 어려운 문제를 해결할 수 있도록 한다.

신경망의 개념은 본래 생물학적 신경계(Biological Nervous System)의 구성과 정보 처리 메커니즘(Information Processing Mechanism)에서 영감을 얻었다. 생물학적 뉴런(Biological Neuron)은 신호를 수신하고 정보를 통합하며, 상호 연결된 경로를 통해 다른 뉴런과 통신한다. 인공 뉴런(Artificial Neuron)은 이러한 과정의 단순화된 수학적 추상화(Mathematical Abstraction)를 채택하지만, 현대 신경망은 구조, 학습 메커니즘(Learning Mechanism), 계산 동작 측면에서 생물학적 뇌와 상당한 차이가 있다.

인공 뉴런(Artificial Neuron)은 일반적인 신경망의 기본 계산 단위(Computational Unit)를 나타낸다. 인공 뉴런은 수치적 입력(Numerical Input)을 받아 각 입력에 해당하는 가중치(Weight)를 곱하고, 가중합(Weighted Sum)을 계산한 후 일반적으로 편향(Bias) 항을 추가한다. 계산된 값은 활성화 함수(Activation Function)를 통해 처리된다. 이러한 일련의 과정은 뉴런이 입력 정보를 후속 계산 연산에 기여할 수 있는 출력으로 변환하도록 한다.

가중치(Weight)와 편향(Bias)은 신경망이 정보를 처리하는 방식을 결정하는 기본적인 학습 가능 매개변수(Trainable Parameter)이다. 가중치는 개별 입력 신호의 영향력을 제어하며, 편향은 입력과 독립적으로 뉴런의 응답을 이동시켜 추가적인 유연성(Flexibility)을 제공한다. 학습 과정에서 이러한 매개변수는 신경망의 예측(Prediction)과 의도된 학습 목표(Learning Objective) 사이의 관계를 개선하기 위해 점진적으로 조정된다.

활성화 함수(Activation Function)는 신경망에 비선형 변환(Nonlinear Transformation)을 도입하여 선형 연산(Linear Operation)만으로는 적절하게 표현할 수 없는 관계를 나타낼 수 있도록 한다. 비선형 활성화 함수가 없다면 아핀 변환(Affine Transformation)으로만 구성된 일반적인 신경망은 단일 아핀 변환과 수학적으로 동일하게 유지된다. 따라서 비선형성(Nonlinearity)은 다층 신경망(Multilayer Neural Network)의 표현 능력(Expressive Capability)을 확장하는 데 핵심적인 역할을 한다.

일반적인 순방향 신경망(Feedforward Neural Network)은 입력층(Input Layer), 하나 이상의 은닉층(Hidden Layer), 출력층(Output Layer)으로 구성된다. 입력층은 외부 정보의 수치적 표현(Numerical Representation)을 수신하며, 은닉층은 학습 가능한 연산(Trainable Operation)을 통해 이러한 표현을 점진적으로 변환한다. 출력층은 분류 점수(Classification Score), 수치적 예측(Numerical Prediction), 학습된 특징 표현(Learned Feature Representation)과 같이 대상 응용 분야에 적합한 결과를 생성한다.

입력 데이터(Input Data)는 일반적으로 신경망에서 처리되기 전에 수치적 형식(Numerical Format)으로 표현되어야 한다. 이미지는 픽셀 값(Pixel Value)의 다차원 배열(Multidimensional Array)로 표현할 수 있으며, 텍스트는 토큰 시퀀스(Token Sequence) 또는 임베딩(Embedding)으로 표현할 수 있다. 센서 측정값(Sensor Measurement)은 수치 벡터(Numerical Vector) 또는 시계열 신호(Time-Series Signal)로 표현할 수 있다. 이러한 입력의 구성, 품질 및 전처리(Preprocessing)는 최종 계산 모델의 효과성과 신뢰성(Reliability)에 상당한 영향을 미친다.

은닉층(Hidden Layer)은 신경망이 입력 데이터의 유용한 특성을 포착하는 중간 표현(Intermediate Representation)을 구성할 수 있도록 한다. 엔지니어가 모든 관련 특징(Feature)을 수작업으로 정의하는 대신, 신경망은 목표를 달성하는 데 필요한 내부 변환(Internal Transformation)을 학습할 수 있다. 적절한 아키텍처(Architecture)에서는 연속적인 계층이 점차 추상적인 표현(Abstract Representation)을 형성하여 단순한 특징의 조합으로부터 복잡한 패턴이 나타날 수 있도록 한다.

출력층(Output Layer)은 학습된 내부 표현(Internal Representation)을 특정 작업에 적합한 결과(Task-Specific Result)로 변환하는 방식을 결정한다. 분류 문제(Classification Problem)에서 신경망은 서로 다른 범주에 해당하는 점수를 생성하고, 이를 확률(Probability)로 변환할 수 있다. 회귀 문제(Regression Problem)에서는 출력이 연속적인 수치적 값을 나타낼 수 있다. 다른 응용 분야에서는 분할 맵(Segmentation Map), 생성된 시퀀스(Generated Sequence), 다차원 제어 명령(Multidimensional Control Command)과 같은 구조화된 출력(Structured Output)이 필요하다.

수학적 관점에서 신경망은 입력 공간(Input Space)을 출력 공간(Output Space)으로 매핑(Mapping)하는 매개변수화된 함수(Parameterized Function)로 이해할 수 있다. 신경망의 전체적인 동작은 상호 연결된 수학적 변환(Mathematical Transformation)의 합성(Composition)과 관련 매개변수에 의해 결정된다. 학습은 주어진 목표에 따라 이러한 함수가 입력과 출력 사이의 원하는 관계를 근사할 수 있도록 적절한 매개변수 값을 찾는 과정이다.

신경망은 수학적 연산과 연산 사이의 의존 관계(Dependency)를 설명하는 계산 그래프(Computation Graph)를 사용하여 표현할 수도 있다. 노드(Node)는 계산 연산 또는 값을 나타내며, 연결(Connection)은 서로 다른 구성 요소 사이에서 정보가 이동하는 방식을 나타낸다. 이러한 표현 방식은 복잡한 신경망 구조를 이해하고, 수치 계산(Numerical Computation)을 실행하며, 학습 과정에 필요한 도함수(Derivative)를 계산하기 위한 체계적인 기반을 제공한다.

입력 정보를 신경망을 통해 전달하여 출력을 생성하는 과정을 순전파(Forward Pass)라고 한다. 이 과정에서 각 계산 계층(Computational Layer)은 이전 연산으로부터 정보를 전달받아 자체적인 수학적 변환을 적용한다. 중간 결과(Intermediate Result)는 최종 예측(Final Prediction)이 생성될 때까지 신경망을 통해 전파된다. 순전파는 모델 학습(Model Training)과 실제 추론(Inference) 모두에서 기본적인 역할을 수행한다.

손실 함수(Loss Function)는 신경망이 학습 목표를 얼마나 효과적으로 충족하는지를 정량적으로 측정하는 수단을 제공한다. 지도학습(Supervised Learning)에서는 일반적으로 예측된 출력(Predicted Output)과 이에 대응하는 목표값(Target Value) 사이의 차이를 평가한다. 분류(Classification), 회귀(Regression), 표현 학습(Representation Learning) 및 기타 계산 작업은 성공적인 예측을 정의하는 방식이 근본적으로 다르므로, 응용 분야에 따라 서로 다른 손실 함수가 필요하다.

신경망 학습(Neural Network Training)은 일반적으로 순방향 계산(Forward Computation), 손실 함수 평가(Loss Function Evaluation), 기울기 계산(Gradient Computation), 학습 가능 매개변수 갱신(Parameter Update)을 반복적으로 수행하는 과정으로 구성된다. 역전파(Backpropagation)는 개별 매개변수가 손실에 어떠한 영향을 미치는지 효율적으로 계산하는 메커니즘을 제공한다. 최적화 알고리즘(Optimization Algorithm)은 이러한 정보를 활용하여 반복적인 학습 과정에서 학습 목표를 개선하는 방향으로 매개변수 값을 수정한다.

모델 아키텍처(Model Architecture)와 모델 매개변수(Model Parameter)의 구분은 신경망을 이해하는 데 필수적이다. 아키텍처는 계층의 구성, 계산 연산, 연결 구조(Connectivity), 정보 흐름(Information Flow)을 정의한다. 매개변수는 이러한 연산의 구체적인 수치적 동작을 결정한다. 따라서 동일한 아키텍처를 가진 두 신경망이라도 학습 데이터(Training Data), 초기화(Initialization), 최적화 이력(Optimization History)에 따라 상당히 다른 성능을 나타낼 수 있다.

신경망은 아키텍처와 학습 과정을 제어하는 구성 선택 사항인 하이퍼파라미터(Hyperparameter)에도 의존한다. 대표적인 예로 계층 수(Number of Layers), 은닉 차원(Hidden Dimension), 학습률(Learning Rate), 배치 크기(Batch Size), 학습 기간(Training Duration) 등이 있다. 일반적인 학습 가능 가중치 및 편향과 달리, 이러한 값은 학습 효과성과 계산 요구사항(Computational Requirement) 사이의 균형을 유지하기 위해 엔지니어링 의사결정 또는 외부 최적화 절차를 통해 선택된다.

신경망의 표현 용량(Expressive Capacity)은 서로 다른 함수와 관계를 표현할 수 있는 능력을 의미한다. 신경망의 깊이(Depth), 너비(Width), 아키텍처 복잡성(Architectural Complexity)을 증가시키면 이러한 표현 용량을 확장하여 더욱 복잡한 문제를 해결할 가능성이 높아진다. 그러나 학습 품질은 데이터 가용성(Data Availability), 최적화 안정성(Optimization Stability), 일반화(Generalization)에도 의존하므로, 더 큰 표현 용량이 자동으로 우수한 성능을 보장하는 것은 아니다.

일반화(Generalization)는 학습된 신경망이 이전에 접하지 않은 데이터에 대해서도 효과적으로 동작할 수 있는 능력을 의미한다. 학습 사례를 단순히 암기하는 신경망은 매우 우수한 학습 성능(Training Performance)을 달성할 수 있지만, 익숙하지 않은 조건에서는 신뢰할 수 없는 예측을 생성할 수 있다. 따라서 효과적인 신경망 개발을 위해서는 의미 있는 일반화를 지원할 수 있도록 모델 용량(Model Capacity), 학습 목표, 데이터 다양성(Data Diversity), 정규화(Regularization) 사이의 균형을 유지해야 한다.

현대 신경망 아키텍처(Neural Network Architecture)는 전통적인 완전 연결 신경망(Fully Connected Neural Network)의 범위를 크게 넘어 발전하였다. 합성곱 신경망(Convolutional Neural Network, CNN)은 공간적 구조(Spatial Structure)를 활용하며, 순환 신경망(Recurrent Neural Network, RNN)은 순차적 의존성(Sequential Dependency)을 처리한다. 트랜스포머(Transformer)는 요소 사이의 관계를 모델링하기 위해 어텐션 메커니즘(Attention Mechanism)을 활용한다. 내부 구성은 서로 다르지만, 이러한 아키텍처는 조정 가능한 매개변수를 통해 유용한 계산 변환을 학습한다는 기본 원리를 공유한다.

신경망은 이미지 인식(Image Recognition), 객체 검출(Object Detection), 자연어 처리(Natural Language Processing), 음성 인식(Speech Recognition), 산업 검사(Industrial Inspection), 자율주행(Autonomous Navigation), 로봇 인지(Robotic Perception)를 포함한 광범위한 실제 응용 분야를 지원한다. 피지컬 AI(Physical AI) 시스템에서 신경망은 카메라 이미지, 센서 측정값, 환경 관측 정보(Environmental Observation)를 인지(Perception), 예측(Prediction), 계획(Planning), 의사결정(Decision-Making)을 지원하는 표현으로 변환할 수 있다.

신경망은 다양한 능력에도 불구하고 중요한 한계(Limitation)를 가지고 있다. 신경망의 예측은 학습 데이터, 아키텍처 가정(Architectural Assumption), 학습 목표에 크게 의존한다. 데이터 분포 변화(Distribution Shift), 익숙하지 않은 환경, 충분히 표현되지 않은 조건에서는 잘못된 결과를 생성할 수 있다. 또한 내부 표현을 해석하기 어려울 수 있으므로, 실제 응용 분야에서는 체계적인 평가(Systematic Evaluation)와 신뢰성 검증(Reliability Verification)이 필수적이다.

신경망을 이해하기 위해서는 수학적 기초(Mathematical Foundation), 계산 구조(Computational Structure), 학습 메커니즘(Learning Mechanism), 실용적인 엔지니어링 고려사항(Engineering Consideration)을 통합적으로 이해해야 한다. 생물학적 영감(Biological Inspiration)은 역사적 배경을 제공하며, 계산 그래프는 연산 사이의 의존 관계를 설명한다. 가중치와 편향은 학습 가능한 동작을 정의하고, 순전파는 예측을 생성한다. 이러한 구성 요소는 손실 함수 및 최적화(Optimization)와 함께 더욱 정교한 딥러닝 시스템(Deep Learning System)을 학습하기 위한 핵심적인 기반을 형성한다.

## 01.01 Biological Inspiration and Limits

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

인공 신경망(Artificial Neural Network)은 본래 생물학적 신경계(Biological Nervous System)의 구조와 정보 처리 메커니즘(Information Processing Mechanism)에서 영감을 얻었다. 인간의 뇌는 상호 연결된 대규모 뉴런 집단이 집합적으로 인지(Perception), 학습(Learning), 기억(Memory), 추론(Reasoning), 적응 행동(Adaptive Behavior)을 지원할 수 있음을 보여준다. 초기 인공지능(Artificial Intelligence) 연구자들은 디지털 컴퓨터(Digital Computer)에서 구현할 수 있는 단순화된 수학적 모델(Mathematical Model)을 통해 생물학적 계산(Biological Computation)의 일부 원리를 재현하고자 하였다.

생물학적 뉴런(Biological Neuron)은 전기적 신호(Electrical Signal)와 화학적 신호(Chemical Signal)를 통해 정보를 수신하고, 통합하며, 전달하는 특수한 세포이다. 일반적인 뉴런은 수상돌기(Dendrite), 세포체(Cell Body), 축삭(Axon), 시냅스 말단(Synaptic Terminal)으로 구성된다. 수상돌기는 다른 뉴런으로부터 신호를 수신하며, 세포체는 입력된 정보를 통합한다. 적절한 생리학적 조건(Physiological Condition)이 충족되면 뉴런은 전기적 충격(Electrical Impulse)을 생성하고, 이 신호는 축삭을 따라 연결된 다른 세포로 전달된다.

시냅스(Synapse)는 생물학적 뉴런 사이의 통신 인터페이스(Communication Interface)를 제공하며, 신경계에서 정보가 전파되는 방식을 결정하는 데 핵심적인 역할을 한다. 시냅스 전달(Synaptic Transmission)의 효과는 신경전달물질(Neurotransmitter)의 활동과 시냅스 강도(Synaptic Strength)의 변화를 포함한 다양한 생물학적 메커니즘에 따라 달라진다. 이러한 특성은 인공 신경망에서 조정 가능한 연결 가중치(Adjustable Connection Weight)의 개념에 영감을 제공하였지만, 인공 가중치는 이를 상당히 단순화한 수학적 추상화(Mathematical Abstraction)에 해당한다.

인공 뉴런(Artificial Neuron)은 수치 계산(Numerical Computation)을 통해 생물학적 뉴런의 일부 특성을 구현한다. 인공 뉴런은 여러 입력값(Input Value)을 수신하고, 각각에 대응하는 가중치(Weight)를 곱한 후 가중 입력(Weighted Input)을 결합하고 활성화 함수(Activation Function)를 적용한다. 이러한 수학적 구조는 생물학적 신호 수신(Signal Reception), 정보 통합(Information Integration), 응답 생성(Response Generation) 과정에 개략적으로 대응한다. 그러나 인공 뉴런은 생물학적 세포 내부에서 발생하는 세부적인 전기적, 화학적, 생리학적 과정을 재현하지 않는다.

활성화 임계값(Activation Threshold)의 개념은 생물학적 신경계와 인공 신경계 사이의 또 다른 중요한 연관성을 나타낸다. 생물학적 뉴런은 적절한 조건에서 막전위(Membrane Potential)가 특정 임계값에 도달하면 활동전위(Action Potential)를 생성할 수 있다. 초기 인공 뉴런 모델은 뉴런이 활성화된 출력을 생성해야 하는지를 결정하기 위해 단순화된 임계값 함수(Threshold Function)를 채택하였다. 현대의 활성화 함수는 연속적 또는 구간별 비선형 수학적 변환(Piecewise Nonlinear Mathematical Transformation)을 통해 이러한 개념을 확장한다.

생물학적 신경망(Biological Neural Network)은 광범위한 연결성(Connectivity)을 나타내며, 고립된 계산 단위가 아닌 분산된 뉴런 집단을 통해 정보를 처리할 수 있도록 한다. 개별 뉴런은 일반적으로 비교적 제한적인 연산을 수행하지만, 뉴런 사이의 집합적 상호작용(Collective Interaction)은 정교한 인지 기능(Cognitive Function)과 행동 기능(Behavioral Function)을 지원한다. 인공 신경망은 다수의 계산 단위(Computational Unit)를 복잡한 관계를 표현할 수 있는 상호 연결된 구조로 결합함으로써 유사한 구성 원리를 채택한다.

생물학적 신경계에서의 학습은 경험에 따라 신경 구조와 연결이 변화할 수 있는 능력을 의미하는 신경 가소성(Neural Plasticity)과 밀접하게 관련되어 있다. 시냅스 가소성(Synaptic Plasticity)은 생물학적 활동과 환경 조건에 따라 뉴런 사이의 통신 강도(Communication Strength)가 증가하거나 감소할 수 있도록 한다. 인공 신경망은 지정된 계산 목표(Computational Objective)에 대한 성능을 개선하기 위해 학습 과정에서 학습 가능 매개변수(Trainable Parameter)를 조정함으로써 이와 유사한 원리를 적용한다.

헵 학습(Hebbian Learning)은 초기 신경망 연구에 중요한 영향을 미친 생물학적 영감 중 하나이다. 핵심 원리는 뉴런 사이에서 반복적으로 발생하는 협응 활동(Coordinated Activity)이 해당 뉴런의 연결을 강화할 수 있다는 것이다. 이러한 개념은 뉴런 활동(Neuronal Activity) 사이의 관계를 기반으로 하는 수학적 학습 규칙(Mathematical Learning Rule)의 발전에 기여하였다. 그러나 현대 딥러닝(Deep Learning)은 일반적으로 생물학적 시냅스 적응(Biological Synaptic Adaptation)에 대한 전통적인 해석과 상당한 차이가 있는 기울기 기반 최적화(Gradient-Based Optimization) 방법에 의존한다.

역전파(Backpropagation)는 생물학적 학습(Biological Learning)과 인공 신경망 학습(Artificial Neural Network Training) 사이의 근본적인 차이를 보여준다. 인공 신경망은 일반적으로 상호 연결된 수학적 연산을 통해 오차 관련 정보(Error-Related Information)를 역방향으로 전파하여 기울기(Gradient)를 계산한다. 이러한 기울기는 손실 함수(Loss Function)를 감소시키기 위해 개별 매개변수를 어떻게 조정해야 하는지를 결정한다. 생물학적 신경계에서는 전체 신경 아키텍처(Neural Architecture)에 걸쳐 표준 역전파(Standard Backpropagation)를 직접적으로 재현하는 메커니즘이 확립되어 있지 않다.

정보 표현(Information Representation) 역시 생물학적 신경망과 인공 신경망 사이에서 상당한 차이를 나타낸다. 생물학적 뉴런은 일반적으로 스파이크(Spike)라고 불리는 시간적으로 분산된 전기적 충격과 화학적 신호 전달 메커니즘(Chemical Signaling Mechanism)을 통해 통신한다. 일반적인 인공 뉴런은 부동소수점 연산(Floating-Point Arithmetic) 또는 정수 연산(Integer Arithmetic)으로 표현되는 수치적 값을 교환한다. 이러한 표현 방식은 효율적인 수학적 계산을 가능하게 하지만, 생물학적 통신의 다양한 시간적 특성(Temporal Characteristic)과 생리학적 특성(Physiological Characteristic)을 생략한다.

생물학적 신경계는 고도로 병렬화되고 분산되며, 빈번하게 비동기적으로 수행되는 프로세스(Asynchronous Process)를 통해 동작한다. 수많은 뉴런은 동시에 신호를 수신하고, 정보를 통합하며, 국소적인 생리학적 조건(Local Physiological Condition)에 따라 응답한다. 인공 신경망 역시 그래픽 처리 장치(Graphics Processing Unit, GPU)와 특수 목적 가속기(Specialized Accelerator)에서 실행될 때 병렬 계산(Parallel Computation)을 지원한다. 그러나 인공 신경망의 연산은 일반적으로 명시적으로 정의된 계산 그래프(Computation Graph)와 하드웨어 실행 일정(Hardware Execution Schedule)을 중심으로 구성된다.

에너지 효율성(Energy Efficiency)은 생물학적 지능 시스템과 인공 지능 시스템 사이의 또 다른 중요한 차이점이다. 인간의 뇌는 일반적인 조건에서 약 20와트(Watt)의 대사 전력(Metabolic Power)을 소비하면서 매우 다양한 인지 기능을 수행한다. 대규모 인공 신경망(Large-Scale Artificial Neural Network)은 학습(Training)과 배포(Deployment) 과정에서 상당한 전기 에너지(Electrical Energy)를 요구할 수 있다. 그러나 생물학적 시스템과 인공 시스템은 근본적으로 다른 계산 조건과 환경 조건에서 서로 다른 연산을 수행하므로 직접적인 비교는 여전히 어렵다.

생물학적 학습은 주변 환경과의 지속적인 상호작용(Continuous Interaction)을 통해 빈번하게 이루어진다. 인간과 동물은 감각 관측(Sensory Observation), 물리적 행동(Physical Action), 피드백(Feedback), 탐색(Exploration), 사회적 상호작용(Social Interaction)을 통해 지식을 획득한다. 일반적인 인공 신경망은 사전에 정의된 데이터셋(Predefined Dataset)과 명시적으로 지정된 학습 목표(Learning Objective)를 사용하여 학습되는 경우가 많다. 강화학습(Reinforcement Learning)과 지속학습(Continual Learning)이 보다 상호작용적인 메커니즘을 도입하고 있지만, 생물학적 학습의 유연성을 완전하게 재현하지는 못한다.

기억 구조(Memory Organization)는 생물학적 유사성(Biological Analogy)의 한계를 보여주는 또 다른 사례이다. 생물학적 기억(Biological Memory)은 여러 뇌 영역, 시냅스 변화(Synaptic Modification), 신경 활동 패턴(Neural Activity Pattern), 기억 공고화 과정(Memory Consolidation Process) 사이의 복잡한 상호작용을 포함한다. 인공 신경망은 주로 학습된 관계를 수치적 매개변수(Numerical Parameter)에 인코딩(Encoding)하며, 일시적인 정보는 활성화 값(Activation Value) 또는 특수한 메모리 구조(Specialized Memory Structure)를 통해 유지할 수 있다. 이러한 메커니즘을 인간의 기억 시스템(Human Memory System)과 직접적으로 동일한 것으로 간주해서는 안 된다.

생물학적 신경계는 시냅스 강도의 변화를 넘어서는 구조적 적응성(Structural Adaptability)을 가지고 있다. 신경 발달(Neural Development), 시냅스 형성(Synaptic Formation), 연결 제거(Connection Elimination), 기능적 재구성(Functional Reorganization)은 생명체의 전체 수명에 걸쳐 적응에 기여한다. 대부분의 일반적인 인공 신경망은 학습 과정에서 사전에 정의된 아키텍처(Predefined Architecture)를 유지하며, 주로 수치적 매개변수를 수정한다. 아키텍처 탐색(Architecture Search), 동적 신경망(Dynamic Neural Network), 가지치기(Pruning)는 구조적 유연성(Structural Flexibility)을 도입하지만, 여전히 단순화된 엔지니어링 메커니즘에 해당한다.

스파이킹 신경망(Spiking Neural Network, SNN)은 시간에 따라 발생하는 이산적 이벤트(Discrete Event)를 통해 정보를 표현함으로써 추가적인 생물학적 특성을 반영하고자 한다. 주로 수치적 활성화 값을 통해 통신하는 일반적인 인공 뉴런과 달리, 스파이킹 뉴런(Spiking Neuron)은 내부 상태 동역학(Internal State Dynamics)에 따라 이벤트를 생성한다. 이러한 모델은 이벤트 기반 계산(Event-Driven Computation)과 뉴로모픽 하드웨어(Neuromorphic Hardware) 개발에 새로운 가능성을 제공하지만, 학습과 대규모 배포(Large-Scale Deployment) 과정에서는 고유한 기술적 과제(Technical Challenge)가 존재한다.

뉴로모픽 컴퓨팅(Neuromorphic Computing)은 신경 정보 처리(Neural Information Processing)의 일부 특성을 재현하고자 함으로써 생물학적 영감을 하드웨어 아키텍처(Hardware Architecture) 영역으로 확장한다. 뉴로모픽 시스템(Neuromorphic System)은 분산 메모리(Distributed Memory), 이벤트 기반 통신(Event-Driven Communication), 비동기 실행(Asynchronous Execution), 특수 목적 뉴런 회로(Specialized Neuron Circuit)를 활용할 수 있다. 이러한 시스템의 목표는 생물학적 뇌의 완전한 인공 복제본을 구축하는 것보다는 감각 정보 처리(Sensory Processing)와 자율 시스템(Autonomous System)의 에너지 소비를 줄이고 응답성(Responsiveness)을 향상하는 데 있다.

따라서 인공 신경망의 생물학적 영감(Biological Inspiration)은 생물학적 지능(Biological Intelligence)의 완전한 모델이 아니라 계산 원리(Computational Principle)의 원천으로 이해해야 한다. 인공 신경망은 수학적 처리 가능성(Mathematical Tractability), 계산 효율성(Computational Efficiency), 실용적인 확장성(Practical Scalability)을 확보하기 위해 신경 메커니즘(Neural Mechanism)을 의도적으로 단순화한다. 인공 신경망의 효과성은 생물학적 사실성(Biological Realism) 자체보다는 설계된 아키텍처(Engineered Architecture), 수치 최적화(Numerical Optimization), 학습 데이터(Training Data), 컴퓨팅 인프라(Computing Infrastructure)에서 비롯된다.

피지컬 AI(Physical AI)와 로보틱스(Robotics) 분야에서 생물학적 원리는 인지(Perception), 센서 융합(Sensor Fusion), 적응 제어(Adaptive Control), 운동 협응(Motor Coordination), 자율 의사결정(Autonomous Decision-Making)에 관한 연구에 지속적으로 영향을 미치고 있다. 그러나 성공적인 엔지니어링을 위해서는 이러한 원리를 지연시간(Latency), 신뢰성(Reliability), 에너지(Energy), 안전성(Safety) 요구사항을 충족하는 측정 가능한 계산 메커니즘으로 변환해야 한다. 생물학적 유사성만으로는 인공 신경망이 실제 환경(Real-World Environment)에서 효과적으로 동작할 수 있음을 보장하지 않는다.

생물학적 신경계에서 얻은 영감과 그 한계를 함께 이해하는 것은 신경망 엔지니어링(Neural Network Engineering)의 중요한 개념적 기반(Conceptual Foundation)을 형성한다. 생물학적 뉴런은 상호 연결된 계산(Interconnected Computation), 조정 가능한 연결(Adjustable Connection), 비선형 응답(Nonlinear Response), 적응 행동(Adaptive Behavior)에 대한 역사적 동기를 제공한다. 현대 인공 신경망은 이러한 개념을 계산 그래프(Computation Graph), 학습 가능 매개변수(Trainable Parameter), 활성화 함수(Activation Function), 최적화 알고리즘(Optimization Algorithm)을 통해 동작을 분석할 수 있는 수학적 구조(Mathematical Structure)로 변환한다.

## 01.02 Computation Graphs

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

계산 그래프(Computation Graph)는 계산 연산(Computational Operation)이 어떻게 구성되고, 연산 사이에서 정보가 어떻게 흐르는지를 설명하는 수학적 표현(Mathematical Representation)이다. 신경망(Neural Network)에서 계산 그래프는 입력 데이터(Input Data)에서 출력 예측(Output Prediction)으로 이어지는 변환을 표현하기 위한 체계적인 프레임워크(Framework)를 제공한다. 또한 수학적 연산(Mathematical Operation), 중간값(Intermediate Value), 학습 가능 매개변수(Trainable Parameter), 학습 목표(Learning Objective) 사이의 명시적인 관계를 설정한다.

계산 그래프는 일반적으로 노드(Node)와 방향성 간선(Directed Edge)으로 구성된다. 표현 방식에 따라 노드는 수학적 연산, 입력 변수(Input Variable), 매개변수(Parameter) 또는 중간 계산 결과(Intermediate Computational Result)에 대응한다. 방향성 간선은 이러한 구성 요소 사이의 의존 관계(Dependency)를 설명하고 정보가 전달되는 방식을 나타낸다. 이러한 구성은 복잡한 수학적 표현을 보다 쉽게 분석하고, 실행하며, 미분하고, 최적화할 수 있도록 한다.

단순한 수학적 표현(Mathematical Expression)은 여러 기본 연산(Elementary Operation)으로 분해하여 계산 그래프로 표현할 수 있다. 예를 들어 곱셈(Multiplication), 덧셈(Addition), 비선형 활성화(Nonlinear Activation)를 포함하는 표현은 개별 계산 단계(Computational Stage)로 분리할 수 있다. 각 단계는 이전 연산으로부터 값을 전달받고, 후속 단계에서 사용할 수 있는 중간 결과를 생성함으로써 구조화된 계산 순서(Structured Computational Sequence)를 형성한다.

일반적인 순방향 신경망(Feedforward Neural Network)에서 계산 그래프는 일반적으로 방향성 비순환 그래프(Directed Acyclic Graph, DAG)를 형성한다. 방향성 비순환 그래프는 순환 의존성(Circular Dependency)이 없는 방향성 연결(Directed Connection)을 포함한다. 이러한 특성은 계산 연산을 유효한 실행 순서(Execution Order)로 배치할 수 있도록 하며, 각 연산이 해당 계산을 수행하기 전에 필요한 모든 입력값(Input Value)을 전달받도록 보장한다.

계산 그래프를 해석할 때 계산 연산(Computational Operation)과 계산값(Computational Value)을 구분하는 것은 중요하다. 연산은 행렬 곱셈(Matrix Multiplication), 원소별 덧셈(Elementwise Addition), 합성곱(Convolution), 활성화(Activation)와 같은 수학적 변환(Mathematical Transformation)을 정의한다. 계산값은 이러한 연산에서 사용되거나 생성되는 수치적 정보(Numerical Information)를 나타낸다. 두 요소는 신경망의 수학적 구조(Mathematical Structure)와 실행을 제어하는 의존 관계를 함께 설명한다.

입력 노드(Input Node)는 학습 샘플(Training Sample), 센서 측정값(Sensor Measurement), 목표 레이블(Target Label)을 포함하여 외부에서 제공되는 정보를 나타낸다. 매개변수 노드(Parameter Node)는 가중치(Weight)와 편향(Bias)처럼 조정 가능한 수치적 값을 나타내며, 상수 노드(Constant Node)는 고정된 값을 나타낸다. 이러한 구성 요소는 유사한 수학적 연산에 참여할 수 있지만, 일반적으로 모델 최적화(Model Optimization) 과정에서 지정된 학습 가능 매개변수만 갱신된다는 점에서 서로 다른 역할을 수행한다.

신경망 계층(Neural Network Layer)은 계산 그래프 내부에서 상호 연결된 연산의 집합으로 표현할 수 있다. 예를 들어 완전 연결 계층(Fully Connected Layer)은 일반적으로 행렬 곱셈(Matrix Multiplication), 편향 덧셈(Bias Addition), 비선형 활성화(Nonlinear Activation)를 수행한다. 이러한 연산을 개별적으로 표현하면 계층의 기저 수학적 구조(Underlying Mathematical Structure)를 명확하게 파악할 수 있으며, 입력값과 매개변수가 출력에 어떠한 영향을 미치는지 분석하기 위한 기반을 제공한다.

순전파(Forward Pass)는 계산 그래프의 입력 노드에서 출력 노드(Output Node) 방향으로 계산을 수행하는 과정에 해당한다. 각 연산은 필요한 입력값이 준비된 이후에 실행된다. 중간 결과(Intermediate Result)는 최종 예측(Final Prediction)이 생성될 때까지 후속 연산으로 전달된다. 이러한 과정은 신경망 학습(Neural Network Training)과 추론(Inference) 모두에서 사용되는 기본적인 계산 메커니즘(Computational Mechanism)을 나타낸다.

순전파 과정에서 생성되는 중간값은 이후의 기울기 계산(Gradient Computation)에 필요하므로 저장될 수 있다. 이러한 값에는 계층 활성화 값(Layer Activation), 정규화 통계(Normalization Statistics), 기타 연산별 결과(Operation-Specific Result)가 포함된다. 중간 정보를 저장하면 미분(Differentiation) 과정에서 계산을 반복해야 하는 필요성이 감소하지만, 메모리 소비량(Memory Consumption)이 증가한다. 이러한 문제는 특히 심층 신경망(Deep Neural Network)과 대규모 배치 학습 작업(Large-Batch Training Workload)에서 중요하다.

손실 함수(Loss Function)는 신경망 예측의 품질을 평가하는 수학적 연산으로 계산 그래프에 포함될 수 있다. 지도학습(Supervised Learning)에서 손실 연산(Loss Operation)은 일반적으로 예측된 출력(Predicted Output)과 이에 대응하는 목표값(Target Value)을 입력받는다. 손실 연산의 결과는 정량적인 학습 목표(Quantitative Learning Objective)를 제공하며, 신경망의 학습 가능 매개변수와 최적화 과정에서 개선하고자 하는 성능 측정값(Performance Measure) 사이의 계산 의존성(Computational Dependency)을 설정한다.

역방향 계산(Backward Pass)은 계산 그래프의 의존 구조(Dependency Structure)를 활용하여 학습 가능 매개변수에 대한 손실의 도함수(Derivative)를 계산한다. 학습 목표에서 시작하여 미분 정보(Derivative Information)는 손실 생성에 관여한 연산을 통해 역방향으로 전파된다. 이러한 과정은 가능한 모든 매개변수 변화(Parameter Variation)를 개별적으로 평가하지 않고도 각각의 매개변수 변화가 최종 학습 목표에 어떠한 영향을 미치는지 신경망이 계산할 수 있도록 한다.

미적분학(Calculus)의 연쇄 법칙(Chain Rule)은 계산 그래프를 통한 미분의 수학적 기반(Mathematical Foundation)을 제공한다. 계산 결과가 여러 연속적인 변환(Successive Transformation)에 의존하는 경우, 해당 결과의 도함수는 각 변환의 국소 도함수(Local Derivative)를 결합하여 계산할 수 있다. 계산 그래프는 이러한 의존 관계를 명시적으로 구성함으로써 복잡한 도함수를 상호 연결된 기본 연산을 통해 체계적으로 계산할 수 있도록 한다.

하나의 계산값이 여러 후속 연산에 기여하는 경우, 해당 값의 전체 기울기(Total Gradient)는 관련된 모든 의존 경로(Dependency Path)에서 발생하는 기여도를 반영해야 한다. 기울기 누적(Gradient Accumulation)은 미분 과정에서 이러한 기여도를 결합한다. 이러한 원리는 분기 구조(Branching Structure), 공유 매개변수(Shared Parameter), 잔차 연결(Residual Connection), 다중 학습 목표(Multiple Learning Objective)를 포함하는 신경망에서 특히 중요하며, 이러한 구조에서는 정보가 여러 계산 경로(Computational Pathway)를 통해 전파될 수 있다.

자동 미분(Automatic Differentiation)은 기본 연산에 확립된 미분 규칙(Differentiation Rule)을 적용하여 도함수를 계산하는 계산 기법(Computational Technique)이다. 작은 입력 변화(Input Perturbation)를 통해 도함수를 추정하는 수치 미분(Numerical Differentiation)과 달리, 자동 미분은 실제 계산 구조(Computational Structure)를 활용한다. 또한 완전한 기호 표현(Symbolic Expression)을 반드시 구성하지 않고도 미분 계산을 수행한다는 점에서 기호 미분(Symbolic Differentiation)과도 차이가 있다.

순방향 자동 미분(Forward-Mode Automatic Differentiation)은 일반적인 계산값과 함께 미분 정보를 입력에서 출력 방향으로 전파한다. 역방향 자동 미분(Reverse-Mode Automatic Differentiation)은 선택된 출력에서 해당 출력의 의존 요소 방향으로 미분 정보를 역전파한다. 신경망 학습에서는 일반적으로 스칼라 손실 함수(Scalar Loss Function)가 매우 많은 학습 가능 매개변수에 의존하므로, 역방향 자동 미분이 특히 적합하다.

정적 계산 그래프(Static Computation Graph)는 수치적 실행(Numerical Execution)이 이루어지기 전에 계산 연산과 의존 관계를 정의한다. 이러한 접근 방식은 소프트웨어 프레임워크(Software Framework)가 그래프를 분석하고, 최적화 기회(Optimization Opportunity)를 식별하며, 계산 자원(Computational Resource)을 할당하고, 효율적인 실행 전략(Execution Strategy)을 준비할 수 있도록 한다. 그러나 매우 동적인 제어 흐름(Dynamic Control Flow)이나 입력 의존적 계산 구조(Input-Dependent Computational Structure)를 정적 그래프 내부에서 효과적으로 표현하기 위해서는 추가적인 메커니즘이 필요할 수 있다.

동적 계산 그래프(Dynamic Computation Graph)는 수학적 연산이 실행되는 과정에서 구성되거나 기록된다. 따라서 그래프의 구조는 조건부 의사결정(Conditional Decision), 가변 길이 시퀀스(Variable-Length Sequence), 기타 실행 시점 의존적 동작(Runtime-Dependent Behavior)을 반영할 수 있다. 이러한 접근 방식은 모델 개발(Model Development)과 디버깅(Debugging) 과정에서 유연성을 제공한다. 현대 머신러닝 프레임워크(Machine Learning Framework)는 프로그래밍 유연성(Programming Flexibility)과 계산 효율성(Computational Efficiency) 사이의 균형을 유지하기 위해 동적 실행(Dynamic Execution)을 그래프 캡처(Graph Capture) 및 컴파일(Compilation)과 결합하는 경우가 많다.

계산 그래프는 신경망 실행(Neural Network Execution)을 최적화하기 위한 기반도 제공한다. 그래프 최적화(Graph Optimization) 기법에는 연산 융합(Operation Fusion), 상수 접기(Constant Folding), 중복 계산 제거(Redundant Computation Elimination), 메모리 할당(Memory Allocation) 개선 등이 포함된다. 연산 융합은 호환 가능한 연산을 결합하여 중간 메모리 전송(Intermediate Memory Transfer)과 실행 오버헤드(Execution Overhead)를 감소시킨다. 이러한 변환은 허용 가능한 수치적 오차 범위(Numerical Tolerance) 내에서 의도된 수학적 동작을 유지하면서 계산 성능(Computational Performance)을 개선하는 것을 목표로 한다.

계산 그래프의 크기와 복잡성이 증가함에 따라 메모리 관리(Memory Management)는 더욱 중요해진다. 기울기 체크포인팅(Gradient Checkpointing)은 선택된 중간값만 저장하고 나머지 중간값은 역방향 계산 과정에서 재계산(Recomputation)함으로써 메모리 요구량(Memory Requirement)을 감소시킨다. 이러한 기법은 메모리 소비량과 계산 비용(Computational Cost) 사이의 절충 관계(Trade-Off)를 형성하며, 제한된 하드웨어 메모리 용량(Hardware Memory Capacity) 내에서 더 큰 신경망이나 학습 배치(Training Batch)를 처리할 수 있도록 한다.

분산 학습(Distributed Training)과 가속 추론(Accelerated Inference)에서 계산 그래프는 연산을 서로 다른 처리 장치(Processing Device)에 할당하는 방식을 결정하는 데 도움을 준다. 독립적인 연산(Independent Operation)은 동시에 실행될 수 있지만, 의존적인 연산(Dependent Operation)은 적절한 동기화(Synchronization)와 데이터 전송(Data Transfer)을 필요로 한다. 효과적인 그래프 분할(Graph Partitioning)과 실행 스케줄링(Execution Scheduling)은 하드웨어 활용률(Hardware Utilization)을 향상하고, 통신 오버헤드(Communication Overhead)를 감소시키며, 여러 가속기(Accelerator)에 걸쳐 확장 가능한 계산(Scalable Computation)을 지원할 수 있다.

계산 그래프를 이해하는 것은 개별 계층의 추상화(Abstraction)를 넘어 신경망의 동작을 분석하는 데 필수적이다. 계산 그래프는 수학적 연산, 데이터 흐름(Data Flow), 매개변수 의존성(Parameter Dependency), 순방향 계산(Forward Computation), 기울기 전파(Gradient Propagation) 사이의 명시적인 관계를 설정한다. 이러한 통합 표현(Unified Representation)은 역전파(Backpropagation), 자동 미분(Automatic Differentiation), 최적화 알고리즘(Optimization Algorithm), 효율적인 신경망 구현(Neural Network Implementation)을 학습하기 위한 개념적 기반(Conceptual Foundation)을 제공한다.

## 01.03 Parameters Weights and Biases

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

매개변수(Parameter)는 신경망(Neural Network)이 입력 정보를 의미 있는 출력으로 변환하는 방식을 결정하는 수치적 값이다. 매개변수는 계산 모델(Computational Model)의 조정 가능한 구성 요소를 나타내며, 지정된 학습 목표(Learning Objective)를 충족하기 위해 학습 과정에서 점진적으로 수정된다. 일반적인 신경망에서 가중치(Weight)와 편향(Bias)은 학습 가능 매개변수(Trainable Parameter)의 주요 유형을 구성하며, 학습된 계산 동작(Learned Computational Behavior)의 수학적 기반을 형성한다.

가중치(Weight)는 입력값(Input Value)이 후속 계산 연산(Computational Operation)에 미치는 영향력을 결정하는 수치적 계수(Numerical Coefficient)이다. 인공 뉴런(Artificial Neuron) 내부에서는 각각의 입력값에 대응하는 가중치를 곱한 후 계산된 결과를 결합한다. 양의 가중치(Positive Weight)와 음의 가중치(Negative Weight)는 결과적인 활성화(Activation)에 서로 다른 방식으로 기여할 수 있으며, 가중치의 크기(Magnitude)는 주변 계산 구조의 맥락에서 개별 입력의 기여 강도를 결정한다.

편향(Bias)은 입력값과 독립적으로 가중 계산(Weighted Computation)의 결과를 이동시키는 추가적인 학습 가능 수치이다. 조정 가능한 오프셋(Adjustable Offset)을 도입함으로써 편향은 모든 입력값이 0인 경우에도 인공 뉴런의 응답을 수정할 수 있도록 한다. 이러한 추가적인 유연성(Flexibility)은 신경망이 입력 좌표계(Input Coordinate System)의 원점(Origin)을 통과하는 변환으로 제한될 경우 표현하기 어려운 관계를 나타낼 수 있도록 한다.

일반적인 인공 뉴런에서 수행되는 수학적 연산(Mathematical Operation)은 입력값에 각각 대응하는 가중치를 곱하는 과정에서 시작된다. 이러한 곱셈 결과를 합산한 후 편향 항(Bias Term)을 추가하여 활성화 이전 값(Preactivation Value)을 생성한다. 이후 활성화 함수(Activation Function)는 해당 값을 뉴런의 출력으로 변환한다. 가중합(Weighted Summation), 편향 덧셈(Bias Addition), 비선형 활성화(Nonlinear Activation)의 결합은 다양한 신경망의 기본적인 계산 구조(Computational Structure)를 형성한다.

수학적 관점에서 가중치와 편향의 결합은 아핀 변환(Affine Transformation)을 정의한다. 선형 변환(Linear Transformation)은 크기 조정(Scaling), 회전(Rotation), 투영(Projection)과 같은 연산을 통해 입력 정보를 수정하는 반면, 아핀 변환은 편향 항을 통해 추가적인 평행 이동(Translation)을 허용한다. 비선형 활성화 함수(Nonlinear Activation Function)와 결합된 연속적인 아핀 변환은 다층 신경망(Multilayer Neural Network)이 점차 복잡해지는 수학적 관계를 근사할 수 있도록 한다.

완전 연결 신경망(Fully Connected Neural Network)에서 가중치는 일반적으로 행렬(Matrix)로 구성되며, 편향은 벡터(Vector)로 표현된다. 가중치 행렬(Weight Matrix)의 각 원소는 입력 특징(Input Feature)과 출력 뉴런(Output Neuron) 사이의 연결을 나타낸다. 이에 대응하는 편향 벡터(Bias Vector)는 각 출력 뉴런에 대한 독립적인 오프셋(Independent Offset)을 포함한다. 이러한 표현 방식은 효율적인 행렬 연산(Matrix Operation)과 벡터 연산(Vector Operation)을 통해 여러 뉴런의 계산을 동시에 수행할 수 있도록 한다.

가중치 행렬과 편향 벡터의 차원(Dimension)은 신경망의 아키텍처 구성(Architectural Configuration)에 따라 결정된다. 지정된 수의 입력 특징과 출력 뉴런을 가진 완전 연결 계층(Fully Connected Layer)은 모든 입력과 출력 사이의 연결마다 하나의 가중치를 필요로 하며, 편향이 활성화된 경우 각 출력 뉴런마다 하나의 편향을 필요로 한다. 따라서 인접 계층(Adjacent Layer)의 너비(Width)를 증가시키면 학습 가능 매개변수의 수와 관련 계산 요구사항(Computational Requirement)이 상당히 증가할 수 있다.

가중치와 편향은 개별적인 수치 값을 수작업으로 할당하는 방식이 아니라 학습(Training)을 통해 기능적 의미(Functional Significance)를 획득한다. 학습 과정에서 신경망은 정의된 목표를 기준으로 예측을 평가하고, 그에 따라 매개변수를 조정한다. 반복적인 매개변수 갱신(Parameter Update)은 개별 계층에서 수행되는 변환을 점진적으로 수정하며, 신경망이 의도된 계산 작업(Computational Task)을 지원하는 내부 표현(Internal Representation)을 형성할 수 있도록 한다.

매개변수 초기화(Parameter Initialization)는 학습이 시작되기 전에 신경망의 수치적 초기 조건(Numerical Initial Condition)을 설정한다. 가중치는 일반적으로 신중하게 선택된 통계적 특성(Statistical Property)을 가진 무작위 분포(Random Distribution)를 사용하여 초기화되며, 편향은 흔히 0 또는 기타 적절한 값으로 초기화된다. 효과적인 초기화는 뉴런 사이의 대칭성(Symmetry)을 깨뜨리고, 적절한 활성화 크기(Activation Magnitude)를 유지하며, 여러 계산 계층(Computational Layer)에 걸쳐 안정적인 기울기 전파(Gradient Propagation)를 지원한다.

가중치와 편향을 갱신하는 과정은 손실 함수(Loss Function)에 대해 계산된 기울기(Gradient)에 의존한다. 기울기는 현재의 계산 조건(Computational Condition)에서 매개변수의 작은 변화가 학습 목표에 어떠한 영향을 미치는지를 나타낸다. 최적화 알고리즘(Optimization Algorithm)은 이러한 정보를 활용하여 매개변수 갱신의 방향(Direction)과 크기(Magnitude)를 결정하고, 반복적인 학습 과정(Training Iteration)을 통해 신경망의 성능이 개선되도록 점진적으로 수정한다.

학습률(Learning Rate)은 최적화(Optimization) 과정에서 매개변수가 얼마나 빠르게 변화하는지를 제어하는 데 중요한 역할을 한다. 지나치게 큰 갱신은 불안정한 학습(Unstable Learning)을 유발하거나 수렴(Convergence)을 방해할 수 있으며, 지나치게 작은 갱신은 비효율적인 학습을 초래할 수 있다. 확률적 경사하강법(Stochastic Gradient Descent, SGD), 모멘텀 기반 방법(Momentum-Based Method), 아담(Adam)과 같은 최적화 알고리즘은 다양한 계산 조건에서 효과적인 매개변수 갱신을 결정하기 위해 서로 다른 메커니즘을 적용한다.

학습 가능 매개변수의 수는 신경망의 크기(Model Size)와 잠재적인 표현 용량(Representational Capacity)을 측정하는 기본적인 지표를 제공한다. 더 많은 매개변수를 포함하는 신경망은 일반적으로 더욱 광범위한 수학적 관계를 표현할 수 있지만, 매개변수 개수(Parameter Count)만으로 학습 효과성(Learning Effectiveness)이 결정되는 것은 아니다. 아키텍처 구성(Architectural Organization), 학습 데이터 품질(Training Data Quality), 최적화 안정성(Optimization Stability), 계산 제약조건(Computational Constraint) 역시 사용 가능한 매개변수가 얼마나 효과적으로 활용되는지에 영향을 미친다.

매개변수 공유(Parameter Sharing)는 모든 연결에 독립적인 매개변수를 유지하는 대신 여러 계산 연산에서 동일한 학습 가능 값을 재사용할 수 있도록 한다. 합성곱 신경망(Convolutional Neural Network, CNN)은 서로 다른 공간적 위치(Spatial Location)에 공유된 커널 가중치(Shared Kernel Weight)를 적용하며, 순환 신경망(Recurrent Neural Network, RNN)은 순차적인 처리 단계(Sequential Processing Step)에 걸쳐 매개변수를 재사용한다. 매개변수 공유는 모델 크기를 감소시키고, 학습 효율성(Learning Efficiency)과 일반화(Generalization)를 개선할 수 있는 구조적 가정(Structural Assumption)을 도입한다.

신경망 내부의 모든 수치적 값이 반드시 학습 가능 매개변수에 해당하는 것은 아니다. 일부 값은 고정 상수(Fixed Constant)이며, 다른 값은 중간 활성화 값(Intermediate Activation), 누적 통계량(Accumulated Statistics) 또는 외부에서 선택된 하이퍼파라미터(Hyperparameter)를 나타낸다. 예를 들어 학습률은 매개변수 갱신을 제어하지만, 일반적으로 표준 역전파(Standard Backpropagation)를 통해 학습되지는 않는다. 이러한 유형을 구분하는 것은 모델 구성(Model Configuration), 계산 동작(Computational Behavior), 최적화 과정을 이해하는 데 필수적이다.

정규화 기법(Regularization Technique)은 학습 과정에서 가중치와 기타 학습 가능 매개변수가 형성되는 방식에 영향을 미친다. L1 정규화(L1 Regularization)는 매개변수 희소성(Parameter Sparsity)을 유도하며, L2 정규화(L2 Regularization)는 추가적인 손실 항(Loss Term)을 통해 큰 매개변수 값에 페널티(Penalty)를 부과한다. 가중치 감쇠(Weight Decay)는 최적화 과정에서 매개변수의 증가를 제어하는 또 다른 메커니즘을 제공한다. 이러한 기법은 적절하게 구성될 경우 과도한 모델 복잡성(Model Complexity)을 제한하고 일반화 성능(Generalization Performance)을 개선하는 데 도움을 줄 수 있다.

매개변수 동결(Parameter Freezing)은 특정 학습 절차(Training Procedure)에서 선택된 학습 가능 매개변수가 변경되지 않도록 하는 기법이다. 이러한 기법은 이전에 학습된 표현(Learned Representation)을 유지하면서 선택된 계층을 새로운 작업에 적응시키는 전이학습(Transfer Learning)에서 빈번하게 활용된다. 매개변수 동결은 학습 요구사항(Training Requirement)을 감소시키고, 유용한 특징(Useful Feature)을 보존하며, 사용 가능한 학습 데이터 또는 계산 자원(Computational Resource)이 제한된 경우 불필요한 수정을 줄일 수 있다.

가중치와 편향을 표현하는 데 사용되는 수치 정밀도(Numerical Precision)는 메모리 소비량(Memory Consumption), 계산 효율성(Computational Efficiency), 수치적 동작(Numerical Behavior)에 직접적인 영향을 미친다. 신경망은 학습 및 배포 요구사항(Deployment Requirement)에 따라 32비트 부동소수점(32-Bit Floating-Point), 16비트 부동소수점(16-Bit Floating-Point) 또는 더 낮은 정밀도의 수치 형식(Lower-Precision Numerical Format)을 사용할 수 있다. 양자화(Quantization)는 추론 효율성(Inference Efficiency)을 개선하기 위해 매개변수의 정밀도를 더욱 낮추지만, 예측 품질(Prediction Quality)에 미치는 영향은 신중하게 평가해야 한다.

실제 신경망 배포(Neural Network Deployment) 과정에서 학습된 매개변수(Trained Parameter)는 일반적으로 관련 아키텍처 정보(Architectural Information)와 함께 모델 체크포인트(Model Checkpoint)에 저장된다. 학습 체크포인트(Training Checkpoint)는 최적화 상태(Optimizer State), 학습률 스케줄(Learning Rate Schedule), 최적화를 재개하는 데 필요한 기타 정보를 추가로 포함할 수 있다. 신뢰할 수 있는 매개변수 직렬화(Parameter Serialization)와 버전 관리(Version Management)는 실험 결과를 재현하고, 서로 다른 환경 사이에서 모델을 이전하며, 일관된 배포 동작(Deployment Behavior)을 유지하는 데 필수적이다.

가중치와 편향을 이해하기 위해서는 학습된 지능(Learned Intelligence)이 고립된 개별 매개변수 값이 아니라 매개변수 사이의 집합적 상호작용(Collective Interaction)에서 형성된다는 점을 인식해야 한다. 개별 매개변수는 일반적으로 주변 연산, 활성화 함수, 신경망 아키텍처(Neural Network Architecture)와의 관계를 통해 의미를 획득한다. 이러한 조정 가능한 수치적 구성 요소는 함께 신경망 계층(Neural Network Layer), 순방향 계산(Forward Computation), 손실 함수(Loss Function), 역전파(Backpropagation), 최적화(Optimization)를 학습하기 위한 핵심적인 기반을 형성한다.

## 01.04 Layers Inputs and Outputs

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

신경망 계층(Neural Network Layer)은 입력 정보를 수신하고, 정의된 수학적 변환(Mathematical Transformation)을 적용하여 출력 표현(Output Representation)을 생성하는 계산 구성 요소(Computational Component)이다. 계층은 신경망 연산을 구성하고 연속적인 계산 단계(Computational Stage) 사이의 관계를 설정하기 위한 모듈형 구조(Modular Structure)를 제공한다. 여러 계층을 연결함으로써 신경망은 원시 입력 데이터(Raw Input Data)를 예측(Prediction), 분류(Classification), 의사결정(Decision-Making)에 적합한 표현으로 점진적으로 변환할 수 있다.

일반적인 순방향 신경망(Feedforward Neural Network)의 구성은 입력층(Input Layer), 하나 이상의 은닉층(Hidden Layer), 출력층(Output Layer)으로 이루어진다. 각 계층은 전체 계산 아키텍처(Computational Architecture) 내에서 고유한 역할을 수행한다. 입력층은 외부 데이터(External Data)와의 인터페이스(Interface)를 설정하고, 은닉층은 유용한 정보를 추출하고 변환하며, 출력층은 학습된 표현(Learned Representation)을 대상 응용 분야(Target Application)에 적합한 결과로 변환한다.

입력층(Input Layer)은 신경망에 입력되는 정보의 예상 구조(Structure)와 차원성(Dimensionality)을 정의한다. 응용 분야에 따라 입력 데이터는 수치 벡터(Numerical Vector), 다차원 이미지 배열(Multidimensional Image Array), 순차적 관측값(Sequential Observation), 구조화된 센서 측정값(Structured Sensor Measurement)으로 구성될 수 있다. 입력층의 주요 기능은 외부 정보가 표현되고 후속 계산 연산(Computational Operation)에 제공되는 방식을 설정하는 것이므로, 입력층 자체가 반드시 학습 가능 매개변수(Trainable Parameter)를 포함하는 것은 아니다.

입력 특징(Input Feature)은 처리되는 정보의 개별적인 측정 가능 특성 또는 파생 특성(Derived Characteristic)을 나타낸다. 표 형식 데이터셋(Tabular Dataset)에서 특징은 수치적 측정값(Numerical Measurement) 또는 인코딩된 범주형 변수(Encoded Categorical Variable)에 대응할 수 있다. 컴퓨터 비전(Computer Vision)에서 입력 특징은 초기 단계에서 공간 차원(Spatial Dimension)과 색상 채널(Color Channel)에 따라 구성된 픽셀 값(Pixel Value)으로 이루어진다. 자연어 처리(Natural Language Processing)에서는 일반적으로 이산 토큰(Discrete Token)을 수치적 임베딩(Numerical Embedding)으로 변환한 후 후속 신경망 계층에서 처리한다.

입력 텐서(Input Tensor)의 형태(Shape)는 수치적 정보가 여러 차원에 걸쳐 어떻게 구성되는지를 설명한다. 단순한 특징 벡터(Feature Vector)는 하나의 특징 차원(Feature Dimension)을 포함할 수 있으며, 이미지 텐서(Image Tensor)는 일반적으로 높이(Height), 너비(Width), 채널(Channel) 차원을 포함한다. 순차적 입력(Sequential Input)은 추가적으로 시간 차원(Temporal Dimension) 또는 시퀀스 차원(Sequence Dimension)을 포함할 수 있다. 각 신경망 계층은 자체적인 수학적 연산과 호환되는 형식으로 정보를 수신해야 하므로, 텐서 형태(Tensor Shape)를 정확하게 해석하는 것은 필수적이다.

배치 처리(Batch Processing)는 신경망 내부에서 여러 입력 샘플(Input Sample)을 동시에 평가할 수 있도록 한다. 일반적으로 입력 텐서에는 단일 계산 단계에서 처리되는 독립적인 샘플을 구분하기 위해 배치 차원(Batch Dimension)이 추가된다. 이러한 구성은 병렬 하드웨어(Parallel Hardware)에서 계산 효율성(Computational Efficiency)을 향상하고, 학습 과정에서 기울기 추정(Gradient Estimation)을 지원한다. 그러나 배치 크기(Batch Size)의 증가는 메모리 요구사항(Memory Requirement), 최적화 동작(Optimization Behavior), 전체적인 학습 성능(Training Performance)에도 영향을 미친다.

은닉층(Hidden Layer)은 신경망의 입력 인터페이스(Input Interface)와 출력 인터페이스(Output Interface) 사이에 위치하는 계산 단계이다. 은닉층의 주요 목적은 입력 정보를 학습 목표(Learning Objective)를 지원하는 중간 표현(Intermediate Representation)으로 변환하는 것이다. 각 은닉층은 이전 연산으로부터 정보를 전달받고, 가중 계산(Weighted Computation), 비선형 활성화(Nonlinear Activation), 정규화(Normalization) 또는 기타 아키텍처별 처리 메커니즘(Architecture-Specific Processing Mechanism)을 포함할 수 있는 수학적 변환을 적용한다.

완전 연결 계층(Fully Connected Layer)은 신경망 계층의 가장 기본적인 유형 중 하나이다. 모든 출력 뉴런(Output Neuron)은 이에 대응하는 학습 가능 가중치(Trainable Weight)의 집합을 통해 모든 입력 특징으로부터 정보를 전달받는다. 완전 연결 계층은 일반적으로 행렬 곱셈(Matrix Multiplication)과 편향 덧셈(Bias Addition)을 수행하며, 필요에 따라 활성화 함수(Activation Function)가 후속 연산으로 적용된다. 완전 연결 계층은 특징 변환(Feature Transformation), 차원 조정(Dimensionality Adjustment), 분류, 회귀(Regression), 다른 계층에서 추출된 정보의 통합(Information Integration)에 광범위하게 사용된다.

활성화 함수(Activation Function)는 계산 아키텍처에 비선형 동작(Nonlinear Behavior)을 도입하기 때문에 은닉층과 빈번하게 결합된다. 비선형 변환(Nonlinear Transformation)이 없다면 일반적인 아핀 계층(Affine Layer)의 연속적인 구성은 수학적으로 단일 아핀 변환(Affine Transformation)과 동일하게 유지된다. 비선형 활성화는 연속적인 계층이 더욱 풍부한 표현(Expressive Representation)을 구성하고, 복잡한 관계를 포착하며, 선형 연산(Linear Operation)만으로는 적절하게 모델링할 수 없는 함수를 근사할 수 있도록 한다.

신경망 계층의 너비(Width)는 해당 계층의 출력 표현과 관련된 뉴런(Neuron), 채널(Channel) 또는 특징 차원(Feature Dimension)의 수를 나타낸다. 더 넓은 계층은 일반적으로 추가적인 표현 용량(Representational Capacity)을 제공하지만, 매개변수 개수(Parameter Count), 계산 비용(Computational Cost), 메모리 소비량(Memory Consumption)을 증가시킬 수 있다. 적절한 계층 너비는 대상 문제의 복잡성(Complexity), 입력 데이터의 특성, 아키텍처 설계(Architectural Design), 사용 가능한 계산 자원(Computational Resource)에 따라 결정된다.

신경망의 깊이(Depth)는 아키텍처 내부에 존재하는 연속적인 계산 계층(Computational Layer) 또는 계산 단계의 수를 나타낸다. 깊이를 증가시키면 정보가 여러 변환을 거칠 수 있으며, 계층적 표현(Hierarchical Representation)의 형성을 지원할 수 있다. 그러나 더욱 깊은 신경망은 기울기 전파(Gradient Propagation), 최적화 안정성(Optimization Stability), 계산 지연시간(Computational Latency), 메모리 관리(Memory Management)와 관련된 문제를 발생시킬 수 있으므로, 적절한 아키텍처 및 학습 전략(Training Strategy)이 필요하다.

서로 다른 유형의 계층은 입력 정보의 특정 특성을 활용하도록 설계된다. 합성곱 계층(Convolutional Layer)은 국소적인 공간 관계(Local Spatial Relationship)를 처리하고, 순환 계층(Recurrent Layer)은 순차적 의존성(Sequential Dependency)을 반영하며, 어텐션 계층(Attention Layer)은 표현을 구성하는 서로 다른 요소 사이의 관계를 평가한다. 이러한 특수화된 계산 구조(Specialized Computational Structure)는 학습 효율성(Learning Efficiency)을 향상하고 특정 응용 분야(Application Domain)에 더욱 적합한 표현을 제공할 수 있는 아키텍처 가정(Architectural Assumption)을 도입한다.

은닉층에서 생성되는 중간 표현은 일반적으로 활성화 값(Activation) 또는 특징 표현(Feature Representation)이라고 한다. 이러한 수치적 값은 입력 데이터, 학습 가능 매개변수, 이전 계층에서 적용된 수학적 연산에 따라 결정된다. 개별 특징을 항상 직접적으로 해석할 수 있는 것은 아니지만, 중간 표현은 후속 계산 단계를 지원하는 유용한 패턴(Useful Pattern), 문맥적 관계(Contextual Relationship), 작업 관련 특성(Task-Relevant Characteristic)을 인코딩(Encoding)할 수 있다.

신경망 계층 사이의 정보 흐름(Information Flow)이 반드시 엄격한 순차적 구조(Sequential Structure)를 따르는 것은 아니다. 현대 신경망 아키텍처는 분기 경로(Branching Pathway), 잔차 연결(Residual Connection), 특징 연결(Feature Concatenation), 병렬 계산 모듈(Parallel Computational Module)을 빈번하게 포함한다. 이러한 연결은 서로 다른 처리 단계에서 생성된 정보를 결합하고, 유용한 표현을 보존하며, 기울기 전파를 개선할 수 있도록 한다. 결과적으로 이러한 아키텍처는 상호 연결된 계산 그래프(Interconnected Computation Graph)로 설명하는 것이 더욱 정확하다.

출력층(Output Layer)은 최종 내부 표현(Final Internal Representation)이 대상 작업(Target Task)에 적합한 결과로 변환되는 방식을 정의한다. 출력층의 차원성, 수학적 변환, 활성화 함수는 요구되는 출력 형식(Output Format)에 따라 선택되어야 한다. 내부 계산의 유용성(Computational Usefulness)을 중심으로 표현이 최적화되는 은닉층과 달리, 출력층은 학습된 특징(Learned Feature)과 외부에서 의미 있게 활용할 수 있는 예측(Externally Meaningful Prediction) 사이의 직접적인 관계를 설정한다.

분류 문제(Classification Problem)에서 출력층은 일반적으로 로짓(Logit)이라고 불리는 수치적 점수를 생성하며, 각 점수는 대상 범주(Target Category)에 대응한다. 소프트맥스 함수(Softmax Function)는 이러한 점수를 상호 배타적인 클래스(Mutually Exclusive Class)에 대한 정규화된 확률 분포(Normalized Probability Distribution)로 변환할 수 있다. 시그모이드 함수(Sigmoid Function)는 이진 분류(Binary Classification) 또는 독립적인 다중 레이블 예측(Multilabel Prediction)에 빈번하게 사용된다. 적절한 출력 표현은 대상 범주와 예측 목표(Prediction Objective)가 정의되는 방식에 따라 결정된다.

회귀 문제(Regression Problem)에서 출력층은 거리(Distance), 온도(Temperature), 속도(Velocity), 추정 중량(Estimated Weight)과 같은 물리량을 나타내는 연속적인 수치적 값을 생성한다. 제한되지 않은 수치 예측(Unrestricted Numerical Prediction)이 필요한 경우 회귀 출력(Regression Output)은 항등 활성화 함수(Identity Activation Function)를 사용할 수 있으며, 제한된 범위의 값을 예측해야 하는 경우에는 범위가 제한된 활성화 함수(Bounded Activation Function)가 적합할 수 있다. 출력 차원성(Output Dimensionality)은 신경망이 단일 수치값을 예측하는지 또는 여러 관련 변수를 동시에 예측하는지에 따라 결정된다.

더욱 발전된 신경망 응용 분야에서는 단순한 분류 점수(Classification Score)나 수치 벡터가 아닌 구조화된 출력(Structured Output)이 필요하다. 의미론적 분할 모델(Semantic Segmentation Model)은 공간적 예측 맵(Spatial Prediction Map)을 생성하고, 객체 검출 모델(Object Detection Model)은 경계 상자(Bounding Box)와 범주 점수(Category Score)를 생성하며, 시퀀스 생성 모델(Sequence Generation Model)은 순서가 지정된 토큰의 집합을 생성한다. 로봇 시스템(Robotic System)은 궤적(Trajectory), 제어 명령(Control Command), 행동 분포(Action Distribution)를 생성할 수 있으므로, 대상 시스템의 운용 특성(Operational Characteristic)을 반영하는 출력 구조가 필요하다.

출력 표현과 손실 함수(Loss Function) 사이의 관계는 신경망 학습의 기본적인 요소이다. 손실 함수는 예측된 출력(Predicted Output)이 지정된 학습 목표를 얼마나 효과적으로 충족하는지를 평가한다. 따라서 출력층은 선택된 손실 함수의 수학적 가정(Mathematical Assumption)과 호환되는 값을 생성해야 한다. 출력 활성화(Output Activation), 목표값 인코딩(Target Encoding), 손실 계산(Loss Computation)을 부적절하게 결합하면 불안정한 학습(Unstable Training)이나 실제 성능을 잘못 나타내는 성능 측정값(Performance Measurement)이 발생할 수 있다.

계층(Layer), 입력(Input), 출력(Output)을 이해하는 것은 신경망 아키텍처를 상호 연결된 계산 변환(Computational Transformation)의 시퀀스(Sequence) 또는 그래프(Graph)로 분석하기 위한 기반을 형성한다. 입력 인터페이스는 외부 정보가 모델에 입력되는 방식을 결정하고, 은닉층은 유용한 내부 표현(Internal Representation)을 구성하며, 출력 인터페이스는 작업별 예측(Task-Specific Prediction)을 생성한다. 이러한 구성 요소는 함께 순방향 계산(Forward Computation), 손실 평가(Loss Evaluation), 기울기 전파(Gradient Propagation), 실용적인 신경망 엔지니어링(Neural Network Engineering)을 이해하기 위한 구조적 기반(Structural Foundation)을 제공한다.

## 01.05 Forward Pass [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

순전파(Forward Pass)는 신경망(Neural Network)이 입력 데이터를 출력 예측(Output Prediction)으로 변환하는 계산 과정(Computational Process)이다. 이 과정에서 정보는 신경망의 아키텍처(Architecture)에 따라 상호 연결된 계층과 수학적 연산을 통해 전파된다. 순전파는 입력 표현(Input Representation), 학습 가능 매개변수(Trainable Parameter), 중간 활성화 값(Intermediate Activation), 최종 출력(Final Output) 사이의 관계를 설정하며, 학습(Training)과 추론(Inference) 모두의 계산적 기반(Computational Foundation)을 형성한다.

순전파는 입력 데이터(Input Data)가 적절한 수치적 형식(Numerical Format)으로 신경망에 제공될 때 시작된다. 응용 분야에 따라 이러한 정보는 특징 벡터(Feature Vector), 이미지 텐서(Image Tensor), 토큰 임베딩(Token Embedding), 순차적 센서 측정값(Sequential Sensor Measurement)으로 구성될 수 있다. 호환되지 않는 텐서 형태(Tensor Shape)나 부적절한 데이터 형식(Data Format)은 후속 연산이 올바르게 실행되는 것을 방해할 수 있으므로, 입력 표현은 신경망의 차원적 요구사항(Dimensional Requirement)과 수치적 요구사항(Numerical Requirement)을 충족해야 한다.

일반적인 인공 뉴런(Artificial Neuron) 내부에서 순방향 계산(Forward Computation)은 입력값에 각각 대응하는 가중치(Weight)를 곱하고, 계산된 곱셈 결과를 합산한 후 편향 항(Bias Term)을 추가하는 과정으로 이루어진다. 이러한 연산은 입력 정보의 아핀 변환(Affine Transformation)을 나타내는 활성화 이전 값(Preactivation Value)을 생성한다. 이후 활성화 함수(Activation Function)를 적용하여 뉴런의 출력을 생성하며, 선택된 활성화 함수가 비선형인 경우 비선형 동작(Nonlinear Behavior)이 도입된다.

완전 연결 계층(Fully Connected Layer)에서 순전파는 일반적으로 개별 뉴런의 계산이 아닌 행렬 곱셈(Matrix Multiplication)과 벡터 덧셈(Vector Addition)을 통해 구현된다. 입력 샘플(Input Sample)은 텐서(Tensor)로 구성되며, 학습 가능 가중치(Trainable Weight)는 행렬(Matrix)로 표현된다. 편향 벡터(Bias Vector)는 호환 가능한 브로드캐스팅 연산(Broadcasting Operation)을 통해 계산 결과에 추가된다. 이러한 수학적 구성은 여러 뉴런과 입력 샘플에 걸쳐 효율적인 병렬 계산(Parallel Computation)을 가능하게 한다.

활성화 함수(Activation Function)는 순전파 과정에서 정보가 신경망을 통해 전파되는 방식을 결정하는 데 핵심적인 역할을 한다. 정류 선형 유닛(Rectified Linear Unit, ReLU), 시그모이드(Sigmoid), 쌍곡 탄젠트(Hyperbolic Tangent, Tanh), 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU)과 같은 함수는 서로 다른 수학적 특성(Mathematical Property)에 따라 활성화 이전 값을 변환한다. 활성화 함수의 선택은 활성화 분포(Activation Distribution), 표현 용량(Representational Capacity), 수치 안정성(Numerical Stability), 후속 계산 계층(Computational Layer)의 동작에 영향을 미친다.

신경망이 여러 은닉층(Hidden Layer)을 포함하는 경우, 한 계층의 출력은 후속 계층의 입력이 된다. 각 계산 단계(Computational Stage)는 자체적인 변환을 적용하여 정보가 대상 학습 목표(Learning Objective)를 지원하는 표현으로 점진적으로 재구성되도록 한다. 적절한 아키텍처에서는 초기 계층(Early Layer)이 비교적 단순한 특성을 포착할 수 있으며, 더욱 깊은 계층(Deeper Layer)은 이러한 특성을 결합하여 점차 추상적이고 작업과 관련된 표현(Task-Relevant Representation)을 형성한다.

순전파는 연산 사이의 의존 관계(Dependency)를 준수하는 순서에 따라 계산 그래프(Computation Graph)를 평가하는 과정으로 이해할 수 있다. 입력 노드(Input Node)는 초기 수치적 값을 제공하고, 매개변수 노드(Parameter Node)는 학습 가능한 값을 제공하며, 연산 노드(Operation Node)는 수학적 변환을 수행한다. 중간 결과(Intermediate Result)는 필요한 출력이 생성될 때까지 방향성 연결(Directed Connection)을 따라 전파되며, 복잡한 신경망 아키텍처를 실행하기 위한 체계적인 프레임워크(Framework)를 제공한다.

현대 신경망은 단순한 순차적 계층 구성(Sequential Layer Arrangement)을 넘어서는 계산 구조(Computational Structure)를 빈번하게 포함한다. 잔차 연결(Residual Connection)은 정보가 선택된 변환을 우회할 수 있도록 하며, 분기 경로(Branching Pathway)는 병렬 처리(Parallel Processing)를 가능하게 하고, 특징 연결(Feature Concatenation)은 서로 다른 계산 단계에서 생성된 표현을 결합한다. 순전파 과정에서 이러한 구조는 정보가 계산 그래프 전체에 걸쳐 어떻게 분배되고, 결합되며, 전달되는지를 결정한다.

서로 다른 신경망 아키텍처는 각각의 특수화된 수학적 구조(Specialized Mathematical Structure)에 따라 순방향 계산을 구현한다. 합성곱 신경망(Convolutional Neural Network, CNN)은 공간 영역(Spatial Region)에 걸쳐 필터(Filter)를 적용하고, 순환 신경망(Recurrent Neural Network, RNN)은 순차적 관측값에 따라 내부 상태(Internal State)를 갱신하며, 트랜스포머(Transformer)는 입력 요소 사이의 어텐션 기반 관계(Attention-Based Relationship)를 계산한다. 이러한 차이에도 불구하고 모든 아키텍처는 상호 연결된 계산 연산을 통해 입력 정보를 출력으로 변환한다는 기본 원리를 공유한다.

배치 처리(Batch Processing)는 순전파가 단일 실행 단계(Execution Step)에서 여러 입력 샘플을 평가할 수 있도록 한다. 각 샘플을 별도의 함수 호출(Function Call)을 통해 독립적으로 처리하는 대신, 신경망 프레임워크(Neural Network Framework)는 샘플을 배치 차원(Batch Dimension)이 포함된 다차원 텐서(Multidimensional Tensor)로 구성한다. 이러한 접근 방식은 하드웨어 활용률(Hardware Utilization)과 계산 처리량(Computational Throughput)을 향상하지만, 더 큰 배치는 메모리 소비량(Memory Consumption)을 증가시키고 지연시간에 민감한 응용 분야(Latency-Sensitive Application)에 영향을 미칠 수 있다.

텐서 형태 관리(Tensor Shape Management)는 순방향 계산 전체에서 중요한 요구사항이다. 각 계층은 특정 차원적 특성(Dimensional Characteristic)을 가진 입력을 요구하며, 자체적인 수학적 구성에 따라 출력을 생성한다. 형태 변경(Reshaping), 전치(Transposition), 평탄화(Flattening), 브로드캐스팅(Broadcasting)과 같은 연산은 표현이 서로 다른 계산 단계 사이에서 이동할 수 있도록 한다. 잘못된 차원적 가정(Dimensional Assumption)은 실행 오류(Execution Error) 또는 의도하지 않은 수학적 동작(Mathematical Behavior)을 초래할 수 있다.

정규화 연산(Normalization Operation)은 중간 표현(Intermediate Representation)의 통계적 특성(Statistical Property)을 조절하기 위해 순전파 과정에 포함될 수 있다. 배치 정규화(Batch Normalization), 계층 정규화(Layer Normalization), 기타 관련 기법은 지정된 정규화 규칙(Normalization Rule)에 따라 활성화 값을 변환한다. 이러한 연산은 수치 안정성을 향상하고 최적화 동작(Optimization Behavior)에 영향을 미칠 수 있지만, 계산 특성은 선택된 정규화 방법과 모델이 학습 모드(Training Mode) 또는 평가 모드(Evaluation Mode)에서 동작하는지에 따라 달라진다.

일부 신경망 구성 요소는 학습과 추론 과정에서 서로 다르게 동작한다. 드롭아웃(Dropout)은 규제(Regularization)를 지원하기 위해 학습 과정에서 선택된 활성화 값을 무작위로 비활성화하지만, 일반적인 추론 과정에서는 이러한 확률적 연산(Stochastic Operation)이 비활성화된다. 배치 정규화는 일반적으로 학습 과정에서 현재 배치 통계량(Batch Statistics)을 사용하고, 평가 과정에서는 누적된 이동 통계량(Running Statistics)을 사용한다. 따라서 신뢰할 수 있고 일관된 순방향 계산을 수행하기 위해서는 모델의 동작 모드(Operating Mode)를 올바르게 설정하는 것이 필수적이다.

학습 과정에서 순전파는 예측값(Prediction)을 생성하며, 이후 이러한 예측값은 손실 함수(Loss Function)를 사용하여 평가된다. 손실(Loss)은 예측된 결과와 지정된 학습 목표 사이의 차이를 측정한다. 순방향 계산 자체는 일반적으로 학습 가능 매개변수를 갱신하지 않지만, 이후 학습 단계에서 수행되는 기울기 계산(Gradient Computation), 역전파(Backpropagation), 최적화(Optimization)에 필요한 수치적 관계(Numerical Relationship)를 설정한다.

순전파 과정에서 생성되는 중간 활성화 값은 역전파 과정에서 도함수(Derivative)를 계산하는 데 필요하므로 빈번하게 저장된다. 이러한 값을 저장하면 불필요한 재계산(Recomputation)을 방지할 수 있지만, 특히 심층 신경망(Deep Neural Network)과 대규모 학습 배치(Large Training Batch)에서 메모리 요구사항이 증가한다. 추론 과정에서는 일반적으로 기울기 추적(Gradient Tracking)을 비활성화할 수 있으므로, 메모리 소비량을 감소시키고 계산 자원(Computational Resource)을 더욱 효율적으로 활용할 수 있다.

순전파의 출력은 최종 계산 계층(Final Computational Layer)의 구성과 대상 응용 분야의 요구사항에 따라 달라진다. 분류 신경망(Classification Network)은 로짓(Logit) 또는 확률 분포(Probability Distribution)를 생성할 수 있으며, 회귀 신경망(Regression Network)은 연속적인 수치 예측(Continuous Numerical Prediction)을 생성하고, 구조화된 예측 모델(Structured Prediction Model)은 공간 맵(Spatial Map) 또는 순차적 출력(Sequential Output)을 생성한다. 이러한 결과를 적절하게 해석하기 위해서는 출력 표현의 수학적 의미(Mathematical Meaning)와 차원적 구성(Dimensional Organization)을 이해해야 한다.

수치 안정성(Numerical Stability)은 순방향 계산 과정에서 중요한 엔지니어링 고려사항(Engineering Consideration)이다. 지나치게 크거나 작은 수치적 값은 특히 저정밀도 연산(Lower-Precision Arithmetic)을 사용할 때 오버플로(Overflow), 언더플로(Underflow), 정밀도 저하(Reduced Precision)를 발생시킬 수 있다. 적절한 매개변수 초기화(Parameter Initialization), 입력 정규화(Input Normalization), 안정적인 수학적 구현(Stable Mathematical Implementation), 적합한 활성화 함수는 연속적인 계층에 걸쳐 신뢰할 수 있는 계산 동작을 유지하고 수치적 오류(Numerical Error)가 신경망 전체로 전파되는 것을 방지하는 데 도움을 준다.

딥러닝 프레임워크(Deep Learning Framework)는 텐서가 계산 연산 사이에서 이동하는 방식을 지정하는 프로그래밍 가능한 모델 정의(Programmable Model Definition)를 통해 순방향 계산을 구현한다. 파이토치(PyTorch)에서는 일반적으로 \`forward\` 메서드(Method)가 이러한 동작을 정의하며, 텐서플로(TensorFlow)와 케라스(Keras)는 모델 및 계층 호출(Model and Layer Call)을 통해 유사한 메커니즘을 제공한다. 이러한 인터페이스는 개발자가 재사용 가능한 계산 모듈(Reusable Computational Module)을 구성하고, 중간 표현을 검사하며, 순방향 실행(Forward Execution)을 자동 미분(Automatic Differentiation)과 통합할 수 있도록 한다.

순전파 디버깅(Forward Pass Debugging)은 서로 다른 계산 단계에서 텐서 형태, 수치 범위(Numerical Range), 활성화 분포, 출력 일관성(Output Consistency)을 검사하는 과정을 포함한다. 예상하지 못한 값은 잘못된 전처리(Preprocessing), 호환되지 않는 차원, 불안정한 매개변수 또는 부적절한 아키텍처 구성(Architectural Configuration)을 나타낼 수 있다. 중간 결과에 대한 체계적인 검사(Systematic Inspection)는 계산 문제가 기울기 계산, 최적화 또는 실제 추론 성능(Inference Performance)에 영향을 미치기 전에 해당 문제를 분리하고 식별하는 데 도움을 준다.

순전파를 이해하는 것은 신경망의 수학적 기반(Mathematical Foundation)과 실제 구현(Practical Implementation)을 연결하는 데 필수적이다. 순전파는 입력 표현, 가중치, 편향, 활성화 함수, 상호 연결된 계층이 집합적으로 의미 있는 예측을 생성하는 방식을 보여준다. 손실 평가(Loss Evaluation) 및 역방향 계산(Backward Computation)과 함께 순전파는 신경망이 데이터로부터 학습하고 실제 응용 분야(Real-World Application)에서 계산 작업을 수행할 수 있도록 하는 기본적인 실행 주기(Execution Cycle)를 형성한다.

## 01.06 Loss Functions Overview [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

손실 함수(Loss Function)는 신경망(Neural Network)이 지정된 학습 목표(Learning Objective)를 얼마나 효과적으로 충족하는지를 정량화하는 수학적 함수(Mathematical Function)이다. 손실 함수는 예측된 출력(Predicted Output)과 원하는 결과 사이의 관계를 평가하여 모델 최적화(Model Optimization)를 유도하는 수치적 측정값을 생성한다. 예측 오차(Prediction Error) 또는 기타 학습 요구사항(Learning Requirement)을 측정 가능한 수치로 변환함으로써 손실 함수는 순방향 계산(Forward Computation)과 매개변수 조정(Parameter Adjustment) 사이의 연결을 설정한다.

손실 함수의 기본적인 목적은 학습 과정에서 계산 동작(Computational Behavior)을 평가하기 위한 객관적인 기준(Objective Criterion)을 제공하는 것이다. 신경망은 순전파(Forward Pass)를 통해 예측을 생성하지만, 이러한 예측 자체만으로는 모델이 성공적으로 동작했는지를 판단할 수 없다. 손실 함수는 대상 응용 분야(Target Application)의 수학적 요구사항(Mathematical Requirement)에 따라 바람직하지 않은 예측에 수치적 페널티(Numerical Penalty)를 부과함으로써 이러한 정보를 제공한다.

지도학습(Supervised Learning)에서 손실 함수는 일반적으로 예측된 출력과 레이블이 지정된 학습 데이터(Labeled Training Data)에서 제공되는 실제 정답값(Ground-Truth Value)을 비교한다. 이러한 값 사이의 차이(Discrepancy)는 각 예측과 관련된 손실(Loss)을 결정한다. 일반적으로 더 작은 손실값(Loss Value)은 지정된 목표와 더욱 높은 일치도를 나타내지만, 손실의 수치적 크기(Numerical Magnitude)는 항상 해당 손실의 수학적 정의(Mathematical Definition)와 응용 분야의 맥락(Application Context)에 따라 해석되어야 한다.

신경망 학습을 분석할 때 손실 함수(Loss Function)와 목적 함수(Objective Function)를 구분하는 것은 유용하다. 손실 함수는 일반적으로 개별 샘플(Sample) 또는 배치(Batch)에 대한 예측 품질(Prediction Quality)을 측정하는 반면, 목적 함수는 집계된 손실(Aggregated Loss)과 규제(Regularization) 또는 운용 제약조건(Operational Constraint)을 나타내는 추가적인 항을 결합할 수 있다. 최적화 알고리즘(Optimization Algorithm)은 신경망의 학습 가능 매개변수(Trainable Parameter)를 수정함으로써 결과적인 목적 함수의 값을 최소화하고자 한다.

회귀 문제(Regression Problem)는 연속적인 수치 예측(Continuous Numerical Prediction)과 목표값(Target Value) 사이의 차이를 평가하는 손실 함수를 필요로 한다. 평균 제곱 오차(Mean Squared Error, MSE)는 가장 널리 사용되는 회귀 손실 함수(Regression Loss Function) 중 하나이며, 예측값과 대응하는 목표값 사이의 차이를 제곱한 후 평균을 계산한다. 오차를 제곱하면 큰 편차(Large Deviation)에 부과되는 상대적인 페널티가 증가하므로, 이러한 손실 함수는 상당한 예측 오차와 이상치(Outlier)에 특히 민감하다.

평균 절대 오차(Mean Absolute Error, MAE)는 예측값과 목표값 사이의 절대 차이(Absolute Difference)에 대한 평균을 계산하여 회귀 성능(Regression Performance)을 평가한다. 평균 제곱 오차와 달리 평균 절대 오차는 예측 오차의 크기에 비례하여 선형적으로 증가한다. 이러한 특성은 평균 절대 오차가 극단적인 편차(Extreme Deviation)에 덜 민감하도록 하며, 수치 추정(Numerical Estimation), 산업 측정(Industrial Measurement), 센서 기반 회귀(Sensor-Based Regression)와 같이 예측 오차에 비례하는 페널티가 필요한 응용 분야에서 유용하게 활용될 수 있도록 한다.

후버 손실(Huber Loss)은 설정 가능한 전환 임계값(Transition Threshold)을 통해 평균 제곱 오차와 평균 절대 오차의 특성을 결합한다. 작은 예측 오차에는 이차 페널티(Quadratic Penalty)가 부과되며, 더 큰 오차에는 선형 페널티(Linear Penalty)가 부과된다. 이러한 수학적 구조는 정확한 예측에 가까운 영역에서 매끄러운 최적화 동작(Smooth Optimization Behavior)을 제공하는 동시에 큰 이상치의 영향력을 감소시키므로, 잡음이 포함되거나 불완전한 측정값(Noisy or Imperfect Measurement)을 처리하는 회귀 작업에 적합하다.

분류 문제(Classification Problem)는 예측된 범주 점수(Category Score)가 목표 레이블(Target Label)에 얼마나 효과적으로 대응하는지를 평가하는 손실 함수를 필요로 한다. 교차 엔트로피 손실(Cross-Entropy Loss)은 올바른 클래스에 할당된 확률의 음의 로그값(Negative Logarithmic Probability)을 측정하기 때문에 널리 사용된다. 목표 범주에 높은 확률을 할당하는 예측에는 비교적 작은 페널티가 부과되는 반면, 높은 확신도를 가진 잘못된 예측(Confident but Incorrect Prediction)은 학습 과정에서 상당히 큰 손실값을 생성할 수 있다.

이진 교차 엔트로피(Binary Cross-Entropy, BCE)는 두 가지 가능한 결과 또는 독립적인 이진 레이블(Independent Binary Label)을 포함하는 학습 목표를 위해 설계된다. 이진 교차 엔트로피는 잘못된 확률 할당(Probability Assignment)에 페널티를 부과함으로써 예측 확률(Predicted Probability)과 이진 목표값(Binary Target Value) 사이의 관계를 평가한다. 이진 교차 엔트로피는 이진 분류(Binary Classification), 다중 레이블 인식(Multilabel Recognition), 결함 검출(Defect Detection), 개별 출력 결정이 독립적인 양성 또는 음성 조건(Positive or Negative Condition)을 나타내는 기타 응용 분야에서 일반적으로 활용된다.

범주형 교차 엔트로피(Categorical Cross-Entropy)는 분류 목표를 여러 상호 배타적 범주(Mutually Exclusive Category)를 포함하는 문제로 확장한다. 신경망은 일반적으로 로짓(Logit)을 생성하며, 이러한 로짓은 소프트맥스 함수(Softmax Function)를 통해 정규화된 확률(Normalized Probability)로 변환된다. 결과적인 손실은 올바른 범주에 할당된 확률을 평가하며, 매개변수 최적화(Parameter Optimization)를 통해 모델이 적절한 분류 점수(Classification Score)를 증가시키는 동시에 경쟁 범주의 점수(Competing Score)를 감소시키도록 유도한다.

출력 표현(Output Representation)과 손실 함수 사이의 수학적 호환성(Mathematical Compatibility)은 신뢰할 수 있는 신경망 학습에 필수적이다. 일부 손실 함수 구현(Loss Implementation)은 정규화된 확률을 입력으로 요구하는 반면, 다른 구현은 정규화되지 않은 로짓(Unnormalized Logit)을 직접 입력받아 내부적으로 필요한 변환을 수행한다. 시그모이드 함수(Sigmoid Function) 또는 소프트맥스 함수가 이미 손실 함수에 포함되어 있음에도 추가적으로 적용하면 잘못된 계산, 약화된 기울기(Weakened Gradient), 바람직하지 않은 최적화 동작(Optimization Behavior)이 발생할 수 있다.

수치적으로 안정적인 손실 함수 구현(Numerically Stable Loss Implementation)은 신경망이 극단적인 예측 점수(Extreme Prediction Score)를 생성할 때 특히 중요하다. 지수 함수(Exponential Function) 또는 로그 함수(Logarithmic Function)를 직접 계산하면 오버플로(Overflow), 언더플로(Underflow), 정의되지 않은 수치적 결과(Undefined Numerical Result)가 발생할 수 있다. 현대 딥러닝 프레임워크(Deep Learning Framework)는 안정적인 수학적 공식(Mathematical Formulation)을 사용하여 활성화 연산(Activation Operation)과 손실 연산(Loss Operation)을 결합하는 경우가 많으며, 이를 통해 광범위한 수치 범위에서 분류 목표를 신뢰성 있게 평가할 수 있도록 한다.

손실 함수는 일반적으로 배치 처리(Batch Processing) 과정에서 여러 학습 샘플(Training Sample)에 걸쳐 평가된다. 개별 샘플의 손실은 합산(Summation), 평균화(Averaging), 가중 축약(Weighted Reduction)을 통해 집계되어 최적화에 적합한 스칼라 값(Scalar Value)을 생성할 수 있다. 선택된 축약 방식(Reduction Method)은 기울기 크기(Gradient Magnitude)에 영향을 미치며, 배치 크기(Batch Size)와 학습률(Learning Rate) 사이의 관계에도 영향을 줄 수 있으므로, 일관된 손실 집계(Loss Aggregation)는 재현 가능한 학습 동작(Reproducible Training Behavior)을 위해 중요하다.

클래스 불균형(Class Imbalance)은 일반적인 분류 손실 함수의 효과성에 상당한 영향을 미칠 수 있다. 특정 범주가 다른 범주보다 훨씬 빈번하게 나타나는 경우, 집계된 학습 목표는 다수 클래스 샘플(Majority-Class Sample)에 의해 지배될 수 있다. 가중 교차 엔트로피(Weighted Cross-Entropy)는 개별 클래스에 서로 다른 중요도를 할당하며, 포컬 손실(Focal Loss)은 쉽게 분류되는 샘플의 기여도를 감소시키고 더욱 어려운 예측을 강조함으로써 불균형 조건(Imbalanced Condition)에서의 학습을 지원한다.

복잡한 신경망 응용 분야에서는 서로 다른 학습 요구사항을 표현하기 위해 여러 손실 구성 요소(Loss Component)가 빈번하게 필요하다. 객체 검출 모델(Object Detection Model)은 분류 손실(Classification Loss)과 위치 추정 손실(Localization Loss)을 결합할 수 있으며, 로봇 인지 시스템(Robotic Perception System)은 인식(Recognition), 깊이 추정(Depth Estimation), 기하학적 일관성(Geometric Consistency)을 공동으로 최적화할 수 있다. 각 구성 요소는 선택된 가중 계수(Weighting Factor)에 따라 전체 목적 함수에 기여하며, 공유 아키텍처(Shared Architecture) 내부에서 여러 계산 능력(Computational Capability)이 함께 발전할 수 있도록 한다.

규제 항(Regularization Term)은 매개변수 동작(Parameter Behavior)에 영향을 미치고 일반화(Generalization)를 개선하기 위해 전체 학습 목적 함수에 포함될 수 있다. L1 규제(L1 Regularization)는 선택된 매개변수의 절댓값 크기에 페널티를 부과하는 반면, L2 규제(L2 Regularization)는 해당 매개변수의 제곱 크기에 페널티를 부과한다. 이러한 추가적인 항은 최적화 지형(Optimization Landscape)을 수정하고 특정한 매개변수 특성(Parameter Characteristic)을 유도하지만, 그 효과성은 적절한 계수 선택(Coefficient Selection)과 학습 문제(Learning Problem)의 특성에 따라 달라진다.

손실 함수는 역전파(Backpropagation) 과정에서 기울기 계산(Gradient Computation)의 시작점을 제공한다. 순전파가 예측값을 생성하고 손실이 평가된 이후, 자동 미분(Automatic Differentiation)은 학습 가능 매개변수에 따라 목적 함수가 어떻게 변화하는지를 계산한다. 최적화 알고리즘은 이러한 기울기(Gradient)를 활용하여 매개변수 갱신(Parameter Update)을 결정하며, 예측(Prediction), 손실 평가(Loss Evaluation), 미분(Differentiation), 수치 최적화(Numerical Optimization)를 포함하는 지속적인 학습 주기(Learning Cycle)를 형성한다.

학습 손실(Training Loss)과 검증 손실(Validation Loss)은 신경망의 학습 동작에 대한 상호 보완적인 정보(Complementary Information)를 제공한다. 학습 손실은 매개변수 최적화에 사용된 샘플에 대한 성능을 측정하는 반면, 검증 손실은 별도의 데이터(Separate Data)에 대한 성능을 평가한다. 학습 손실이 감소하는 동시에 검증 손실이 증가하는 현상은 과적합(Overfitting)을 나타낼 수 있으며, 두 측정값이 지속적으로 높은 경우에는 불충분한 모델 용량(Model Capacity), 부적절한 최적화 설정(Optimization Setting), 충분하지 않은 데이터 품질(Data Quality) 등의 문제가 존재할 수 있다.

손실 함수는 실제 모델 성능을 평가하는 데 사용되는 평가 지표(Evaluation Metric)와도 구분되어야 한다. 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), F1 점수(F1 Score), 평균 정밀도 평균(Mean Average Precision, mAP)과 같은 지표는 응용 분야별로 의미 있는 측정값을 제공할 수 있지만, 기울기 기반 최적화(Gradient-Based Optimization)에 직접적으로 적합하지 않을 수 있다. 미분 가능한 손실 함수(Differentiable Loss Function)는 계산적으로 효과적인 대리 목적 함수(Surrogate Objective Function)로 활용될 수 있으며, 평가 지표는 결과적으로 생성된 모델이 운용 요구사항(Operational Requirement)을 충족하는지를 판단한다.

적절한 손실 함수를 선택하기 위해서는 대상 작업(Target Task), 출력 표현, 데이터 분포(Data Distribution), 오차 특성(Error Characteristic), 실용적인 엔지니어링 목표(Engineering Objective)를 이해해야 한다. 적합한 손실 함수는 유용한 정보를 제공하는 기울기(Informative Gradient)를 생성하고, 의도된 학습 동작(Learning Behavior)을 반영하는 페널티를 부과해야 한다. 계산 그래프(Computation Graph), 학습 가능 매개변수, 신경망 계층(Neural Network Layer), 순방향 계산과 함께 손실 함수는 역전파, 최적화, 효과적인 신경망 학습을 위한 수학적 기반(Mathematical Foundation)을 형성한다.
