**Volume 18. Neural Networks**

# 02. Perceptron and MLP

## 02.00 History of Perceptron

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

퍼셉트론(Perceptron)의 역사는 인공지능(Artificial Intelligence)과 계산 신경과학(Computational Neuroscience)에서 가장 중요한 발전 과정 중 하나를 나타낸다. 퍼셉트론은 기계가 사전에 정의된 규칙에만 의존하는 것이 아니라 경험을 통해 의사결정 능력(Decision-Making Capability)을 획득할 수 있다는 개념을 확립하였다. 현대 신경망(Neural Network)은 훨씬 정교해졌지만, 퍼셉트론이 도입한 기본 원리는 여전히 현대 딥러닝 아키텍처(Deep Learning Architecture)의 핵심을 구성한다.

퍼셉트론의 지적 기원은 생물학적 뉴런(Biological Neuron)과 지능의 수학적 모델(Mathematical Model)에 대한 초기 연구로 거슬러 올라간다. 20세기 전반기에 연구자들은 인간 두뇌의 정보 처리 메커니즘(Information Processing Mechanism)을 수학적으로 표현할 수 있는지를 탐구하기 시작하였다. 이러한 학제 간 연구(Interdisciplinary Research)는 신경과학(Neuroscience), 수학(Mathematics), 심리학(Psychology), 전기공학(Electrical Engineering), 그리고 당시 등장하기 시작한 컴퓨터 과학(Computer Science)을 연결하였다.

1943년 워런 매컬러(Warren McCulloch)와 월터 피츠(Walter Pitts)는 논문 「신경 활동에 내재된 관념의 논리적 계산(A Logical Calculus of the Ideas Immanent in Nervous Activity)」에서 인공 뉴런(Artificial Neuron)의 수학적 모델을 제시하였다. 이들의 모델은 이진 입력(Binary Input)과 출력(Output), 그리고 임계값 기반 의사결정 메커니즘(Threshold-Based Decision Mechanism)을 통해 뉴런의 활동을 표현하였다. 결합된 입력이 사전에 정의된 조건을 충족하면 인공 뉴런이 활성화되어 출력을 생성하였다.

매컬러-피츠 뉴런(McCulloch--Pitts Neuron)은 단순화된 계산 단위(Computational Unit)로 구성된 네트워크가 논리 연산(Logical Operation)을 구현할 수 있음을 입증하였다. 논리곱(AND), 논리합(OR), 논리 부정(NOT)과 같은 연산은 인공 뉴런을 적절하게 구성함으로써 표현할 수 있었다. 이러한 성과는 생물학적 정보 처리(Biological Information Processing)와 수학적 계산(Mathematical Computation) 사이의 이론적 연결을 확립하였으며, 상호 연결된 기본 계산 단위로부터 복잡한 계산 동작이 나타날 수 있음을 시사하였다.

그러나 매컬러-피츠 모델(McCulloch--Pitts Model)은 경험으로부터 자동으로 학습하기 위한 효과적인 메커니즘을 갖추지 못하였다. 연결 매개변수(Connection Parameter)와 활성화 조건(Activation Condition)은 일반적으로 수동으로 지정해야 했다. 이 모델은 인공 뉴런의 계산 가능성을 입증하였지만, 관측 데이터(Observed Data)에 따라 동작을 적응시키는 일반적인 방법을 제공하지는 못하였다. 이러한 한계를 극복하는 것은 이후 신경망 연구(Neural Network Research)의 주요 목표가 되었다.

또 다른 중요한 발전은 1949년 도널드 헵(Donald Hebb)이 「행동의 조직화(The Organization of Behavior)」를 출판하면서 이루어졌다. 헵은 생물학적 뉴런 사이에서 반복적으로 발생하는 동시 활동이 뉴런 간 연결을 강화할 수 있다고 제안하였다. 이후 헵 학습(Hebbian Learning)으로 알려진 이 원리는 적응형 신경 시스템(Adaptive Neural System)의 중요한 개념적 기반을 제공하였다. 이는 학습이 기본 계산 구조의 변경이 아니라 연결 강도(Connection Strength)의 변화를 통해 이루어질 수 있음을 시사하였다.

이러한 이론적 발전을 기반으로 프랭크 로젠블랫(Frank Rosenblatt)은 1957년 코넬 항공 연구소(Cornell Aeronautical Laboratory)에서 연구를 수행하면서 퍼셉트론(Perceptron)을 소개하였다. 로젠블랫은 감각 정보(Sensory Information)로부터 패턴을 학습할 수 있는 계산 시스템(Computational System)을 개발하고자 하였다. 그의 접근 방식은 단순화된 신경 계산(Neural Computation), 조정 가능한 연결 가중치(Adjustable Connection Weight), 통계적 학습(Statistical Learning), 생물학적 영감(Biological Inspiration)을 적응형 패턴 인식(Adaptive Pattern Recognition)을 위한 통합 프레임워크로 결합하였다.

1958년 로젠블랫은 「퍼셉트론: 두뇌의 정보 저장 및 조직화를 위한 확률적 모델(The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain)」이라는 논문을 발표하였다. 이 논문은 퍼셉트론을 학습 사례에 반복적으로 노출됨으로써 분류 능력(Classification Capability)을 획득할 수 있는 모델로 제시하였다. 기존의 규칙 기반 프로그램(Rule-Based Program)과 달리 퍼셉트론은 학습 신호(Training Signal)에 따라 내부 매개변수(Internal Parameter)를 수정할 수 있었으며, 지도학습(Supervised Learning)의 초기 실용적 기반을 확립하였다.

이후 로젠블랫은 주로 시각적 패턴 인식(Visual Pattern Recognition)을 목적으로 설계된 물리적 구현체인 마크 I 퍼셉트론(Mark I Perceptron)을 개발하였다. 이 시스템은 광감지 입력 배열(Photosensitive Input Array), 전기적 연결(Electrical Connection), 전기기계적 구성 요소(Electromechanical Component)를 통해 구현된 조정 가능한 가중치(Adjustable Weight)를 포함하였다. 이러한 시스템의 구축은 학습 메커니즘(Learning Mechanism)이 수학적 추상화(Mathematical Abstraction)뿐만 아니라 실제로 동작하는 물리적 컴퓨팅 시스템(Physical Computing System)으로도 구현될 수 있음을 입증하였다.

초기의 퍼셉트론 아키텍처(Perceptron Architecture)는 감각 유닛(Sensory Unit), 연합 유닛(Association Unit), 반응 유닛(Response Unit)으로 구성되었다. 감각 유닛은 외부 환경으로부터 정보를 수신하고, 연합 유닛은 감각 신호(Sensory Signal)를 변환하며, 반응 유닛은 분류 결정(Classification Decision)을 생성하였다. 이러한 아키텍처는 현대 교과서에서 일반적으로 소개되는 단순화된 단일 뉴런 퍼셉트론(Single-Neuron Perceptron)과는 차이가 있지만, 두 구조 모두 적응형 가중 연결(Adaptive Weighted Connection)이라는 기본 원리를 공유하였다.

단순화된 수학적 형태에서 퍼셉트론은 여러 개의 수치 입력(Numerical Input)을 받아 각각의 입력에 대응하는 가중치(Weight)를 곱하고, 그 결과를 편향 항(Bias Term)과 함께 결합한다. 임계값 활성화 함수(Threshold Activation Function)는 결합된 값을 이산 출력(Discrete Output)으로 변환한다. 가중치는 개별 입력 특징(Input Feature)의 상대적인 영향력을 결정하며, 편향(Bias)은 입력 특징 공간(Input Feature Space)에서 결정 경계(Decision Boundary)의 위치를 조정한다.

퍼셉트론의 가장 혁신적인 특징은 학습 메커니즘(Learning Mechanism)이었다. 예측 출력(Predicted Output)이 기대 목표값(Expected Target)과 다를 경우, 시스템은 관측된 분류 오차(Classification Error)에 따라 가중치를 조정하였다. 올바르게 분류된 사례에 대해서는 일반적으로 매개변수를 수정할 필요가 없었다. 레이블이 지정된 학습 사례(Labeled Training Example)에 반복적으로 노출됨으로써 퍼셉트론은 서로 다른 입력 패턴의 범주를 구분하는 결정 경계(Decision Boundary)를 점진적으로 형성할 수 있었다.

이러한 학습 메커니즘은 전통적인 기호주의 인공지능(Symbolic Artificial Intelligence)에서 벗어나는 중요한 전환을 나타냈다. 연구자들은 분류에 필요한 모든 조건을 명시적으로 프로그래밍하는 대신 대표적인 학습 사례(Training Example)를 제공하고 시스템이 적절한 매개변수(Parameter)를 스스로 발견하도록 할 수 있었다. 이러한 데이터 기반 접근 방식(Data-Driven Approach)은 체계적인 매개변수 최적화(Parameter Optimization)를 통해 모델의 동작이 형성되는 현대 기계학습 패러다임(Machine Learning Paradigm)을 예고하였다.

퍼셉트론 학습(Perceptron Learning)의 수학적 특성은 1950년대 후반부터 1960년대 초반까지 광범위하게 연구되었다. 퍼셉트론 수렴 정리(Perceptron Convergence Theorem)는 학습 데이터(Training Data)가 선형 분리 가능(Linearly Separable)한 경우 학습 알고리즘(Learning Algorithm)이 유한한 횟수의 매개변수 갱신 이후 데이터를 분리하는 결정 경계를 찾아낼 수 있음을 확립하였다. 이러한 결과는 중요한 이론적 보장(Theoretical Guarantee)을 제공하는 동시에 성공적인 학습이 가능한 조건을 명확하게 보여주었다.

선형 분리 가능성(Linear Separability)은 퍼셉트론의 능력을 이해하는 핵심 개념이 되었다. 단일 퍼셉트론(Single Perceptron)은 2차원 공간(Two-Dimensional Space)에서 직선(Line), 3차원 공간(Three-Dimensional Space)에서 평면(Plane), 그리고 고차원 공간(Higher-Dimensional Space)에서 초평면(Hyperplane)을 사용하여 두 클래스를 분리할 수 있다. 따라서 특정 논리 연산과 분류 문제(Classification Problem)를 해결할 수 있지만, 입력 변수(Input Variable) 사이의 임의의 비선형 관계(Nonlinear Relationship)를 독립적으로 표현할 수는 없다.

1960년대 초반 버나드 위드로(Bernard Widrow)와 마시안 호프(Marcian Hoff)는 적응형 선형 뉴런(Adaptive Linear Neuron)인 아달라인(ADALINE)을 소개하였으며, 이를 통해 새로운 학습 전략(Learning Strategy)을 기반으로 적응형 신경 계산(Adaptive Neural Computation)을 확장하였다. 고전적인 퍼셉트론과 달리 아달라인은 연속적인 선형 출력(Continuous Linear Output)으로부터 계산된 오차를 사용하여 매개변수를 조정하였다. 최소 평균 제곱 학습 규칙(Least Mean Squares Learning Rule)은 신경망, 적응형 신호 처리(Adaptive Signal Processing), 수치 최적화(Numerical Optimization) 사이의 중요한 연결을 확립하였다.

초기의 높은 기대에도 불구하고 연구자들은 단층 퍼셉트론 아키텍처(Single-Layer Perceptron Architecture)의 중요한 한계를 점차 인식하게 되었다. 대표적으로 자주 논의된 사례는 배타적 논리합(Exclusive OR, XOR) 연산이었다. 배타적 논리합의 출력 범주는 단일 선형 결정 경계(Single Linear Decision Boundary)를 사용하여 분리할 수 없다. 따라서 학습 데이터의 양이나 매개변수 갱신(Parameter Update) 횟수와 관계없이 단일 고전적 퍼셉트론은 전체 배타적 논리합 함수(XOR Function)를 올바르게 표현할 수 없다.

1969년 마빈 민스키(Marvin Minsky)와 시모어 페퍼트(Seymour Papert)는 「퍼셉트론: 계산 기하학 입문(Perceptrons: An Introduction to Computational Geometry)」을 출판하였다. 이들의 연구는 퍼셉트론 아키텍처의 수학적 한계(Mathematical Limitation), 특히 제한된 특징 표현(Restricted Feature Representation)과 단층 의사결정 메커니즘(Single-Layer Decision Mechanism)에 관련된 한계를 체계적으로 분석하였다. 이 출판물은 지나치게 낙관적인 기대에 의문을 제기하였으며, 기계 지능(Machine Intelligence)에 대한 광범위한 주장을 제시하기 전에 아키텍처의 한계를 이해하는 것이 중요함을 강조하였다.

이 출판물의 영향은 1970년대 신경망 연구에 대한 관심 감소와 자주 연관되어 설명된다. 그러나 이러한 역사적 변화는 제한된 계산 자원(Computational Resource), 불충분한 학습 데이터(Training Data), 미성숙한 최적화 방법(Optimization Method), 기호주의 인공지능(Symbolic Artificial Intelligence)과의 경쟁 등 여러 요인에 의해 발생하였다. 이 시기에도 신경망 연구는 지속되었지만, 연구의 사회적 가시성(Visibility)과 기관의 지원(Institutional Support)은 상당한 차이를 보였다.

단층 퍼셉트론의 여러 한계를 해결하기 위한 근본적인 방법은 추가적인 계산 계층(Computational Layer)을 도입하는 것이었다. 여러 인공 뉴런을 중간 은닉층(Hidden Layer)으로 연결함으로써 연구자들은 비선형 결정 경계(Nonlinear Decision Boundary)를 표현할 수 있는 시스템을 구성할 수 있었다. 이러한 다층 아키텍처(Multilayer Architecture)는 다층 퍼셉트론(Multilayer Perceptron, MLP)으로 알려지게 되었으며, 인공 신경망(Artificial Neural Network)의 표현 능력(Representational Capacity)을 크게 확장하였다.

그러나 다층 아키텍처의 개발은 어려운 학습 문제(Learning Problem)를 발생시켰다. 기존의 퍼셉트론 학습 규칙(Perceptron Learning Rule)은 출력 오차(Output Error)와 관련된 매개변수를 직접 조정할 수 있었지만, 은닉층 내부에 존재하는 뉴런의 적절한 갱신 값을 결정하는 것은 훨씬 복잡하였다. 연구자들은 상호 연결된 계산 계층 전체에 오차 정보(Error Information)를 전달하고 각 매개변수가 최종 예측 오차(Final Prediction Error)에 기여하는 정도를 결정하기 위한 체계적인 메커니즘이 필요하였다.

역전파(Backpropagation)의 발전은 이러한 문제에 효과적인 해결책을 제공하였다. 세포 린나인마(Seppo Linnainmaa)와 폴 워보스(Paul Werbos)의 연구를 포함하여 자동 미분(Automatic Differentiation)과 기울기 기반 학습(Gradient-Based Learning)에 대한 초기 연구는 역전파의 수학적 기반을 확립하였다. 1986년 데이비드 루멜하트(David Rumelhart), 제프리 힌턴(Geoffrey Hinton), 로널드 윌리엄스(Ronald Williams)는 내부 표현 학습(Internal Representation Learning)에 관한 영향력 있는 연구를 통해 다층 신경망(Multilayer Neural Network)을 학습시키기 위한 역전파를 널리 확산시켰다.

역전파는 미적분학(Calculus)의 연쇄 법칙(Chain Rule)을 적용하여 신경망이 상호 연결된 여러 계층 전체에서 기울기(Gradient)를 계산할 수 있도록 하였다. 미분 가능한 활성화 함수(Differentiable Activation Function) 및 기울기 기반 최적화(Gradient-Based Optimization)와 결합함으로써 은닉층 매개변수(Hidden-Layer Parameter)를 체계적으로 조정할 수 있게 되었다. 결과적으로 다층 퍼셉트론은 수동으로 설계된 입력 변환(Manually Engineered Input Transformation)에만 의존하지 않고 중간 특징 표현(Intermediate Feature Representation)을 학습할 수 있게 되었다.

1980년대 후반의 추가적인 이론적 발전은 특정 다층 신경망의 보편 근사 능력(Universal Approximation Capability)을 확립하였다. 연구자들은 적절한 비선형 활성화 함수(Nonlinear Activation Function)와 충분한 수의 은닉 유닛(Hidden Unit)을 갖춘 순방향 신경망(Feedforward Neural Network)이 콤팩트 정의역(Compact Domain)에서 광범위한 연속 함수(Continuous Function)를 근사할 수 있음을 입증하였다. 이러한 연구 결과는 다층 퍼셉트론의 표현 능력(Expressive Capability)에 대한 수학적 근거를 제공하였다.

1990년대와 2000년대 초반에 신경망은 필기체 인식(Handwriting Recognition), 금융 예측(Financial Forecasting), 산업 모니터링(Industrial Monitoring), 적응형 제어(Adaptive Control), 신호 처리(Signal Processing) 등 다양한 분야에 점차 적용되었다. 그럼에도 불구하고 계산 자원의 한계, 기울기 불안정성(Gradient Instability), 불충분한 데이터셋(Dataset)으로 인해 대규모 신경망의 학습은 여전히 어려웠다. 이러한 문제는 활성화 함수(Activation Function), 매개변수 초기화(Parameter Initialization), 최적화 알고리즘(Optimization Algorithm), 신경망 아키텍처(Network Architecture)에 대한 지속적인 연구를 촉진하였다.

2000년대와 2010년대에 현대 딥러닝(Deep Learning)이 등장하면서 초기 퍼셉트론의 개념은 더욱 정교한 계산 시스템을 위한 기반으로 발전하였다. 그래픽 처리 장치(Graphics Processing Unit, GPU), 대규모 데이터셋(Large-Scale Dataset), 최적화 기법(Optimization Technique), 소프트웨어 프레임워크(Software Framework)의 발전은 연구자들이 수많은 계산 계층과 수백만 개에서 수십억 개에 이르는 조정 가능한 매개변수를 포함하는 신경망을 학습할 수 있도록 하였다.

합성곱 신경망(Convolutional Neural Network, CNN), 순환 신경망(Recurrent Neural Network, RNN), 트랜스포머(Transformer)와 같은 현대 아키텍처는 초기 인공 뉴런이 도입한 핵심 계산 원리를 유지하고 있다. 가중 변환(Weighted Transformation), 편향 매개변수(Bias Parameter), 비선형 활성화 함수(Nonlinear Activation Function), 매개변수 조정을 통한 학습은 여전히 기본 구성 요소로 사용된다. 다층 퍼셉트론 역시 분류 헤드(Classification Head), 회귀 모듈(Regression Module), 특징 변환 네트워크(Feature Transformation Network), 트랜스포머 아키텍처 내부의 순방향 계산 구성 요소(Feedforward Component)로 지속적으로 활용되고 있다.

퍼셉트론의 역사적 중요성은 초기의 분류 능력(Classification Capability)을 넘어선다. 퍼셉트론은 수학적 계산(Mathematical Computation), 적응형 동작(Adaptive Behavior), 데이터 기반 학습(Data-Driven Learning) 사이의 실용적인 관계를 확립하였다. 또한 퍼셉트론의 한계는 성공적인 인공지능을 구현하기 위해 단순히 학습 반복 횟수(Training Iteration)를 증가시키는 것이 아니라 적절한 아키텍처 용량(Architectural Capacity), 효과적인 학습 알고리즘(Learning Algorithm), 의미 있는 특징 표현(Feature Representation)이 필요하다는 사실을 보여주었다.

공학적 관점(Engineering Perspective)에서 퍼셉트론은 모델 복잡도(Model Complexity)와 계산 효율성(Computational Efficiency)을 이해하기 위한 중요한 기준 모델(Baseline Model)로 남아 있다. 비교적 단순한 구조를 통해 연구자들은 결정 경계(Decision Boundary), 매개변수 갱신(Parameter Update), 수렴 동작(Convergence Behavior), 분류 오차(Classification Error)를 직접 분석할 수 있다. 또한 퍼셉트론과 다층 아키텍처의 성능을 비교함으로써 특정 데이터셋의 특성에 비추어 추가적인 모델 복잡도가 정당화될 수 있는지를 판단할 수 있다.

매컬러-피츠 뉴런(McCulloch--Pitts Neuron)에서 로젠블랫의 퍼셉트론(Rosenblatt's Perceptron), 적응형 선형 모델(Adaptive Linear Model), 다층 퍼셉트론(Multilayer Perceptron), 현대 심층 신경망(Deep Neural Network)으로 이어지는 발전 과정은 인공지능 연구의 누적적 특성(Cumulative Nature)을 보여준다. 각 세대의 모델은 유용한 기본 원리를 유지하면서 이전 계산 모델에서 발견된 한계를 해결하였다. 이러한 역사적 발전 과정은 이론적 발견(Theoretical Discovery)과 실용적인 공학 혁신(Engineering Innovation)이 어떻게 상호 보완적으로 발전하는지를 보여준다.

퍼셉트론의 역사를 이해하는 것은 단일 뉴런 모델(Single Neuron Model), 선형 분리 가능성(Linear Separability), 퍼셉트론 학습 규칙(Perceptron Learning Rule), 로지스틱 뉴런(Logistic Neuron), 다층 아키텍처(Multilayer Architecture), 보편 근사 이론(Universal Approximation Theory)을 학습하기 위한 필수적인 배경을 제공한다. 또한 초기 연결주의 연구(Connectionist Research)와 현대 딥러닝 사이의 개념적 연결(Conceptual Bridge)을 확립하며, 비교적 단순한 적응형 계산 메커니즘(Adaptive Computational Mechanism)이 어떻게 현대 인공지능의 핵심적인 기반 구성 요소(Foundational Building Block)로 발전하였는지를 보여준다.

## 02.01 Single Neuron Model

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

단일 뉴런 모델(Single Neuron Model)은 인공 신경망(Artificial Neural Network)의 기본적인 계산 구성 요소(Computational Building Block)를 나타낸다. 이 모델은 조정 가능한 매개변수(Adjustable Parameter)를 통해 정보를 수신하고 처리하며 출력으로 변환하는 과정을 수학적으로 추상화한다. 현대 딥러닝 시스템(Deep Learning System)은 수많은 상호 연결된 뉴런으로 구성되지만, 개별 뉴런의 동작을 이해하는 것은 더욱 복잡한 신경망 아키텍처(Neural Network Architecture)의 기반이 되는 계산 원리(Computational Principle)를 설명하는 데 필수적이다.

단일 뉴런 모델의 개념적 기반은 생물학적 뉴런(Biological Neuron)에 대한 단순화된 관찰에서 비롯된다. 생물학적 뉴런은 수상돌기(Dendrite)를 통해 신호를 수신하고, 세포체(Cell Body) 내부에서 입력 정보를 통합하며, 적절한 조건에서 전기적 반응(Electrical Response)을 생성한다. 인공 뉴런(Artificial Neuron)은 이러한 생물학적 과정을 수학적 연산(Mathematical Operation)으로 추상화하는 동시에 생물학적 정보 처리(Biological Information Processing)와 관련된 복잡한 생리학적 메커니즘(Physiological Mechanism)의 상당 부분을 의도적으로 제외한다.

인공 뉴런은 일반적으로 입력 변수(Input Variable), 연결 가중치(Connection Weight), 편향 매개변수(Bias Parameter), 집계 연산(Aggregation Operation), 활성화 함수(Activation Function)로 구성된다. 각 구성 요소는 전체 정보 처리 메커니즘(Information Processing Mechanism) 내에서 특정한 계산 역할을 수행한다. 입력 변수는 사용 가능한 정보를 나타내고, 가중치는 개별 입력의 영향력을 결정하며, 편향은 반응 임계값(Response Threshold)을 조정하고, 활성화 함수는 집계된 정보를 적절한 출력으로 변환한다.

단일 뉴런의 입력 변수는 일반적으로 여러 특징(Feature)을 포함하는 수치 벡터(Numerical Vector)로 표현된다. 이러한 특징은 물리적 센서(Physical Sensor), 이미지 픽셀(Image Pixel), 통계적 측정값(Statistical Measurement), 금융 기록(Financial Record), 또는 이전에 계산된 표현(Computed Representation)으로부터 생성될 수 있다. 입력 벡터(Input Vector)의 차원(Dimensionality)은 뉴런이 동시에 처리할 수 있는 개별 정보원의 수를 결정하며, 이러한 입력의 수치적 특성(Numerical Characteristic)은 뉴런의 계산 동작에 영향을 미친다.

각 입력 변수에는 뉴런의 내부 계산에 대한 기여도를 결정하는 대응 가중치(Corresponding Weight)가 연결된다. 양의 가중치(Positive Weight)는 해당 입력이 증가함에 따라 집계된 반응(Aggregated Response)을 증가시키는 반면, 음의 가중치(Negative Weight)는 반대의 효과를 발생시킨다. 크기가 0에 가까운 가중치는 해당 입력이 뉴런에 미치는 직접적인 영향이 상대적으로 작다는 것을 나타낸다. 다만 전체적인 중요도(Importance)는 특징 스케일링(Feature Scaling)에도 영향을 받을 수 있다.

단일 뉴런의 주요 계산 연산은 입력 변수의 가중합(Weighted Summation)이다. 각 입력에 대응하는 가중치를 곱한 후, 계산된 곱셈 결과를 모두 더한다. 이러한 연산은 수학적으로 z = wᵀx + b로 표현할 수 있으며, 여기서 x는 입력 벡터(Input Vector), w는 가중치 벡터(Weight Vector), b는 편향 매개변수(Bias Parameter), z는 활성화 이전의 집계된 값을 나타낸다. 이 값은 일반적으로 사전 활성화 값(Pre-Activation Value)이라고 한다.

가중합은 입력 공간(Input Space)과 뉴런의 내부 반응(Internal Response) 사이에 수학적 관계(Mathematical Relationship)를 형성한다. 선형대수학(Linear Algebra)의 관점에서 이러한 연산은 다차원 입력 벡터(Multidimensional Input Vector)를 스칼라 값(Scalar Value)으로 투영하는 아핀 변환(Affine Transformation)에 해당한다. 이러한 변환을 통해 뉴런은 조정 가능한 매개변수에 의해 결정되는 상대적 기여도를 반영하여 여러 특징을 하나의 통합된 수치 표현(Unified Numerical Representation)으로 결합할 수 있다.

편향 매개변수(Bias Parameter)는 뉴런이 입력값과 독립적으로 내부 반응을 이동시킬 수 있도록 함으로써 추가적인 유연성(Flexibility)을 제공한다. 편향이 없는 경우 선형 뉴런(Linear Neuron)의 영수준 결정 경계(Zero-Level Decision Boundary)는 반드시 입력 특징 공간(Input Feature Space)의 원점(Origin)을 통과해야 한다. 편향을 도입하면 이러한 경계를 다양한 위치로 이동시킬 수 있으며, 원래의 입력 변수를 수정하지 않고도 뉴런이 더욱 광범위한 관계를 표현할 수 있게 된다.

예를 들어, 값이 각각 2와 3인 두 개의 수치 입력(Numerical Input), 각각 0.5와 −0.4인 대응 가중치(Corresponding Weight), 그리고 0.3의 편향(Bias)을 갖는 뉴런을 고려할 수 있다. 가중합을 계산하면 사전 활성화 값(Pre-Activation Value)은 0.1이 된다. 이러한 간단한 계산은 개별 입력의 기여도가 서로 강화하거나 상쇄할 수 있으며, 활성화 함수에 의해 처리되기 전에 편향이 최종 집계 반응(Final Aggregated Response)을 어떻게 수정하는지를 보여준다.

활성화 함수(Activation Function)는 집계된 입력이 뉴런의 최종 출력(Final Output)으로 변환되는 방식을 결정한다. 일반적으로 출력은 y = f(z)로 표현할 수 있으며, 여기서 f는 선택된 활성화 함수를 나타낸다. 서로 다른 활성화 함수는 서로 다른 반응 특성(Response Characteristic)을 생성한다. 이를 통해 인공 뉴런은 더 큰 계산 시스템 내부에서 이진 의사결정(Binary Decision), 연속적인 수치 예측(Continuous Numerical Prediction), 유계 변환(Bounded Transformation), 비선형 특징 추출(Nonlinear Feature Extraction)을 수행할 수 있다.

고전적 퍼셉트론(Classical Perceptron)은 집계된 입력을 이진 출력(Binary Output)으로 변환하는 임계값 활성화 함수(Threshold Activation Function)를 사용한다. 사전 활성화 값이 지정된 임계값(Threshold)보다 크거나 같은 경우 뉴런은 일반적으로 1로 표현되는 활성 출력(Active Output)을 생성한다. 그렇지 않은 경우에는 일반적으로 0으로 표현되는 비활성 출력(Inactive Output)을 생성한다. 이러한 메커니즘을 통해 뉴런은 기본적인 이진 분류(Binary Classification)와 논리적 의사결정 연산(Logical Decision-Making Operation)을 구현할 수 있다.

임계값 활성화 함수는 직관적인 의사결정 메커니즘(Decision-Making Mechanism)을 제공하지만, 불연속적인 수학적 동작(Discontinuous Mathematical Behavior)은 기울기 기반 학습(Gradient-Based Learning)에 중요한 한계를 발생시킨다. 이 함수의 도함수(Derivative)는 거의 모든 지점에서 0이며 임계값 자체에서는 정의되지 않는다. 따라서 일반적인 경사하강법(Gradient Descent)은 표준 역전파(Backpropagation)를 통해 유의미한 매개변수 갱신 값을 얻기 위해 이러한 활성화 함수를 직접 사용할 수 없으며, 이는 대안적인 미분 가능 활성화 함수(Differentiable Activation Function)의 개발을 촉진하였다.

시그모이드 활성화 함수(Sigmoid Activation Function)는 임의의 실수 입력(Real-Valued Input)을 0과 1 사이의 구간으로 매핑하는 연속적인 변환(Continuous Transformation)을 제공한다. 경성 임계값 함수(Hard Threshold Function)와 달리 시그모이드는 비활성 반응(Inactive Response)과 활성 반응(Active Response) 사이에서 점진적인 전환을 생성한다. 이러한 특성은 미분 가능한 이진 분류 모델(Differentiable Binary Classification Model)에 적합하며, 적절한 확률적 목적 함수(Probabilistic Objective)를 사용하여 모델을 학습하면 출력은 추정 확률(Estimated Probability)을 나타낼 수 있다.

다른 활성화 함수는 적용 목적에 따라 서로 다른 계산 특성(Computational Property)을 제공한다. 쌍곡 탄젠트 함수(Hyperbolic Tangent Function)는 −1과 1 사이의 유계 출력(Bounded Output)을 생성하는 반면, 정류 선형 유닛(Rectified Linear Unit, ReLU)은 음수 입력에 대해 0을 반환하고 양수 입력값을 그대로 유지한다. 선형 활성화 함수(Linear Activation Function)는 집계된 값을 직접 유지하며, 뉴런이 연속적인 수치 예측(Continuous Numerical Prediction)을 생성하도록 설계된 경우 특히 유용하다.

단일 뉴런의 기하학적 해석(Geometric Interpretation)은 뉴런의 표현 능력(Representational Capability)에 대한 중요한 통찰을 제공한다. 임계값 기반 뉴런(Threshold-Based Neuron)의 경우 방정식 wᵀx + b = 0은 입력 특징 공간 내부에서 결정 경계(Decision Boundary)를 정의한다. 2차원 공간에서는 이러한 경계가 직선(Straight Line)에 해당하며, 3차원 공간에서는 평면(Plane)에 해당한다. 고차원 공간(Higher-Dimensional Space)에서 이에 대응하는 수학적 구조는 초평면(Hyperplane)이라고 한다.

가중치 벡터(Weight Vector)는 결정 경계의 방향(Orientation)을 결정하는 반면, 편향(Bias)은 원점을 기준으로 결정 경계의 위치(Position)를 결정한다. 결정 경계의 서로 반대되는 측면에 위치한 입력 샘플(Input Sample)은 서로 다른 분류 출력(Classification Output)을 생성한다. 가중치와 편향을 수정함으로써 뉴런은 기본 계산 구조(Computational Structure)를 변경하지 않고도 분류 동작(Classification Behavior)을 변화시킬 수 있으며, 이를 통해 매개변수 학습(Parameter Learning)과 분류의 기하학적 구조(Geometry of Classification) 사이에 직접적인 연결이 형성된다.

단일 임계값 뉴런(Single Threshold Neuron)은 논리곱(AND), 논리합(OR), 논리 부정(NOT)을 포함하는 여러 기본 논리 연산(Elementary Logical Operation)을 성공적으로 표현할 수 있다. 가중치와 편향을 적절하게 조합하면 뉴런은 이러한 연산과 관련된 입력 패턴(Input Pattern)을 구분할 수 있다. 그러나 패턴을 분류하는 능력은 근본적으로 선형 분리 가능성(Linear Separability)에 의해 제한된다. 이는 주어진 특징 공간(Feature Space)에서 목표 범주(Target Category)가 단일 선형 결정 경계(Single Linear Decision Boundary)를 사용하여 구분될 수 있어야 함을 의미한다.

배타적 논리합(Exclusive OR, XOR) 연산은 이러한 아키텍처적 한계(Architectural Limitation)를 보여주는 대표적인 사례이다. 배타적 논리합의 양성 출력 범주(Positive Output Category)와 음성 출력 범주(Negative Output Category)는 원래의 2차원 이진 입력 공간(Two-Dimensional Binary Input Space)에서 단일 직선으로 분리할 수 없다. 따라서 기존의 단일 임계값 뉴런의 가중치와 편향을 조정하는 것만으로는 가능한 모든 배타적 논리합 입력 조합에 대해 올바른 분류 결과를 생성할 수 없다. 이러한 한계를 극복하려면 추가적인 특징 변환(Feature Transformation)이나 상호 연결된 계산 유닛(Interconnected Computational Unit)이 필요하다.

단일 뉴런의 학습 과정(Learning Process)은 생성된 출력이 기대 목표값(Expected Target)과 더욱 일치하도록 매개변수를 조정하는 과정으로 이루어진다. 지도학습(Supervised Learning) 과정에서 뉴런은 대응하는 목표값(Target Value)이 포함된 입력 사례(Input Example)를 수신한다. 예측 출력(Predicted Output)과 기대 출력(Expected Output) 사이의 차이는 가중치와 편향을 수정하는 데 활용할 수 있는 정보를 제공하며, 지정된 계산 작업(Computational Task)에 대한 뉴런의 성능을 점진적으로 개선한다.

구체적인 매개변수 조정 메커니즘(Parameter Adjustment Mechanism)은 뉴런 모델(Neuron Model), 활성화 함수(Activation Function), 학습 목적(Learning Objective)에 따라 달라진다. 고전적 퍼셉트론은 잘못 분류된 사례를 기반으로 하는 오차 기반 갱신 규칙(Error-Driven Update Rule)을 사용하는 반면, 미분 가능한 뉴런 모델(Differentiable Neuron Model)은 일반적으로 기울기 기반 최적화(Gradient-Based Optimization)를 사용한다. 두 경우 모두 학습은 출력을 생성하는 계산 연산을 수동으로 재정의하는 대신 뉴런의 수치 매개변수(Numerical Parameter)를 수정한다.

학습률(Learning Rate)은 학습 과정에서 매개변수 조정의 크기를 제어한다. 지나치게 높은 학습률은 불안정한 갱신(Unstable Update)을 발생시키거나 효과적인 수렴(Convergence)을 방해할 수 있으며, 지나치게 낮은 학습률은 학습 속도를 불필요하게 느리게 만들 수 있다. 따라서 적절한 학습률을 선택하기 위해서는 입력 특징 분포(Input Feature Distribution), 선택된 최적화 알고리즘(Optimization Algorithm), 최소화하려는 목적 함수(Objective Function)의 수학적 특성을 고려해야 한다.

입력 특징의 수치적 스케일(Numerical Scale) 역시 단일 뉴런의 학습 동작(Learning Behavior)에 영향을 미친다. 수치 범위(Numerical Range)가 크게 다른 특징은 가중합과 매개변수 갱신에 불균형하게 기여할 수 있다. 입력 표준화(Input Standardization) 또는 정규화(Normalization)는 이러한 차이를 줄이고 최적화 안정성(Optimization Stability)을 향상시킬 수 있다. 그러나 신뢰할 수 있는 계산 동작을 보장하기 위해서는 전처리(Preprocessing)가 의미 있는 정보를 보존해야 하며, 학습(Training)과 추론(Inference) 사이에서 일관되게 유지되어야 한다.

매개변수 초기화(Parameter Initialization)는 뉴런이 학습을 시작하는 초기 구성(Initial Configuration)을 설정한다. 모델과 학습 알고리즘에 따라 가중치는 처음에 0, 작은 무작위 값(Random Value), 또는 기타 적절한 수치 구성(Numerical Configuration)으로 설정될 수 있다. 독립적인 단일 뉴런에서 초기화(Initialization)는 비교적 단순하지만, 수많은 뉴런이 상호 연결되어 조화롭고 안정적인 학습을 필요로 하는 다층 아키텍처(Multilayer Architecture)에서는 그 중요성이 크게 증가한다.

단일 뉴런의 계산 단순성(Computational Simplicity)은 자원이 제한된 응용 분야(Resource-Constrained Application)에서 특히 매력적인 특성을 제공한다. 순방향 계산(Forward Computation)은 제한된 수의 곱셈(Multiplication), 덧셈(Addition), 활성화 연산(Activation Operation)만을 필요로 한다. n개의 특징을 포함하는 입력 벡터의 경우 가중합은 일반적으로 n에 대해 선형 계산 복잡도(Linear Computational Complexity)를 갖는다. 이러한 특성은 임베디드 프로세서(Embedded Processor), 마이크로컨트롤러(Microcontroller), 특수 목적 엣지 컴퓨팅 하드웨어(Specialized Edge Computing Hardware)에서 효율적인 구현을 가능하게 한다.

단일 뉴런 모델은 측정 가능한 입력 변수를 사용하는 기본적인 산업 의사결정 작업(Industrial Decision-Making Task)에 적용될 수 있다. 예를 들어, 뉴런은 온도(Temperature), 진동(Vibration), 압력(Pressure), 전류(Electrical Current) 측정값을 결합하여 장비가 지정된 조건 내에서 작동하고 있는지를 추정할 수 있다. 기반이 되는 관계가 충분히 단순한 경우 이러한 모델은 비교적 투명한 매개변수 동작(Parameter Behavior)과 함께 계산적으로 효율적인 예측(Computationally Efficient Prediction)을 제공할 수 있다.

그럼에도 불구하고 단일 뉴런의 실용적 유용성(Practical Usefulness)은 목표 관계(Target Relationship)의 복잡성에 크게 의존한다. 실제 데이터셋(Real-World Dataset)은 비선형 상호작용(Nonlinear Interaction), 중첩된 범주(Overlapping Category), 측정 잡음(Measurement Noise), 변화하는 환경 조건(Environmental Condition)을 빈번하게 포함한다. 단일 아핀 변환(Single Affine Transformation)과 기존 활성화 함수의 조합만으로는 이러한 특성을 충분히 포착하지 못할 수 있으며, 추가적인 계산 계층(Computational Layer)이나 더욱 유용한 특징 표현(Feature Representation)이 필요하게 된다.

여러 인공 뉴런을 연결하면 신경망은 개별 뉴런이 갖는 이러한 한계의 상당 부분을 극복할 수 있다. 각 뉴런은 자신의 입력을 후속 계산 유닛(Subsequent Computational Unit)에서 사용할 수 있는 중간 표현(Intermediate Representation)으로 변환할 수 있다. 뉴런을 여러 계층으로 구성하고 적절한 비선형 활성화 함수(Nonlinear Activation Function)를 통합함으로써 신경망은 점차 복잡한 표현(Complex Representation)을 구축하고, 독립적인 단일 뉴런으로는 포착할 수 없는 관계를 근사(Approximation)할 수 있다.

따라서 단일 뉴런 모델(Single Neuron Model)은 퍼셉트론 학습(Perceptron Learning), 로지스틱 뉴런(Logistic Neuron), 선형 분리 가능성(Linear Separability), 다층 퍼셉트론 아키텍처(Multilayer Perceptron Architecture)를 이해하기 위한 개념적 기반(Conceptual Foundation)을 확립한다. 이러한 기본 연산은 대규모 행렬 계산(Large-Scale Matrix Computation)을 통해 구현되는 경우에도 현대 딥러닝 시스템 전반에 걸쳐 유지된다. 개별 뉴런이 정보를 집계하고 출력을 생성하며 매개변수를 조정하는 방식을 이해하는 것은 더욱 정교한 인공 신경망을 설계(Design), 학습(Training), 평가(Evaluation), 배포(Deployment)하기 위한 필수적인 지식을 제공한다.

## 02.02 Linear Separability

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

선형 분리 가능성(Linear Separability)은 서로 다른 데이터 범주를 선형 결정 경계(Linear Decision Boundary)를 사용하여 구분할 수 있는지를 설명하는 기계학습(Machine Learning)과 신경망 이론(Neural Network Theory)의 기본 개념이다. 이는 단순한 분류 모델(Classification Model), 특히 단층 퍼셉트론(Single-Layer Perceptron)의 표현 능력(Representational Capability)을 결정한다. 선형 분리 가능성을 이해하는 것은 데이터 표현(Data Representation), 모델 아키텍처(Model Architecture), 분류 성능(Classification Performance) 사이의 관계에 대한 필수적인 통찰을 제공한다.

서로 다른 클래스(Class)에 속하는 샘플을 올바르게 분리하는 선형 경계(Linear Boundary)가 존재할 때 해당 데이터셋(Dataset)은 선형 분리 가능(Linearly Separable)하다고 간주된다. 이진 분류(Binary Classification)에서는 한 클래스에 속하는 모든 샘플이 경계의 한쪽에 위치해야 하며, 다른 클래스에 속하는 샘플은 반대쪽에 위치해야 한다. 이러한 경계의 존재 여부는 선택된 입력 특징 공간(Input Feature Space) 내에서 샘플의 기하학적 배치(Geometric Arrangement)에 따라 결정된다.

선형 분리 가능성의 수학적 기반은 단일 인공 뉴런(Single Artificial Neuron)이 수행하는 아핀 변환(Affine Transformation)과 밀접하게 관련되어 있다. 입력 벡터(Input Vector) x, 가중치 벡터(Weight Vector) w, 편향 매개변수(Bias Parameter) b가 주어지면, 식 z = wᵀx + b는 스칼라 반응(Scalar Response)을 정의한다. 방정식 wᵀx + b = 0은 입력 특징 공간을 서로 다른 분류 결과(Classification Outcome)와 관련된 두 영역으로 나누는 결정 경계(Decision Boundary)를 형성한다.

목표 레이블(Target Label)이 양의 1과 음의 1로 표현되는 이진 분류에서 엄격한 선형 분리 가능성(Strict Linear Separability)은 모든 학습 샘플(Training Sample)에 대해 yᵢ(wᵀxᵢ + b)가 0보다 커지도록 하는 가중치와 편향이 존재해야 함을 의미한다. 이러한 조건은 각 샘플이 올바른 부호(Sign)를 갖는 반응을 생성하도록 보장한다. 이러한 매개변수가 존재하는 경우 선형 분류기(Linear Classifier)는 이론적으로 주어진 학습 데이터셋(Training Dataset)에 대해 완벽한 분류(Perfect Classification)를 달성할 수 있다.

선형 분리 가능성의 기하학적 해석(Geometric Interpretation)은 입력 특징 공간의 차원(Dimensionality)에 따라 달라진다. 1차원 공간(One-Dimensional Space)에서 결정 경계는 단일 임계값(Threshold Value)에 해당한다. 2차원 공간(Two-Dimensional Space)에서는 직선(Straight Line)이 되며, 3차원 공간(Three-Dimensional Space)에서는 평면(Plane)이 된다. 고차원 공간(Higher-Dimensional Space)에서 이에 대응하는 구조는 초평면(Hyperplane)이라고 하며, 특징 공간을 서로 구분되는 두 개의 반공간(Half-Space)으로 나눈다.

가중치 벡터(Weight Vector)는 분리 초평면(Separating Hyperplane)의 방향(Orientation)을 결정하며, 초평면의 표면에 수직이다. 개별 가중치의 상대적인 값을 변경하면 특징 공간 내부에서 결정 경계가 회전한다. 편향 매개변수(Bias Parameter)는 원점(Origin)을 기준으로 경계의 변위(Displacement)를 제어한다. 이러한 매개변수는 함께 작용하여 선형 분류기가 학습 샘플의 분포(Distribution)에 따라 결정 경계의 위치를 설정할 수 있도록 한다.

선형 분리 가능성의 대표적인 사례는 두 그룹의 2차원 샘플(Two-Dimensional Sample)이 명확하게 분리된 영역을 차지하는 경우에서 관찰할 수 있다. 한 그룹은 두 입력 특징(Input Feature)에 대해 상대적으로 낮은 값을 갖는 샘플로 구성되고, 다른 그룹은 상대적으로 높은 값을 갖는 샘플로 구성된다고 가정할 수 있다. 적절하게 배치된 직선은 이러한 그룹을 완전히 구분할 수 있으며, 이를 통해 단일 퍼셉트론(Single Perceptron)은 학습 오차(Training Error) 없이 모든 샘플을 분류할 수 있다.

기본 논리 연산(Elementary Logical Operation)은 선형 분리 가능한 분류 문제의 유용한 사례를 제공한다. 논리곱(AND) 연산은 두 이진 입력(Binary Input)이 모두 양성일 때만 양성 출력(Positive Output)을 생성하는 반면, 논리합(OR) 연산은 적어도 하나의 입력이 양성일 때 양성 출력을 생성한다. 두 경우 모두 적절한 가중치와 편향을 사용하여 원래의 입력 공간(Original Input Space) 내에서 양성 출력 범주와 음성 출력 범주를 분리하는 단일 선형 결정 경계(Single Linear Decision Boundary)를 형성할 수 있다.

일반적으로 XOR로 알려진 배타적 논리합(Exclusive OR) 연산은 근본적으로 다른 기하학적 배치(Geometric Arrangement)를 보여준다. 두 이진 입력이 서로 다를 때 양성 출력이 발생하는 반면, 두 입력이 동일할 때는 음성 출력(Negative Output)이 발생한다. 가능한 네 가지 입력 조합(Input Combination)을 2차원 공간에 표현하면 양성 범주와 음성 범주가 정사각형(Square)의 꼭짓점에 교대로 위치하게 되며, 단일 직선으로는 이러한 범주를 분리할 수 없다.

단일 퍼셉트론이 배타적 논리합 문제(XOR Problem)를 해결할 수 없는 것은 불충분한 학습(Insufficient Training)의 결과가 아니라 아키텍처적 한계(Architectural Limitation)이다. 학습 반복 횟수(Training Iteration)를 증가시키거나, 학습률(Learning Rate)을 수정하거나, 동일한 입력 조합에 대한 추가적인 사례를 수집하더라도 이러한 표현 제약(Representational Constraint)을 제거할 수 없다. 해당 모델은 원래의 입력 변수(Input Variable)와 목표 출력(Target Output) 사이의 비선형 관계(Nonlinear Relationship)를 표현하는 데 필요한 계산 구조(Computational Structure)를 갖추지 못하고 있다.

선형 분리 가능성은 퍼셉트론 수렴 정리(Perceptron Convergence Theorem)와 직접적으로 연결된다. 이 정리는 학습 데이터셋이 선형 분리 가능한 경우 고전적 퍼셉트론 학습 알고리즘(Classical Perceptron Learning Algorithm)이 유한한 횟수의 매개변수 갱신(Parameter Update) 이후 분리 초평면을 찾아낼 수 있음을 확립한다. 이러한 보장(Guarantee)은 유한한 데이터셋(Finite Dataset)과 퍼셉트론 갱신 규칙(Perceptron Update Rule)의 적절한 적용을 전제로 하며, 지도 선형 분류(Supervised Linear Classification)의 중요한 이론적 기반을 제공한다.

학습 데이터셋이 선형 분리 가능하지 않은 경우 고전적 퍼셉트론 학습 알고리즘은 동일한 수렴 보장(Convergence Guarantee)을 갖지 않는다. 잘못 분류된 샘플(Misclassified Sample)이 반복적으로 매개변수 조정(Parameter Adjustment)을 유발하여, 결정 경계가 완벽한 분류를 달성하지 못한 상태에서 여러 구성 사이를 지속적으로 이동할 수 있다. 이러한 동작은 최적화(Optimization)가 선택된 모델의 표현 용량(Representational Capacity)에 존재하는 근본적인 한계를 극복할 수 없음을 보여준다.

분류 마진(Classification Margin)의 개념은 선형 분리 가능성에 대한 추가적인 관점을 제공한다. 마진(Margin)은 결정 경계와 가장 가까운 학습 샘플 사이의 기하학적 거리(Geometric Distance)를 나타낸다. 일반적으로 더 큰 마진은 분류기가 예측을 변경하기 전에 입력 특징의 더 큰 교란(Perturbation)을 허용할 수 있음을 의미한다. 따라서 분리 경계(Separating Boundary)가 존재한다는 사실이 가능한 모든 경계가 동일한 수준의 강건한 분류(Robust Classification)를 제공한다는 것을 의미하지는 않는다.

서포트 벡터 머신(Support Vector Machine, SVM)은 서로 다른 클래스 사이의 마진을 최대화하는 결정 경계를 명시적으로 탐색함으로써 선형 분리(Linear Separation)의 개념을 확장한다. 적절한 분리 초평면 중 어느 하나로 수렴할 수 있는 고전적 퍼셉트론과 달리, 경성 마진 서포트 벡터 머신(Hard-Margin Support Vector Machine)은 분리 가능한 데이터에 대해 최대 마진 해(Maximum-Margin Solution)를 선택한다. 이러한 접근 방식은 최적화 목적 함수(Optimization Objective)가 선형 분류기의 강건성(Robustness)과 기하학적 특성(Geometric Property)에 어떻게 영향을 미칠 수 있는지를 보여준다.

실제 데이터셋(Real-World Dataset)은 중첩된 클래스 분포(Overlapping Class Distribution), 측정 잡음(Measurement Noise), 모호한 레이블(Ambiguous Label), 예외적인 관측값(Exceptional Observation)을 빈번하게 포함한다. 이러한 조건에서는 선형 결정 경계가 유용한 예측 성능(Predictive Performance)을 제공하더라도 엄격한 선형 분리 가능성이 존재하지 않을 수 있다. 따라서 실용적인 분류 방법(Practical Classification Method)은 제한된 수의 분류 오차(Classification Error)를 허용하면서 예측 정확도(Predictive Accuracy), 모델 복잡도(Model Complexity), 일반화 능력(Generalization Capability) 사이의 균형을 유지하는 목적 함수를 최적화하는 경우가 많다.

연성 마진 서포트 벡터 머신(Soft-Margin Support Vector Machine)과 로지스틱 회귀(Logistic Regression)는 선형 분리 가능하지 않은 데이터셋(Non-Separable Dataset)에서도 동작할 수 있는 선형 분류 접근 방식(Linear Classification Approach)의 사례를 제공한다. 연성 마진 방법은 마진 제약 조건(Margin Constraint)의 제한적인 위반을 허용하는 반면, 로지스틱 회귀는 연속적인 활성화 함수(Continuous Activation Function)를 통해 클래스 확률(Class Probability)을 추정한다. 이러한 모델은 원래의 특징 공간에서 선형 결정 경계를 유지하지만, 학습 목적 함수(Learning Objective)는 모든 학습 샘플의 완벽한 분리를 요구하지 않는다.

선형 분리 가능성의 중요한 특성은 특징 표현(Feature Representation)에 대한 의존성(Dependency)이다. 원래의 입력 공간에서 선형 분리 가능하지 않은 데이터셋도 적절한 변환(Transformation)을 수행한 이후에는 분리 가능해질 수 있다. 예를 들어, 상호작용 항(Interaction Term), 다항식 특징(Polynomial Feature), 거리 기반 측정값(Distance-Based Measurement)을 도입하면 원래의 변수만으로 표현하기 어려운 관계를 드러낼 수 있다. 따라서 특징 공학(Feature Engineering)은 선형 분류 모델의 실질적인 표현 능력을 확장할 수 있다.

배타적 논리합 문제는 특징 변환(Feature Transformation)이 겉으로 드러나는 선형 분리 불가능성(Linear Inseparability)을 어떻게 극복할 수 있는지를 보여준다. 두 이진 입력의 곱(Product)을 나타내는 추가적인 특징을 도입하면 분류 문제의 기하학적 구조(Geometry)가 변경된다. 이렇게 확장된 특징 공간(Expanded Feature Space)에서는 적절한 초평면을 사용하여 양성 범주와 음성 범주를 분리할 수 있다. 결과적으로 분류기는 변환된 특징(Transformed Feature)에 대해서는 선형성을 유지하지만, 원래의 입력 공간에서는 비선형 관계를 표현한다.

다층 퍼셉트론(Multilayer Perceptron, MLP)은 중간 특징 변환(Intermediate Feature Transformation)을 자동으로 학습함으로써 비선형 분류 문제(Nonlinear Classification Problem)를 해결하기 위한 더욱 유연한 메커니즘을 제공한다. 은닉층(Hidden Layer)은 가중합(Weighted Summation)과 비선형 활성화 함수(Nonlinear Activation Function)를 결합하여 원래 입력 데이터의 새로운 표현을 구성한다. 이후의 계층은 이러한 학습된 표현(Learned Representation)을 사용하여 분류를 수행할 수 있으며, 분리 불가능한 입력 분포(Non-Separable Input Distribution)를 더욱 쉽게 분리할 수 있는 특징 공간으로 변환할 수 있다.

비선형 활성화 함수는 이러한 변환 과정에서 필수적이다. 비선형 연산(Nonlinear Operation)이 없는 여러 아핀 변환은 수학적으로 단일 아핀 변환(Single Affine Transformation)과 동일하기 때문이다. 따라서 단순히 선형 계층(Linear Layer)의 수를 증가시키는 것만으로는 선형 분리 가능성의 근본적인 제약을 극복할 수 없다. 비선형 활성화 함수를 도입하면 신경망은 원래의 입력 공간에서 단일 초평면으로 표현할 수 없는 복잡한 결정 영역(Complex Decision Region)을 구성할 수 있다.

실용적인 딥러닝 시스템(Deep Learning System)에서 선형 분리 가능성은 원시 입력 데이터(Raw Input Data)에서 직접 분석되기보다는 학습된 표현 공간(Learned Representation Space) 내부에서 분석되는 경우가 많다. 심층 신경망(Deep Neural Network)은 이미지(Image), 센서 측정값(Sensor Measurement), 텍스트(Text)를 향상된 클래스 분리(Class Separation) 특성을 나타내는 고차원 특징 벡터(High-Dimensional Feature Vector)로 변환할 수 있다. 앞선 신경망이 충분히 유용한 표현을 학습한 경우, 이후의 비교적 단순한 선형 분류 계층(Linear Classification Layer)은 정확한 예측을 생성할 수 있다.

그러나 학습 데이터에 대한 완벽한 선형 분리(Perfect Linear Separation)를 달성한다고 해서 이전에 관측되지 않은 사례(Unseen Example)에 대한 신뢰할 수 있는 성능이 보장되는 것은 아니다. 고차원 특징 공간(High-Dimensional Feature Space)은 모델이 우연히 나타난 패턴(Incidental Pattern)이나 잡음(Noise)을 활용하여 학습 샘플을 분리할 수 있도록 할 수 있다. 이러한 동작은 과적합(Overfitting)과 낮은 일반화 성능(Poor Generalization)으로 이어질 수 있다. 따라서 선형 분리 가능성을 평가할 때는 원래의 학습 데이터셋을 넘어서는 예측 성능을 평가하는 검증 절차(Validation Procedure)가 함께 수행되어야 한다.

선형 분리 가능성에 대한 실용적 분석(Practical Analysis)은 엔지니어가 적절한 모델 아키텍처를 선택하는 데 도움을 줄 수 있다. 단순한 선형 분류기가 만족스러운 검증 성능(Validation Performance)을 달성하는 경우 추가적인 은닉층을 도입하는 것은 계산 요구사항(Computational Requirement)을 증가시키면서 제한적인 이점만 제공할 수 있다. 반대로 비선형 특징 관계(Nonlinear Feature Relationship)와 관련된 지속적인 분류 오차(Persistent Classification Error)는 특징 변환, 다층 아키텍처(Multilayer Architecture), 또는 대안적인 분류 방법(Alternative Classification Method)이 필요함을 나타낼 수 있다.

선형 분리 가능성은 계산 효율성(Computational Efficiency), 해석 가능성(Interpretability), 운영 신뢰성(Operational Reliability)이 중요한 산업 인공지능 응용 분야(Industrial Artificial Intelligence Application)에서 특히 중요하다. 예를 들어, 온도(Temperature), 압력(Pressure), 진동(Vibration) 측정값을 사용하여 장비의 정상 상태(Normal Condition)와 비정상 상태(Abnormal Condition)를 구분하는 작업은 안정적인 운영 조건(Stable Operating Condition)에서 선형 경계를 통해 수행할 수 있다. 그러나 이러한 측정값 사이에 더욱 복잡한 상호작용이 존재하는 경우 다양한 환경에서 신뢰할 수 있는 분류를 달성하기 위해 비선형 모델(Nonlinear Model)이 필요할 수 있다.

선형 분리 가능성을 이해하는 것은 단일 뉴런 모델(Single Neuron Model)과 더욱 발전된 신경망 아키텍처(Advanced Neural Network Architecture) 사이의 개념적 연결(Conceptual Bridge)을 확립한다. 이는 특정 분류 작업이 단순한 퍼셉트론을 사용하여 해결될 수 있는 이유, 다른 작업이 비선형 변환(Nonlinear Transformation)을 필요로 하는 이유, 그리고 학습된 특징 표현(Learned Feature Representation)이 분류 능력(Classification Capability)을 향상시키는 방식을 설명한다. 이러한 원리는 퍼셉트론 학습 규칙(Perceptron Learning Rule), 로지스틱 뉴런(Logistic Neuron), 다층 퍼셉트론(Multilayer Perceptron), 보편 근사 이론(Universal Approximation Theory)을 학습하기 위한 필수적인 기반을 제공한다.

## 02.03 Perceptron Learning Rule [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

퍼셉트론 학습 규칙(Perceptron Learning Rule)은 인공 신경망(Artificial Neural Network)을 학습시키기 위해 개발된 가장 초기의 기본적인 알고리즘(Algorithm) 중 하나이다. 프랭크 로젠블랫(Frank Rosenblatt)이 도입한 이 학습 규칙은 분류 오차(Classification Error)를 기반으로 단일 인공 뉴런(Single Artificial Neuron)의 가중치(Weight)와 편향(Bias)을 조정하기 위한 체계적인 메커니즘을 확립한다. 주요 목적은 서로 다른 목표 범주(Target Category)에 속하는 입력 샘플을 올바르게 분리하는 선형 결정 경계(Linear Decision Boundary)를 찾아내는 것이다.

퍼셉트론 학습 규칙은 각 학습 사례(Training Example)가 입력 특징 벡터(Input Feature Vector)와 대응하는 목표 레이블(Target Label)로 구성되는 지도학습 프레임워크(Supervised Learning Framework) 내에서 동작한다. 알고리즘은 퍼셉트론이 생성한 예측 출력(Predicted Output)을 기대 목표값(Expected Target Value)과 비교한다. 두 값 사이에 불일치(Discrepancy)가 발생할 때마다 내부 매개변수(Internal Parameter)를 수정하여 이후 학습 사례에 대한 모델의 분류 동작(Classification Behavior)을 개선한다.

퍼셉트론 학습 규칙의 수학적 기반은 가중합(Weighted Sum)의 계산에서 시작된다. 입력 벡터(Input Vector) x, 가중치 벡터(Weight Vector) w, 편향 매개변수(Bias Parameter) b가 주어지면 사전 활성화 값(Pre-Activation Value)은 z = wᵀx + b로 계산된다. 이 값은 모든 입력 특징(Input Feature)의 결합된 기여도를 나타내며, 임계값 기반 활성화 함수(Threshold-Based Activation Function)에 의해 처리된 이후 분류 결과(Classification Outcome)를 결정한다.

일반적인 이진 퍼셉트론(Binary Perceptron)에서 활성화 함수(Activation Function)는 사전 활성화 값이 0보다 크거나 같을 때 1을 출력하고, 그렇지 않은 경우 0을 출력한다. 이러한 이산 출력(Discrete Output)은 입력 샘플의 예측 클래스(Predicted Class)를 나타낸다. 임계값 연산(Threshold Operation)은 입력 특징 공간(Input Feature Space)을 방정식 wᵀx + b = 0으로 정의되는 선형 결정 경계에 의해 분리된 두 영역으로 나눈다.

학습 과정(Learning Process)은 가중치 벡터와 편향 매개변수를 초기화(Initialization)하는 것에서 시작된다. 고전적 퍼셉트론(Classical Perceptron)의 경우 이러한 매개변수는 0 또는 작은 수치 값으로 초기화할 수 있다. 다층 신경망(Multilayer Neural Network)과 달리 단일 퍼셉트론은 은닉 유닛(Hidden Unit) 사이의 대칭성을 깨기 위한 무작위 초기화(Random Initialization)를 필요로 하지 않는다. 초기 매개변수(Initial Parameter)는 학습 사례에 반복적으로 노출되면서 점진적으로 수정되는 초기 결정 경계(Initial Decision Boundary)를 형성한다.

각 학습 반복(Training Iteration) 과정에서 입력 샘플(Input Sample)이 퍼셉트론에 제공되며, 현재 매개변수(Current Parameter)를 사용하여 예측 출력을 계산한다. 예측 오차(Prediction Error)는 목표 레이블에서 예측 출력을 빼는 방식으로 결정되며, e = y − ŷ로 표현된다. 이진 레이블(Binary Label)이 0과 1로 표현되는 경우 이러한 오차는 −1, 0, +1이라는 세 가지 가능한 값 중 하나를 갖는다.

예측 오차가 0인 경우 퍼셉트론은 현재 학습 샘플(Training Sample)을 올바르게 분류한 것이므로 매개변수 조정(Parameter Adjustment)이 필요하지 않다. 예측 오차가 0이 아닌 경우 학습 알고리즘(Learning Algorithm)은 분류 오차의 방향에 따라 가중치와 편향을 수정한다. 이러한 선택적 갱신 메커니즘(Selective Update Mechanism)은 고전적 퍼셉트론을 미분 가능한 목적 함수(Differentiable Objective Function)를 지속적으로 최적화하는 학습 알고리즘과 구분하는 특징이다.

가중치 갱신 규칙(Weight Update Rule)은 수학적으로 w_new = w_old + η(y − ŷ)x로 표현된다. 여기서 η는 학습률(Learning Rate), y는 목표 레이블(Target Label), ŷ는 예측 출력(Predicted Output)을 나타낸다. 각 가중치는 예측 오차와 대응하는 입력 특징에 비례하여 조정된다. 이러한 수학적 표현(Mathematical Formulation)을 통해 개별 입력 변수(Input Variable)는 매개변수 보정(Parameter Correction)의 크기와 방향에 영향을 미칠 수 있다.

편향 매개변수(Bias Parameter)는 이에 대응하는 식인 b_new = b_old + η(y − ŷ)를 사용하여 갱신된다. 개별 가중치와 달리 편향 조정(Bias Adjustment)은 입력 특징의 수치 값에 직접적으로 의존하지 않는다. 편향의 주요 기능은 결정 경계의 위치를 이동시키는 것이며, 이를 통해 퍼셉트론은 가중치 벡터의 방향(Orientation) 변화와 독립적으로 분류 임계값(Classification Threshold)을 수정할 수 있다.

학습률(Learning Rate)은 각 갱신의 크기를 제어하는 양의 수치 매개변수(Positive Numerical Parameter)이다. 높은 학습률은 더 큰 매개변수 보정(Parameter Correction)을 발생시키는 반면, 낮은 학습률은 더욱 점진적인 변화를 발생시킨다. 0으로 초기화하고 일정한 양의 학습률(Constant Positive Learning Rate)을 사용하는 고전적 퍼셉트론에서는 학습률의 변경이 주로 매개변수의 크기를 재조정(Rescaling)하며, 반드시 분류 결정(Classification Decision)의 순서를 변화시키는 것은 아니다.

두 개의 입력 특징, 각각 0.2와 −0.1인 초기 가중치(Initial Weight), 0의 편향, 0.1의 학습률을 갖는 퍼셉트론을 고려할 수 있다. 입력 벡터가 1과 2라는 값을 포함하고 기대 목표 레이블(Expected Target Label)이 0이라고 가정한다. 사전 활성화 값은 0.2 × 1 − 0.1 × 2 = 0이 된다. 지정된 임계값 규칙(Threshold Convention)에 따라 퍼셉트론은 1을 예측 출력으로 생성하므로 분류 오차(Classification Error)가 발생한다.

기대 출력(Expected Output)이 0이고 예측 출력(Predicted Output)이 1이므로 예측 오차는 −1이다. 퍼셉트론 학습 규칙을 적용하면 첫 번째 가중치는 0.1로, 두 번째 가중치는 −0.3으로, 편향은 −0.1로 변경된다. 동일한 입력을 다시 평가하면 사전 활성화 값은 −0.6이 되며, 올바른 분류 출력(Classification Output)인 0을 생성한다. 이러한 사례는 개별 분류 오차가 모델 매개변수(Model Parameter)를 직접적으로 수정하는 방식을 보여준다.

퍼셉트론 학습 규칙의 기하학적 해석(Geometric Interpretation)은 알고리즘의 동작에 대한 중요한 통찰을 제공한다. 각각의 매개변수 갱신(Parameter Update)은 입력 특징 공간 내부에서 분리 초평면(Separating Hyperplane)의 방향 또는 위치를 수정한다. 양성 샘플(Positive Sample)이 잘못 분류된 경우 갱신은 해당 샘플의 사전 활성화 반응(Pre-Activation Response)을 증가시킨다. 반대로 음성 샘플(Negative Sample)이 잘못 분류된 경우 갱신은 해당 샘플의 사전 활성화 반응을 감소시킨다.

보정 크기(Correction Magnitude)는 잘못 분류된 입력 샘플(Misclassified Input Sample)의 수치적 특성(Numerical Characteristic)에 부분적으로 의존한다. 표준 학습 규칙(Standard Learning Rule)에서 절댓값(Absolute Value)이 더 큰 특징은 더 큰 가중치 조정(Weight Adjustment)에 기여한다. 따라서 특징 스케일링(Feature Scaling)의 차이는 학습 과정의 진행 경로(Learning Trajectory)에 영향을 미칠 수 있다. 적절한 입력 표준화(Input Standardization)는 수치적 동작(Numerical Behavior)을 개선하고 개별 특징의 크기에 대한 과도한 의존성을 줄일 수 있다.

전체 학습 과정(Complete Training Process)은 일반적으로 학습 데이터셋(Training Dataset)을 반복적으로 순회하는 방식으로 이루어지며, 각각의 완전한 순회를 에포크(Epoch)라고 한다. 하나의 에포크 동안 퍼셉트론은 개별 학습 샘플을 평가하고 분류 오차가 발생할 때마다 즉시 매개변수를 갱신한다. 이러한 샘플 단위 조정 메커니즘(Sample-by-Sample Adjustment Mechanism)은 개별 관측값(Individual Observation)이 제공될 때마다 매개변수 갱신을 수행할 수 있으므로 일반적으로 온라인 학습(Online Learning)이라고 한다.

학습은 퍼셉트론이 분류 오차 없이 전체 에포크를 완료하거나 사전에 정의된 최대 반복 횟수(Maximum Number of Iterations)에 도달할 때까지 지속된다. 오차 없는 에포크(Error-Free Epoch)는 현재 매개변수가 학습 데이터셋의 모든 샘플을 올바르게 분류한다는 것을 의미한다. 데이터가 선형 분리 가능(Linearly Separable)하지 않은 경우 고전적 알고리즘이 무한정 갱신을 지속할 수 있으므로 최대 에포크 제한(Maximum Epoch Limit)을 설정하는 것이 특히 중요하다.

대안적인 수학적 표현(Alternative Mathematical Formulation)은 0과 1 대신 −1과 +1로 표현되는 이진 클래스 레이블(Binary Class Label)을 사용한다. 이러한 규칙에서 y(wᵀx + b)가 0보다 작거나 같은 경우 해당 샘플은 잘못 분류되었거나 결정 경계 위에 위치한 것으로 간주된다. 이에 대응하는 갱신 규칙은 w_new = w_old + ηyx 및 b_new = b_old + ηy가 되며, 이는 이론적 분석(Theoretical Analysis)에서 자주 사용되는 간결한 수학적 표현을 제공한다.

퍼셉트론 수렴 정리(Perceptron Convergence Theorem)는 이러한 학습 알고리즘에 대한 중요한 수학적 보장(Mathematical Guarantee)을 확립한다. 유한한 학습 데이터셋(Finite Training Dataset)이 엄격하게 선형 분리 가능(Strictly Linearly Separable)한 경우 고전적 퍼셉트론 학습 규칙은 유한한 횟수의 분류 오류 이후 분리 초평면을 찾아낼 수 있다. 이 정리는 적절한 조건에서 개별 분류 오차를 기반으로 반복적으로 수행되는 국소적 보정(Local Correction)이 전체적으로 일관된 분류 해(Classification Solution)를 생성할 수 있음을 입증한다.

수렴 동작(Convergence Behavior)은 분류 마진(Classification Margin) 및 입력 특징 벡터의 크기(Magnitude)와 밀접하게 관련되어 있다. 표준적인 가정(Standard Assumption)하에서 최대 오류 횟수(Maximum Number of Mistakes)는 최대 입력 노름(Maximum Input Norm)과 기하학적 분리 마진(Geometric Separation Margin) 사이의 비율을 사용하여 상한을 설정할 수 있다. 일반적으로 더 큰 분리 마진을 갖는 데이터셋은 클래스 사이의 마진이 매우 좁은 데이터셋보다 유리한 이론적 수렴 한계(Theoretical Convergence Bound)를 제공한다.

그러나 퍼셉트론 수렴 정리는 결과적으로 생성된 결정 경계가 분류 마진을 최대화한다는 것을 보장하지 않는다. 여러 분리 초평면이 동일한 학습 데이터셋을 올바르게 분류할 수 있으며, 퍼셉트론은 초기화(Initialization)와 샘플 제시 순서(Sample Presentation Order)에 따라 서로 다른 해(Solution)로 수렴할 수 있다. 이러한 특성은 퍼셉트론을 경성 마진 서포트 벡터 머신(Hard-Margin Support Vector Machine)과 같은 최대 마진 분류 방법(Maximum-Margin Classification Method)과 구분한다.

학습 데이터셋이 선형 분리 가능하지 않은 경우 고전적 퍼셉트론 학습 규칙은 오차 없는 구성(Error-Free Configuration)에 도달하지 못한 채 반복적으로 매개변수를 수정할 수 있다. 하나의 샘플에 대한 분류를 보정하는 과정에서 이전에 올바르게 분류되었던 다른 샘플이 잘못 분류될 수 있다. 이러한 동작은 반드시 학습 알고리즘의 잘못된 구현(Incorrect Implementation)을 의미하는 것이 아니라 모델 아키텍처(Model Architecture)의 한계를 반영한다.

포켓 알고리즘(Pocket Algorithm)은 선형 분리 불가능한 데이터셋(Non-Separable Dataset)에 대한 퍼셉트론의 동작을 개선하기 위한 하나의 접근 방식을 제공한다. 가장 최근에 갱신된 매개변수만 유지하는 대신, 관측된 분류 성능(Classification Performance)이 가장 우수한 매개변수 구성(Parameter Configuration)을 보존한다. 이러한 접근 방식은 선형 분류기(Linear Classifier)의 표현 한계(Representational Limitation)를 제거하지는 못하지만, 이후의 매개변수 갱신으로 인해 최종 모델의 성능이 불필요하게 저하되는 것을 방지할 수 있다.

평균 퍼셉트론(Averaged Perceptron)은 전체 학습 과정에서 나타난 매개변수 구성의 평균(Average)을 계산하는 또 다른 확장 방법을 제공한다. 평균화(Averaging)는 개별 학습 사례에 대한 민감도(Sensitivity)를 줄이고 더욱 안정적인 예측(Stable Prediction)을 생성할 수 있으며, 특히 학습 데이터가 잡음(Noise)이나 중첩된 클래스 분포(Overlapping Class Distribution)를 포함하는 경우 유용하다. 이러한 확장 방법은 자연어 처리(Natural Language Processing, NLP)와 순차 예측(Sequential Prediction)을 포함하는 실용적인 기계학습 작업에 적용되어 왔다.

최적화 관점(Optimization Perspective)에서 퍼셉트론 학습 규칙은 구간별 선형 퍼셉트론 손실 함수(Piecewise Linear Perceptron Loss)를 통해 해석할 수 있다. 레이블이 −1과 +1로 표현되는 경우 손실(Loss)은 L = max(0, −yz)로 표현할 수 있으며, 여기서 z는 사전 활성화 값(Pre-Activation Value)을 나타낸다. 매개변수 갱신은 잘못 분류된 샘플에 대한 부분 기울기 기반 보정(Subgradient-Based Correction)에 해당하며, 결정 경계 위에 직접 위치한 샘플에 대해서는 적절한 부분 기울기(Subgradient)를 선택한다.

이러한 해석은 고전적 퍼셉트론 학습(Classical Perceptron Learning)과 현대 최적화 방법(Modern Optimization Method) 사이의 연결을 확립한다. 그러나 퍼셉트론은 불연속적인 임계값 활성화 함수(Discontinuous Threshold Activation Function)를 직접 미분하지 않는다. 대신 갱신 메커니즘(Update Mechanism)은 분류 오차 또는 이에 상응하는 대리 목적 함수(Surrogate Objective)를 통해 동작한다. 이러한 차이는 퍼셉트론 학습을 경사하강법(Gradient Descent), 로지스틱 회귀(Logistic Regression), 역전파 기반 신경망 학습(Backpropagation-Based Neural Network Training)과 비교할 때 중요하다.

로지스틱 뉴런(Logistic Neuron)은 경성 임계값 활성화 함수(Hard Threshold Activation Function)를 미분 가능한 시그모이드 함수(Differentiable Sigmoid Function)로 대체함으로써 고전적 퍼셉트론을 확장한다. 이러한 수정은 연속적인 확률 추정(Continuous Probability Estimation)을 가능하게 하며, 이진 교차 엔트로피(Binary Cross-Entropy)와 같은 미분 가능한 손실 함수(Differentiable Loss Function)를 통한 최적화를 지원한다. 고전적 퍼셉트론과 달리 로지스틱 모델(Logistic Model)은 학습 샘플이 이미 올바르게 분류된 경우에도 유의미한 학습 신호(Learning Signal)를 수신할 수 있다.

퍼셉트론 학습 규칙은 특수한 딥러닝 프레임워크(Deep Learning Framework)를 필요로 하지 않고 기본적인 수치 연산(Numerical Operation)을 사용하여 효율적으로 구현할 수 있다. 실용적인 구현(Practical Implementation)에는 매개변수 초기화(Parameter Initialization), 가중합(Weighted Summation), 임계값 활성화(Threshold Activation), 예측 오차 계산(Prediction Error Calculation), 매개변수 갱신(Parameter Update), 에포크 기반 종료 조건(Epoch-Based Stopping Condition)이 필요하다. 이러한 연산은 일반적인 프로그래밍 언어(Programming Language) 또는 넘파이(NumPy)와 같은 수치 계산 라이브러리(Numerical Computing Library)를 사용하여 구현할 수 있다.

구현 과정에서 엔지니어는 입력 벡터와 가중치 벡터의 차원(Dimension)이 일치하는지, 목표 레이블이 선택된 인코딩 규칙(Encoding Convention)을 따르는지, 활성화 임계값(Activation Threshold)이 갱신 규칙과 일치하는지를 검증해야 한다. 에포크별 분류 오차를 모니터링(Monitoring)하는 것은 구현 문제(Implementation Issue), 수렴 동작(Convergence Behavior), 학습 데이터셋과 관련된 잠재적 한계(Potential Limitation)를 식별하기 위한 직관적인 진단 메커니즘(Diagnostic Mechanism)을 제공한다.

개별 학습 샘플을 처리하는 계산 복잡도(Computational Complexity)는 대략 O(d)이며, 여기서 d는 입력 특징의 수를 나타낸다. n개의 샘플을 포함하는 데이터셋을 E개의 에포크에 걸쳐 학습하는 경우 전체 계산 복잡도(Overall Computational Complexity)는 대략 O(End)이다. 모델은 O(d)의 매개변수 저장 공간(Parameter Storage)만을 필요로 하므로 퍼셉트론은 경량 분류 작업(Lightweight Classification Task)과 자원이 제한된 컴퓨팅 환경(Resource-Constrained Computing Environment)에 특히 적합하다.

산업 인공지능 응용 분야(Industrial Artificial Intelligence Application)에서 퍼셉트론 학습은 센서 측정값(Sensor Measurement), 장비 운영 상태(Equipment Operating Condition), 기본적인 품질 검사 결정(Quality Inspection Decision)과 관련된 이진 분류 작업(Binary Classification Task)을 위한 효율적인 기준 모델(Baseline Model)을 제공할 수 있다. 낮은 계산 요구사항(Computational Requirement)과 투명한 매개변수 갱신 메커니즘은 더욱 복잡한 신경망 아키텍처를 도입하기 전에 단순한 선형 모델(Linear Model)이 운영 요구사항(Operational Requirement)을 충족할 수 있는지를 평가하는 데 유용하다.

퍼셉트론 학습 규칙의 역사적 및 기술적 중요성(Historical and Technical Significance)은 직접적인 분류 능력(Classification Capability)을 넘어선다. 퍼셉트론 학습 규칙은 계산 모델(Computational Model)이 관측된 오차(Observed Error)에 의해 유도되는 체계적인 매개변수 조정을 통해 자신의 동작을 개선할 수 있다는 기본 원리를 도입하였다. 이러한 원리는 현대 지도학습(Supervised Learning), 확률적 최적화(Stochastic Optimization), 적응형 신호 처리(Adaptive Signal Processing), 그리고 점차 정교해지는 인공 신경망의 학습에서 여전히 핵심적인 역할을 수행한다.

퍼셉트론 학습 규칙(Perceptron Learning Rule)을 이해하는 것은 로지스틱 뉴런(Logistic Neuron), 미분 가능한 활성화 함수(Differentiable Activation Function), 손실 함수(Loss Function), 경사하강법(Gradient Descent), 다층 퍼셉트론 아키텍처(Multilayer Perceptron Architecture)를 학습하기 위한 필수적인 기반을 확립한다. 퍼셉트론 학습 규칙의 수학적 단순성(Mathematical Simplicity)은 예측 오차와 매개변수 갱신 사이의 관계를 특히 명확하게 보여준다. 동시에 이러한 학습 규칙의 한계는 현대 딥러닝 시스템이 비선형 표현(Nonlinear Representation), 미분 가능한 계산 구조(Differentiable Computational Structure), 더욱 발전된 최적화 메커니즘(Advanced Optimization Mechanism)을 필요로 하는 이유를 설명한다.

## 02.04 Logistic Neuron and Sigmoid [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

로지스틱 뉴런(Logistic Neuron)은 가중 입력(Weighted Input)을 출력으로 변환하기 위한 연속적이고 미분 가능한 메커니즘을 도입한 고전적 퍼셉트론(Classical Perceptron)의 중요한 확장 모델이다. 경성 임계값 함수(Hard Threshold Function)를 통해 이산적인 분류 결정(Discrete Classification Decision)을 생성하는 퍼셉트론과 달리, 로지스틱 뉴런은 시그모이드 활성화 함수(Sigmoid Activation Function)를 사용하여 0과 1 사이의 연속적인 값을 생성한다. 이러한 수정은 기울기 기반 학습(Gradient-Based Learning)의 기반을 확립한다.

로지스틱 뉴런의 계산 구조(Computational Structure)는 입력 벡터(Input Vector), 가중치 벡터(Weight Vector), 편향 매개변수(Bias Parameter), 시그모이드 활성화 함수(Sigmoid Activation Function)로 구성된다. 입력 벡터 x, 가중치 w, 편향 b가 주어지면 뉴런은 먼저 사전 활성화 값(Pre-Activation Value)을 z = wᵀx + b로 계산한다. 이러한 아핀 변환(Affine Transformation)은 개별 입력 특징(Input Feature)의 기여도를 하나의 스칼라 값(Scalar Value)으로 결합하며, 이후 시그모이드 함수에 의해 변환되어 최종 출력(Final Output)을 생성한다.

시그모이드 활성화 함수(Sigmoid Activation Function)는 수학적으로 σ(z) = 1 / (1 + exp(−z))로 정의된다. 이 함수는 임의의 유한한 실수 입력(Real-Valued Input)을 엄격하게 0과 1 사이에 위치하는 출력으로 변환한다. 큰 양의 입력(Positive Input)은 1에 가까워지는 출력을 생성하는 반면, 큰 음의 입력(Negative Input)은 0에 가까워지는 출력을 생성한다. 입력이 정확히 0인 경우 시그모이드 함수는 0.5를 출력하며, 이진 분류 결정(Binary Classification Decision)을 위한 자연스러운 중간값(Midpoint)을 형성한다.

시그모이드 함수의 특징적인 S자형 반응(S-Shaped Response)은 낮은 활성화 상태(Low Activation State)와 높은 활성화 상태(High Activation State) 사이에서 점진적인 전환(Gradual Transition)을 제공한다. 지정된 경계에서 출력이 급격하게 변경되는 경성 임계값 함수(Hard Threshold Function)와 달리, 시그모이드 함수는 입력의 변화에 연속적으로 반응한다. 이러한 매끄러운 동작(Smooth Behavior)은 가중치, 편향 또는 입력 특징의 작은 변화가 로지스틱 뉴런의 출력에 대응하는 변화를 발생시킬 수 있도록 한다.

로지스틱 뉴런의 출력은 모델이 적절한 확률적 목적 함수(Probabilistic Objective)를 사용하여 학습된 경우 양성 클래스(Positive Class)에 속할 추정 확률(Estimated Probability)로 해석할 수 있다. 예를 들어, 0.8이라는 출력은 양성 클래스에 속할 추정 확률이 80%임을 나타낸다. 그러나 이러한 해석의 신뢰성(Reliability)은 학습 데이터(Training Data)의 품질, 모델의 적합성(Model Suitability), 그리고 예측의 확률 보정(Calibration)에 따라 달라진다.

로지스틱 뉴런(Logistic Neuron)과 로지스틱 회귀(Logistic Regression) 사이의 관계는 특히 중요하다. 이진 교차 엔트로피(Binary Cross-Entropy)를 사용하여 이진 분류(Binary Classification)를 수행하도록 학습된 단일 로지스틱 뉴런은 수학적으로 표준 이진 로지스틱 회귀 모델(Binary Logistic Regression Model)과 동일하다. 두 접근 방식 모두 입력 변수(Input Variable)의 아핀 결합(Affine Combination)에 시그모이드 함수를 적용하여 목표 클래스(Target Class)의 조건부 확률(Conditional Probability)을 추정한다. 다만 신경망 용어(Neural Network Terminology)에서는 계산 유닛(Computational Unit) 자체를 강조한다.

로지스틱 뉴런은 로그 오즈(Log-Odds)의 개념을 통해 자연스러운 해석을 제공한다. p가 양성 클래스의 추정 확률을 나타내는 경우 오즈(Odds)의 로그는 log(p / (1 − p)) = wᵀx + b로 표현할 수 있다. 이러한 관계는 뉴런이 로그 오즈를 입력 변수의 아핀 함수(Affine Function)로 모델링하는 반면, 시그모이드 함수는 이러한 값을 범위가 제한된 확률 표현(Bounded Probability Representation)으로 변환한다는 것을 보여준다.

고정된 확률 임계값(Fixed Probability Threshold)을 사용하는 경우 로지스틱 뉴런의 결정 경계(Decision Boundary)는 원래의 입력 특징 공간(Original Input Feature Space)에서 선형성을 유지한다. 일반적인 임계값인 0.5를 사용하는 경우 결정 경계는 wᵀx + b = 0으로 정의된다. 시그모이드 함수 자체는 비선형(Nonlinear)이지만 단조 특성(Monotonic Behavior)을 갖기 때문에 단일 로지스틱 뉴런은 배타적 논리합 문제(XOR Problem)와 같이 비선형 결정 경계(Nonlinear Decision Boundary)를 필요로 하는 분류 문제를 독립적으로 해결할 수 없다.

시그모이드 함수의 가장 중요한 수학적 특성(Mathematical Property) 중 하나는 미분 가능성(Differentiability)이다. 시그모이드 함수의 도함수(Derivative)는 σ′(z) = σ(z)(1 − σ(z))로 간결하게 표현할 수 있다. 이러한 관계는 지수 표현(Exponential Expression)을 별도로 다시 계산하지 않고 활성화 출력(Activation Output)으로부터 직접 도함수를 계산할 수 있도록 한다. 이러한 수학적 단순성(Mathematical Simplicity)은 시그모이드 함수를 기울기 계산(Gradient Calculation)과 신경망 학습(Neural Network Training)에 편리하게 활용할 수 있도록 한다.

시그모이드 함수의 도함수는 사전 활성화 값(Pre-Activation Value)이 0일 때 최대값(Maximum Value)인 0.25에 도달한다. 입력값이 점차 큰 양수 또는 음수가 될수록 도함수는 0에 가까워진다. 따라서 뉴런은 활성화 범위(Activation Range)의 중심 부근에서 입력 변화(Input Variation)에 가장 민감하게 반응하며, 출력이 두 극단적인 확률값(Extreme Probability Value) 중 하나에 가까워질수록 점차 민감도(Sensitivity)가 감소한다.

로지스틱 뉴런을 학습시키기 위해서는 예측 확률(Predicted Probability)과 기대 목표 레이블(Expected Target Label) 사이의 불일치를 측정하는 목적 함수(Objective Function)가 필요하다. 이러한 목적으로 이진 교차 엔트로피(Binary Cross-Entropy)가 일반적으로 사용되며, L = −[y log(p) + (1 − y) log(1 − p)]로 표현할 수 있다. 여기서 y는 이진 목표값(Binary Target)을 나타내고, p는 예측 확률을 나타낸다. 이러한 목적 함수는 잘못된 예측(Incorrect Prediction), 특히 과도한 확신(Excessive Confidence)을 갖는 잘못된 예측에 더 큰 페널티(Penalty)를 부과한다.

시그모이드 활성화 함수와 이진 교차 엔트로피를 결합하면 특히 유용한 수학적 단순화(Mathematical Simplification)가 이루어진다. 사전 활성화 값에 대한 손실 함수의 도함수(Loss Derivative)는 p − y가 된다. 결과적으로 가중치 벡터에 대한 기울기(Weight Gradient)는 (p − y)x가 되며, 편향에 대한 기울기(Bias Gradient)는 p − y가 된다. 이러한 수학적 표현은 지도학습(Supervised Learning) 과정에서 매개변수 조정(Parameter Adjustment)을 계산하기 위한 효율적인 메커니즘을 제공한다.

경사하강법(Gradient Descent)은 계산된 손실 기울기(Loss Gradient)의 반대 방향으로 매개변수를 이동시킴으로써 로지스틱 뉴런의 매개변수를 갱신한다. 가중치 갱신(Weight Update)은 w_new = w_old − η(p − y)x로 표현할 수 있으며, 편향 갱신(Bias Update)은 b_new = b_old − η(p − y)가 된다. 학습률(Learning Rate) η는 각 조정의 크기를 결정하며, 이를 통해 모델은 학습 사례(Training Example)에 반복적으로 노출되면서 예측 성능을 점진적으로 개선할 수 있다.

고전적 퍼셉트론 학습 규칙(Classical Perceptron Learning Rule)과 달리 로지스틱 뉴런 학습(Logistic Neuron Training)은 입력 샘플이 올바르게 분류된 경우에도 0이 아닌 매개변수 갱신(Nonzero Parameter Update)을 생성할 수 있다. 예측 확률이 0.6인 양성 샘플(Positive Sample)은 0.5의 임계값을 기준으로 올바르게 분류되지만, 예측값은 여전히 목표값인 1과 차이가 있다. 결과적으로 생성되는 기울기는 모델이 단순히 이산적인 분류 오차(Discrete Classification Error)를 보정하는 것을 넘어 추정 확률을 개선하도록 유도한다.

예를 들어, 입력값이 각각 2와 1이고, 대응하는 가중치가 각각 0.4와 −0.2이며, 편향이 0.1인 로지스틱 뉴런을 고려할 수 있다. 계산된 사전 활성화 값은 0.7이며, 시그모이드 함수는 약 0.668의 출력을 생성한다. 기대 목표값(Expected Target)이 1인 경우 사전 활성화 값에 대한 손실 기울기는 약 −0.332가 된다. 이러한 기울기는 가중치와 편향을 조정하기 위한 연속적인 학습 신호(Continuous Learning Signal)를 제공한다.

이진 교차 엔트로피를 사용하여 학습되는 단일 로지스틱 뉴런의 최적화 목적 함수(Optimization Objective)는 가중치와 편향에 대해 볼록성(Convexity)을 갖는다. 이러한 특성은 로지스틱 회귀를 일반적으로 비볼록 최적화 지형(Nonconvex Optimization Landscape)을 갖는 다층 신경망(Multilayer Neural Network)과 구분한다. 그럼에도 불구하고 완벽하게 분리 가능한 학습 데이터(Perfectly Separable Training Data)는 정규화되지 않은 로지스틱 회귀(Unregularized Logistic Regression)의 매개변수가 유한한 최적해(Finite Optimal Solution)에 접근하지 못한 채 지속적으로 증가하도록 할 수 있으므로 실제 적용에서는 정규화(Regularization)가 중요하다.

시그모이드 함수는 활성화 포화(Activation Saturation)라고 알려진 현상도 나타낸다. 사전 활성화 값의 크기가 충분히 커지면 출력은 0 또는 1에 가까워지고 도함수는 극도로 작아진다. 다층 신경망에서 역전파(Backpropagation) 과정 중 이러한 작은 도함수를 반복적으로 곱하면 기울기 소실 문제(Vanishing Gradient Problem)가 발생하는 데 기여할 수 있으며, 이로 인해 앞쪽 계층(Earlier Layer)이 효과적인 학습 신호(Effective Learning Signal)를 수신하기 어려워진다.

적절한 특징 스케일링(Feature Scaling)과 매개변수 초기화(Parameter Initialization)는 조기 활성화 포화(Premature Activation Saturation)가 발생할 가능성을 줄일 수 있다. 입력 특징을 표준화(Standardization)하면 더욱 일관된 수치 범위(Numerical Range)를 유지하는 데 도움이 되며, 적절한 초기 가중치(Initial Weight)는 사전 활성화 값을 시그모이드 도함수가 유의미한 정보를 제공하는 영역 근처에 유지할 수 있다. 이러한 방법은 시그모이드 뉴런이 여러 상호 연결된 계층을 포함하는 더욱 깊은 계산 아키텍처(Deeper Computational Architecture)에 통합될 때 특히 중요하다.

수치 안정성(Numerical Stability)은 로지스틱 뉴런을 구현할 때 고려해야 하는 또 다른 중요한 요소이다. 극도로 작은 음의 입력에 대해 exp(−z)를 직접 계산하면 수치 오버플로(Numerical Overflow)가 발생할 수 있으며, 0에 가까운 확률의 로그를 계산하면 계산 오류(Computational Error)가 발생할 수 있다. 따라서 안정적인 구현(Stable Implementation)은 대안적인 수학적 표현(Alternative Mathematical Formulation), 특수 수치 함수(Specialized Numerical Function), 또는 일반적으로 로짓(Logit)이라고 하는 변환 이전의 사전 활성화 값을 직접 처리하는 손실 함수를 사용한다.

현대 기계학습 프레임워크(Machine Learning Framework)는 시그모이드 활성화와 이진 교차 엔트로피를 하나의 수치적으로 안정적인 연산(Numerically Stable Operation)으로 결합하는 경우가 많다. 예를 들어, 파이토치(PyTorch)는 원시 로짓(Raw Logit)을 입력으로 받아 필요한 계산을 내부적으로 수행하는 BCEWithLogitsLoss를 제공한다. 이러한 접근 방식은 학습 과정에서 불필요한 중간 확률 계산(Intermediate Probability Calculation)을 방지하고 수치 불안정성(Numerical Instability)을 줄인다. 추론(Inference) 과정에서 확률값이 필요한 경우에는 시그모이드 활성화를 별도로 적용할 수 있다.

수치 계산 라이브러리(Numerical Computing Library)를 사용한 로지스틱 뉴런의 구현에는 제한된 수의 기본 연산(Fundamental Operation)만 필요하다. 입력 벡터에 대응하는 가중치를 곱하고 편향을 더한 다음, 시그모이드 함수가 예측 확률을 생성한다. 이후 이진 교차 엔트로피와 관련 기울기(Associated Gradient)를 계산하여 매개변수를 갱신한다. 벡터화 구현(Vectorized Implementation)을 사용하면 행렬 연산(Matrix Operation)을 통해 여러 학습 샘플을 효율적으로 처리할 수 있다.

분류에 사용되는 확률 임계값(Probability Threshold)은 반드시 0.5로 고정될 필요는 없다. 실제 응용 분야에서는 위양성 예측(False-Positive Prediction)과 위음성 예측(False-Negative Prediction)의 상대적 비용(Relative Cost)에 따라 서로 다른 임계값을 선택할 수 있다. 임계값을 조정하면 학습된 가중치(Learned Weight)와 편향을 수정하지 않고도 분류 동작(Classification Behavior)을 변경할 수 있다. 이를 통해 동일한 로지스틱 뉴런이 다양한 운영 요구사항(Operational Requirement)과 의사결정 정책(Decision-Making Policy)을 지원할 수 있다.

로지스틱 뉴런은 이진 의사결정(Binary Decision)과 확률적 평가(Probabilistic Assessment)를 포함하는 산업 인공지능 응용 분야(Industrial Artificial Intelligence Application)에서 특히 유용하다. 로지스틱 뉴런은 장비 고장(Equipment Failure), 불량 제품(Defective Product), 비정상 센서 측정값(Abnormal Sensor Reading), 바람직하지 않은 운영 상태(Undesirable Operating Condition)가 발생할 가능성을 추정할 수 있다. 비교적 낮은 계산 요구사항(Computational Requirement)과 해석 가능한 매개변수 구조(Interpretable Parameter Structure)는 임베디드 프로세서(Embedded Processor) 및 엣지 컴퓨팅 장치(Edge Computing Device)에 배포되는 경량 분류 시스템(Lightweight Classification System)에 적합한 특성을 제공한다.

현대 심층 신경망(Deep Neural Network)은 은닉층(Hidden Layer)에서 정류 선형 유닛(Rectified Linear Unit, ReLU) 또는 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU)과 같은 활성화 함수를 자주 사용하지만, 시그모이드 함수는 여전히 이진 분류 출력(Binary Classification Output), 독립적인 다중 레이블 예측(Independent Multilabel Prediction), 게이팅 메커니즘(Gating Mechanism)에 광범위하게 활용된다. 장단기 기억 신경망(Long Short-Term Memory Network, LSTM)과 같은 순환 신경망 아키텍처(Recurrent Neural Network Architecture) 역시 정보 흐름(Information Flow)을 제어하기 위해 시그모이드 기반 게이트(Sigmoid-Based Gate)를 사용하며, 이는 유계 활성화 메커니즘(Bounded Activation Mechanism)의 지속적인 중요성을 보여준다.

로지스틱 뉴런(Logistic Neuron)과 시그모이드 활성화 함수(Sigmoid Activation Function)를 이해하는 것은 고전적 퍼셉트론 학습(Classical Perceptron Learning)과 현대의 미분 가능한 신경망 학습(Differentiable Neural Network Training) 사이의 필수적인 연결을 확립한다. 연속적인 활성화(Continuous Activation), 확률적 해석(Probabilistic Interpretation), 손실 기반 최적화(Loss-Based Optimization), 해석적으로 계산 가능한 기울기(Analytically Computable Gradient)의 결합은 더욱 정교한 학습 아키텍처(Learning Architecture)를 위한 수학적 기반을 제공한다. 이러한 원리는 다층 퍼셉트론(Multilayer Perceptron), 역전파(Backpropagation), 현대 딥러닝 시스템(Deep Learning System)을 이해하는 데 필수적이다.

## 02.05 Multilayer Perceptron Architecture

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

일반적으로 MLP로 약칭되는 다층 퍼셉트론(Multilayer Perceptron)은 여러 상호 연결된 계층을 통해 단일 퍼셉트론(Single Perceptron)의 계산 능력(Computational Capability)을 확장하는 순방향 인공 신경망(Feedforward Artificial Neural Network)이다. 아핀 변환(Affine Transformation)과 비선형 활성화 함수(Nonlinear Activation Function)를 결합함으로써 다층 퍼셉트론은 입력 변수(Input Variable)와 목표 출력(Target Output) 사이의 복잡한 관계를 표현할 수 있다. 이러한 아키텍처 원리(Architectural Principle)는 현대 딥러닝 시스템(Deep Learning System)의 근본적인 기반을 확립한다.

일반적인 다층 퍼셉트론 아키텍처(Multilayer Perceptron Architecture)는 입력층(Input Layer), 하나 이상의 은닉층(Hidden Layer), 출력층(Output Layer)으로 구성된다. 입력층은 수치적 특징 표현(Numerical Feature Representation)을 수신하는 반면, 은닉층은 연속적인 계산 변환(Computational Transformation)을 수행한다. 출력층은 최종 은닉 표현(Final Hidden Representation)을 클래스 확률(Class Probability), 연속적인 수치 값(Continuous Numerical Value), 다차원 출력(Multidimensional Output)과 같이 목표 작업(Target Task)에 적합한 예측 결과로 변환한다.

입력층(Input Layer)은 신경망에 제공되는 정보의 차원(Dimensionality)을 정의한다. 각 입력 유닛(Input Unit)은 일반적으로 개별 특징(Feature)에 대응하지만, 이러한 특징은 원시 측정값(Raw Measurement)이나 이전에 추출된 표현(Previously Extracted Representation)을 나타낼 수도 있다. 예를 들어, 산업 모니터링 시스템(Industrial Monitoring System)은 온도(Temperature), 진동(Vibration), 압력(Pressure), 전류(Electrical Current) 측정값을 수신할 수 있으며, 각 변수는 입력 벡터(Input Vector) 내에서 대응하는 위치를 차지한다.

은닉층(Hidden Layer)은 중간 표현(Intermediate Representation)을 학습하는 주요 계산 구성 요소(Computational Component)를 형성한다. 각 은닉 뉴런(Hidden Neuron)은 이전 계층으로부터 정보를 수신하고, 가중합(Weighted Sum)을 계산하며, 편향(Bias)을 더한 후 활성화 함수(Activation Function)를 적용한다. 각 은닉층 내부에 여러 뉴런을 구성함으로써 신경망은 입력 특징의 서로 다른 조합을 동시에 추출하고 점차 더욱 유용한 내부 표현(Internal Representation)을 구성할 수 있다.

일반적인 완전 연결 다층 퍼셉트론(Fully Connected MLP)에서 하나의 계산 계층(Computational Layer)에 속하는 모든 뉴런은 이전 계층의 모든 유닛으로부터 입력을 수신한다. 각 연결에는 수신 뉴런(Receiving Neuron)에 대한 기여도를 결정하는 학습 가능한 가중치(Trainable Weight)가 연결되어 있다. 이러한 밀집 연결성(Dense Connectivity)은 특징 사이의 유연한 상호작용(Flexible Interaction)을 가능하게 하지만, 인접 계층(Adjacent Layer)의 차원과 너비가 증가함에 따라 학습 가능한 매개변수(Trainable Parameter)의 수도 증가시킨다.

개별 계층의 수학적 연산(Mathematical Operation)은 h⁽ˡ⁾ = f⁽ˡ⁾(W⁽ˡ⁾h⁽ˡ⁻¹⁾ + b⁽ˡ⁾)로 표현할 수 있다. 여기서 W는 가중치 행렬(Weight Matrix), b는 편향 벡터(Bias Vector), f는 활성화 함수(Activation Function)를 나타낸다. 위첨자(Superscript) l은 현재 계층을 식별한다. 초기 표현(Initial Representation) h⁽⁰⁾은 원래의 입력 벡터(Original Input Vector)에 해당하며, 이후의 표현은 이러한 변환을 반복적으로 적용함으로써 계산된다.

완전 연결 계층(Fully Connected Layer)의 가중치 행렬(Weight Matrix)은 인접 계층 사이에서 정보가 전달되는 방식을 결정한다. 이전 계층이 m개의 유닛을 포함하고 현재 계층이 n개의 뉴런을 포함하는 경우 가중치 행렬은 n × m의 차원을 가지며, 편향 벡터는 n개의 요소(Element)를 포함한다. 결과적으로 해당 계층의 전체 학습 가능한 매개변수 수는 nm + n이 되며, 이를 통해 아키텍처 차원(Architectural Dimension)과 매개변수 복잡도(Parameter Complexity) 사이에 직접적인 관계가 형성된다.

예를 들어, 네 개의 입력 특징(Input Feature), 여덟 개의 뉴런을 포함하는 첫 번째 은닉층(First Hidden Layer), 여섯 개의 뉴런을 포함하는 두 번째 은닉층(Second Hidden Layer), 두 개의 뉴런을 포함하는 출력층(Output Layer)으로 구성된 다층 퍼셉트론을 고려할 수 있다. 세 개의 계산 계층은 각각 40개, 54개, 14개의 학습 가능한 매개변수를 포함한다. 따라서 전체 신경망은 총 108개의 학습 가능한 매개변수를 포함하며, 이는 신경망 너비(Network Width)와 연결성(Connectivity)이 아키텍처의 전체 매개변수 요구사항(Parameter Requirement)을 결정하는 방식을 보여준다.

입력층에서 은닉층을 거쳐 출력층으로 정보가 순차적으로 이동하는 과정은 순방향 전파(Forward Propagation)라고 한다. 이러한 과정에서 각 계층은 순환 연결(Recurrent Connection)을 생성하지 않고 이전 계층에서 생성된 표현을 변환한다. 결과적으로 생성되는 출력은 제공된 입력(Supplied Input), 현재 매개변수 구성(Current Parameter Configuration), 개별 계산 계층에 대해 선택된 활성화 함수에 따라 결정된다.

비선형 활성화 함수(Nonlinear Activation Function)는 다층 퍼셉트론의 표현 능력(Representational Capability)에 필수적이다. 비선형 활성화가 없는 경우 연속적인 아핀 변환(Successive Affine Transformation)은 수학적으로 하나의 아핀 변환(Single Affine Transformation)으로 결합될 수 있다. 따라서 계층의 수를 증가시키더라도 비선형 관계(Nonlinear Relationship)를 표현하는 능력은 근본적으로 향상되지 않는다. 비선형 활성화는 신경망이 훨씬 높은 복잡도를 갖는 결정 경계(Decision Boundary)와 함수 매핑(Functional Mapping)을 구성할 수 있도록 한다.

다층 퍼셉트론 아키텍처에서 일반적으로 사용되는 활성화 함수에는 시그모이드 함수(Sigmoid Function), 쌍곡 탄젠트 함수(Hyperbolic Tangent Function), 정류 선형 유닛(Rectified Linear Unit, ReLU), 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU)이 포함된다. 각 함수는 출력 범위(Output Range), 미분 가능성(Differentiability), 기울기 동작(Gradient Behavior), 계산 요구사항(Computational Requirement)과 관련하여 서로 다른 수학적 특성을 나타낸다. 정류 선형 유닛과 그 변형(Variant)은 비교적 단순한 계산을 제공하고 특정 기울기 포화 문제(Gradient Saturation Problem)를 완화하므로 은닉층에서 자주 사용된다.

출력층(Output Layer)은 목표 예측 작업(Target Prediction Task)의 특성에 따라 설계되어야 한다. 이진 분류(Binary Classification)는 일반적으로 시그모이드 활성화(Sigmoid Activation)를 사용하는 단일 출력 뉴런(Single Output Neuron)을 활용하는 반면, 상호 배타적 다중 클래스 분류(Mutually Exclusive Multiclass Classification)는 일반적으로 여러 출력 로짓(Output Logit)에 소프트맥스(Softmax)를 적용한다. 회귀 작업(Regression Task)은 일반적으로 선형 출력 활성화(Linear Output Activation)를 사용하지만, 목표 변수(Target Variable)가 사전에 정의된 수치 범위를 갖는 경우 유계 활성화 함수(Bounded Activation Function)가 적합할 수 있다.

신경망 깊이(Network Depth)는 연속적으로 구성된 계산 계층의 수를 나타내며, 신경망 너비(Network Width)는 개별 계층에 포함된 뉴런의 수를 의미한다. 너비를 증가시키면 하나의 계층이 더 많은 특징 변환(Feature Transformation)을 동시에 구성할 수 있는 반면, 깊이를 증가시키면 변환의 계층적 합성(Hierarchical Composition)이 가능해진다. 이러한 두 가지 아키텍처 차원(Architectural Dimension)은 표현 용량(Representational Capacity), 계산 복잡도(Computational Complexity), 메모리 사용량(Memory Consumption), 신경망 학습의 난이도(Training Difficulty)에 영향을 미친다.

다층 퍼셉트론이 배타적 논리합 문제(Exclusive OR Problem, XOR)를 해결할 수 있다는 사실은 은닉층과 비선형 활성화의 중요성을 보여준다. 단일 퍼셉트론은 하나의 선형 결정 경계(Linear Decision Boundary)를 사용하여 배타적 논리합 범주를 분리할 수 없다. 적절한 은닉층을 갖는 다층 퍼셉트론은 관련 입력 조합(Input Combination)을 구분하는 중간 특징(Intermediate Feature)을 구성할 수 있으며, 이를 통해 출력층은 이러한 특징을 결합하여 올바른 비선형 분류 함수(Nonlinear Classification Function)를 생성할 수 있다.

다층 퍼셉트론의 표현 능력(Representational Capability)은 보편 근사 정리(Universal Approximation Theorem)와 밀접하게 관련되어 있다. 적절한 수학적 조건(Mathematical Condition)하에서 충분히 넓은 은닉층과 적합한 비선형 활성화 함수를 포함하는 순방향 신경망(Feedforward Neural Network)은 콤팩트 정의역(Compact Domain)에서 연속 함수(Continuous Function)를 근사할 수 있다. 그러나 이러한 이론적 특성(Theoretical Property)이 효율적인 근사(Efficient Approximation), 성공적인 최적화(Successful Optimization), 이전에 관측되지 않은 데이터에 대한 신뢰할 수 있는 일반화(Reliable Generalization)를 보장하는 것은 아니다.

다층 퍼셉트론의 학습(MLP Training)은 선택된 손실 함수(Loss Function)를 최소화하기 위해 가중치 행렬과 편향 벡터를 조정하는 과정으로 이루어진다. 손실은 신경망의 예측값(Network Prediction)과 기대 목표 출력(Expected Target Output) 사이의 불일치를 측정한다. 단일 뉴런 학습(Single-Neuron Learning)과 달리 매개변수 조정(Parameter Adjustment)은 은닉층 계산(Hidden-Layer Computation)이 최종 예측에 미치는 간접적인 영향을 고려해야 하므로 신경망 전체에 기울기 정보(Gradient Information)를 전달하기 위한 체계적인 메커니즘이 필요하다.

역전파(Backpropagation)는 미적분학(Calculus)의 연쇄 법칙(Chain Rule)을 적용하여 연속적인 계층 전체에서 학습 가능한 매개변수의 기울기를 계산함으로써 이러한 메커니즘을 제공한다. 출력 손실(Output Loss)에서 시작하여 기울기 정보는 계산 구조(Computational Structure)를 따라 역방향으로 전파된다. 이후 확률적 경사하강법(Stochastic Gradient Descent, SGD) 또는 아담(Adam)과 같은 최적화 알고리즘(Optimization Algorithm)은 이러한 기울기를 사용하여 매개변수를 갱신하고, 지정된 예측 작업을 수행하는 신경망의 능력을 점진적으로 개선한다.

매개변수 초기화(Parameter Initialization)는 다층 아키텍처(Multilayer Architecture) 내부에서 안정적인 학습 동작(Stable Learning Behavior)을 확립하는 데 중요한 역할을 수행한다. 동일한 은닉층에 속하는 뉴런에 동일한 초기 가중치(Initial Weight)를 할당하면 뉴런이 서로 다른 표현(Distinct Representation)을 학습하는 것을 방해할 수 있다. 자비에 초기화(Xavier Initialization)와 헤 초기화(He Initialization)를 포함하는 무작위 초기화 방법(Randomized Initialization Method)은 아키텍처 차원에 따라 활성화 값(Activation Value)과 기울기의 크기를 제어하는 동시에 이러한 대칭성 문제(Symmetry Problem)를 해결한다.

다층 퍼셉트론의 깊이가 증가하면 기울기 소실(Vanishing Gradient)과 기울기 폭발(Exploding Gradient)과 관련된 어려움이 발생할 수 있다. 역전파 과정에서 기울기는 가중치 행렬과 활성화 함수의 도함수(Activation Derivative)에 의해 반복적으로 변환된다. 계층 전체에서 기울기의 크기가 지속적으로 감소하거나 증가하는 경우 매개변수 갱신(Parameter Update)이 비효율적이거나 불안정해질 수 있다. 적절한 초기화, 활성화 함수, 정규화 기법(Normalization Technique), 잔차 연결(Residual Connection)은 이러한 문제를 완화하는 데 도움을 줄 수 있다.

지나치게 큰 다층 퍼셉트론은 새로운 관측값(New Observation)에 대해 일반화할 수 있는 의미 있는 관계를 학습하는 대신 학습 데이터셋(Training Dataset)에 포함된 우연한 패턴(Incidental Pattern)이나 잡음(Noise)을 학습할 수 있다. 가중치 감쇠(Weight Decay), 드롭아웃(Dropout), 조기 종료(Early Stopping)와 같은 정규화 기법(Regularization Technique)은 이러한 위험을 줄일 수 있다. 따라서 아키텍처 설계 결정(Architectural Decision)은 학습 손실(Training Loss)을 최소화하는 능력뿐만 아니라 모델 용량(Model Capacity), 사용 가능한 데이터(Available Data), 기대 일반화 성능(Expected Generalization Performance) 사이의 균형도 고려해야 한다.

다층 퍼셉트론의 계산 요구사항(Computational Requirement)은 주로 완전 연결 변환(Fully Connected Transformation)에 의해 결정된다. m개의 입력 유닛과 n개의 출력 뉴런을 연결하는 계층은 단일 순방향 평가(Forward Evaluation)에 대해 대략 mn회의 곱셈-누산 연산(Multiply-Accumulate Operation, MAC)을 필요로 한다. 결과적으로 더 큰 아키텍처는 추가적인 처리 시간(Processing Time)과 메모리 자원(Memory Resource)을 필요로 하므로 실시간 응용 분야(Real-Time Application)와 자원이 제한된 응용 분야(Resource-Constrained Application)에서는 계층 차원(Layer Dimension)의 선택이 특히 중요하다.

산업 인공지능 시스템(Industrial Artificial Intelligence System)에서 다층 퍼셉트론은 구조화된 센서 측정값(Structured Sensor Measurement), 장비 운영 매개변수(Equipment Operating Parameter), 다른 모델에서 추출된 수치 특징(Numerical Feature)을 처리할 수 있다. 유연한 아키텍처(Flexible Architecture)는 고장 감지(Fault Detection), 품질 예측(Quality Prediction), 공정 최적화(Process Optimization), 장비 상태 모니터링(Equipment Condition Monitoring)을 지원한다. 입력 데이터가 유용한 정보를 포함하는 수치 특징으로 구성된 경우 적절하게 설계된 다층 퍼셉트론은 고도로 특화된 신경망 구조(Specialized Network Structure)를 필요로 하지 않고도 효과적인 예측을 제공할 수 있다.

일반적인 다층 퍼셉트론은 공간적 지역성(Spatial Locality)이나 시간적 순서(Temporal Ordering)를 명시적으로 활용하지 않지만, 더욱 특화된 신경망 아키텍처(Specialized Neural Network Architecture)의 중요한 구성 요소로 계속 사용되고 있다. 합성곱 신경망(Convolutional Neural Network, CNN)은 최종 예측(Final Prediction)을 위해 완전 연결 계층을 사용할 수 있으며, 트랜스포머(Transformer)는 개별 토큰 표현(Token Representation)을 변환하기 위해 순방향 다층 퍼셉트론 블록(Feedforward MLP Block)을 사용한다. 이러한 응용 사례는 기본적인 다층 퍼셉트론 아키텍처가 점차 정교해지는 계산 시스템(Computational System)을 어떻게 지속적으로 지원하는지를 보여준다.

효과적인 다층 퍼셉트론을 설계하기 위해서는 입력 차원(Input Dimensionality), 은닉층 깊이(Hidden-Layer Depth), 신경망 너비(Network Width), 활성화 함수(Activation Function), 출력 구조(Output Structure), 계산 제약 조건(Computational Constraint)을 체계적으로 고려해야 한다. 엔지니어는 더 큰 신경망이 반드시 더 우수한 성능을 제공한다고 가정하는 대신 일관된 학습 및 검증 절차(Training and Validation Procedure)를 사용하여 대안적인 구성(Alternative Configuration)을 평가해야 한다. 이러한 아키텍처 원리를 이해하는 것은 함수 근사(Function Approximation), 다층 퍼셉트론 기반 분류(MLP-Based Classification), 회귀(Regression), 고급 딥러닝 아키텍처(Advanced Deep Learning Architecture)를 학습하기 위한 필수적인 기반을 확립한다.

## 02.06 Universal Approximation Theorem

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

보편 근사 정리(Universal Approximation Theorem)는 인공 신경망(Artificial Neural Network)의 표현 능력(Representational Capability)을 확립하는 근본적인 수학적 결과(Mathematical Result)이다. 이 정리는 충분히 많은 수의 은닉 뉴런(Hidden Neuron)과 적절한 비선형 활성화 함수(Nonlinear Activation Function)를 포함하는 순방향 신경망(Feedforward Neural Network)이 콤팩트 정의역(Compact Domain)에서 임의의 연속 함수(Continuous Function)를 원하는 정확도 수준까지 근사할 수 있음을 입증한다.

이 정리는 다층 퍼셉트론(Multilayer Perceptron)이 입력 변수(Input Variable)와 목표 출력(Target Output) 사이의 복잡한 관계를 표현할 수 있는 이유에 대한 이론적 설명(Theoretical Explanation)을 제공한다. 원래의 특징 공간(Feature Space)에서 아핀 관계(Affine Relationship)로 제한되는 전통적인 선형 모델(Linear Model)과 달리, 신경망은 여러 비선형 변환(Nonlinear Transformation)을 결합하여 유연한 함수 표현(Functional Representation)을 구성한다. 이러한 능력은 다양한 과학 및 공학 분야에서 신경망의 활용을 지원한다.

보편 근사(Universal Approximation)의 수학적 기반(Mathematical Foundation)은 1980년대 후반과 1990년대 초반에 수행된 영향력 있는 연구를 통해 확립되었다. 조지 사이벤코(George Cybenko)는 1989년에 연속적인 시그모이드형 활성화 함수(Continuous Sigmoidal Activation Function)를 사용하는 신경망의 근사 특성(Approximation Property)을 입증하였다. 이후 커트 호닉(Kurt Hornik)과 다른 연구자들의 연구는 이러한 결과를 확장하여 신경망이 보편 근사 능력(Universal Approximation Capability)을 갖기 위한 더욱 광범위한 조건을 확립하였다.

유한 차원 유클리드 공간(Finite-Dimensional Euclidean Space)의 콤팩트 부분집합(Compact Subset) K에서 정의되는 연속 목표 함수(Continuous Target Function) f를 고려할 수 있다. 임의의 양의 근사 허용 오차(Approximation Tolerance) ε에 대해 보편 근사 정리는 요구되는 아키텍처 및 활성화 조건(Architectural and Activation Condition)이 충족되는 경우, K에 속하는 모든 입력 x에 대한 f(x)와 F(x) 사이의 최대 절대 차이(Maximum Absolute Difference)가 ε보다 작은 적절한 신경망 F를 구성할 수 있음을 확립한다.

일반적인 단일 은닉층 신경망(Single-Hidden-Layer Neural Network)은 F(x) = Σᵢ αᵢσ(wᵢᵀx + bᵢ) + c라는 수식을 통해 출력을 표현할 수 있다. 여기서 σ는 비선형 활성화 함수(Nonlinear Activation Function), wᵢ와 bᵢ는 개별 은닉 뉴런의 가중치(Weight)와 편향(Bias), αᵢ는 각각에 대응하는 출력 가중치(Output Weight), c는 출력 편향(Output Bias)을 나타낸다. 은닉 뉴런의 수를 증가시키면 신경망이 표현할 수 있는 함수의 집합(Function Set)이 확장된다.

콤팩트성 요구 조건(Compactness Requirement)은 보편 근사 정리의 수학적 적용 범위(Mathematical Scope)를 이해하는 데 중요하다. 유한 차원 유클리드 공간에서 콤팩트 집합(Compact Set)은 닫혀 있고 유계인 집합(Closed and Bounded Set)이다. 근사 정의역(Approximation Domain)을 이러한 영역으로 제한하면 신경망이 무한한 입력 공간(Input Space) 전체 또는 지정된 정의역 외부에서 임의의 함수 동작을 재현할 필요 없이 균등 근사 보장(Uniform Approximation Guarantee)을 확립할 수 있다.

비선형 활성화 함수(Nonlinear Activation Function)는 보편 근사에서 핵심적인 역할을 수행한다. 모든 은닉 뉴런이 선형 활성화 함수(Linear Activation Function)만을 사용하는 경우 신경망의 깊이(Depth)나 너비(Width)에 관계없이 전체 신경망은 하나의 아핀 변환(Single Affine Transformation)으로 축소될 수 있다. 이러한 아키텍처는 임의의 비선형 함수(Nonlinear Function)를 근사할 수 없다. 따라서 비선형 활성화(Nonlinear Activation)는 신경망의 표현 능력을 확장하기 위한 필수적인 수학적 메커니즘(Mathematical Mechanism)을 제공한다.

보편 근사 정리의 초기 수학적 정식화(Early Mathematical Formulation)는 로지스틱 시그모이드(Logistic Sigmoid)를 포함하는 시그모이드형 활성화 함수(Sigmoidal Activation Function)를 강조하였다. 이후의 이론적 발전(Theoretical Development)은 근사 능력이 훨씬 광범위한 활성화 함수의 부류로 확장된다는 것을 입증하였다. 적절한 정칙성 조건(Regularity Condition)하에서 비다항식 활성화 함수(Nonpolynomial Activation Function)는 보편 근사 특성을 제공하며, 여기에는 쌍곡 탄젠트 함수(Hyperbolic Tangent Function)와 정류 선형 유닛(Rectified Linear Unit, ReLU)과 같이 널리 사용되는 함수가 포함된다.

근사 메커니즘(Approximation Mechanism)은 은닉 뉴런을 개별적인 함수 구성 요소(Functional Building Block)로 고려함으로써 이해할 수 있다. 각 뉴런은 가중치, 편향, 활성화 함수에 의해 결정되는 반응(Response)을 생성한다. 출력층(Output Layer)은 가중합(Weighted Summation)을 통해 이러한 반응을 결합한다. 매개변수(Parameter)를 조정하고 사용 가능한 구성 요소의 수를 증가시킴으로써 신경망은 복잡한 목표 함수(Complex Target Function)에 대한 점차 정밀한 근사 표현(Approximation Representation)을 구성할 수 있다.

정류 선형 유닛 활성화(Rectified Linear Unit Activation)를 사용하는 신경망에서 개별 뉴런은 계산 구조(Computational Structure)에 구간별 선형 변환(Piecewise Linear Transformation)을 도입한다. 여러 정류 선형 유닛 뉴런(ReLU Neuron)을 결합하면 다양한 영역(Region)과 기울기(Slope)를 갖는 연속적인 구간별 선형 함수(Continuous Piecewise Linear Function)를 구성할 수 있다. 적절하게 구성된 뉴런의 수가 증가함에 따라 이러한 구간별 선형 표현(Piecewise Linear Representation)은 점차 감소하는 오차로 연속적인 비선형 함수를 근사할 수 있다.

간단한 예로 유계 수치 구간(Bounded Numerical Interval)에서 이차 함수(Quadratic Function)를 근사하는 경우를 고려할 수 있다. 개별 선형 뉴런(Linear Neuron)은 이차 관계(Quadratic Relationship)의 곡률(Curvature)을 재현할 수 없지만, 여러 정류 선형 유닛 뉴런은 서로 다른 기울기를 갖는 연결된 선형 구간(Connected Linear Segment)을 생성할 수 있다. 구간의 수를 증가시키면 결과적으로 생성된 신경망은 지정된 근사 정의역(Approximation Domain) 전체에서 원래의 곡률을 더욱 정확하게 재현할 수 있다.

보편 근사 정리는 개념적으로 다차원 입력(Multidimensional Input)과 다차원 출력(Multidimensional Output)으로도 확장된다. 신경망은 스칼라 함수(Scalar Function)에 제한되지 않고 여러 상호작용하는 입력 변수(Multiple Interacting Input Variables)를 포함하는 관계를 근사할 수 있다. 벡터값 연속 함수(Vector-Valued Continuous Function)는 개별 출력 성분(Output Component)에 적합한 표현을 구성함으로써 근사할 수 있으며, 이를 통해 여러 동시 예측(Simultaneous Prediction)과 복잡한 물리적 관계(Complex Physical Relationship)를 포함하는 응용 분야를 지원할 수 있다.

정확한 표현(Exact Representation)과 임의 정밀도 근사(Arbitrary Approximation) 사이에는 중요한 차이가 존재한다. 보편 근사 정리는 일반적으로 유한한 신경망(Finite Neural Network)이 모든 연속 함수를 정확하게 재현할 수 있음을 확립하지 않는다. 대신 적절한 신경망 구성(Network Configuration)을 선택함으로써 근사 오차(Approximation Error)를 임의로 지정된 양의 허용 오차(Positive Tolerance)보다 작게 줄일 수 있음을 확립한다. 따라서 더욱 엄격한 정확도 요구사항(Accuracy Requirement)은 추가적인 은닉 뉴런이나 더욱 정교한 아키텍처를 필요로 할 수 있다.

보편 근사 정리는 근본적으로 구성적 학습 알고리즘(Constructive Training Algorithm)이 아니라 존재성 결과(Existence Result)이다. 이 정리는 적절한 신경망 매개변수(Network Parameter)와 아키텍처 구성(Architectural Configuration)이 존재한다는 것을 확립하지만, 반드시 이를 찾아내기 위한 실용적인 절차(Practical Procedure)를 제공하는 것은 아니다. 따라서 보편 근사는 경사하강법(Gradient Descent), 역전파(Backpropagation), 기타 최적화 알고리즘(Optimization Algorithm)이 합리적인 계산 자원 한도(Computational Budget) 내에서 요구되는 매개변수 구성을 성공적으로 찾아낼 수 있음을 보장하지 않는다.

또 다른 중요한 한계는 지정된 근사 정확도(Approximation Accuracy)를 달성하기 위해 필요한 뉴런의 수와 관련되어 있다. 충분히 넓은 단일 은닉층 신경망(Sufficiently Wide Single-Hidden-Layer Network)이 보편 근사 능력을 가질 수 있지만, 특정 목표 함수는 현실적으로 사용하기 어려울 정도로 많은 수의 뉴런을 필요로 할 수 있다. 보편 근사 정리 자체는 일반적으로 효율적인 아키텍처 설계(Efficient Architectural Design)나 특정 응용 분야에 필요한 계산 자원(Computational Resource)의 유용한 상한(Upper Bound)을 제공하지 않는다.

심층 신경망(Deep Neural Network)은 비선형 변환의 계층적 합성(Hierarchical Composition)을 통해 이러한 효율성 문제의 일부를 해결한다. 복잡한 함수를 하나의 넓은 은닉층(Wide Hidden Layer) 내부에서 전적으로 구성하는 대신, 심층 아키텍처(Deep Architecture)는 여러 연속적인 계층에 표현을 분산시킬 수 있다. 특정 함수 부류(Function Class)의 경우 이러한 합성적 구조(Compositional Structure)는 얕은 신경망(Shallow Neural Network)을 사용하여 달성할 수 있는 표현보다 훨씬 높은 매개변수 효율성(Parameter Efficiency)을 갖는 표현을 가능하게 한다.

신경망 깊이(Network Depth)와 근사 효율성(Approximation Efficiency) 사이의 관계는 딥러닝(Deep Learning)에 대한 중요한 이론적 동기(Theoretical Motivation)를 제공한다. 깊이 분리 결과(Depth Separation Result)는 특정 함수가 심층 신경망에서는 효율적으로 표현될 수 있는 반면, 얕은 아키텍처(Shallow Architecture)에서는 훨씬 더 큰 너비를 필요로 할 수 있음을 입증한다. 그러나 이러한 결과는 특정 수학적 가정(Mathematical Assumption)에 의존하며, 모든 근사 문제(Approximation Problem)에서 더 깊은 신경망이 보편적으로 우수하다는 것을 확립하지는 않는다.

보편 근사(Universal Approximation)는 통계적 일반화(Statistical Generalization)와도 구분되어야 한다. 신경망은 목표 함수를 정확하게 근사하기에 충분한 표현 용량(Representational Capacity)을 갖고 있으면서도 이전에 관측되지 않은 데이터(Unseen Observation)에 대해 낮은 성능을 나타낼 수 있다. 일반화(Generalization)는 학습 데이터(Training Data)의 품질과 양, 기저 데이터 분포(Underlying Data Distribution), 최적화 과정(Optimization Process), 정규화 방법(Regularization Method), 모델 복잡도(Model Complexity)와 학습 문제(Learning Problem) 사이의 관계에 따라 달라진다.

실제 지도학습(Supervised Learning)에서 예측 오차(Prediction Error)는 근사 오차(Approximation Error), 추정 오차(Estimation Error), 최적화 오차(Optimization Error)를 통해 이해할 수 있다. 근사 오차는 선택된 모델 부류(Model Class)의 한계를 반영하고, 추정 오차는 유한한 데이터(Finite Data)를 사용한 학습에서 발생하며, 최적화 오차는 불완전한 매개변수 최적화(Incomplete Parameter Optimization)로부터 발생한다. 보편 근사 정리는 이러한 추가적인 예측 오차의 원인을 제거하기보다는 주로 표현상의 한계(Representational Limitation)를 다룬다.

보편 근사 정리는 학습 정의역(Training Domain)이나 근사 정의역(Approximation Domain)을 벗어나는 영역에서 신뢰할 수 있는 외삽(Extrapolation)을 자동으로 보장하지 않는다. 신경망은 지정된 운영 범위(Operating Range) 내에서 물리적 관계(Physical Relationship)를 정확하게 재현하면서도 해당 범위를 벗어나는 경우 비현실적인 예측(Unrealistic Prediction)을 생성할 수 있다. 이러한 한계는 환경 조건(Environmental Condition), 장비 특성(Equipment Characteristic), 운영 매개변수(Operational Parameter)가 학습 과정에서 표현된 조건과 상당히 다를 수 있는 공학적 응용 분야(Engineering Application)에서 특히 중요하다.

분류 응용 분야(Classification Application)에서 보편 근사는 복잡한 비선형 결정 함수(Nonlinear Decision Function)를 구성하기 위한 이론적 기반(Theoretical Foundation)을 제공한다. 이산적인 클래스 레이블 함수(Discrete Class-Label Function)는 불연속적(Discontinuous)일 수 있지만, 신경망은 적절한 가정하에서 연속적인 분류 점수(Continuous Classification Score)나 조건부 확률 함수(Conditional Probability Function)를 근사할 수 있다. 이러한 근사 결과에 적절한 결정 임계값(Decision Threshold)을 적용하면 기존 선형 분류기(Conventional Linear Classifier)의 능력을 넘어서는 분류 경계(Classification Boundary)를 구성할 수 있다.

회귀 응용 분야(Regression Application)에서 보편 근사는 수치 입력 특징(Numerical Input Feature)과 연속적인 목표 변수(Continuous Target Variable) 사이의 비선형 관계(Nonlinear Relationship)를 모델링하는 것을 지원한다. 대표적인 사례에는 에너지 소비량 예측(Energy Consumption Prediction), 장비 열화 추정(Equipment Degradation Estimation), 재료 거동 모델링(Material Behavior Modeling), 비선형 시스템 동역학 근사(Nonlinear System Dynamics Approximation)가 포함된다. 그럼에도 불구하고 신뢰할 수 있는 예측을 달성하기 위해서는 대표성 있는 학습 데이터(Representative Training Data), 적절한 손실 함수(Loss Function), 효과적인 최적화(Effective Optimization), 체계적인 검증 절차(Systematic Validation Procedure)가 필요하다.

산업 인공지능(Industrial Artificial Intelligence)과 물리적 인공지능(Physical AI) 시스템은 센서 관측값(Sensor Observation), 환경 조건(Environmental Condition), 기계적 상태(Mechanical State), 제어 변수(Control Variable) 사이의 복잡한 관계를 포함하는 경우가 많다. 명시적인 해석적 모델(Explicit Analytical Model)을 사용할 수 없거나 계산 비용이 높은 경우 신경망은 이러한 관계를 근사할 수 있다. 그러나 근사 능력만으로는 물리적 일관성(Physical Consistency), 운영 안전성(Operational Safety), 시스템 안정성(System Stability), 공학적 제약 조건(Engineering Constraint)의 준수를 보장할 수 없다.

보편 근사 정리(Universal Approximation Theorem)의 실용적 가치는 표현 용량(Representational Capacity)과 실제 학습 성능(Actual Learning Performance) 사이의 차이를 명확하게 설명하는 동시에 신경망의 이론적 잠재력(Theoretical Potential)을 확립하는 데 있다. 효과적인 신경망 공학(Neural Network Engineering)은 근사 정확도(Approximation Accuracy), 아키텍처 복잡도(Architectural Complexity), 계산 효율성(Computational Efficiency), 최적화 안정성(Optimization Stability), 일반화(Generalization) 사이의 균형을 유지해야 한다. 이러한 관계를 이해하는 것은 분류(Classification), 회귀(Regression), 고급 딥러닝 응용 분야(Advanced Deep Learning Application)를 위한 신뢰할 수 있는 다층 퍼셉트론(Multilayer Perceptron)을 개발하는 데 필수적인 기반을 제공한다.

## 02.07 MLP for Classification [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

분류를 위한 다층 퍼셉트론(Multilayer Perceptron for Classification)은 수치 특징(Numerical Feature)과 목표 레이블(Target Label) 사이의 관계를 학습하여 입력 샘플(Input Sample)을 사전에 정의된 범주(Predefined Category)에 할당하도록 설계된 순방향 신경망(Feedforward Neural Network)이다. 선형 결정 경계(Linear Decision Boundary)로 제한되는 단일 퍼셉트론(Single Perceptron)과 달리, 다층 퍼셉트론은 여러 계산 계층(Computational Layer)과 비선형 활성화 함수(Nonlinear Activation Function)를 결합하여 복잡하고 중첩된 특징 분포(Overlapping Feature Distribution)를 나타내는 클래스를 구분할 수 있다.

다층 퍼셉트론 분류기(MLP Classifier)의 아키텍처는 일반적으로 입력층(Input Layer), 하나 이상의 은닉층(Hidden Layer), 출력층(Output Layer)으로 구성된다. 입력층은 특징 벡터(Feature Vector)를 수신하는 반면, 은닉층은 이러한 특징을 클래스 판별(Class Discrimination)을 지원하는 표현으로 점진적으로 변환한다. 출력층은 학습 문제(Learning Problem)에 의해 정의된 목표 범주(Target Category)에 대응하는 분류 점수(Classification Score) 또는 추정 확률(Estimated Probability)을 생성한다.

입력 특징(Input Feature)은 신경망에서 처리되기 전에 수치적으로 표현되어야 한다. 연속적인 측정값(Continuous Measurement)은 적절한 전처리(Preprocessing) 이후 직접 제공할 수 있지만, 범주형 변수(Categorical Variable)는 원-핫 인코딩(One-Hot Encoding)이나 학습된 임베딩(Learned Embedding)을 필요로 할 수 있다. 수치적 스케일(Numerical Scale)의 차이는 활성화 분포(Activation Distribution), 기울기 크기(Gradient Magnitude), 최적화 과정(Optimization Process)의 안정성에 영향을 미칠 수 있으므로 특징 표준화(Feature Standardization)가 특히 유용하다.

은닉층(Hidden Layer)은 다층 퍼셉트론 분류기가 입력 특징의 원래 표현에만 의존하지 않고 비선형 조합(Nonlinear Combination)을 학습할 수 있도록 한다. 각 은닉 뉴런(Hidden Neuron)은 아핀 변환(Affine Transformation)을 계산한 후 비선형 활성화 함수(Nonlinear Activation Function)를 적용한다. 연속적인 계층(Successive Layer)은 점차 더욱 유용한 정보를 포함하는 표현을 구성할 수 있으며, 이를 통해 분류기는 원래의 특징 공간(Original Feature Space)에서 효과적으로 분리할 수 없는 범주를 구분할 수 있다.

출력 아키텍처(Output Architecture)는 분류 문제가 이진 분류(Binary Classification), 다중 클래스 분류(Multiclass Classification), 다중 레이블 분류(Multilabel Classification) 중 어떤 예측을 포함하는지에 따라 달라진다. 이진 분류는 상호 배타적인 두 범주를 구분하는 반면, 다중 클래스 분류는 각 샘플을 여러 상호 배타적 범주(Mutually Exclusive Category) 중 하나에 할당한다. 다중 레이블 분류는 여러 범주가 동일한 입력 샘플에 동시에 연결될 수 있도록 한다.

이진 분류(Binary Classification)의 경우 출력층은 일반적으로 하나의 뉴런을 포함하며, 해당 뉴런의 사전 활성화 값(Pre-Activation Value)은 시그모이드 함수(Sigmoid Function)에 의해 변환된다. 출력 로짓(Output Logit) z가 주어지면 추정된 양성 클래스 확률(Positive-Class Probability)은 p = 1 / (1 + exp(−z))로 계산된다. 일반적으로 0.5로 설정되는 결정 임계값(Decision Threshold)은 이러한 확률을 이산적인 클래스 예측(Discrete Class Prediction)으로 변환하지만, 운영 요구사항(Operational Requirement)에 따라 다른 임계값을 선택할 수도 있다.

다중 클래스 분류(Multiclass Classification)는 일반적으로 각 목표 범주에 대해 하나의 뉴런을 포함하는 출력층을 사용한다. 일반적으로 로짓(Logit)이라고 하는 원시 출력(Raw Output)은 소프트맥스 함수(Softmax Function)를 사용하여 정규화된 확률 분포(Normalized Probability Distribution)로 변환된다. 인덱스 i로 표시되는 클래스의 추정 확률은 pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)로 계산된다. 결과적으로 생성된 확률의 합은 1이 되며, 이는 목표 범주의 상호 배타적 특성(Mutually Exclusive Nature)을 반영한다.

다중 레이블 분류(Multilabel Classification)는 공유 소프트맥스 변환(Shared Softmax Transformation) 대신 독립적인 시그모이드 활성화(Independent Sigmoid Activation)를 사용한다. 각 출력 뉴런(Output Neuron)은 다른 출력 뉴런과 독립적으로 자신에게 대응하는 레이블이 존재할 확률을 추정한다. 이러한 아키텍처는 여러 레이블을 동시에 예측할 수 있도록 하므로 중첩된 속성(Overlapping Attribute), 장비 고장 조합(Equipment Fault Combination), 단일 관측값 내의 복수 상태(Multiple Condition)를 포함하는 응용 분야에 적합하다.

다층 퍼셉트론 분류기를 학습시키기 위해서는 예측 출력(Predicted Output)과 목표 레이블(Target Label) 사이의 불일치를 측정하는 적절한 손실 함수(Loss Function)가 필요하다. 이진 교차 엔트로피(Binary Cross-Entropy)는 일반적으로 이진 분류와 다중 레이블 분류에 사용되는 반면, 범주형 교차 엔트로피(Categorical Cross-Entropy)는 상호 배타적 다중 클래스 분류에 널리 사용된다. 이러한 목적 함수(Objective Function)는 잘못된 확률 추정(Incorrect Probability Estimation)에 페널티(Penalty)를 부과하고 매개변수 최적화(Parameter Optimization)를 위한 미분 가능한 학습 신호(Differentiable Learning Signal)를 제공한다.

원-핫 인코딩된 목표 레이블(One-Hot Encoded Target Label)을 사용하는 다중 클래스 분류에서 범주형 교차 엔트로피는 L = −Σᵢ yᵢ log(pᵢ)로 표현할 수 있다. 여기서 yᵢ는 목표값(Target Value)을 나타내고, pᵢ는 클래스 i의 예측 확률(Predicted Probability)을 나타낸다. 올바른 클래스(Correct Class)만 목표값으로 1을 가지므로 해당 수식은 올바른 클래스의 예측 확률에 대한 음의 로그(Negative Logarithm)로 단순화되며, 잘못된 범주에 높은 확신도를 부여하는 예측에 큰 페널티를 부과한다.

순방향 전파(Forward Propagation) 과정에서 입력 샘플은 출력층이 분류 로짓(Classification Logit)이나 확률을 생성할 때까지 은닉층을 순차적으로 통과한다. 손실 함수는 이러한 예측값을 대응하는 목표 레이블과 비교한다. 이후 역전파(Backpropagation)는 연쇄 법칙(Chain Rule)을 적용하여 가중치 행렬(Weight Matrix)과 편향 벡터(Bias Vector)에 대한 기울기를 계산하며, 이를 통해 각 학습 가능한 매개변수(Trainable Parameter)가 분류 손실(Classification Loss)에 미치는 기여도를 평가할 수 있다.

확률적 경사하강법(Stochastic Gradient Descent, SGD), 모멘텀 기반 방법(Momentum-Based Method), 아담(Adam)과 같은 최적화 알고리즘(Optimization Algorithm)은 계산된 기울기를 사용하여 신경망 매개변수를 갱신한다. 학습률(Learning Rate)은 이러한 갱신의 크기를 제어하는 반면, 배치 크기(Batch Size)는 각 기울기 추정(Gradient Estimation)에 기여하는 학습 샘플의 수를 결정한다. 적절한 최적화 설정(Optimization Setting)은 과도한 계산 비용(Computational Cost)이나 불안정한 매개변수 변동(Parameter Fluctuation) 없이 안정적인 수렴(Stable Convergence)을 달성하는 데 필수적이다.

파이토치(PyTorch)와 같은 딥러닝 프레임워크(Deep Learning Framework)를 사용하는 실용적인 구현에서는 일반적으로 일련의 선형 계층(Linear Layer)과 비선형 활성화 함수를 통해 다층 퍼셉트론 분류기를 정의한다. 예를 들어, 20개의 입력 특징을 수신하는 신경망은 각각 128개와 64개의 뉴런을 포함하는 은닉층으로 구성될 수 있으며, 이후 다섯 개의 목표 클래스에 대응하는 다섯 개의 뉴런을 포함하는 출력층을 배치할 수 있다. 각 은닉층 이후에 정류 선형 유닛 활성화(ReLU Activation)를 적용하여 비선형 변환을 도입할 수 있다.

파이토치(PyTorch)에서 CrossEntropyLoss는 원시 다중 클래스 로짓(Raw Multiclass Logit)과 정수 클래스 인덱스(Integer Class Index)를 직접 입력받으며, 내부적으로 로그 소프트맥스(Log-Softmax)와 음의 로그 우도(Negative Log-Likelihood) 계산을 수치적으로 안정적인 방식으로 결합하여 수행한다. 따라서 학습 과정에서 이 손실 함수를 적용하기 전에 명시적인 소프트맥스 연산(Explicit Softmax Operation)을 수행해서는 안 된다. 이진 분류 또는 다중 레이블 분류의 경우 BCEWithLogitsLoss는 시그모이드 활성화와 이진 교차 엔트로피를 안정적으로 결합하는 대응 연산을 제공한다.

학습 워크플로(Training Workflow)는 일반적으로 사용 가능한 데이터를 학습 데이터셋(Training Dataset), 검증 데이터셋(Validation Dataset), 테스트 데이터셋(Test Dataset)으로 분리하는 것에서 시작된다. 학습 데이터셋은 신경망 매개변수를 최적화하는 데 사용되는 반면, 검증 데이터셋은 하이퍼파라미터 선택(Hyperparameter Selection)과 성능 모니터링(Performance Monitoring)을 지원한다. 테스트 데이터셋은 이전에 관측되지 않은 샘플(Unseen Sample)에 대한 최종 분류 성능(Classification Performance)을 평가할 수 있도록 이러한 의사결정 과정으로부터 독립적으로 유지되어야 한다.

클래스 불균형(Class Imbalance)은 다층 퍼셉트론 분류기를 학습시킬 때 중요한 문제를 나타낸다. 특정 범주가 다른 범주보다 훨씬 자주 발생하는 경우 신경망은 소수 클래스(Minority Class)에 대해 낮은 성능을 나타내면서도 높은 전체 정확도(Overall Accuracy)를 달성할 수 있다. 클래스 가중치 손실 함수(Class-Weighted Loss Function), 균형 샘플링(Balanced Sampling), 신중하게 설계된 데이터 증강(Data Augmentation)은 과소 대표된 범주(Underrepresented Category)가 학습 과정에 기여하는 비중을 증가시킴으로써 이러한 편향(Bias)을 줄일 수 있다.

분류 정확도(Classification Accuracy)는 올바르게 예측된 샘플의 비율을 측정하지만, 모든 조건에서 모델의 동작을 완전하게 설명하지는 못한다. 정밀도(Precision), 재현율(Recall), F1 점수(F1-Score), 혼동 행렬(Confusion Matrix)은 분류 오차(Classification Error)에 대한 상호 보완적인 정보를 제공한다. 불균형 다중 클래스 문제(Imbalanced Multiclass Problem)의 경우 매크로 평균 평가지표(Macro-Averaged Metric)는 상대적인 발생 빈도와 관계없이 개별 범주에 동일한 중요도를 부여하므로 특히 유용하다.

혼동 행렬(Confusion Matrix)은 실제 범주(Actual Category)와 예측 범주(Predicted Category) 사이의 관계에 대한 구조화된 표현(Structured Representation)을 제공한다. 올바른 예측(Correct Prediction)은 주대각선(Main Diagonal)을 따라 나타나는 반면, 비대각선 요소(Off-Diagonal Element)는 특정 분류 오차를 식별한다. 이러한 패턴을 분석하면 종합 성능 지표(Aggregate Performance Metric)만으로는 명확하게 나타나지 않을 수 있는 중첩된 특징 분포(Overlapping Feature Distribution), 불충분한 학습 사례(Insufficient Training Example), 일관되지 않은 레이블(Inconsistent Label), 아키텍처 한계(Architectural Limitation)를 발견할 수 있다.

과도한 표현 용량(Representational Capacity)을 갖는 다층 퍼셉트론 분류기는 일반화 가능한 클래스 특성(Generalizable Class Characteristic) 대신 우연한 패턴(Incidental Pattern)을 학습함으로써 학습 데이터셋에 과적합(Overfitting)될 수 있다. 가중치 감쇠(Weight Decay), 드롭아웃(Dropout), 조기 종료(Early Stopping)와 같은 정규화 기법(Regularization Technique)은 이러한 위험을 줄이는 데 도움이 된다. 최적화 과정 전체에서 학습 손실(Training Loss)과 검증 손실(Validation Loss)을 모니터링하면 모델이 효과적으로 학습하고 있는지 또는 과적합이 시작되고 있는지를 판단하기 위한 중요한 근거를 제공할 수 있다.

다층 퍼셉트론 분류기가 생성하는 예측 확률(Predicted Probability)이 반드시 실제 분류 신뢰도(Classification Confidence)에 대한 신뢰할 수 있는 추정값과 일치하는 것은 아니다. 모델은 의사결정이 잘못된 경우에도 높은 확신도를 갖는 예측(Highly Confident Prediction)을 생성할 수 있다. 온도 스케일링(Temperature Scaling)을 포함하는 확률 보정 기법(Probability Calibration Technique)은 예측 신뢰도(Predicted Confidence)와 관측된 정답률(Observed Correctness) 사이의 관계를 개선할 수 있으며, 특히 분류 출력이 중요한 운영 의사결정(Operational Decision)을 지원하는 경우 유용하다.

결정 임계값(Decision Threshold)은 목표 응용 분야의 목적(Objective)과 오류 비용(Error Cost)에 따라 선택되어야 한다. 산업 고장 감지(Industrial Fault Detection)에서 중대한 장비 고장(Critical Equipment Fault)을 식별하지 못하는 것은 불필요한 검사 요청(Inspection Request)을 생성하는 것보다 더욱 심각한 결과를 초래할 수 있다. 분류 임계값(Classification Threshold)을 조정하면 정밀도(Precision)가 감소하는 대신 재현율(Recall)을 향상시킬 수 있으며, 이를 통해 모델의 의사결정 동작(Decision Behavior)이 실제 운영 우선순위(Operational Priority)를 반영하도록 할 수 있다.

다층 퍼셉트론 분류기는 입력 데이터가 센서 측정값(Sensor Measurement), 장비 매개변수(Equipment Parameter), 통계적 기술자(Statistical Descriptor), 다른 신경망에서 추출된 표현(Extracted Representation)과 같은 구조화된 수치 특징(Structured Numerical Feature)으로 구성되는 경우 특히 효과적이다. 대표적인 응용 분야에는 산업 인공지능 시스템(Industrial Artificial Intelligence System) 내에서의 제품 품질 분류(Product Quality Classification), 장비 상태 평가(Equipment Condition Assessment), 공정 이상 식별(Process Anomaly Identification), 재료 인식(Material Recognition), 운영 상태 판별(Operating-State Discrimination)이 포함된다.

일반적인 다층 퍼셉트론 아키텍처는 공간적 지역성(Spatial Locality), 시간적 의존성(Temporal Dependency), 인접 관측값(Neighboring Observation) 사이의 관계를 명시적으로 반영하지 않는다. 따라서 고차원 이미지(High-Dimensional Image), 긴 순차 신호(Long Sequential Signal), 복잡한 공간 데이터(Complex Spatial Data)에 직접 적용하는 경우 과도한 매개변수와 학습 자원(Training Resource)이 필요할 수 있다. 합성곱 신경망(Convolutional Neural Network, CNN)이나 순환 신경망(Recurrent Neural Network, RNN)과 같은 특화된 아키텍처(Specialized Architecture)는 다층 퍼셉트론 분류 헤드(MLP Classification Head)가 최종 예측을 생성하기 전에 적절한 표현을 추출할 수 있다.

엣지 컴퓨팅(Edge Computing)과 물리적 인공지능(Physical AI) 응용 분야에서 다층 퍼셉트론 분류기의 아키텍처는 분류 성능(Classification Performance)과 추론 지연 시간(Inference Latency), 메모리 사용량(Memory Consumption), 에너지 요구사항(Energy Requirement), 하드웨어 제약(Hardware Limitation) 사이의 균형을 유지해야 한다. 소형 은닉층(Compact Hidden Layer), 적절한 특징 선택(Feature Selection), 모델 양자화(Model Quantization)는 배포 효율성(Deployment Efficiency)을 개선할 수 있다. 성능은 실험실 환경의 정확도 측정(Laboratory Accuracy Measurement)에만 의존하지 않고 대표적인 운영 조건(Representative Operating Condition)에서 실제 목표 하드웨어(Target Hardware)를 사용하여 평가해야 한다.

따라서 신뢰할 수 있는 다층 퍼셉트론 분류기(MLP Classifier)를 개발하기 위해서는 단순히 은닉층을 선택하고 분류 손실을 최소화하는 것 이상의 과정이 필요하다. 효과적인 공학적 접근 방식(Engineering Approach)은 데이터 전처리(Data Preprocessing), 아키텍처 설계(Architectural Design), 적절한 출력 활성화(Output Activation), 안정적인 최적화(Stable Optimization), 정규화(Regularization), 확률 보정(Probability Calibration), 체계적인 평가(Systematic Evaluation)를 통합한다. 이러한 관계를 이해하는 것은 다양한 응용 환경(Application Environment)에서 유의미한 일반화(Meaningful Generalization), 계산 효율성(Computational Efficiency), 신뢰할 수 있는 성능(Dependable Performance)을 달성하는 분류 시스템(Classification System)을 구축하기 위한 실용적인 기반을 확립한다.

## 02.08 MLP for Regression [w/Code]

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

회귀를 위한 다층 퍼셉트론(Multilayer Perceptron for Regression)은 입력 특징(Input Feature)과 목표 변수(Target Variable) 사이의 관계를 학습하여 연속적인 수치 값(Continuous Numerical Value)을 예측하도록 설계된 순방향 신경망(Feedforward Neural Network)이다. 샘플을 이산적인 범주(Discrete Category)에 할당하는 분류 모델(Classification Model)과 달리, 회귀 모델(Regression Model)은 온도(Temperature), 거리(Distance), 무게(Weight), 속도(Velocity), 에너지 소비량(Energy Consumption) 또는 물리적 및 계산 시스템의 기타 측정 가능한 특성을 추정한다.

다층 퍼셉트론 회귀 모델(MLP Regression Model)의 기본 아키텍처(Fundamental Architecture)는 입력층(Input Layer), 하나 이상의 은닉층(Hidden Layer), 출력층(Output Layer)으로 구성된다. 입력층은 수치 특징 벡터(Numerical Feature Vector)를 수신하는 반면, 은닉층은 연속적인 비선형 변환(Nonlinear Transformation)을 수행한다. 출력층은 목표 변수의 차원(Dimensionality)과 특성(Characteristic)에 따라 최종 은닉 표현(Final Hidden Representation)을 하나 이상의 연속적인 수치 예측값(Continuous Numerical Prediction)으로 변환한다.

기존의 선형 회귀(Conventional Linear Regression)는 목표 변수가 입력 특징의 아핀 결합(Affine Combination)을 통해 표현될 수 있다고 가정한다. 이러한 접근 방식은 계산 효율성(Computational Efficiency)과 해석 가능성(Interpretability)이 높지만, 복잡한 비선형 관계(Complex Nonlinear Relationship)를 모델링하기에는 불충분할 수 있다. 다층 퍼셉트론은 입력과 출력 사이에서 더욱 유연한 매핑(Mapping)을 가능하게 하는 은닉 뉴런(Hidden Neuron)과 비선형 활성화 함수(Nonlinear Activation Function)를 도입함으로써 회귀 능력(Regression Capability)을 확장한다.

다층 퍼셉트론 회귀 모델의 표현 능력(Representational Capability)은 보편 근사 정리(Universal Approximation Theorem)와 밀접하게 관련되어 있다. 적절한 수학적 조건(Mathematical Condition)하에서 충분히 큰 은닉층을 포함하는 신경망은 콤팩트 정의역(Compact Domain)에서 연속적인 목표 함수(Continuous Target Function)를 근사할 수 있다. 그러나 이러한 이론적 능력(Theoretical Capability)은 대표성 있고 충분한 정보를 포함하는 데이터(Representative and Informative Data)를 사용하여 모델을 효과적으로 학습시키지 않는 한 정확한 예측(Accurate Prediction)을 보장하지 않는다.

입력 전처리(Input Preprocessing)는 회귀 모델 개발(Regression Model Development)에서 중요한 역할을 수행한다. 수치 특징(Numerical Feature)은 서로 상당히 다른 스케일(Scale), 분포(Distribution), 측정 단위(Measurement Unit)를 나타낼 수 있으며, 이로 인해 불안정한 활성화 값(Unstable Activation Value)과 비효율적인 최적화(Inefficient Optimization)가 발생할 수 있다. 표준화(Standardization) 또는 정규화(Normalization)는 수치적 일관성(Numerical Consistency)을 개선할 수 있으며, 결측값(Missing Value), 측정 오차(Measurement Error), 범주형 변수(Categorical Variable)는 적절한 전처리 전략(Preprocessing Strategy)을 사용하여 처리해야 한다.

목표 변수 스케일링(Target Variable Scaling)은 다층 퍼셉트론 회귀 모델의 학습 동작(Training Behavior)을 개선할 수도 있다. 목표값(Target Value)이 큰 수치적 크기(Numerical Magnitude)를 갖거나 서로 상당히 다른 범위를 갖는 경우, 이를 표준화된 표현(Standardized Representation) 또는 정규화된 표현(Normalized Representation)으로 변환하면 기울기 동작(Gradient Behavior)을 개선할 수 있다. 변환된 공간(Transformed Space)에서 생성된 예측값은 이후 대응하는 역변환(Inverse Transformation)을 사용하여 원래의 측정 단위로 다시 변환해야 한다.

은닉층(Hidden Layer)은 입력 변수와 연속적인 목표값(Continuous Target) 사이의 관계를 포착하는 중간 표현(Intermediate Representation)을 추출하는 역할을 수행한다. 각 뉴런은 아핀 변환(Affine Transformation)을 계산한 후 비선형 활성화 함수를 적용한다. 정류 선형 유닛(Rectified Linear Unit, ReLU), 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU), 쌍곡 탄젠트 함수(Hyperbolic Tangent Function)와 같은 활성화 함수는 기존 선형 회귀로 충분하게 표현할 수 없는 상호작용(Interaction), 비선형 추세(Nonlinear Trend), 복잡한 의존성(Complex Dependency)을 신경망이 모델링할 수 있도록 한다.

회귀 모델의 출력층(Output Layer)은 일반적으로 선형 활성화 함수(Linear Activation Function)를 사용하여 예측값이 임의의 실수 값(Real Numerical Value)을 가질 수 있도록 한다. 분류 출력(Classification Output)과 달리 회귀 예측(Regression Prediction)은 일반적으로 시그모이드(Sigmoid) 또는 소프트맥스(Softmax) 변환을 필요로 하지 않는다. 그러나 목표 변수가 음이 아닌 수량(Nonnegative Quantity)이나 0과 1 사이로 제한된 값(Bounded Value)과 같이 특정 범위로 제한되는 경우에는 대안적인 출력 함수(Alternative Output Function)가 적합할 수 있다.

단일 출력 회귀 문제(Single-Output Regression Problem)의 경우 최종 계층은 일반적으로 스칼라 예측값(Scalar Prediction)을 생성하는 하나의 뉴런을 포함한다. 다중 출력 회귀(Multi-Output Regression)에서는 출력층이 서로 다른 연속적인 목표 변수에 대응하는 여러 뉴런을 포함한다. 공유 은닉층(Shared Hidden Layer)은 여러 관련 예측 작업(Related Prediction Task)을 지원하는 표현을 학습할 수 있지만, 목표값의 스케일과 작업 난이도(Task Difficulty)의 차이로 인해 신중하게 균형을 조정한 최적화 목적 함수(Balanced Optimization Objective)가 필요할 수 있다.

다층 퍼셉트론 회귀 모델의 수학적 연산(Mathematical Operation)은 일련의 비선형 변환 이후 최종 출력 매핑(Final Output Mapping)이 수행되는 형태로 표현할 수 있다. 입력 벡터(Input Vector) x가 주어지면 은닉 표현(Hidden Representation)은 h⁽ˡ⁾ = f⁽ˡ⁾(W⁽ˡ⁾h⁽ˡ⁻¹⁾ + b⁽ˡ⁾)로 재귀적으로 계산된다. 최종 예측값(Final Prediction)은 일반적으로 ŷ = W_out h + b_out으로 표현되며, 여기서 h는 마지막 은닉층의 출력(Last Hidden-Layer Output)을 나타내고 최종 매개변수(Final Parameter)는 회귀 매핑(Regression Mapping)을 결정한다.

다층 퍼셉트론 회귀 모델을 학습시키기 위해서는 예측값(Predicted Value)과 실제 목표값(Actual Target Value) 사이의 수치적 불일치(Numerical Discrepancy)를 측정하는 손실 함수(Loss Function)가 필요하다. 평균 제곱 오차(Mean Squared Error), 평균 절대 오차(Mean Absolute Error), 후버 손실(Huber Loss)은 일반적으로 사용되는 회귀 목적 함수(Regression Objective)이다. 각 손실 함수는 예측 오차(Prediction Error)와 이상치(Outlier)에 서로 다르게 반응하므로, 손실 함수의 선택은 목표 응용 분야의 통계적 특성(Statistical Characteristic)과 운영 요구사항(Operational Requirement)을 반영해야 하는 중요한 공학적 의사결정(Engineering Decision)이다.

일반적으로 MSE로 약칭되는 평균 제곱 오차(Mean Squared Error)는 MSE = (1/N)Σᵢ(yᵢ − ŷᵢ)²로 계산된다. 여기서 N은 샘플의 수를 나타내고, yᵢ는 실제 목표값을 나타내며, ŷᵢ는 예측값을 나타낸다. 개별 오차를 제곱하는 것은 큰 편차(Large Deviation)에 더 높은 중요도를 부여한다. 이를 통해 모델이 상당한 예측 오차를 줄이도록 유도하는 동시에 매끄럽고 미분 가능한 최적화 목적 함수(Smooth and Differentiable Optimization Objective)를 제공한다.

일반적으로 MAE로 약칭되는 평균 절대 오차(Mean Absolute Error)는 예측값과 실제값 사이의 절대 차이(Absolute Difference)의 평균을 측정한다. 이는 MAE = (1/N)Σᵢ\|yᵢ − ŷᵢ\|로 표현된다. 평균 제곱 오차와 달리 평균 절대 오차는 예측 오차의 크기에 따라 선형적으로 증가하므로 극단적인 관측값(Extreme Observation)에 대한 민감도(Sensitivity)가 상대적으로 낮다. 또한 결과적으로 생성되는 평가지표(Metric)가 목표 변수의 원래 측정 단위를 유지하므로 해석이 직관적이다.

후버 손실(Huber Loss)은 비교적 작은 예측 오차에 대해서는 이차 페널티(Quadratic Penalty)를 적용하고, 더 큰 오차에 대해서는 선형 페널티(Linear Penalty)를 적용함으로써 평균 제곱 오차와 평균 절대 오차의 특성을 결합한다. 설정 가능한 임계값(Configurable Threshold)은 이러한 두 영역 사이의 전환(Transition)을 결정한다. 이러한 접근 방식은 정확한 예측값 주변에서의 매끄러운 기울기 동작(Smooth Gradient Behavior)과 비정상적으로 큰 오차 또는 잡음이 포함된 목표 측정값(Noisy Target Measurement)에 대한 낮은 민감도 사이에서 유용한 절충안(Compromise)을 제공한다.

순방향 전파(Forward Propagation) 과정에서 입력 특징은 출력층이 연속적인 예측값을 생성할 때까지 은닉층을 통과한다. 선택된 회귀 손실 함수(Regression Loss Function)는 이러한 예측값을 대응하는 목표값과 비교한다. 이후 역전파(Backpropagation)는 신경망 전체에서 기울기(Gradient)를 계산하며, 이를 통해 확률적 경사하강법(Stochastic Gradient Descent, SGD)이나 아담(Adam)과 같은 최적화 알고리즘(Optimization Algorithm)이 가중치 행렬(Weight Matrix)과 편향 벡터(Bias Vector)를 점진적으로 조정할 수 있다.

실용적인 파이토치 구현(PyTorch Implementation)은 10개의 입력 특징, 각각 64개와 32개의 뉴런을 포함하는 은닉층, 하나의 선형 출력 뉴런(Linear Output Neuron)으로 구성되는 회귀 신경망(Regression Network)을 정의할 수 있다. 각 은닉층 이후에 정류 선형 유닛 활성화(ReLU Activation)를 적용할 수 있으며, 출력층은 값의 범위가 제한되지 않은 상태로 유지된다. MSELoss 함수는 학습 목적 함수(Training Objective)를 계산할 수 있으며, 아담 최적화 알고리즘(Adam Optimizer)은 자동 미분(Automatic Differentiation)을 통해 생성된 기울기를 사용하여 신경망 매개변수를 갱신할 수 있다.

학습 워크플로(Training Workflow)는 사용 가능한 관측값을 학습 데이터셋(Training Dataset), 검증 데이터셋(Validation Dataset), 테스트 데이터셋(Test Dataset)으로 분리해야 한다. 학습 데이터는 모델 매개변수를 최적화하는 데 사용되고, 검증 데이터는 아키텍처 선택(Architectural Selection)과 하이퍼파라미터 조정(Hyperparameter Tuning)을 지원하며, 테스트 데이터는 예측 성능(Predictive Performance)에 대한 독립적인 평가(Independent Assessment)를 제공한다. 모델 개발 과정에서 정보 누출(Information Leakage)이 발생하는 것을 방지하기 위해 전처리 변환(Preprocessing Transformation)은 오직 학습 데이터만을 사용하여 적합시켜야 한다.

회귀 성능(Regression Performance)은 일반적으로 평균 절대 오차(MAE), 평균 제곱 오차(MSE), 평균 제곱근 오차(Root Mean Squared Error), 결정 계수(Coefficient of Determination)와 같은 평가지표를 사용하여 평가한다. 일반적으로 RMSE로 약칭되는 평균 제곱근 오차는 평균 제곱 오차의 제곱근(Square Root)이며, 예측 오차를 원래 목표 변수의 측정 단위로 표현한다. 일반적으로 R²로 표현되는 결정 계수는 평균값을 상수로 예측하는 기준 모델(Constant-Mean Reference)에 대한 상대적인 예측 성능을 측정하며, 예측 성능이 해당 기준 모델보다 낮은 경우 음수(Negative Value)가 될 수 있다.

잔차 분석(Residual Analysis)은 회귀 모델의 동작에 대한 추가적인 통찰을 제공한다. 잔차(Residual)는 관측된 목표값(Observed Target Value)과 이에 대응하는 예측값 사이의 차이이다. 운영 조건(Operating Condition), 목표값 범위(Target Range), 입력 특징값(Input Feature Value)에 따른 잔차 분포(Residual Distribution)를 분석하면 종합 성능 지표(Aggregate Performance Metric)만으로는 식별하기 어려운 체계적인 예측 편향(Systematic Prediction Bias), 이분산성(Heteroscedasticity), 불충분한 모델 용량(Insufficient Model Capacity), 누락된 설명 변수(Missing Explanatory Variable)를 발견할 수 있다.

지나치게 복잡한 다층 퍼셉트론 회귀 모델은 의미 있는 기저 패턴(Underlying Pattern) 대신 측정 잡음(Measurement Noise)이나 우연한 관계(Incidental Relationship)를 학습함으로써 학습 데이터셋에 과적합(Overfitting)될 수 있다. 가중치 감쇠(Weight Decay), 드롭아웃(Dropout), 조기 종료(Early Stopping)와 같은 정규화 기법(Regularization Technique)은 이러한 위험을 줄일 수 있다. 학습 손실(Training Loss)과 검증 손실(Validation Loss)을 모니터링하면 추가적인 모델 복잡도(Model Complexity)가 일반화(Generalization)를 개선하는지 또는 단순히 학습 관측값에 대한 민감도를 증가시키는지를 엔지니어가 식별하는 데 도움이 된다.

일반적인 다층 퍼셉트론 회귀 모델은 예측 불확실성(Predictive Uncertainty)에 대한 명시적인 측정값보다는 점 추정값(Point Estimate)을 생성한다. 불확실성 인식(Uncertainty Awareness)이 필요한 응용 분야에서는 분위수 회귀(Quantile Regression), 확률적 출력층(Probabilistic Output Layer), 심층 앙상블(Deep Ensemble)과 같은 대안적인 접근 방식을 통해 예측 구간(Prediction Interval)이나 조건부 분포(Conditional Distribution)를 추정할 수 있다. 이러한 방법은 특히 측정값에 잡음이 포함되거나 운영 조건이 가변적인 경우 예측 신뢰성(Prediction Reliability)에 대한 추가적인 정보를 제공한다.

신뢰할 수 있는 외삽(Reliable Extrapolation)은 여전히 신경망 회귀(Neural Network Regression)의 중요한 한계로 남아 있다. 다층 퍼셉트론은 학습 데이터셋에 표현된 범위 내에서 관계를 정확하게 근사하면서도 해당 범위를 벗어나는 경우 비현실적인 예측(Unrealistic Prediction)을 생성할 수 있다. 따라서 물리적 공정(Physical Process)을 포함하는 응용 분야에서는 모델의 예측값을 수용하기 전에 도메인 제약 조건(Domain Constraint), 대표적인 운영 조건(Representative Operating Condition), 분포 외 입력(Out-of-Distribution Input)을 감지하기 위한 적절한 메커니즘을 고려해야 한다.

산업 인공지능 응용 분야(Industrial Artificial Intelligence Application)는 제품 무게(Product Weight), 장비 온도(Equipment Temperature), 잔여 유효 수명(Remaining Useful Life, RUL), 에너지 소비량(Energy Consumption), 기계적 변위(Mechanical Displacement), 공정 품질 지표(Process Quality Indicator)를 추정하기 위해 다층 퍼셉트론 회귀 모델을 자주 사용한다. 유용한 정보를 포함하는 특징(Informative Feature)을 사용할 수 있는 경우 비교적 소형의 다층 퍼셉트론 아키텍처(Compact MLP Architecture)는 높은 계산 비용을 요구하는 시뮬레이션(Computationally Expensive Simulation)이나 고도로 특화된 해석적 모델(Analytical Model)을 필요로 하지 않고도 효과적인 수치 예측(Numerical Prediction)을 제공할 수 있다.

엣지 컴퓨팅(Edge Computing)과 물리적 인공지능(Physical AI) 시스템에서 회귀 모델은 실시간 상태 추정(Real-Time State Estimation), 센서 보상(Sensor Compensation), 공정 모니터링(Process Monitoring), 제어 관련 예측(Control-Related Prediction)을 지원할 수 있다. 아키텍처 설계 결정(Architectural Decision)은 예측 정확도(Prediction Accuracy)와 추론 지연 시간(Inference Latency), 메모리 사용량(Memory Consumption), 에너지 요구사항(Energy Requirement), 수치 정밀도(Numerical Precision) 사이의 균형을 유지해야 한다. 안전 필수 제어 응용 분야(Safety-Critical Control Application)에서 사용되는 모델은 일반적인 회귀 성능 평가를 넘어 독립적인 검증(Independent Validation)과 적절한 운영 안전장치(Operational Safeguard)도 필요로 한다.

효과적인 다층 퍼셉트론 회귀 모델(MLP Regression Model)을 개발하기 위해서는 데이터 전처리(Data Preprocessing), 목표값 스케일링(Target Scaling), 아키텍처 설계(Architectural Design), 손실 함수 선택(Loss Function Selection), 최적화(Optimization), 정규화(Regularization), 성능 평가(Performance Evaluation)를 체계적으로 통합해야 한다. 궁극적인 목적은 단순히 학습 데이터에 대한 수치적 오차(Numerical Error)를 최소화하는 것이 아니라, 계산 요구사항(Computational Requirement)과 응용 분야별 정확도 제약 조건(Application-Specific Accuracy Constraint)을 충족하면서 대표적인 운영 조건에 대해 일반화할 수 있는 신뢰성 높은 함수 매핑(Reliable Functional Mapping)을 확립하는 것이다.
