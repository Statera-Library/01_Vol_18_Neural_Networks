**Volume 18. Neural Networks**

# 11. Neural Network Architectural Patterns

## 11.00 Depth Width and Model Capacity

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

신경망(Neural Network)의 아키텍처(Architecture)는 입력층(Input Layer)에서 출력층(Output Layer)까지 정보가 변환되고, 표현되며, 처리되는 방식을 결정한다. 깊이(Depth), 너비(Width), 모델 용량(Model Capacity)은 신경망의 학습 능력(Learning Ability), 계산 복잡도(Computational Complexity), 일반화 성능(Generalization Performance)에 영향을 미치는 세 가지 기본 특성이다. 이러한 관계를 이해하는 것은 예측 정확도(Predictive Accuracy), 학습 안정성(Training Stability), 계산 효율성(Computational Efficiency) 사이의 균형을 유지하는 아키텍처를 설계하는 데 필수적이다.

신경망의 깊이(Network Depth)는 순전파(Forward Propagation) 과정에서 정보가 통과하는 연속적인 계산 계층(Computational Layer)의 수를 의미한다. 얕은 신경망(Shallow Neural Network)은 일반적으로 하나 또는 소수의 은닉층(Hidden Layer)을 포함하는 반면, 심층 신경망(Deep Neural Network)은 계층적 구조(Hierarchical Structure)로 구성된 다수의 계층을 포함한다. 깊이가 증가하면 신경망은 연속적인 비선형 변환(Nonlinear Transformation)을 수행하여 원시 입력 정보(Raw Input Information)를 점차 추상적이고 작업에 특화된 표현(Task-specific Representation)으로 변환할 수 있다.

신경망의 너비(Network Width)는 개별 계층에서 사용할 수 있는 뉴런(Neuron), 채널(Channel) 또는 특징 차원(Feature Dimension)의 수를 나타낸다. 완전 연결 신경망(Fully Connected Neural Network)에서 너비는 은닉 뉴런(Hidden Neuron)의 수에 해당한다. 합성곱 신경망(Convolutional Neural Network)에서는 일반적으로 특징 채널(Feature Channel)의 수를 의미하며, 트랜스포머(Transformer) 아키텍처에서는 임베딩 차원(Embedding Dimension)과 은닉 표현 크기(Hidden Representation Size)에 관련된다. 너비가 넓은 계층은 다양한 특징을 동시에 표현할 수 있는 더 큰 공간을 제공한다.

모델 용량(Model Capacity)은 신경망이 복잡한 함수(Complex Function)를 근사하고 데이터 내부의 관계를 포착할 수 있는 능력을 나타낸다. 용량이 부족한 신경망은 학습 문제의 근본적인 구조를 표현하지 못하여 과소적합(Underfitting)이 발생할 수 있다. 반대로 사용 가능한 학습 정보에 비해 유효 용량(Effective Capacity)이 지나치게 큰 신경망은 잡음(Noise)이나 관련성이 낮은 패턴을 암기할 수 있다. 따라서 모델 용량은 아키텍처 구조(Architectural Structure), 매개변수화(Parameterization), 학습 과정(Learning Process)에 의해 결정된다.

신경망 용량의 이론적 기반은 보편 근사 정리(Universal Approximation Theorem)와 밀접하게 관련된다. 적절한 조건에서 충분한 너비를 가진 단일 은닉층(Single Hidden Layer)을 포함하는 순방향 신경망(Feedforward Neural Network)은 콤팩트 정의역(Compact Domain)에서 연속 함수(Continuous Function)를 근사할 수 있다. 그러나 이러한 이론적 특성이 계산 효율성, 성공적인 최적화(Optimization), 효과적인 일반화를 보장하는 것은 아니다. 일부 복잡한 함수는 정확한 근사를 위해 현실적으로 구현하기 어려울 정도로 넓은 얕은 신경망을 요구할 수 있다.

심층 아키텍처(Deep Architecture)는 복잡한 함수를 보다 단순한 변환들의 합성(Composition)으로 표현함으로써 이러한 한계를 해결한다. 심층 신경망은 전체 매핑(Mapping)을 단일 은닉층에서 학습하는 대신 계산 역할을 여러 계층에 분산한다. 이러한 합성 구조(Compositional Structure)는 특정 계층적 함수(Hierarchical Function)를 얕은 아키텍처보다 효율적으로 표현할 수 있으며, 유사한 근사 정확도(Approximation Accuracy)를 달성하는 데 필요한 뉴런 또는 매개변수(Parameter)의 수를 줄일 수 있다.

계층적 특징 학습(Hierarchical Feature Learning)은 신경망의 깊이를 증가시키는 가장 중요한 장점 중 하나이다. 영상 인식(Image Recognition)에서 초기 계층(Early Layer)은 경계선(Edge), 방향성(Orientation), 단순한 질감(Texture)을 검출할 수 있으며, 중간 계층(Intermediate Layer)은 이러한 특징을 결합하여 형태(Shape)와 객체 구성 요소(Object Component)를 형성한다. 더 깊은 계층은 이러한 표현을 의미론적 개념(Semantic Concept)으로 통합한다. 유사한 계층적 변환은 언어 처리(Language Processing), 음향 인식(Acoustic Recognition), 시계열 분석(Time-series Analysis), 멀티모달 학습(Multimodal Learning) 시스템에서도 발생한다.

신경망의 너비를 증가시키는 것은 표현 용량(Representational Capacity)을 향상시키는 또 다른 메커니즘(Mechanism)을 제공한다. 너비가 넓은 계층은 여러 특징 표현(Feature Representation)을 병렬로 유지할 수 있으므로 추가적인 순차 변환(Sequential Transformation) 없이 다양한 관계를 포착할 수 있다. 이러한 특성은 입력 데이터가 다수의 독립적이거나 상관관계가 낮은 특징을 포함하는 경우에 특히 유용하다. 또한 넓은 아키텍처(Wide Architecture)는 은닉 표현 차원(Hidden Representation Dimension) 전체에 정보를 분산하는 과정에서 더 높은 유연성(Flexibility)을 제공할 수 있다.

깊이와 너비의 관계는 모든 학습 문제에서 상호 대체할 수 있는 것은 아니다. 깊고 좁은 신경망(Deep and Narrow Network)은 순차적 변환을 강조하는 반면, 얕고 넓은 신경망(Shallow and Wide Network)은 병렬 특징 표현(Parallel Feature Representation)을 강조한다. 두 아키텍처가 거의 동일한 수의 학습 가능한 매개변수(Trainable Parameter)를 포함하더라도 표현 능력(Expressive Ability), 최적화 동작(Optimization Behavior), 계산 특성(Computational Characteristic)은 상당히 다를 수 있다. 따라서 아키텍처의 기하학적 구조(Architectural Geometry)는 전체 매개변수 수만큼 중요하다.

매개변수 수(Parameter Count)는 모델 용량을 측정하는 편리한 지표이지만 완전한 측정 기준은 아니다. 완전 연결 계층(Fully Connected Layer)에서 학습 가능한 매개변수의 수는 입력 차원(Input Dimension)과 출력 차원(Output Dimension)의 곱에 출력 편향(Output Bias)의 수를 더한 값과 같다. 따라서 연속적인 은닉층의 너비를 증가시키면 매개변수 수가 대략 이차적으로 증가(Quadratic Growth)할 수 있다. 일정한 은닉층 너비(Hidden Width)를 유지하면서 깊이를 증가시키면 일반적으로 매개변수 수는 선형적으로 증가(Linear Growth)한다.

예를 들어, 256개의 입력 특징(Input Feature)을 256개의 출력 뉴런(Output Neuron)에 연결하는 완전 연결 은닉층은 65,536개의 가중치(Weight)와 256개의 편향(Bias)을 포함한다. 두 차원을 모두 512로 증가시키면 262,144개의 가중치와 512개의 편향이 생성되어 매개변수 수가 약 네 배로 증가한다. 반면, 256차원의 은닉층을 하나 추가하면 65,792개의 매개변수가 추가된다. 이러한 관계는 너비 확장(Width Expansion)과 깊이 확장(Depth Expansion)이 서로 다른 계산 및 메모리 요구사항(Memory Requirement)을 발생시키는 이유를 보여준다.

신경망의 실질적인 용량(Practical Capacity)은 활성화 함수(Activation Function)와 비선형 변환에도 의존한다. 비선형 활성화 함수(Nonlinear Activation Function)가 없다면 여러 개의 완전 연결 선형 계층(Linear Layer)을 쌓더라도 단일 아핀 변환(Affine Transformation)과 동일하다. 따라서 추가적인 깊이는 제한적인 표현 능력 향상만을 제공한다. ReLU, GELU, SiLU와 같은 활성화 함수는 비선형 동작(Nonlinear Behavior)을 도입하여 심층 신경망이 점차 복잡한 결정 경계(Decision Boundary)와 함수적 관계(Functional Relationship)를 구성할 수 있도록 한다.

신경망의 깊이를 증가시키면 기울기(Gradient)가 연속적인 계산 계층을 통해 역방향으로 전달되어야 하므로 상당한 최적화 문제(Optimization Challenge)가 발생한다. 미분값(Derivative)의 반복적인 곱셈은 기울기 소실(Vanishing Gradient) 또는 기울기 폭주(Exploding Gradient)를 발생시켜 매개변수 갱신(Parameter Update)을 불안정하거나 비효율적으로 만들 수 있다. 적절한 가중치 초기화(Weight Initialization), 정규화(Normalization), 활성화 함수, 학습률 스케줄(Learning Rate Schedule), 기울기 관리 기법(Gradient Management Technique)은 안정적인 정보 및 기울기 전파를 유지하는 데 필수적이다.

잔차 연결(Residual Connection), 건너뛰기 연결(Skip Connection), 고속도로 아키텍처(Highway Architecture)는 심층 신경망과 관련된 어려움을 해결하기 위한 구조적 메커니즘(Structural Mechanism)을 제공한다. 이러한 패턴은 표현과 기울기가 특정 변환을 우회할 수 있도록 대체 정보 전달 경로(Alternative Information Pathway)를 생성한다. 기울기 전파(Gradient Propagation)를 개선하고 유용한 특징을 보존함으로써 이러한 아키텍처는 훨씬 더 깊은 신경망을 실용적으로 구현할 수 있게 하며, 현대 신경망 설계(Modern Neural Network Design)의 중요한 기반을 형성한다.

너비가 넓은 신경망은 추가적인 뉴런이 중복 표현 경로(Redundant Representational Pathway)와 매개변수 갱신 과정에서 더 높은 유연성을 제공하기 때문에 경우에 따라 더욱 유리한 최적화 동작을 나타낼 수 있다. 과매개변수화 신경망(Overparameterized Network)은 매개변수 수가 학습 샘플(Training Sample)의 수를 초과하더라도 낮은 학습 오차(Training Error)를 달성할 수 있다. 그러나 너비의 증가가 자동으로 더 나은 일반화를 보장하는 것은 아니며, 그 효과는 초기화, 최적화, 규제(Regularization), 데이터 품질(Data Quality), 아키텍처 구성에 따라 달라진다.

모델 용량과 일반화의 관계는 전통적인 편향-분산 상충관계(Bias-Variance Trade-off)만으로 설명하기에는 더욱 복잡하다. 고전적 학습 이론(Classical Learning Theory)은 불충분한 용량을 높은 편향(High Bias)과 연관시키고, 과도한 용량을 잠재적으로 높은 분산(High Variance)과 연관시킨다. 현대 딥러닝(Modern Deep Learning)은 적절한 학습 조건에서 고도로 과매개변수화된 신경망도 효과적으로 일반화할 수 있음을 보여준다. 암묵적 규제(Implicit Regularization)와 학습된 표현(Learned Representation)의 구조는 이러한 동작에 기여한다.

이중 하강 현상(Double Descent Phenomenon)은 모델 용량에 대한 추가적인 관점을 제공한다. 일부 학습 환경에서는 용량이 증가함에 따라 테스트 오차(Test Error)가 처음에는 감소하고, 보간 임계점(Interpolation Threshold) 근처에서 증가한 후, 모델의 과매개변수화 수준이 더욱 높아지면서 다시 감소한다. 이러한 동작은 매개변수 수만으로 일반화 성능을 신뢰성 있게 예측할 수 없음을 보여준다. 그러나 이중 하강 현상은 보편적으로 발생하는 것이 아니며, 데이터셋(Dataset), 아키텍처, 최적화 과정, 실험 조건(Experimental Condition)에 따라 달라진다.

유효 모델 용량(Effective Model Capacity)은 물리적인 아키텍처를 반드시 변경하지 않더라도 규제 기법(Regularization Technique)을 통해 제어할 수 있다. 가중치 감쇠(Weight Decay)는 지나치게 큰 매개변수 값을 억제하고, 드롭아웃(Dropout)은 개별 뉴런에 대한 의존성을 감소시키며, 조기 종료(Early Stopping)는 학습 데이터에 대한 장기간의 적응을 제한한다. 데이터 증강(Data Augmentation)은 사용 가능한 학습 샘플의 다양성을 확장한다. 이러한 기법은 신경망이 이론적인 표현 용량(Theoretical Representational Capacity) 내에서 어떠한 함수를 학습하는지에 영향을 미친다.

병목 계층(Bottleneck Layer)은 표현 차원(Representation Dimension)과 계산 복잡도를 제어하기 위한 아키텍처 기반 접근 방식(Architectural Approach)을 제공한다. 중간 표현(Intermediate Representation)의 너비를 일시적으로 감소시킴으로써 신경망은 압축된 특징 처리(Compact Feature Processing)를 유도하고 계산 비용이 높은 연산을 줄일 수 있다. 추가적인 용량이 필요한 경우 후속 계층(Subsequent Layer)은 표현 차원을 복원하거나 확장할 수 있다. 그러나 지나치게 좁은 병목 계층은 중요한 정보를 손실시키고 아키텍처의 전체적인 표현 능력을 제한할 수 있다.

현대 신경망 아키텍처는 전체 신경망에서 동일한 차원을 유지하기보다 비균일한 깊이 및 너비 분포(Nonuniform Depth and Width Distribution)를 사용하는 경우가 많다. 초기 계층은 상세한 입력 정보를 보존하고, 중간 계층은 특징 차원을 확장하며, 후기 계층(Later Layer)은 예측을 위해 표현을 압축할 수 있다. 어텐션 모듈(Attention Module)과 특화된 계산 블록(Specialized Computational Block)은 신경망이 학습 작업의 특성에 따라 표현 용량을 할당할 수 있도록 한다.

계산 효율성은 표현 용량과 함께 평가되어야 한다. 깊이의 증가는 일반적으로 더 많은 순차 연산(Sequential Operation)을 발생시키며, 이는 추론 지연시간(Inference Latency)을 증가시키고 병렬 실행(Parallel Execution)을 제한할 수 있다. 너비의 증가는 일반적으로 더 큰 행렬 연산(Matrix Operation)을 발생시키므로 하드웨어 병렬성(Hardware Parallelism)의 이점을 활용할 수 있지만 추가적인 메모리 대역폭(Memory Bandwidth)과 저장 공간(Storage Space)을 요구한다. 실제 실행 성능(Execution Performance)은 하드웨어 아키텍처(Hardware Architecture), 수치 정밀도(Numerical Precision), 연산자 구현(Operator Implementation), 배치 크기(Batch Size)에 따라 달라진다.

학습 메모리 요구사항(Training Memory Requirement) 역시 깊은 아키텍처와 넓은 아키텍처 사이에서 차이가 발생한다. 심층 신경망은 역전파(Backpropagation)를 위해 다수의 계층에서 생성되는 중간 활성화 값(Intermediate Activation)을 저장해야 할 수 있는 반면, 넓은 신경망은 개별 계층에서 더 큰 활성화 텐서(Activation Tensor)를 생성한다. 혼합 정밀도(Mixed Precision), 활성화 체크포인팅(Activation Checkpointing), 메모리 효율적 계산 연산자(Memory-efficient Computational Operator)와 같은 기법은 이러한 요구사항을 감소시킬 수 있다. 따라서 아키텍처 설계에서는 매개변수 저장 공간뿐만 아니라 활성화 메모리(Activation Memory)도 고려해야 한다.

신경망의 규모 확장(Neural Network Scaling)은 모델의 깊이, 너비, 학습 데이터 규모(Training Data Volume), 계산 자원(Computational Resource) 사이의 균형을 요구한다. 충분한 학습 정보나 최적화 자원을 제공하지 않은 상태에서 모델 크기(Model Size)를 증가시키면 한계효용 감소(Diminishing Returns)가 발생할 수 있다. 반대로 모델 용량이 불충분한 상태에서 데이터셋의 크기를 증가시키면 학습 성능이 제한될 수 있다. 균형적 규모 확장(Coordinated Scaling)은 학습 효율성(Learning Efficiency)과 예측 품질(Predictive Quality)을 향상시키기 위해 이러한 요소에 가용 자원을 적절하게 분배하는 것을 목표로 한다.

실질적인 아키텍처 개발(Architecture Development)에서 깊이와 너비는 사전에 결정된 상수가 아니라 실험적 설계 변수(Experimental Design Variable)로 취급되어야 한다. 적절한 깊이와 너비를 가진 기준 신경망(Baseline Network)을 구축한 후 통제된 아키텍처 변경(Controlled Architectural Modification)을 수행할 수 있다. 일관된 학습 조건(Training Condition)에서 더 깊거나 넓은 변형 모델(Model Variant)을 비교하면 성능 제한의 원인이 불충분한 표현 용량, 최적화 문제 또는 부족한 학습 데이터에서 비롯되는지를 파악하는 데 도움이 된다.

아키텍처 평가(Architecture Evaluation)에는 학습 손실(Training Loss), 검증 손실(Validation Loss), 예측 정확도, 매개변수 수, 계산 연산량(Computational Operation Count), 최대 메모리 사용량(Peak Memory Consumption), 추론 지연시간, 처리량(Throughput)이 포함되어야 한다. 제거 실험(Ablation Study)은 개별 아키텍처 변경의 기여도를 분리하여 평가할 수 있으며, 반복 실험(Repeated Experiment)은 일관된 성능 향상과 무작위 변동(Random Variation)을 구분하는 데 도움이 된다. 동일한 매개변수, 계산량 또는 지연시간 예산(Latency Budget)에서 수행하는 비교는 아키텍처 효율성(Architectural Efficiency)에 대한 상호 보완적인 관점을 제공한다.

산업 인공지능(Industrial AI)과 엣지 컴퓨팅(Edge Computing) 환경에서 모델 용량을 최대화하는 것이 유일한 목표인 경우는 드물다. 실시간 인식(Real-time Perception), 자율 로보틱스(Autonomous Robotics), 임베디드 지능(Embedded Intelligence), 산업 검사 시스템(Industrial Inspection System)은 응답시간(Response Time), 전력 소비(Power Consumption), 열적 안정성(Thermal Stability), 하드웨어 가용성(Hardware Availability)과 관련된 운영 제약조건(Operational Constraint)을 충족해야 한다. 깊이와 너비가 신중하게 배분된 소형 아키텍처(Compact Architecture)는 예측 정확도가 소폭 높은 대규모 신경망보다 더 높은 실질적 가치를 제공할 수 있다.

궁극적으로 깊이, 너비, 모델 용량은 신경망 아키텍처 설계의 구조적 기반(Structural Foundation)을 형성한다. 깊이는 계층적 학습(Hierarchical Learning)과 합성적 학습(Compositional Learning)을 가능하게 하고, 너비는 다양한 병렬 표현(Parallel Representation)을 지원하며, 용량은 신경망이 잠재적으로 학습할 수 있는 함수의 범위(Function Space)를 결정한다. 이러한 요소를 최적화, 규제, 잔차 연결, 병목 계층, 어텐션 메커니즘(Attention Mechanism), 모듈형 설계(Modular Design)와 효과적으로 통합함으로써 정확하고 확장 가능하며 계산 효율적인 신경망을 개발할 수 있다.

## 11.01 Residual Connections

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

잔차 연결(Residual Connection)은 신경망(Neural Network)이 연속적인 계층을 통해 정보를 보존하면서 복잡한 변환(Complex Transformation)을 학습할 수 있도록 하는 기본적인 아키텍처 패턴(Architectural Pattern)이다. 각 계층 그룹이 입력에 대한 완전한 변환을 학습하도록 요구하는 대신, 잔차 아키텍처(Residual Architecture)는 원래의 표현(Original Representation)을 학습된 수정값(Learned Modification)과 결합할 수 있는 직접적인 경로(Direct Pathway)를 도입한다. 이러한 접근 방식은 심층 신경망(Deep Neural Network)의 학습 가능성(Trainability)을 향상시키고 계층적 특징 학습(Hierarchical Feature Learning)을 지원한다.

잔차 연결의 도입 배경은 신경망의 깊이(Network Depth)를 증가시키는 과정에서 발생하는 어려움에서 비롯된다. 더 깊은 아키텍처는 이론적으로 더 큰 표현 용량(Representational Capacity)을 가지지만, 추가적인 계층이 도입됨에 따라 실제 성능(Practical Performance)이 반드시 향상되는 것은 아니다. 기존의 심층 신경망(Conventional Deep Network)은 동일한 함수를 표현할 수 있는 충분한 용량을 가지고 있더라도 얕은 신경망(Shallow Network)보다 더 높은 학습 오차(Training Error)를 나타낼 수 있다.

이러한 현상은 성능 저하 문제(Degradation Problem)라고 하며, 일반적인 과적합(Overfitting)과는 구별된다. 과적합은 학습 성능(Training Performance)이 향상되는 반면 일반화 성능(Generalization Performance)이 저하될 때 발생한다. 반면, 성능 저하 문제는 신경망의 깊이가 증가함에 따라 학습 오차가 증가하는 현상을 의미한다. 이러한 동작은 최적화 과정(Optimization Process)이 점차 복잡해지는 계산 구조(Computational Structure) 내에서 적절한 매개변수 구성(Parameter Configuration)을 발견하는 데 어려움을 겪고 있음을 나타낸다.

잔차 학습(Residual Learning)은 신경망이 학습해야 하는 변환을 재정의(Reformulation)함으로써 이러한 어려움을 해결한다. 원하는 매핑(Desired Mapping) H(x)를 직접 근사하는 대신, 잔차 블록(Residual Block)은 원하는 매핑과 원래 입력(Original Input)의 차이로 정의되는 잔차 함수(Residual Function) F(x)를 학습한다. 결과적인 출력은 H(x) = F(x) + x로 표현되며, 여기서 x는 입력을 나타내고 F(x)는 잔차 분기(Residual Branch)에 의해 학습된 변환을 나타낸다.

잔차 학습의 핵심 원리(Core Principle)는 연속적인 변환을 통해 전체 표현을 재구성(Reconstruction)하는 것보다 기존 표현(Existing Representation)을 수정하는 것이 더 쉬울 수 있다는 점이다. 원하는 매핑이 항등 변환(Identity Transformation)에 가까운 경우, 잔차 분기는 상대적으로 작은 보정값(Correction)만을 학습하면 된다. 수정이 필요하지 않은 경우 잔차 함수는 0에 가까워질 수 있으며, 이를 통해 원래 입력이 최소한의 변경만으로 블록을 통과하여 전파될 수 있다.

일반적인 잔차 블록은 변환 분기(Transformation Branch)와 지름길 분기(Shortcut Branch)로 구성된다. 변환 분기는 완전 연결 계층(Fully Connected Layer), 합성곱 계층(Convolutional Layer), 정규화 계층(Normalization Layer), 활성화 함수(Activation Function)와 같은 학습 가능한 연산(Trainable Operation)을 포함한다. 지름길 분기는 입력을 블록의 출력 방향으로 직접 전달한다. 두 분기의 출력은 원소별 덧셈(Element-wise Addition)을 통해 결합되어 보존된 정보(Preserved Information)와 새롭게 학습된 정보(Newly Learned Information)를 모두 포함하는 표현을 생성한다.

항등 지름길(Identity Shortcut)은 잔차 연결의 가장 단순한 구현 방식(Implementation Method)을 나타낸다. 입력 텐서(Input Tensor)와 출력 텐서(Output Tensor)가 동일한 차원을 가지는 경우, 지름길 분기는 추가적인 학습 가능 매개변수(Trainable Parameter)를 도입하지 않고 입력을 전달할 수 있다. 이러한 설계는 최소한의 계산 오버헤드(Computational Overhead)로 효율적인 정보 전달 경로(Information Pathway)를 제공한다. 항등 지름길은 일관된 표현 차원(Representation Dimension)을 가진 반복적인 계산 블록(Computational Block)을 포함하는 아키텍처에서 특히 유용하다.

입력 차원(Input Dimension)과 출력 차원(Output Dimension)이 서로 다른 경우, 두 표현 중 하나를 수정하지 않고는 직접적인 원소별 덧셈을 수행할 수 없다. 투영 지름길(Projection Shortcut)은 입력을 잔차 분기와 결합하기 전에 학습 가능한 변환(Learnable Transformation)을 적용함으로써 이러한 문제를 해결한다. 완전 연결 투영(Fully Connected Projection) 또는 1×1 합성곱(One-by-One Convolution)은 잔차 학습 구조(Residual Learning Structure)를 유지하면서 특징 차원(Feature Dimension), 채널 수(Channel Count), 공간 해상도(Spatial Resolution)를 정렬하기 위해 일반적으로 사용된다.

잔차 연결은 역전파(Backpropagation) 과정에서 기울기 전파(Gradient Propagation)에 상당한 영향을 미친다. 기존의 순차적 신경망(Sequential Network)에서 기울기(Gradient)는 모든 중간 변환(Intermediate Transformation)을 통과해야 하므로 지나치게 작아지거나 커질 수 있다. 잔차 블록은 입력에 대한 출력의 미분값(Derivative)에 가산적 항등 성분(Additive Identity Component)을 도입한다. 이러한 성분은 잔차 변환(Residual Transformation)의 미분값에 전적으로 의존하지 않는 대체 기울기 전달 경로(Alternative Gradient Pathway)를 제공한다.

y = x + F(x)로 정의되는 잔차 블록에서 입력에 대한 미분값은 항등 성분(Identity Component)과 잔차 함수의 야코비안(Jacobian)으로 구성된다. 따라서 잔차 분기가 상대적으로 작은 미분값을 생성하더라도 기울기는 지름길을 통해 전파될 수 있다. 잔차 연결이 기울기 소실(Vanishing Gradient)이나 기울기 폭주(Exploding Gradient)를 완전히 제거하는 것은 아니지만, 심층 계산 구조(Deep Computational Structure) 전반에서 기울기 전달 가능성(Gradient Accessibility)을 상당히 향상시킨다.

잔차 연결의 장점은 여러 개의 블록이 연속적으로 쌓인 구조(Stacked Block Structure)에서도 나타난다. 각 블록은 이전 블록에서 전달받은 표현에 점진적인 변환(Incremental Transformation)을 추가한다. 따라서 정보는 단일한 비선형 연산(Nonlinear Operation)의 순차적 경로에만 의존하지 않고 직접 경로(Direct Pathway)와 변환 경로(Transformed Pathway)의 조합을 통해 전달될 수 있다. 이러한 구조는 심층 신경망이 초기 계산 단계(Early Computational Stage)의 유용한 정보를 보존하면서 표현을 점진적으로 정제(Progressive Refinement)할 수 있도록 한다.

잔차 연결은 일반적으로 ResNet이라고 불리는 잔차 신경망(Residual Network)을 통해 널리 알려지게 되었다. 이러한 아키텍처는 수십 개 또는 수백 개의 계층을 포함하는 합성곱 신경망(Convolutional Neural Network)이 잔차 학습을 통해 효과적으로 학습될 수 있음을 입증하였다. 이러한 성공은 잔차 연결을 표준적인 아키텍처 구성 요소(Standard Architectural Component)로 정착시켰으며, 정보 전파(Information Propagation)와 기울기 전파가 구조적으로 지원될 때 신경망의 깊이를 증가시키는 것이 훨씬 더 실용적이라는 사실을 보여주었다.

잔차 블록은 정규화 함수(Normalization Function)와 활성화 함수의 다양한 배치 방식(Arrangement)에 따라 구성될 수 있다. 후활성화 잔차 블록(Post-activation Residual Block)에서는 잔차 분기와 지름길 분기가 결합된 이후 활성화 함수가 적용된다. 사전 활성화 잔차 블록(Pre-activation Residual Block)에서는 일반적으로 학습 가능한 변환 이전에 정규화와 활성화가 배치된다. 사전 활성화 설계(Pre-activation Design)는 연속적인 블록 사이에서 더욱 직접적인 항등 경로(Identity Pathway)를 보존하여 매우 깊은 아키텍처에서 정보 전파를 지원할 수 있다.

병목 잔차 블록(Bottleneck Residual Block)은 표준 잔차 아키텍처의 계산 효율적인 변형(Computationally Efficient Variation)을 제공한다. 이러한 블록은 계산 비용이 높은 변환을 수행하기 전에 중간 표현(Intermediate Representation)의 차원을 일시적으로 감소시키고, 이후 필요한 출력 차원을 복원한다. 잔차 학습과 차원 축소(Dimensionality Reduction)를 결합함으로써 병목 아키텍처(Bottleneck Architecture)는 매개변수 수(Parameter Count), 계산 복잡도(Computational Complexity), 메모리 소비량(Memory Consumption)을 제어하면서 상당한 신경망 깊이를 지원할 수 있다.

잔차 연결은 합성곱 신경망에만 제한되지 않는다. 다층 퍼셉트론(Multilayer Perceptron, MLP)은 완전 연결 블록(Fully Connected Block) 사이에 잔차 경로(Residual Pathway)를 통합하여 더 깊은 아키텍처가 정형 데이터(Tabular Data), 임베딩(Embedding), 수치 특징(Numerical Feature)을 처리할 수 있도록 한다. 현대적인 MLP 기반 아키텍처(Modern MLP-based Architecture)는 반복적인 계산 단계 전반에서 학습 안정성(Training Stability)을 향상시키고 유용한 표현을 보존하기 위해 정규화 및 특징 혼합 연산(Feature-mixing Operation)과 함께 잔차 연결을 사용하는 경우가 많다.

트랜스포머 아키텍처(Transformer Architecture) 역시 잔차 연결에 광범위하게 의존한다. 어텐션 모듈(Attention Module)과 순방향 신경망(Feedforward Neural Network)은 일반적으로 문맥 정보(Contextual Information)와 비선형 특징 변환(Nonlinear Feature Transformation)을 통합하면서 입력 표현(Input Representation)을 보존하는 잔차 구조(Residual Structure)로 구성된다. 이러한 연결은 토큰 임베딩(Token Embedding)의 반복적인 정제(Iterative Refinement)를 지원하며, 심층 언어 모델(Deep Language Model), 비전 트랜스포머(Vision Transformer), 멀티모달 신경망(Multimodal Neural Network)의 성공적인 학습에 기여한다.

잔차 연결과 정규화 사이의 상호작용(Interaction)은 심층 아키텍처에서 특히 중요하다. 정규화는 활성화 값의 크기(Activation Magnitude)를 조절하는 데 도움을 주는 반면, 잔차 경로는 정보를 보존하고 기울기 전파를 촉진한다. 그러나 정규화 계층의 배치 위치(Placement)는 최적화 동작(Optimization Behavior)에 상당한 영향을 미칠 수 있다. 따라서 사전 정규화(Pre-normalization)와 사후 정규화(Post-normalization)와 같은 아키텍처 구성(Architectural Configuration)은 다수의 잔차 블록을 포함하는 신경망을 설계할 때 신중하게 고려되어야 한다.

잔차 스케일링(Residual Scaling)은 학습된 변환의 크기를 제어하기 위한 추가적인 메커니즘(Mechanism)을 제공한다. 잔차 함수를 입력에 직접 더하는 대신, 스케일링 계수(Scaling Coefficient)를 사용하여 잔차 함수의 기여도(Contribution)를 조절할 수 있다. 이러한 접근 방식은 특히 초기 학습 단계(Early Training Stage)에서 개별 블록이 지나치게 큰 수정값을 도입하는 것을 방지할 수 있다. 학습 가능한 스케일링 매개변수(Learnable Scaling Parameter)와 깊이 의존적 초기화 전략(Depth-dependent Initialization Strategy)은 매우 깊은 신경망의 안정성을 더욱 향상시킬 수 있다.

잔차 연결은 모델 용량(Model Capacity)의 효과적인 활용(Effective Utilization)에도 영향을 미친다. 심층 잔차 신경망(Deep Residual Network)은 모든 입력에 대해 모든 블록이 반드시 상당한 변환을 수행하도록 요구하지 않는다. 일부 블록은 상대적으로 작은 보정값을 학습하는 반면, 다른 블록은 더욱 중요한 특징 수정(Feature Modification)에 기여할 수 있다. 이러한 유연성(Flexibility)은 신경망이 학습 문제(Learning Problem)의 복잡성과 특성에 따라 표현 역할(Representational Responsibility)을 여러 계층에 분산할 수 있도록 한다.

잔차 연결의 다양한 장점에도 불구하고 성공적인 학습이나 우수한 일반화 성능을 보장하는 것은 아니다. 부적절한 초기화(Initialization), 지나치게 높은 학습률(Learning Rate), 불충분한 정규화, 잘못 설계된 투영 지름길은 여전히 불안정한 최적화(Unstable Optimization)를 발생시킬 수 있다. 또한 잔차 블록의 수를 증가시키면 추가적인 계산 및 메모리 요구사항(Memory Requirement)이 발생한다. 따라서 잔차 아키텍처 설계는 최적화 전략(Optimization Strategy), 규제 기법(Regularization Method), 가용 하드웨어 자원(Available Hardware Resource)과 조화를 이루어야 한다.

실질적인 신경망 개발(Neural Network Development)에서 잔차 연결의 효과는 통제된 아키텍처 비교(Controlled Architectural Comparison)를 통해 평가할 수 있다. 유사한 깊이와 매개변수 수를 가진 기존의 순차적 신경망과 잔차 신경망을 일관된 실험 조건(Experimental Condition)에서 학습시킬 수 있다. 학습 손실(Training Loss), 검증 성능(Validation Performance), 기울기 크기(Gradient Magnitude), 수렴 속도(Convergence Speed), 추론 지연시간(Inference Latency), 메모리 소비량은 잔차 학습의 실제 기여도를 파악하기 위한 유용한 측정 지표(Measurement Metric)를 제공한다.

산업 인공지능(Industrial AI) 응용 분야에서 잔차 아키텍처는 영상 검사(Visual Inspection), 객체 검출(Object Detection), 센서 융합(Sensor Fusion), 예지 보전(Predictive Maintenance), 로봇 인식(Robotic Perception)에 광범위하게 적용될 수 있다. 기존 표현을 보존하면서 작업에 특화된 정제(Task-specific Refinement)를 도입하는 능력은 이러한 아키텍처를 복잡한 인식 문제(Recognition Problem)에 적합하게 만든다. 그러나 엣지 컴퓨팅(Edge Computing) 환경에서는 실시간 처리(Real-time Processing)와 자원 제약조건(Resource Constraint)을 충족하기 위해 잔차 블록의 깊이, 너비(Width), 계산 연산(Computational Operation)을 신중하게 선택해야 한다.

궁극적으로 잔차 연결은 심층 신경망 설계(Deep Neural Network Design)를 순수한 순차적 처리 구조(Sequential Processing Structure)에서 점진적인 표현 정제(Incremental Representation Refinement)와 대체 정보 전달 경로(Alternative Information Pathway)를 지원하는 아키텍처로 전환한다. 항등 매핑(Identity Mapping)과 학습된 잔차 변환(Learned Residual Transformation)을 결합함으로써 최적화 가능성(Optimization Accessibility)을 향상시키고, 가치 있는 특징을 보존하며, 더 깊은 아키텍처를 구현할 수 있도록 한다. 정규화, 병목 계층(Bottleneck Layer), 어텐션 메커니즘(Attention Mechanism), 모듈형 설계(Modular Design)와의 통합은 현대 딥러닝 아키텍처(Modern Deep Learning Architecture)의 기본적인 설계 원리(Fundamental Design Principle)를 확립한다.

## 11.02 Skip Connections and Highway Networks

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

건너뛰기 연결(Skip Connection)과 고속도로 신경망(Highway Network)은 심층 신경망(Deep Neural Network)에서 정보 전달(Information Transmission)과 최적화(Optimization)를 향상시키기 위해 설계된 아키텍처 패턴(Architectural Pattern)이다. 기존의 순차적 아키텍처(Sequential Architecture)는 정보가 모든 중간 계층(Intermediate Layer)을 통과하도록 요구하므로 정보 손실(Information Loss)과 기울기 불안정성(Gradient Instability)이 발생할 수 있다. 이러한 패턴은 대체 계산 경로(Alternative Computational Pathway)를 구축함으로써 신경망이 복잡한 비선형 변환(Nonlinear Transformation)을 수행하면서 유용한 표현(Representation)을 보존할 수 있도록 한다.

건너뛰기 연결은 신경망 내부에서 서로 인접하지 않은 계층(Nonadjacent Layer) 사이의 직접 연결(Direct Connection)을 의미한다. 정보 흐름(Information Flow)을 연속적인 계층으로 제한하는 대신, 건너뛰기 연결은 초기 표현(Earlier Representation)이 하나 이상의 중간 변환(Intermediate Transformation)을 우회하여 이후의 계산에 직접 기여할 수 있도록 한다. 이러한 구조적 변경(Structural Modification)은 다중 정보 전달 경로(Multiple Information Pathway)를 생성하고, 심층 계층이 순차적 특징 처리(Sequential Feature Processing)에만 의존하는 정도를 감소시킨다.

건너뛰기 연결의 도입 배경은 신경망 깊이(Network Depth)를 증가시키는 과정에서 발생하는 한계와 밀접하게 관련된다. 추가적인 계층이 도입되면 반복적인 비선형 변환이 유용한 입력 특성(Input Characteristic)을 억제하거나 중간 표현(Intermediate Representation)을 왜곡할 수 있다. 역전파(Backpropagation) 과정에서 미분값(Derivative)의 반복적인 곱셈은 기울기 소실(Vanishing Gradient)이나 기울기 폭주(Exploding Gradient)를 발생시킬 수도 있다. 건너뛰기 연결은 정보와 기울기 전달(Gradient Transmission)을 위한 더 짧은 경로를 제공함으로써 이러한 어려움을 해결한다.

잔차 연결(Residual Connection)은 초기 표현이 원소별 덧셈(Element-wise Addition)을 통해 학습된 변환(Learned Transformation)과 결합되는 건너뛰기 연결의 특정 형태를 나타낸다. 그러나 건너뛰기 연결은 더욱 광범위한 아키텍처 메커니즘(Architectural Mechanism)을 포함한다. 신경망 아키텍처의 요구사항에 따라 덧셈(Addition), 연결 결합(Concatenation), 학습 가능한 투영(Learnable Projection), 게이팅 연산(Gating Operation)을 사용하여 서로 다른 계산 단계(Computational Stage)의 정보를 통합할 수 있다.

가산적 건너뛰기 연결(Additive Skip Connection)은 서로 대응하는 텐서 원소(Tensor Element)를 더함으로써 표현을 결합한다. 이러한 접근 방식은 호환 가능한 입력 차원(Input Dimension)과 출력 차원(Output Dimension)을 요구하며, 일반적으로 최소한의 계산 오버헤드(Computational Overhead)만을 발생시킨다. 결과 표현의 차원(Dimensionality)을 유지함으로써 가산적 연결은 반복적인 계산 블록(Computational Block)을 효율적으로 구성할 수 있도록 한다. 잔차 신경망(Residual Network)은 안정적인 최적화(Stable Optimization)와 점진적인 특징 정제(Incremental Feature Refinement)를 지원하기 위해 이러한 메커니즘을 광범위하게 활용한다.

연결 결합형 건너뛰기 연결(Concatenative Skip Connection)은 선택된 특징 차원(Feature Dimension)을 따라 초기 표현과 후기 표현(Later Representation)을 연결하여 결합한다. 가산적 연결과 달리 연결 결합(Concatenation)은 후속 변환(Subsequent Transformation)이 적용되기 전에 개별 특징 구성 요소(Feature Component)를 보존한다. 이러한 메커니즘은 후기 계층이 원래 특징(Original Feature)과 새롭게 생성된 특징(Newly Generated Feature)에 독립적으로 접근할 수 있도록 하지만, 표현 차원, 매개변수 수(Parameter Count), 메모리 소비량(Memory Consumption)을 증가시킬 수 있다.

인코더-디코더 아키텍처(Encoder-Decoder Architecture)는 표현 압축(Representation Compression) 과정에서 손실된 정보를 복원하기 위해 연결 결합형 건너뛰기 연결을 자주 활용한다. 영상 분할(Image Segmentation)에서 인코더(Encoder)는 의미론적 특징(Semantic Feature)을 추출하면서 공간 해상도(Spatial Resolution)를 점진적으로 감소시킨다. 건너뛰기 연결은 대응하는 인코더 단계(Encoder Stage)의 고해상도 특징(High-resolution Feature)을 디코더 단계(Decoder Stage)로 전달하여 상세한 공간적 경계(Spatial Boundary)를 재구성하고 픽셀 수준 예측(Pixel-level Prediction)의 정확도를 향상시킨다.

밀집 연결성(Dense Connectivity)은 각 계층을 여러 이전 계층(Preceding Layer)과 연결함으로써 건너뛰기 연결의 개념을 확장한다. 밀집 연결 아키텍처(Densely Connected Architecture)에서는 초기 특징 표현(Feature Representation)이 후속 계산 단계에서 직접 접근 가능한 상태로 유지된다. 이러한 설계는 특징 재사용(Feature Reuse)을 촉진하고 다수의 기울기 전파 경로(Gradient Propagation Pathway)를 제공한다. 그러나 광범위한 연결 결합은 활성화 메모리 요구사항(Activation Memory Requirement)을 증가시키고 특징 차원 관리(Feature Dimension Management)에 추가적인 복잡성을 발생시킬 수 있다.

기존의 건너뛰기 연결은 정보 흐름을 향상시키지만, 그 기여도(Contribution)는 일반적으로 고정된 아키텍처 구조(Fixed Architectural Structure)에 의해 결정된다. 예를 들어, 항등 지름길(Identity Shortcut)은 특정 샘플(Sample)에 대해 해당 정보를 보존하는 것이 유익한지 여부와 관계없이 입력을 전달한다. 고속도로 신경망은 신경망이 변환된 표현(Transformed Representation)과 직접 전달된 표현(Directly Transmitted Representation)의 상대적 기여도(Relative Contribution)를 조절할 수 있도록 학습 가능한 제어 메커니즘(Learnable Control Mechanism)을 도입한다.

고속도로 신경망은 게이트 기반 정보 전달 경로(Gated Information Pathway)를 통해 매우 깊은 신경망의 최적화를 촉진하기 위해 도입되었다. 이러한 설계는 순환 신경망(Recurrent Neural Network), 특히 장단기 기억 신경망(Long Short-Term Memory Network, LSTM)에서 사용되는 게이팅 메커니즘(Gating Mechanism)으로부터 영감을 받았다. 고속도로 신경망은 지름길 전달(Shortcut Transmission)을 무조건적인 연산(Unconditional Operation)으로 처리하는 대신, 정보가 어떻게 처리되고 전파되어야 하는지를 동적으로 결정하는 학습 가능한 게이트(Trainable Gate)를 사용한다.

일반적인 고속도로 계층(Highway Layer)은 변환 함수(Transformation Function), 변환 게이트(Transform Gate), 전달 게이트(Carry Gate)로 구성된다. 변환 함수는 입력으로부터 수정된 표현(Modified Representation)을 생성하며, 변환 게이트는 해당 표현의 기여도를 제어한다. 전달 게이트는 출력으로 직접 전달되는 원래 정보(Original Information)의 양을 조절한다. 이러한 구성 요소들은 특징 변환(Feature Transformation)과 정보 보존(Information Preservation) 사이의 균형을 유지하기 위한 적응형 메커니즘(Adaptive Mechanism)을 제공한다.

고속도로 계층의 수학적 공식화(Mathematical Formulation)는 y = H(x) ⊙ T(x) + x ⊙ C(x)로 표현할 수 있다. 여기서 H(x)는 학습된 변환(Learned Transformation), T(x)는 변환 게이트, C(x)는 전달 게이트를 나타낸다. 기호 ⊙는 원소별 곱셈(Element-wise Multiplication)을 의미한다. 이러한 공식화는 개별 특징 구성 요소가 학습된 게이트 값(Learned Gate Value)에 따라 서로 다른 비율의 변환된 정보(Transformed Information)와 보존된 정보(Preserved Information)를 전달받을 수 있도록 한다.

일반적인 단순화 방식(Simplification Method)은 전달 게이트를 C(x) = 1 − T(x)로 정의하는 것이다. 이러한 구성에서 고속도로 계층은 y = H(x) ⊙ T(x) + x ⊙ (1 − T(x))로 표현된다. 이러한 상보적 관계(Complementary Relationship)는 독립적으로 학습되는 게이팅 함수(Gating Function)의 수를 감소시키고, 원래 입력(Original Input)과 변환된 표현 사이에서 특징별 보간(Feature-wise Interpolation)을 생성한다. 결과적인 동작은 입력과 학습된 게이팅 매개변수(Learned Gating Parameter) 모두에 의존한다.

변환 게이트는 일반적으로 0과 1 사이의 값을 생성하는 시그모이드 활성화 함수(Sigmoid Activation Function)를 사용하여 구현된다. 게이트 값(Gate Value)이 0에 가까워지면 대응하는 입력 구성 요소(Input Component)는 주로 전달 경로(Carry Pathway)를 통해 보존된다. 게이트 값이 1에 가까워지면 변환된 구성 요소(Transformed Component)가 지배적인 역할을 수행한다. 중간값(Intermediate Value)은 신경망이 보존된 정보와 변환된 정보를 다양한 비율로 결합할 수 있도록 한다.

게이트 초기화(Gate Initialization)는 고속도로 신경망의 최적화에서 중요한 역할을 수행한다. 변환 게이트 편향(Transform Gate Bias)은 게이트가 초기에 전달 경로를 통한 정보 전달을 선호하도록 음수 값(Negative Value)으로 초기화되는 경우가 많다. 이러한 구성은 심층 고속도로 신경망(Deep Highway Network)이 여러 항등 매핑(Identity Mapping)의 집합과 유사한 동작으로 학습을 시작할 수 있도록 한다. 최적화가 진행됨에 따라 게이트는 비선형 변환이 언제, 어디에서 유익한지를 점진적으로 학습할 수 있다.

고속도로 신경망은 전달 메커니즘(Carry Mechanism)을 통해 대체 기울기 전달 경로(Alternative Gradient Pathway)를 제공한다. 전달 게이트가 충분히 열린 상태를 유지하면 기울기는 비선형 변환의 미분값에 전적으로 의존하지 않고 여러 계층을 통과하여 전파될 수 있다. 그러나 전체 기울기(Overall Gradient)는 게이팅 함수 자체의 미분값에도 의존한다. 따라서 고속도로 연결(Highway Connection)은 모든 학습 조건에서 완벽하게 안정적인 기울기 전파를 보장하지는 않지만, 기울기 전달 가능성(Gradient Accessibility)을 향상시킨다.

잔차 신경망과 고속도로 신경망의 주요 차이점은 정보 흐름을 제어하는 접근 방식에 있다. 잔차 신경망은 일반적으로 항등 경로(Identity Pathway)와 별도의 제한이 없는 학습된 잔차 변환(Learned Residual Transformation)을 덧셈을 통해 결합한다. 고속도로 신경망은 변환된 정보와 보존된 정보를 조절하기 위해 곱셈 기반 게이트(Multiplicative Gate)를 사용한다. 잔차 연결은 구조적 단순성(Structural Simplicity)을 강조하는 반면, 고속도로 연결은 입력 의존적 정보 라우팅(Input-dependent Information Routing)을 통해 더 높은 유연성(Flexibility)을 제공한다.

이러한 추가적인 유연성은 계산상의 상충관계(Computational Trade-off)를 발생시킨다. 고속도로 신경망은 학습 가능한 게이팅 함수를 요구하므로 매개변수 수, 계산 연산량(Computational Operation Count), 활성화 메모리 요구사항을 증가시킬 수 있다. 게이트 포화(Gate Saturation)는 기울기 크기(Gradient Magnitude)를 감소시키고 개별 경로의 적응성(Adaptability)을 제한할 수도 있다. 따라서 고속도로 아키텍처의 장점은 적응형 정보 제어(Adaptive Information Control)가 추가적인 최적화 및 계산 복잡도(Computational Complexity)를 정당화할 수 있는지에 따라 달라진다.

건너뛰기 연결과 고속도로 메커니즘(Highway Mechanism)은 유효 신경망 깊이(Effective Network Depth)에도 영향을 미친다. 신경망이 다수의 계산 계층(Computational Layer)을 포함하더라도 개별 표현은 더 짧은 경로를 통해 전달되거나 서로 다른 수준의 변환을 경험할 수 있다. 고속도로 신경망에서 학습된 게이트는 각 단계에서 특정 특징이 수정되는 정도를 조절할 수 있다. 이러한 동작은 실제로 실행되는 연산의 수를 반드시 감소시키지 않더라도 신경망이 표현 처리(Representational Processing)를 적응적으로 조절할 수 있도록 한다.

현대 신경망 아키텍처(Modern Neural Network Architecture)는 지름길 기반 정보 처리(Shortcut-based Information Processing)의 다양한 확장 방식을 통합한다. 트랜스포머 블록(Transformer Block)은 어텐션 변환(Attention Transformation)과 순방향 변환(Feedforward Transformation) 전반에서 토큰 표현(Token Representation)을 보존하기 위해 잔차 경로를 사용한다. 게이트 기반 잔차 아키텍처(Gated Residual Architecture)는 학습된 수정값의 기여도를 조절하며, 특징 융합 신경망(Feature Fusion Network)은 다양한 해상도의 표현을 결합한다. 이러한 설계는 선택적 특징 정제(Selective Feature Refinement) 또는 점진적 특징 정제(Progressive Feature Refinement)를 가능하게 하면서 정보를 보존한다는 공통된 원리를 가진다.

실질적인 아키텍처 개발(Architecture Development)에서 건너뛰기 연결 패턴(Skip Connection Pattern)의 선택은 학습 문제(Learning Problem)의 특성을 반영해야 한다. 가산적 연결은 표현 차원이 일관되게 유지되고 계산 효율성(Computational Efficiency)이 중요한 경우에 적합하다. 연결 결합형 연결은 상호 보완적인 특징(Complementary Feature)이 독립적으로 접근 가능한 상태로 유지되어야 할 때 유용하다. 게이트 기반 고속도로 연결(Gated Highway Connection)은 정보 보존과 변환에 대한 적응형 제어가 측정 가능한 이점(Measurable Benefit)을 제공하는 경우에 적합하다.

아키텍처 평가(Architecture Evaluation)는 통제된 실험 조건(Controlled Experimental Condition)에서 기존의 순차적 신경망(Sequential Network), 잔차 신경망, 연결 결합형 건너뛰기 아키텍처(Concatenative Skip Architecture), 고속도로 신경망을 비교해야 한다. 학습 손실(Training Loss), 검증 성능(Validation Performance), 수렴 속도(Convergence Speed), 기울기 크기, 매개변수 수, 추론 지연시간(Inference Latency)은 상호 보완적인 측정 지표(Complementary Measurement)를 제공한다. 게이트 활성화 통계(Gate Activation Statistics)는 고속도로 신경망이 서로 다른 계층에서 변환 경로와 전달 경로 사이에 정보를 어떻게 분배하는지를 추가적으로 보여줄 수 있다.

산업 인공지능(Industrial AI)과 엣지 컴퓨팅(Edge Computing) 응용 분야에서 지름길 기반 아키텍처(Shortcut-based Architecture)는 저수준 센서 정보(Low-level Sensor Information)와 고수준 의미론적 표현(High-level Semantic Representation)의 통합을 향상시킬 수 있다. 영상 검사(Visual Inspection), 로봇 인식(Robotic Perception), 센서 융합(Sensor Fusion), 이상 탐지(Anomaly Detection)는 심층 처리 단계(Deep Processing Stage) 전반에서 상세한 특징을 보존함으로써 이점을 얻을 수 있다. 그럼에도 불구하고 광범위한 연결 결합과 학습 가능한 게이팅은 메모리 대역폭(Memory Bandwidth), 전력 소비(Power Consumption), 실시간 추론 지연시간(Real-time Inference Latency)과 관련된 운영 제약조건(Operational Constraint)을 고려하여 평가되어야 한다.

궁극적으로 건너뛰기 연결과 고속도로 신경망은 순수한 순차적 신경망의 한계를 극복하기 위한 유연한 아키텍처 기반(Flexible Architectural Foundation)을 확립한다. 건너뛰기 연결은 대체 정보 전달 경로(Alternative Information Pathway)를 생성하는 반면, 고속도로 신경망은 특징 변환과 정보 보존을 조절하는 적응형 게이팅 메커니즘(Adaptive Gating Mechanism)을 도입한다. 이러한 구조를 잔차 학습(Residual Learning), 병목 계층(Bottleneck Layer), 어텐션 메커니즘(Attention Mechanism), 모듈형 신경망 설계(Modular Network Design)와 통합함으로써 더욱 깊고, 높은 표현 능력을 가지며, 효과적으로 학습 가능한 신경망 아키텍처(Neural Network Architecture)의 개발을 지원할 수 있다.

## 11.03 Bottleneck Layers

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

병목 계층(Bottleneck Layer)은 신경망(Neural Network) 내부에서 중간 표현(Intermediate Representation)의 차원(Dimensionality)을 일시적으로 제한하는 아키텍처 구성 요소(Architectural Component)이다. 주요 목적은 계산 복잡도(Computational Complexity)를 제어하고, 매개변수 요구사항(Parameter Requirement)을 감소시키며, 효율적인 특징 표현(Feature Representation)을 유도하는 것이다. 넓은 계층 사이에 좁은 계산 단계(Computational Stage)를 도입함으로써 병목 아키텍처(Bottleneck Architecture)는 신경망이 표현 용량(Representational Capacity)과 계산 및 메모리 효율성(Computational and Memory Efficiency) 사이의 균형을 유지할 수 있도록 한다.

병목의 기본 개념(Fundamental Concept)은 신경망 너비(Network Width)와 계산 비용(Computational Cost) 사이의 관계에서 비롯된다. 너비가 넓은 계층은 다양한 특징을 표현할 수 있지만, 상당한 수의 학습 가능한 매개변수(Trainable Parameter)와 수학적 연산(Mathematical Operation)을 요구하는 경우가 많다. 병목 계층은 추가적인 변환을 수행하기 전에 고차원 표현(High-dimensional Representation)을 저차원 공간(Low-dimensional Space)으로 투영함으로써 이러한 한계를 해결하고, 후속 연산(Subsequent Operation)의 계산 부담(Computational Burden)을 감소시킨다.

일반적인 병목 아키텍처는 차원 축소 단계(Dimensionality Reduction Stage), 중간 변환 단계(Intermediate Transformation Stage), 차원 확장 단계(Dimensionality Expansion Stage)로 구성된다. 축소 단계(Reduction Stage)는 입력 표현(Input Representation)을 더 좁은 특징 공간(Feature Space)으로 압축한다. 중간 단계(Intermediate Stage)는 이러한 압축된 정보(Compressed Information)를 처리하며, 확장 단계(Expansion Stage)는 표현을 필요한 출력 차원(Output Dimension)으로 복원한다. 이러한 단계들은 전체적으로 계산 효율적인 처리 구조(Computationally Efficient Processing Structure)를 형성한다.

병목 변환(Bottleneck Transformation)의 수학적 공식화(Mathematical Formulation)는 y = W₂σ(W₁x + b₁) + b₂로 표현할 수 있다. 여기서 W₁은 입력을 저차원 표현(Low-dimensional Representation)으로 투영하고, σ는 비선형 활성화 함수(Nonlinear Activation Function)를 나타내며, W₂는 중간 표현을 출력 공간(Output Space)으로 확장한다. 중간 표현의 차원은 압축 정도(Degree of Compression)를 결정하고 변환의 표현 용량(Expressive Capacity)에 영향을 미친다.

완전 연결 신경망(Fully Connected Neural Network)에서 병목 계층은 매개변수 수(Parameter Count)를 상당히 감소시킬 수 있다. 두 개의 512차원 표현 사이에서 직접적인 변환(Direct Transformation)을 수행하려면 262,144개의 가중치(Weight)가 필요하다. 128차원의 병목을 도입하면 편향(Bias)을 제외하고 총 131,072개의 가중치를 포함하는 두 개의 변환이 필요하다. 이러한 구성은 원래의 입력 및 출력 차원을 유지하면서 가중치 수를 약 50% 감소시킨다.

축소 단계와 확장 단계 사이에 비선형 활성화 함수가 도입되지 않는 경우, 병목 변환은 더 큰 가중치 행렬(Weight Matrix)의 저랭크 분해(Low-rank Factorization)로 동작한다. 결과적인 변환의 랭크(Rank)는 중간 차원(Intermediate Dimensionality)을 초과할 수 없다. 비선형 활성화 함수는 더욱 복잡한 입력 의존적 변환(Input-dependent Transformation)을 가능하게 함으로써 이러한 공식화를 확장하지만, 좁은 표현은 여전히 구조적 제한(Structural Limitation)을 부과한다.

병목 계층의 효과는 원래 특징 표현(Original Feature Representation)에 존재하는 중복성(Redundancy)에 의존한다. 고차원 표현은 상관관계가 있는 특징(Correlated Feature), 중복된 정보(Duplicated Information), 또는 학습 목적(Learning Objective)에 상대적으로 적게 기여하는 차원을 포함하는 경우가 많다. 적절하게 설계된 병목은 후속 예측(Prediction)이나 의사결정(Decision-making)에 필요한 특성을 유지하면서 이러한 정보를 압축된 표현(Compact Representation)으로 재구성할 수 있다.

그러나 차원 축소가 자동으로 의미 있는 특징 압축(Feature Compression)을 보장하는 것은 아니다. 지나치게 좁은 병목은 중요한 정보를 손실시키고, 특징 다양성(Feature Diversity)을 제한하며, 신경망이 복잡한 관계(Complex Relationship)를 근사하는 것을 방해할 수 있다. 따라서 적절한 병목 너비(Bottleneck Width)는 데이터의 내재적 차원(Intrinsic Dimensionality), 학습 작업의 복잡성(Task Complexity), 후속 계산 단계의 표현 요구사항(Representational Requirement)을 반영해야 한다.

병목 계층은 계산 복잡도가 입력 및 출력 채널(Input and Output Channel)의 수에 크게 의존하는 합성곱 신경망(Convolutional Neural Network)에서 특히 중요하다. 표준 공간 합성곱(Standard Spatial Convolution)은 고차원 특징 맵(High-dimensional Feature Map)에 적용될 때 높은 계산 비용을 발생시킬 수 있다. 병목 아키텍처는 계산 비용이 더 높은 공간 합성곱 연산(Spatial Convolution Operation)을 수행하기 전에 채널 차원(Channel Dimensionality)을 감소시키기 위해 1×1 합성곱(One-by-One Convolution)을 자주 사용한다.

일반적인 합성곱 병목 블록(Convolutional Bottleneck Block)은 채널 축소(Channel Reduction)를 위한 1×1 합성곱, 공간 특징 추출(Spatial Feature Extraction)을 위한 3×3 합성곱(Three-by-Three Convolution), 채널 확장(Channel Expansion)을 위한 또 다른 1×1 합성곱으로 구성된다. 이러한 배치는 채널 변환(Channel Transformation)과 공간 처리(Spatial Processing)를 분리하여 필요한 출력 차원을 유지하면서 계산 비용이 높은 합성곱 연산을 더 좁은 특징 공간에서 수행할 수 있도록 한다.

예를 들어, 256개의 입력 채널(Input Channel)을 256개의 출력 채널(Output Channel)에 연결하는 3×3 합성곱은 589,824개의 가중치를 요구한다. 채널 수(Channel Count)를 64개로 감소시키고, 3×3 합성곱을 수행한 후, 채널 수를 다시 256개로 복원하는 병목 구성(Bottleneck Configuration)은 편향을 제외하고 69,632개의 가중치만을 요구한다. 이는 주어진 구성에서 합성곱 가중치(Convolutional Weight)의 수가 약 88% 감소한다는 것을 의미한다.

병목 계층은 ResNet-50, ResNet-101, ResNet-152와 같은 심층 잔차 신경망(Deep Residual Network)을 통해 특히 중요한 영향력을 가지게 되었다. 이러한 아키텍처는 계산 복잡도가 지나치게 증가하지 않도록 하면서 상당한 신경망 깊이(Network Depth)를 달성하기 위해 병목 잔차 블록(Bottleneck Residual Block)을 사용한다. 차원 축소와 잔차 학습(Residual Learning)의 결합은 연속적인 계산 블록(Computational Block) 사이에서 직접적인 정보 전달 경로(Direct Information Pathway)를 유지하면서 효율적인 특징 변환(Feature Transformation)을 가능하게 한다.

잔차 병목 블록(Residual Bottleneck Block) 내부에서 원래 입력(Original Input)은 지름길 경로(Shortcut Pathway)를 통해 전달되는 반면, 잔차 분기(Residual Branch)는 차원 축소, 특징 변환, 차원 확장을 수행한다. 이후 두 경로의 출력은 원소별 덧셈(Element-wise Addition)을 통해 결합된다. 이러한 배치는 원래 표현(Original Representation)이 압축된 중간 특징 공간(Compressed Intermediate Feature Space)을 우회할 수 있도록 하면서 잔차 수정값(Residual Modification)을 학습하는 데 필요한 계산 비용을 감소시킨다.

잔차 경로(Residual Pathway)의 존재는 중간 병목 차원(Intermediate Bottleneck Dimension)이 입력 차원(Input Dimension)보다 상당히 작은 경우에 특히 중요하다. 지름길 연결(Shortcut Connection)이 없으면 모든 정보는 압축된 표현을 통과해야 한다. 항등 지름길(Identity Shortcut)이 존재하면 원래 표현이 직접 접근 가능한 상태로 유지되는 동안 잔차 분기는 압축된 수정값(Compact Modification)을 학습하는 데 집중할 수 있다. 이러한 차이는 병목 기반 아키텍처(Bottleneck-based Architecture)의 유연성(Flexibility)을 향상시킨다.

병목 비율(Bottleneck Ratio)은 넓은 표현(Wider Representation)과 좁은 중간 표현(Narrower Intermediate Representation) 사이의 관계를 나타낸다. 예를 들어, 256차원 표현을 64차원으로 감소시키는 것은 4:1의 압축 비율(Compression Ratio)에 해당한다. 더 높은 압축 비율은 일반적으로 매개변수 수와 계산 연산량(Computational Operation Count)을 더욱 적극적으로 감소시키지만, 변환 분기(Transformation Branch)에서 처리되는 정보에 더 강한 제한을 부과할 수도 있다.

적절한 병목 비율을 선택하려면 계산 효율성(Computational Efficiency)과 표현 용량 사이의 균형을 유지해야 한다. 상대적으로 단순하거나 중복성이 높은 특징을 포함하는 작업은 상당한 압축을 허용할 수 있는 반면, 세밀한 구분(Fine-grained Discrimination)이 필요한 작업은 더 넓은 중간 표현으로부터 이점을 얻을 수 있다. 신경망 전체에 균일한 압축 비율(Uniform Compression Ratio)을 적용하는 대신, 설계자는 개별 단계의 기능적 요구사항(Functional Requirement)에 따라 병목 차원(Bottleneck Dimension)을 조정할 수 있다.

역병목 아키텍처(Inverted Bottleneck Architecture)는 차원 관리(Dimensionality Management)를 위한 대안적인 접근 방식을 도입한다. 넓은 표현을 처리하기 전에 압축하는 대신, 역병목(Inverted Bottleneck)은 상대적으로 좁은 입력을 더 높은 차원의 중간 공간(Higher-dimensional Intermediate Space)으로 확장한다. 특징 변환은 이러한 확장된 표현(Expanded Representation) 내부에서 수행되며, 이후 출력은 다시 더 좁은 공간으로 투영된다. 이러한 패턴은 효율적인 모바일 신경망(Efficient Mobile Neural Network)에서 광범위하게 사용된다.

MobileNetV2는 역잔차 블록(Inverted Residual Block), 선형 병목(Linear Bottleneck), 깊이별 분리 합성곱(Depthwise Separable Convolution)을 결합한 대표적인 아키텍처이다. 확장 단계는 비선형 특징 처리(Nonlinear Feature Processing)를 위한 충분한 차원을 제공하며, 깊이별 합성곱(Depthwise Convolution)은 공간 변환(Spatial Transformation)의 계산 비용을 제한한다. 최종 투영(Final Projection)은 압축된 출력 표현(Compact Output Representation)을 생성하여 자원이 제한된 하드웨어(Resource-constrained Hardware)에서 효율적인 신경망 실행(Neural Network Execution)을 가능하게 한다.

선형 병목은 특징을 저차원 표현 공간(Low-dimensional Representation Space)으로 투영할 때 불필요한 정보 손실(Information Loss)을 방지하도록 설계된다. 좁은 표현에 비선형 활성화 함수를 직접 적용하면 후속 계층(Subsequent Layer)에서 복원할 수 없는 정보가 제거될 수 있다. 따라서 일부 아키텍처는 최종 투영 이후의 비선형 활성화를 생략하여 압축된 표현을 보존하는 동시에 더 넓은 중간 단계에서 비선형 변환(Nonlinear Transformation)을 수행한다.

병목 구조(Bottleneck Structure)는 오토인코더(Autoencoder)와 표현 학습(Representation Learning)에서도 중요한 역할을 수행한다. 오토인코더는 디코더(Decoder)를 통해 원래 입력을 재구성(Reconstruction)하기 전에 입력 정보를 잠재 표현(Latent Representation)으로 압축한다. 잠재 표현의 차원이 입력보다 낮은 경우, 이는 정보 병목(Information Bottleneck)으로 작용하여 신경망이 모든 입력 차원을 독립적으로 재현하는 대신 중요한 구조적 특성(Structural Characteristic)을 포착하도록 유도한다.

그러나 아키텍처 병목(Architectural Bottleneck)은 학습 이론(Learning Theory)의 정보 병목 원리(Information Bottleneck Principle)와 구별되어야 한다. 아키텍처 병목은 표현 차원(Representation Dimension)을 명시적으로 제한하는 반면, 정보 병목 원리는 입력에 관한 불필요한 정보를 감소시키면서 목표(Target)와 관련된 정보를 유지하는 데 초점을 맞춘다. 이러한 개념들은 서로 관련되어 있지만, 차원을 감소시키는 것만으로 최적의 정보 압축(Optimal Information Compression)이나 향상된 일반화(Improved Generalization)가 보장되는 것은 아니다.

트랜스포머 아키텍처(Transformer Architecture)와 현대적인 다층 퍼셉트론(Modern Multilayer Perceptron) 역시 병목 기반 차원 변환(Bottleneck-based Dimensionality Transformation)을 사용한다. 표준 트랜스포머 순방향 모듈(Transformer Feedforward Module)은 일반적으로 은닉 차원(Hidden Dimension)을 압축하기보다 확장하지만, 특화된 병목 모듈(Specialized Bottleneck Module)은 계산 요구사항(Computational Requirement)을 감소시키거나 효율적인 적응(Efficient Adaptation)을 지원할 수 있다. 이러한 모듈은 주변 아키텍처의 차원을 유지하면서 선택된 변환이 압축된 특징 공간에서 수행될 수 있도록 한다.

매개변수 효율적 미세조정(Parameter-efficient Fine-tuning) 기법은 병목 어댑터 모듈(Bottleneck Adapter Module)을 자주 활용한다. 이러한 모듈은 사전학습된 은닉 표현(Pretrained Hidden Representation)을 더 작은 중간 공간(Intermediate Space)으로 투영하고, 학습 가능한 변환(Learnable Transformation)을 적용한 후, 결과를 원래 차원으로 다시 투영한다. 대부분의 사전학습된 매개변수(Pretrained Parameter)를 동결(Frozen)한 상태에서 어댑터 매개변수(Adapter Parameter)만을 학습함으로써 병목 어댑터(Bottleneck Adapter)는 상대적으로 제한된 계산 및 저장 공간 요구사항(Storage Requirement)으로 효율적인 작업 적응(Task Adaptation)을 가능하게 한다.

병목 계층은 최적화 동작(Optimization Behavior)과 기울기 전파(Gradient Propagation)에도 영향을 미칠 수 있다. 좁은 중간 표현은 변환 분기를 통해 정보와 기울기(Gradient)가 전파될 수 있는 방향을 제한할 수 있다. 적절한 초기화(Initialization), 정규화(Normalization), 활성화 함수(Activation Function), 잔차 연결(Residual Connection)은 이러한 제한을 완화할 수 있다. 그럼에도 불구하고 필수적인 특징 정보(Essential Feature Information)가 충분히 표현되지 못하는 경우, 과도한 차원 축소(Aggressive Dimensionality Reduction)는 최적화 문제(Optimization Difficulty)를 발생시킬 수 있다.

병목 계층의 계산상 이점(Computational Advantage)은 매개변수 수만이 아니라 실제 실행 측정(Actual Execution Measurement)을 통해 평가되어야 한다. 수학적 연산의 감소가 항상 추론 지연시간(Inference Latency)의 감소로 직접 이어지는 것은 아니다. 하드웨어 활용률(Hardware Utilization), 메모리 접근 패턴(Memory Access Pattern), 텐서 차원(Tensor Dimension), 연산자 구현(Operator Implementation)이 실행 성능에 영향을 미치기 때문이다. 지나치게 좁은 계층은 이론적으로 더 낮은 계산 요구사항을 가지더라도 병렬 처리 하드웨어(Parallel Processing Hardware)를 충분히 활용하지 못할 수 있다.

실질적인 아키텍처 개발(Architecture Development)에서 병목 구성은 다양한 중간 차원과 압축 비율을 포함하는 통제된 실험(Controlled Experiment)을 통해 평가되어야 한다. 예측 정확도(Predictive Accuracy), 학습 손실(Training Loss), 검증 성능(Validation Performance), 매개변수 수, 부동소수점 연산량(Floating-point Operations), 최대 메모리 사용량(Peak Memory Consumption), 추론 지연시간, 처리량(Throughput)은 상호 보완적인 평가 기준(Evaluation Criterion)을 제공한다. 제거 실험(Ablation Study)은 개별 병목 단계가 허용할 수 없는 성능 저하(Performance Degradation)를 발생시키지 않으면서 효율성을 향상시키는지를 파악할 수 있다.

산업 인공지능(Industrial AI)과 엣지 컴퓨팅(Edge Computing) 환경에서 병목 아키텍처는 배포된 신경망(Deployed Neural Network)이 엄격한 자원 제약조건(Resource Constraint) 아래에서 동작하는 경우가 많기 때문에 특히 중요하다. 자동화 영상 검사(Automated Visual Inspection), 로봇 인식(Robotic Perception), 임베디드 센서 처리(Embedded Sensor Processing), 실시간 객체 인식(Real-time Object Recognition)과 같은 응용 분야는 효율적인 특징 추출(Efficient Feature Extraction)을 요구한다. 신중하게 설계된 병목 계층은 신뢰할 수 있는 운영 성능(Operational Performance)에 필요한 표현 품질(Representational Quality)을 유지하면서 계산 요구량(Computational Demand)을 감소시킬 수 있다.

궁극적으로 병목 계층은 표현 차원, 모델 용량(Model Capacity), 계산 효율성 사이의 관계를 관리하기 위한 기본적인 아키텍처 원리(Fundamental Architectural Principle)를 확립한다. 일반적인 병목(Conventional Bottleneck)은 중간 차원을 감소시키는 반면, 역병목은 압축 이전에 중간 차원을 일시적으로 확장한다. 이러한 구조를 잔차 연결, 정규화, 효율적인 합성곱(Efficient Convolution), 어텐션 메커니즘(Attention Mechanism), 모듈형 신경망 설계(Modular Network Design)와 통합함으로써 높은 표현 능력(Expressive Ability)을 가지며, 확장 가능하고(Scalable), 자원 효율적인(Resource-efficient) 신경망을 개발할 수 있다.

## 11.04 Attention as a Neural Module

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

어텐션(Attention)은 계산 모듈(Computational Module)이 관련성이 높은 정보를 선택적으로 강조하면서 상대적으로 유용성이 낮은 특징의 영향을 감소시킬 수 있도록 하는 신경망 메커니즘(Neural Network Mechanism)이다. 고정된 매개변수(Fixed Parameter)를 사용하여 학습된 변환(Learned Transformation)을 적용하는 기존 계층과 달리, 어텐션은 정보 집계(Information Aggregation)를 조절하는 입력 의존적 가중치(Input-dependent Weight)를 생성한다. 이러한 능력은 신경망이 개별 입력의 특성과 문맥(Context)에 동적으로 적응하는 표현(Representation)을 구성할 수 있도록 한다.

어텐션의 도입 배경은 균일한 정보 처리(Uniform Information Processing)의 한계에서 비롯된다. 입력 표현(Input Representation)은 특정 학습 작업(Learning Task)에 대해 서로 다른 관련성 수준(Level of Relevance)을 가지는 여러 특징(Feature), 공간 영역(Spatial Region), 시간적 관측값(Temporal Observation), 의미론적 구성 요소(Semantic Component)를 포함하는 경우가 많다. 모든 구성 요소를 동일하게 처리하면 불필요한 정보가 도입되거나 중요한 관계가 불분명해질 수 있다. 어텐션은 사용 가능한 표현에 계산적 강조(Computational Emphasis)를 어떻게 분배할 것인지를 학습함으로써 이러한 한계를 해결한다.

신경 모듈(Neural Module)로서 어텐션은 전체 신경망이 어텐션 기반 설계(Attention-based Design)를 따르도록 요구하지 않고도 더 큰 아키텍처(Architecture)에 통합될 수 있다. 어텐션은 합성곱 계층(Convolutional Layer) 사이, 순환 신경망(Recurrent Neural Network) 내부, 완전 연결 변환(Fully Connected Transformation)과 함께 또는 잔차 블록(Residual Block) 내부에서 동작할 수 있다. 이러한 모듈형 특성(Modular Characteristic)은 어텐션을 기존의 특징 추출(Feature Extraction) 및 표현 학습(Representation Learning) 메커니즘을 향상시키는 다목적 아키텍처 구성 요소(Versatile Architectural Component)로 만든다.

어텐션의 기본 연산(Fundamental Operation)은 관련성 점수(Relevance Score)를 계산하고, 이러한 점수를 어텐션 가중치(Attention Weight)로 변환하며, 결과적인 가중치에 따라 정보를 집계하는 과정으로 구성된다. 관련성 점수는 선택된 표현 사이의 관계를 나타내는 반면, 어텐션 가중치는 각 표현이 출력에 기여하는 상대적 기여도(Relative Contribution)를 결정한다. 이러한 연산은 신경망이 미분 가능한 정보 선택(Differentiable Information Selection)을 통해 문맥 민감형 표현(Context-sensitive Representation)을 생성할 수 있도록 한다.

일반적인 어텐션 공식화(Attention Formulation)는 질의(Query), 키(Key), 값(Value)이라고 불리는 세 가지 구성 요소를 도입한다. 질의는 탐색하고자 하는 정보를 나타내며, 키는 사용 가능한 정보 출처(Information Source)의 특성을 설명한다. 값은 출력에 실제로 기여하는 표현을 포함한다. 어텐션 모듈(Attention Module)은 질의와 키를 비교함으로써 개별 값이 결과 표현(Resulting Representation)에 얼마나 강하게 영향을 미쳐야 하는지를 결정한다.

질의, 키, 값은 일반적으로 입력 표현에 대한 학습 가능한 선형 투영(Learnable Linear Projection)을 통해 생성된다. 이러한 투영은 신경망이 관련성 추정(Relevance Estimation)과 정보 집계를 위한 특화된 특징 공간(Specialized Feature Space)을 구성할 수 있도록 한다. 원래 표현(Original Representation)이 다양한 특성을 포함하더라도 투영된 표현(Projected Representation)은 학습 목적(Learning Objective)에 유용한 관계를 강조한다. 투영 매개변수(Projection Parameter)는 주변 신경망과 함께 공동으로 최적화(Joint Optimization)된다.

스케일 조정 내적 어텐션(Scaled Dot-product Attention)은 널리 사용되는 공식화 방식으로, Attention(Q, K, V) = softmax(QKᵀ/√dₖ)V로 표현된다. 여기서 Q, K, V는 각각 질의 행렬(Query Matrix), 키 행렬(Key Matrix), 값 행렬(Value Matrix)을 나타낸다. 내적(Dot Product)은 질의와 키 사이의 적합성(Compatibility)을 측정하며, 스케일링 계수(Scaling Factor)는 어텐션 점수(Attention Score)의 크기를 제어한다. 소프트맥스 함수(Softmax Function)는 이러한 점수를 값 표현(Value Representation)을 집계하는 데 사용되는 정규화된 가중치(Normalized Weight)로 변환한다.

내적 어텐션(Dot-product Attention)의 스케일링 계수는 질의 및 키 차원(Query and Key Dimension)이 큰 경우에 특히 중요하다. 일반적인 초기화 가정(Initialization Assumption)에서 내적 점수(Dot-product Score)의 분산(Variance)은 특징 차원(Feature Dimensionality)이 증가함에 따라 증가한다. 지나치게 큰 점수는 소프트맥스 함수의 출력이 일부 요소에 과도하게 집중되도록 하여 기울기 크기(Gradient Magnitude)를 감소시킬 수 있다. 점수를 키 차원(Key Dimension)의 제곱근(Square Root)으로 나누는 것은 더욱 안정적인 최적화 동작(Optimization Behavior)을 유지하는 데 도움이 된다.

가산적 어텐션(Additive Attention)은 관련성 점수를 계산하기 위한 대안적인 접근 방식을 제공한다. 질의와 키 사이의 내적을 직접 계산하는 대신, 가산적 어텐션은 두 표현 사이의 적합성을 추정하기 위해 소규모 학습 가능한 신경망(Trainable Neural Network)을 사용한다. 이러한 공식화는 표현이 서로 다른 특성이나 차원을 가지는 경우에 유연성(Flexibility)을 제공한다. 그러나 계산 특성(Computational Characteristic)은 현대 하드웨어에서 행렬 곱셈(Matrix Multiplication)을 효율적으로 활용할 수 있는 내적 어텐션과 다르다.

자기 어텐션(Self-attention)은 질의, 키, 값이 동일한 입력 표현에서 생성되는 구성(Configuration)이다. 따라서 각 입력 구성 요소(Input Component)는 동일한 표현 내부에 존재하는 다른 구성 요소와의 관계를 조사할 수 있다. 언어 처리(Language Processing)에서 자기 어텐션은 토큰(Token)이 주변 토큰으로부터 문맥 정보(Contextual Information)를 통합할 수 있도록 한다. 컴퓨터 비전(Computer Vision)에서는 공간 영역이나 영상 패치(Image Patch)가 서로 멀리 떨어진 위치에서도 정보를 교환할 수 있도록 한다.

교차 어텐션(Cross-attention)은 서로 다른 두 개의 표현 출처(Representation Source) 사이에서 동작한다. 질의는 하나의 표현에서 생성되는 반면, 키와 값은 다른 표현에서 생성된다. 이러한 메커니즘은 하나의 정보 흐름(Information Stream)이 다른 정보 흐름으로부터 관련 특징(Relevant Feature)을 검색할 수 있도록 한다. 교차 어텐션은 인코더-디코더 아키텍처(Encoder-Decoder Architecture), 멀티모달 학습 시스템(Multimodal Learning System), 센서 융합 신경망(Sensor Fusion Network), 이질적인 정보 출처(Heterogeneous Information Source) 사이의 정렬(Alignment)이 필요한 응용 분야에서 특히 유용하다.

다중 헤드 어텐션(Multi-head Attention)은 독립적으로 학습된 투영(Independently Learned Projection)을 사용하여 여러 어텐션 연산(Attention Operation)을 수행함으로써 어텐션 메커니즘을 확장한다. 각각의 어텐션 헤드(Attention Head)는 입력 내부의 서로 다른 관계 또는 표현 특성(Representational Characteristic)을 포착할 수 있다. 결과적인 출력은 연결 결합(Concatenation)된 후 통합 표현(Unified Representation)으로 투영된다. 이러한 배치는 모든 관계가 단일 어텐션 공간(Single Attention Space) 내부에서 표현되도록 요구하지 않으면서 어텐션 모듈의 유연성을 증가시킨다.

어텐션 모듈은 문맥 의존적 수정값(Context-dependent Modification)을 도입하면서 원래 표현을 보존하기 위해 잔차 연결(Residual Connection)과 자주 통합된다. 잔차 어텐션 블록(Residual Attention Block)은 원소별 덧셈(Element-wise Addition)을 통해 입력과 어텐션 변환(Attention Transformation)의 출력을 결합한다. 이러한 구성은 기존 특징의 완전한 재구성(Complete Reconstruction)을 요구하지 않고도 어텐션 모듈이 기존 특징을 정제(Feature Refinement)할 수 있도록 하며, 심층 아키텍처(Deep Architecture) 전반에서 정보 전파(Information Propagation)와 기울기 전파(Gradient Propagation)를 지원한다.

정규화(Normalization)는 어텐션 기반 신경 모듈(Attention-based Neural Module)의 또 다른 중요한 구성 요소이다. 계층 정규화(Layer Normalization)는 활성화 값의 크기(Activation Magnitude)를 조절하고 최적화 안정성(Optimization Stability)을 향상시키기 위해 일반적으로 어텐션 변환 이전 또는 이후에 적용된다. 어텐션, 정규화, 잔차 경로(Residual Pathway) 사이의 상호작용(Interaction)은 심층 신경망(Deep Neural Network)의 동작에 영향을 미친다. 어텐션 블록(Attention Block)의 수가 증가함에 따라 이러한 구성 요소의 적절한 배치(Placement)는 더욱 중요해진다.

어텐션 메커니즘은 시퀀스 요소(Sequence Element) 사이의 관계에만 제한되지 않는다. 채널 어텐션(Channel Attention)은 입력에 대한 관련성에 따라 특징 채널(Feature Channel)을 선택적으로 강조한다. 공간 어텐션(Spatial Attention)은 특징 맵(Feature Map) 내부에서 서로 다른 공간 위치(Spatial Location)의 기여도를 조절한다. 시간 어텐션(Temporal Attention)은 시간에 따른 관측값에 서로 다른 중요도(Importance Level)를 할당한다. 이러한 변형 방식(Variation)은 일반적인 어텐션 원리(Attention Principle)를 다양한 표현 구조(Representation Structure)와 학습 목적에 맞게 적용한다.

채널 어텐션은 서로 다른 특징 채널이 서로 다른 시각적 특성(Visual Characteristic)이나 의미론적 특성(Semantic Characteristic)을 표현할 수 있기 때문에 합성곱 신경망(Convolutional Neural Network)에서 특히 유용하다. 예를 들어, 압축 및 활성화 모듈(Squeeze-and-Excitation Module)은 공간 정보(Spatial Information)를 집계하여 채널 수준 중요도 가중치(Channel-level Importance Weight)를 생성한다. 이러한 가중치는 원소별 곱셈(Element-wise Multiplication)을 통해 원래 특징 맵을 재조정(Recalibration)하여 신경망이 상대적으로 제한된 계산 오버헤드(Computational Overhead)로 유용한 정보가 포함된 채널(Informative Channel)을 강조할 수 있도록 한다.

공간 어텐션은 신경망이 영상이나 기타 공간 표현(Spatial Representation) 내부에서 관련성이 높은 영역에 집중할 수 있도록 한다. 객체 인식(Object Recognition)과 산업 검사(Industrial Inspection)에서 중요한 정보는 입력의 작은 부분만을 차지할 수 있다. 공간 어텐션은 관련성이 낮은 배경 영역(Background Region)의 영향을 감소시키면서 객체(Object), 경계(Boundary), 결함(Defect)과 관련된 특징을 강화할 수 있다. 그러나 이러한 효과는 학습된 어텐션 패턴(Learned Attention Pattern)의 품질에 따라 달라진다.

시간 어텐션은 서로 다른 시간 단계(Time Step)에서 수집된 관측값이 예측(Prediction)에 불균등하게 기여하는 경우에 유용하다. 시계열 분석(Time-series Analysis), 음성 인식(Speech Recognition), 영상 이해(Video Understanding), 로봇 인식(Robotic Perception)에서는 특정 관측값이 다른 관측값보다 더 유용한 정보가 포함된 사건(Informative Event)을 포함할 수 있다. 시간 어텐션은 사용 가능한 모든 관측값에 동일한 중요도를 할당하는 대신, 신경망이 과거 정보(Historical Information) 또는 문맥 정보를 선택적으로 집계할 수 있도록 한다.

어텐션 메커니즘은 더욱 광범위한 문맥적 상호작용(Contextual Interaction)을 제공함으로써 합성곱 연산(Convolutional Operation)을 보완할 수도 있다. 기존의 합성곱(Conventional Convolution)은 주로 국소 수용 영역(Local Receptive Field) 내부에서 정보를 집계하지만, 더 깊은 계층은 유효 수용 영역(Effective Receptive Field)을 확장한다. 어텐션은 서로 멀리 떨어진 표현 구성 요소(Representation Component) 사이의 관계를 직접 형성할 수 있다. 따라서 합성곱과 어텐션을 결합하면 아키텍처가 국소 특징 추출(Local Feature Extraction)과 광범위한 문맥 정보를 모두 활용할 수 있다.

어텐션의 계산 복잡도(Computational Complexity)는 상호작용하는 표현 요소(Representation Element)의 수와 차원(Dimensionality)에 따라 달라진다. 표준 전역 자기 어텐션(Standard Global Self-attention)은 모든 입력 요소 사이의 쌍별 관계(Pairwise Relationship)를 구성하므로 시퀀스 길이(Sequence Length)에 따라 어텐션 점수 계산량과 저장 공간이 이차적으로 증가(Quadratic Growth)한다. 이러한 특성은 긴 시퀀스(Long Sequence), 고해상도 영상(High-resolution Image), 대규모 센서 관측값(Sensor Observation)을 처리할 때 상당한 제약조건(Limitation)이 될 수 있다.

효율적인 어텐션 아키텍처(Efficient Attention Architecture)는 국소 어텐션(Local Attention), 윈도우 기반 어텐션(Window-based Attention), 희소 어텐션(Sparse Attention), 저랭크 근사(Low-rank Approximation)와 같은 기법을 통해 이러한 한계를 해결한다. 이러한 접근 방식은 계산 요구사항(Computational Requirement)을 감소시키기 위해 선택된 상호작용을 제한하거나 근사한다. 메모리 효율적 어텐션 구현(Memory-efficient Attention Implementation)은 전체 어텐션 행렬(Attention Matrix)을 명시적으로 저장하는 것을 방지할 수도 있다. 각각의 접근 방식은 문맥 포괄 범위(Contextual Coverage), 계산 효율성(Computational Efficiency), 구현 복잡도(Implementation Complexity) 사이에서 서로 다른 상충관계(Trade-off)를 발생시킨다.

어텐션 가중치는 신경 모듈이 입력 구성 요소 전반에 정보를 어떻게 분배하는지를 조사하기 위한 유용한 수단을 제공한다. 그럼에도 불구하고 높은 어텐션 가중치가 예측을 인과적으로 결정하는 특징(Causally Determinant Feature)을 반드시 식별하는 것은 아니다. 최종 출력(Final Output)은 값 표현, 잔차 경로, 후속 변환(Subsequent Transformation), 어텐션 헤드 사이의 상호작용에도 의존한다. 따라서 어텐션 시각화(Attention Visualization)는 통제된 특징 교란(Controlled Feature Perturbation) 및 기타 해석 가능성 기법(Interpretability Method)을 통해 보완되어야 한다.

어텐션 모듈은 투영 차원(Projection Dimension), 어텐션 헤드 수(Number of Attention Heads), 어텐션 윈도우 크기(Attention Window Size), 정규화 구성(Normalization Configuration)을 포함하는 추가적인 아키텍처 하이퍼파라미터(Architectural Hyperparameter)를 도입한다. 이러한 매개변수의 증가가 표현 유연성(Representational Flexibility)을 향상시킬 수 있지만, 계산 비용(Computational Cost)과 최적화 복잡도(Optimization Complexity)를 증가시킬 수도 있다. 이러한 하이퍼파라미터의 선택은 입력 데이터의 구조(Input Data Structure), 필요한 문맥 포괄 범위, 가용 하드웨어 자원(Available Hardware Resource)을 반영해야 한다.

실질적인 신경망 개발(Neural Network Development)에서 어텐션 모듈은 어텐션을 포함하지 않는 아키텍처와의 통제된 비교(Controlled Comparison)를 통해 평가되어야 한다. 예측 정확도(Predictive Accuracy), 검증 손실(Validation Loss), 수렴 동작(Convergence Behavior), 매개변수 수(Parameter Count), 최대 메모리 사용량(Peak Memory Consumption), 추론 지연시간(Inference Latency), 처리량(Throughput)은 상호 보완적인 평가 기준(Evaluation Criterion)을 제공한다. 제거 실험(Ablation Study)은 특정 어텐션 구성 요소가 단순히 모델 복잡도(Model Complexity)를 증가시키는 것이 아니라 의미 있는 성능 향상(Meaningful Improvement)에 기여하는지를 판단할 수 있다.

산업 인공지능(Industrial AI)과 엣지 컴퓨팅(Edge Computing) 환경에서 어텐션 모듈은 작업 관련 정보(Task-relevant Information)를 강조함으로써 영상 검사(Visual Inspection), 객체 검출(Object Detection), 센서 융합(Sensor Fusion), 예지 보전(Predictive Maintenance), 로봇 인식을 향상시킬 수 있다. 그러나 실시간 응용 분야(Real-time Application)는 문맥 모델링 능력(Contextual Modeling Capability)과 계산 지연시간(Computational Latency), 메모리 대역폭(Memory Bandwidth), 전력 소비(Power Consumption) 사이의 균형을 유지해야 한다. 경량 채널 어텐션(Lightweight Channel Attention)이나 제한된 공간 어텐션(Restricted Spatial Attention)은 제한 없는 전역 어텐션(Unrestricted Global Attention)보다 실질적인 이점을 제공할 수 있다.

궁극적으로 신경 모듈로서의 어텐션(Attention as a Neural Module)은 입력 의존적 정보 선택(Input-dependent Information Selection), 문맥적 상호작용, 적응형 특징 집계(Adaptive Feature Aggregation)를 위한 유연한 아키텍처 원리(Flexible Architectural Principle)를 확립한다. 잔차 연결, 병목 계층(Bottleneck Layer), 합성곱 연산, 정규화, 모듈형 신경망 설계(Modular Network Design)와의 통합은 신경망이 복잡한 표현(Complex Representation)을 더욱 효과적으로 처리할 수 있도록 한다. 적절한 어텐션 메커니즘은 실질적인 응용 분야에서 요구되는 계산 효율성을 유지하면서 표현 품질(Representational Quality)을 향상시킬 수 있다.

## 11.05 Modular Network Design

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

모듈형 신경망 설계(Modular Network Design)는 신경망(Neural Network)을 명확하게 정의된 기능적 책임(Functional Responsibility)을 가진 개별 계산 구성 요소(Computational Component)로 구성하는 아키텍처 접근 방식(Architectural Approach)이다. 신경망을 구분되지 않은 단일 계층 시퀀스(Layer Sequence)로 구성하는 대신, 모듈형 아키텍처(Modular Architecture)는 특화된 변환(Specialized Transformation)을 수행하는 재사용 가능한 블록(Reusable Block)을 결합한다. 이러한 접근 방식은 아키텍처 유연성(Architectural Flexibility), 구현 유지보수성(Implementation Maintainability), 실험 재현성(Experimental Reproducibility), 복잡한 학습 시스템(Learning System)의 개발 효율성을 향상시킨다.

신경 모듈(Neural Module)은 입력 표현(Input Representation)을 수신하고, 정의된 변환(Defined Transformation)을 수행하며, 출력 표현(Output Representation)을 생성하는 계산 단위(Computational Unit)이다. 모듈은 개별 계층(Individual Layer), 상호 연결된 다수의 계층(Interconnected Layer), 또는 전체 특화 신경망(Specialized Neural Network)을 포함할 수 있다. 신경 모듈의 핵심 특성은 내부 구현(Internal Implementation)에 대한 완전한 이해를 요구하지 않고도 해당 구성 요소를 더 큰 아키텍처에 통합할 수 있도록 하는 명확한 기능적 경계(Functional Boundary)의 존재이다.

모듈형 설계(Modular Design)의 기본 원리(Fundamental Principle)는 계산 책임(Computational Responsibility)의 분리이다. 특징 추출(Feature Extraction), 차원 축소(Dimensionality Reduction), 문맥 모델링(Contextual Modeling), 정보 융합(Information Fusion), 예측(Prediction)은 서로 다른 모듈에 할당될 수 있다. 이러한 기능을 분리함으로써 신경망 설계자는 전체 아키텍처를 재구성하지 않고도 개별 계산 구성 요소를 수정할 수 있다. 이러한 분리는 복잡한 신경망을 더욱 쉽게 분석(Analysis), 최적화(Optimization), 확장(Extension)할 수 있도록 한다.

모듈 인터페이스(Module Interface)는 서로 다른 계산 구성 요소가 상호작용할 수 있는 조건을 확립한다. 이러한 인터페이스는 입력 및 출력 차원(Input and Output Dimension), 텐서 배치 구조(Tensor Layout), 수치 정밀도(Numerical Precision), 예상되는 표현 특성(Representation Characteristic)을 명시한다. 일관된 인터페이스(Consistent Interface)는 주변 구성 요소에 대한 최소한의 변경만으로 대체 모듈 구현(Alternative Module Implementation)을 교체할 수 있도록 한다. 그러나 차원 호환성(Dimensional Compatibility)만으로는 교체된 표현이 동등한 의미론적 의미(Semantic Meaning)를 유지한다는 것을 보장할 수 없다.

순차적 합성(Sequential Composition)은 모듈형 신경망 구성(Modular Network Organization)의 가장 단순한 형태를 나타낸다. 이러한 구성에서 하나의 모듈 출력은 다음 모듈의 입력이 되어 구조화된 계산 파이프라인(Structured Computational Pipeline)을 형성한다. 일반적인 아키텍처는 입력 투영 모듈(Input Projection Module), 여러 특징 추출 블록(Feature Extraction Block), 표현 집계 모듈(Representation Aggregation Module), 출력 예측 헤드(Output Prediction Head)를 포함할 수 있다. 각각의 구성 요소는 전체 학습 과정(Learning Process)에 특정한 변환을 제공한다.

병렬 합성(Parallel Composition)은 여러 모듈이 동일한 입력 또는 서로 다른 정보 출처(Information Source)를 동시에 처리할 수 있도록 한다. 이후 이러한 모듈의 출력은 덧셈(Addition), 연결 결합(Concatenation), 어텐션(Attention), 또는 기타 특징 융합 메커니즘(Feature Fusion Mechanism)을 통해 결합될 수 있다. 병렬 아키텍처(Parallel Architecture)는 서로 다른 계산 연산(Computational Operation)이 국소 패턴(Local Pattern), 전역 문맥(Global Context), 시간적 의존성(Temporal Dependency), 이질적 센서(Heterogeneous Sensor)의 정보와 같은 상호 보완적인 특성(Complementary Characteristic)을 포착하는 경우에 특히 유용하다.

계층적 모듈형 설계(Hierarchical Modular Design)는 작은 계산 단위를 점진적으로 더 큰 아키텍처 구조(Architectural Structure)로 구성한다. 개별 계층은 기능 블록(Functional Block)을 형성하고, 여러 블록은 처리 단계(Processing Stage)를 형성하며, 여러 단계는 완전한 신경망을 구성한다. 이러한 구성은 저수준 연산(Low-level Operation)과 고수준 학습 목적(High-level Learning Objective) 사이의 일관된 관계를 유지하면서 설계자가 서로 다른 추상화 수준(Level of Abstraction)에서 아키텍처 복잡도(Architectural Complexity)를 관리할 수 있도록 한다.

잔차 블록(Residual Block)은 재사용 가능한 신경 모듈(Reusable Neural Module)의 대표적인 사례를 제공한다. 잔차 블록은 학습된 변환(Learned Transformation)과 원래 표현(Original Representation)을 보존하는 지름길 경로(Shortcut Pathway)를 결합한다. 일관된 인터페이스를 가진 잔차 블록을 반복적으로 사용함으로써 설계자는 상대적으로 안정적인 정보 전파(Information Propagation)와 기울기 전파(Gradient Propagation)를 유지하면서 심층 신경망(Deep Neural Network)을 구성할 수 있다. 블록 깊이(Block Depth), 너비(Width), 내부 연산(Internal Operation)의 변형은 추가적인 아키텍처 유연성을 제공한다.

병목 모듈(Bottleneck Module)은 모듈형 설계가 계산 효율성(Computational Efficiency)을 어떻게 향상시킬 수 있는지를 보여준다. 이러한 모듈은 중간 변환(Intermediate Transformation)의 비용을 제어하기 위해 표현 차원(Representation Dimension)을 일시적으로 축소하거나 확장한다. 외부 입력 및 출력 차원(External Input and Output Dimension)을 일관되게 유지할 수 있기 때문에 서로 다른 병목 구성(Bottleneck Configuration)을 동일한 아키텍처 내부에서 교체할 수 있다. 이러한 특성은 계산 효율성과 표현 용량(Representational Capacity)에 대한 통제된 탐색(Controlled Exploration)을 가능하게 한다.

어텐션 모듈(Attention Module)은 모듈형 신경망 아키텍처(Modular Neural Architecture)에 적응형 정보 처리(Adaptive Information Processing)를 도입한다. 신경망은 입력 표현의 특성에 따라 채널 어텐션(Channel Attention), 공간 어텐션(Spatial Attention), 자기 어텐션(Self-attention), 교차 어텐션(Cross-attention)을 통합할 수 있다. 이러한 모듈은 전체 아키텍처의 재설계(Architectural Redesign)를 요구하지 않고도 합성곱 변환(Convolutional Transformation)이나 완전 연결 변환(Fully Connected Transformation)을 보완할 수 있다. 이러한 모듈형 통합(Modular Integration)은 문맥 모델링 능력(Contextual Modeling Capability)을 선택적으로 향상시킬 수 있도록 한다.

특징 추출과 예측의 분리는 또 다른 중요한 모듈형 설계 패턴(Modular Design Pattern)이다. 특징 추출 백본(Feature Extraction Backbone)은 원시 입력(Raw Input)을 의미 있는 중간 표현(Intermediate Representation)으로 변환하며, 작업별 예측 헤드(Task-specific Prediction Head)는 필요한 출력을 생성한다. 동일한 백본(Backbone)은 서로 다른 예측 헤드(Prediction Head)를 통해 분류(Classification), 회귀(Regression), 객체 검출(Object Detection), 분할(Segmentation)을 지원할 수 있다. 이러한 배치는 표현 재사용(Representation Reuse)을 촉진하고 중복된 특징 학습(Redundant Feature Learning)을 감소시킨다.

다중 작업 학습 아키텍처(Multi-task Learning Architecture)는 공유 모듈(Shared Module)과 여러 작업별 분기(Task-specific Branch)를 결합함으로써 이러한 원리를 확장한다. 공유 계산 구성 요소(Shared Computational Component)는 관련된 여러 작업에서 유용한 표현을 학습하며, 특화 모듈(Specialized Module)은 이러한 표현을 개별 목적(Individual Objective)에 맞게 조정한다. 공유 학습(Shared Learning)은 효율성과 일반화(Generalization)를 향상시킬 수 있지만, 상충하는 작업 기울기(Conflicting Task Gradient)는 성능을 저하시킬 수 있다. 따라서 적절한 손실 균형 조정(Loss Balancing)과 모듈 할당(Module Allocation)은 중요한 설계 고려사항(Design Consideration)이다.

인코더-디코더 아키텍처(Encoder-Decoder Architecture)는 모듈형 표현 처리(Modular Representation Processing)의 구조화된 사례를 제공한다. 인코더(Encoder)는 입력 정보를 중간 표현으로 변환하며, 디코더(Decoder)는 이러한 표현을 필요한 출력 형식(Output Format)으로 변환한다. 추가적인 모듈은 특징 압축(Feature Compression), 문맥적 상호작용(Contextual Interaction), 정보 재구성(Information Reconstruction)을 수행할 수 있다. 건너뛰기 연결(Skip Connection)은 손실될 수 있는 정보를 보존하기 위해 서로 대응하는 인코더 단계(Encoder Stage)와 디코더 단계(Decoder Stage)를 연결할 수 있다.

모듈형 설계는 서로 다른 정보 출처에 특화된 인코더(Specialized Encoder)를 할당함으로써 멀티모달 신경망(Multimodal Neural Network)도 지원한다. 영상(Image), 텍스트(Text), 음향(Audio), 깊이 측정값(Depth Measurement), 수치 센서 관측값(Numerical Sensor Observation)은 서로 다른 전처리(Preprocessing) 및 특징 추출 메커니즘(Feature Extraction Mechanism)을 요구할 수 있다. 융합 모듈(Fusion Module)은 이러한 표현을 공유 계산 공간(Shared Computational Space)으로 결합하며, 후속 모듈(Downstream Module)은 예측 또는 의사결정(Decision-making)을 수행한다. 이러한 분리는 이질적인 데이터 특성(Heterogeneous Data Characteristic)을 수용하고 독립적인 구성 요소 개발(Independent Component Development)을 촉진한다.

매개변수 공유(Parameter Sharing)는 모듈형 아키텍처 설계의 또 다른 측면을 나타낸다. 반복적으로 사용되는 여러 모듈은 독립적인 매개변수 집합(Independent Parameter Set)을 유지하는 대신 동일한 학습 매개변수(Learned Parameter)를 사용할 수 있다. 이러한 접근 방식은 매개변수 저장 공간(Parameter Storage)을 감소시키고 계산 단계 전반에서 일관된 변환(Consistent Transformation)을 유도할 수 있다. 그러나 과도한 매개변수 공유(Excessive Parameter Sharing)는 개별 모듈이 자신의 위치나 기능적 책임에 따라 특화(Specialization)될 수 있는 능력을 제한할 수 있다.

조건부 계산(Conditional Computation)은 서로 다른 입력이 서로 다른 계산 구성 요소를 활성화할 수 있도록 함으로써 모듈형 설계를 확장한다. 라우팅 메커니즘(Routing Mechanism)은 특정 표현의 처리에 어떤 모듈이 기여해야 하는지를 결정한다. 전문가 혼합 아키텍처(Mixture-of-Experts Architecture, MoE)는 학습된 라우팅 함수(Learned Routing Function)를 통해 특화된 전문가 신경망(Specialized Expert Network)을 선택함으로써 이러한 접근 방식을 보여준다. 이러한 설계는 모든 입력에 대해 수행되는 계산량을 비례적으로 증가시키지 않으면서 전체 모델 용량(Total Model Capacity)을 증가시킬 수 있다.

조건부 모듈형 아키텍처(Conditional Modular Architecture)의 장점은 효과적인 라우팅(Effective Routing)과 가용 모듈의 균형 잡힌 활용(Balanced Utilization)에 의존한다. 부적절하게 학습된 라우팅 메커니즘은 소수의 전문가 하위 집합(Expert Subset)을 반복적으로 선택하여 다른 구성 요소가 충분히 활용되지 못하도록 할 수 있다. 추가적인 학습 목적(Training Objective), 용량 제약조건(Capacity Constraint), 부하 분산 메커니즘(Load-balancing Mechanism)은 계산 책임을 분배하는 데 도움이 될 수 있다. 이러한 아키텍처를 배포할 때는 통신 오버헤드(Communication Overhead)와 실행 변동성(Execution Variability)도 고려해야 한다.

모듈형 아키텍처는 종단 간 최적화(End-to-end Optimization)를 통해 공동으로 학습되거나 단계별 학습 절차(Staged Training Procedure)를 사용하여 개발될 수 있다. 공동 학습(Joint Training)은 모든 구성 요소가 전체 학습 목적에 동시에 적응할 수 있도록 한다. 단계별 학습(Staged Training)은 선택된 모듈의 사전학습(Pretraining), 해당 매개변수의 동결(Parameter Freezing), 새롭게 도입된 구성 요소의 후속 최적화(Subsequent Optimization)를 포함할 수 있다. 적절한 전략은 데이터 가용성(Data Availability), 계산 자원(Computational Resource), 요구되는 특화 수준(Degree of Specialization)에 따라 달라진다.

전이 학습(Transfer Learning)은 사전학습된 구성 요소(Pretrained Component)를 새로운 아키텍처에서 재사용할 수 있기 때문에 모듈형 신경망 구성으로부터 상당한 이점을 얻는다. 사전학습된 특징 추출기(Pretrained Feature Extractor)는 새롭게 초기화된 예측 헤드(Newly Initialized Prediction Head)와 결합될 수 있으며, 어댑터 모듈(Adapter Module)은 작업별 수정값(Task-specific Modification)을 도입할 수 있다. 이러한 접근 방식은 전체 신경망을 다시 학습(Retraining)해야 하는 필요성을 감소시키고 새로운 데이터셋(Dataset), 운영 환경(Operating Environment), 학습 목적에 대한 효율적인 적응(Efficient Adaptation)을 지원한다.

모듈 독립성(Module Independence)은 특정 대상을 중심으로 최적화(Targeted Optimization)할 수 있는 기회도 제공한다. 계산 비용이 높은 구성 요소(Computationally Expensive Component)는 프로파일링(Profiling)을 통해 식별되고 더욱 효율적인 대안으로 교체될 수 있다. 양자화(Quantization), 가지치기(Pruning), 지식 증류(Knowledge Distillation), 저랭크 변환(Low-rank Transformation)은 개별 모듈에 선택적으로 적용될 수 있다. 그러나 하나의 구성 요소에 대한 변경이 후속 표현(Downstream Representation)의 동작에 영향을 미칠 수 있으므로 국소적 개선(Local Improvement)은 전체 신경망 내부에서 평가되어야 한다.

PyTorch, TensorFlow, JAX 기반 라이브러리(JAX-based Library)와 같은 소프트웨어 프레임워크(Software Framework)는 재사용 가능한 계산 추상화(Reusable Computational Abstraction)를 통해 모듈형 신경망 구현(Modular Neural Network Implementation)을 지원한다. 개발자는 매개변수, 변환, 구성 설정(Configuration Setting)을 독립적으로 정의된 구성 요소 내부에 캡슐화(Encapsulation)할 수 있다. 일관된 모듈 정의(Consistent Module Definition)는 구현 로직(Implementation Logic)의 불필요한 중복을 감소시키면서 아키텍처 구성(Architecture Construction), 매개변수 관리(Parameter Management), 체크포인팅(Checkpointing), 테스트(Testing), 실험 비교(Experimental Comparison)를 단순화한다.

개별 신경 모듈의 테스트는 신뢰할 수 있는 아키텍처 동작(Reliable Architectural Behavior)을 유지하는 데 필수적이다. 모듈 수준 테스트(Module-level Test)는 텐서 차원(Tensor Dimension), 수치적 안정성(Numerical Stability), 기울기 전파, 매개변수 초기화(Parameter Initialization), 주변 구성 요소와의 호환성(Compatibility)을 검증할 수 있다. 이후 통합 테스트(Integration Test)는 결합된 모듈이 완전한 신경망으로서 올바르게 동작하는지를 조사한다. 이러한 구조화된 검증 과정(Structured Verification Process)은 계산 비용이 높은 학습 실험(Training Experiment)이 수행되기 전에 구현 오류(Implementation Error)를 식별하는 데 도움이 된다.

모듈형 설계는 다양한 장점에도 불구하고 잠재적인 한계(Potential Limitation)를 가진다. 과도한 세분화(Excessive Fragmentation)는 불필요한 인터페이스 변환(Interface Transformation)을 발생시키고, 메모리 이동(Memory Movement)을 증가시키며, 연산자 융합(Operator Fusion)의 기회를 감소시킬 수 있다. 독립적으로 최적화된 모듈(Independently Optimized Module)은 후속 요구사항(Downstream Requirement)과 적절하게 정렬되지 않은 표현을 생성할 수도 있다. 따라서 효과적인 모듈성(Effective Modularity)은 단순히 아키텍처를 가능한 한 많은 구성 요소로 분할하는 것이 아니라 신중하게 선택된 기능적 경계를 요구한다.

아키텍처 평가(Architecture Evaluation)는 개별 모듈 성능(Individual Module Performance)과 전체 신경망 동작(Complete Network Behavior)을 모두 조사해야 한다. 제거 실험(Ablation Study)은 특정 모듈을 제거하거나 교체하거나 수정하여 예측 정확도(Predictive Accuracy), 수렴(Convergence), 계산 효율성에 대한 기여도를 측정할 수 있다. 매개변수 수(Parameter Count), 부동소수점 연산량(Floating-point Operations), 활성화 메모리(Activation Memory), 추론 지연시간(Inference Latency), 처리량(Throughput)은 모듈형 변경(Modular Change)이 의미 있는 시스템 수준의 성능 향상(System-level Improvement)을 제공하는지를 판단하기 위해 일관된 조건(Consistent Condition)에서 평가되어야 한다.

산업 인공지능(Industrial AI)과 엣지 컴퓨팅(Edge Computing) 환경에서 모듈형 신경망 설계는 유지보수 가능하고 적응 가능한 지능 시스템(Maintainable and Adaptable Intelligence System)을 지원한다. 영상 검사(Visual Inspection), 로봇 인식(Robotic Perception), 센서 융합(Sensor Fusion), 예지 보전(Predictive Maintenance) 응용 분야는 독립적으로 발전하는 특화 처리 구성 요소(Specialized Processing Component)를 요구할 수 있다. 모듈형 아키텍처는 확립된 인터페이스(Established Interface)를 유지하면서 특정 대상을 중심으로 한 모델 갱신(Targeted Model Update)과 하드웨어 특화 최적화(Hardware-specific Optimization)를 촉진하지만, 배포 변경사항(Deployment Change)은 여전히 전체 시스템 수준의 검증(System-level Validation)을 거쳐야 한다.

궁극적으로 모듈형 신경망 설계는 재사용 가능하고 특화된 계산 구성 요소로부터 복잡한 신경망 아키텍처(Complex Neural Architecture)를 구성하기 위한 체계적인 기반(Systematic Foundation)을 확립한다. 잔차 연결(Residual Connection), 병목 계층(Bottleneck Layer), 어텐션 메커니즘(Attention Mechanism), 특징 융합(Feature Fusion), 조건부 계산과의 통합은 표현 자원(Representational Resource)과 계산 자원의 유연한 할당(Flexible Allocation)을 가능하게 한다. 신중하게 설계된 모듈 경계(Module Boundary)는 현대 신경망(Modern Neural Network)의 확장 가능한 개발(Scalable Development), 효율적인 실험(Efficient Experimentation), 신뢰할 수 있는 구현(Reliable Implementation), 실질적인 배포(Practical Deployment)를 지원한다.

## 11.06 MLP Mixer and Modern MLPs

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

MLP-Mixer는 주요 처리 블록(Main Processing Block) 내부에서 기존의 공간 합성곱(Spatial Convolution)이나 어텐션 메커니즘(Attention Mechanism)에 의존하지 않고도 다층 퍼셉트론(Multilayer Perceptron, MLP)이 정교한 표현 학습(Representation Learning)을 수행할 수 있음을 보여주는 현대적인 신경망 아키텍처(Neural Network Architecture)이다. 공간 토큰(Spatial Token) 사이의 상호작용과 특징 채널(Feature Channel) 사이의 상호작용을 분리함으로써 MLP-Mixer는 구조화된 고차원 표현(Structured High-dimensional Representation)을 처리하기 위한 대안적인 아키텍처 패턴(Architectural Pattern)을 확립한다.

전통적인 다층 퍼셉트론(Traditional Multilayer Perceptron)은 연속적인 완전 연결 변환(Fully Connected Transformation)과 비선형 활성화 함수(Nonlinear Activation Function)를 통해 입력 표현(Input Representation)을 처리한다. 이러한 신경망은 상당한 표현 유연성(Representational Flexibility)을 제공하지만, 고해상도 영상(High-resolution Image)에 완전 연결 계층(Fully Connected Layer)을 직접 적용하면 과도한 매개변수 요구사항(Parameter Requirement)이 발생할 수 있다. 현대적인 MLP 아키텍처(Modern MLP Architecture)는 입력 데이터의 구조를 활용하는 구조화된 계산 모듈(Structured Computational Module)로 밀집 변환(Dense Transformation)을 구성함으로써 이러한 한계를 해결한다.

MLP-Mixer는 영상 분류(Image Classification)를 위한 합성곱 신경망(Convolutional Neural Network)과 비전 트랜스포머(Vision Transformer)의 대안으로 도입되었다. 기본적인 아키텍처 원리(Fundamental Architectural Principle)는 공간 정보 교환(Spatial Information Exchange)과 채널별 특징 변환(Channel-wise Feature Transformation)이 다층 퍼셉트론을 사용하여 독립적으로 수행될 수 있다는 것이다. 이러한 분리(Separation)는 신경망이 서로 다른 공간 위치(Spatial Location)와 특징 차원(Feature Dimension) 사이의 관계를 포착할 수 있도록 하면서 계산 구조(Computational Structure)를 단순화한다.

MLP-Mixer의 입력 처리 단계(Input Processing Stage)는 영상을 서로 중첩되지 않는 패치(Non-overlapping Patch)의 집합으로 분할한다. 각각의 패치는 평탄화(Flattening)된 후 학습 가능한 선형 변환(Learnable Linear Transformation)을 통해 고정된 차원의 특징 표현(Fixed-dimensional Feature Representation)으로 투영된다. 결과적인 표현은 하나의 차원에 공간 토큰을 배치하고 다른 차원에 특징 채널을 배치하는 행렬(Matrix)로 구성될 수 있다. 이러한 구조화된 표현(Structured Representation)은 연속적인 믹서 블록(Mixer Block)의 입력이 된다.

예를 들어, 224 × 224 픽셀의 해상도(Resolution)를 가진 영상은 16 × 16 픽셀 크기의 패치로 분할되어 196개의 공간 토큰을 생성할 수 있다. 이후 각각의 토큰은 512개 또는 768개의 채널을 포함하는 특징 표현으로 투영될 수 있다. MLP-Mixer는 전체 영상을 하나의 평탄화된 벡터(Flattened Vector)로 처리하는 대신, 중간 계산 단계(Intermediate Computational Stage) 전반에서 분리된 토큰 차원(Token Dimension)과 채널 차원(Channel Dimension)을 유지한다.

믹서 블록은 주로 토큰 혼합 MLP(Token-mixing MLP)와 채널 혼합 MLP(Channel-mixing MLP)로 구성된다. 토큰 혼합 구성 요소(Token-mixing Component)는 공간 토큰 사이에서 정보를 교환하며, 채널 혼합 구성 요소(Channel-mixing Component)는 각각의 토큰 내부에서 특징을 독립적으로 변환한다. 이러한 두 연산은 순차적으로 적용되어 명시적인 합성곱 커널(Convolutional Kernel)이나 어텐션 행렬(Attention Matrix)을 요구하지 않고도 공간 정보 집계(Spatial Information Aggregation)와 특징 정제(Feature Refinement)를 교대로 수행할 수 있도록 한다.

토큰 혼합(Token Mixing)은 입력 표현의 공간 차원(Spatial Dimension)을 따라 동작한다. 각각의 특징 채널에 대해 모든 공간 토큰에서 대응하는 값은 공유 다층 퍼셉트론(Shared Multilayer Perceptron)을 통해 처리된다. 이러한 변환은 서로 다른 영상 영역(Image Region)에서 발생한 정보가 직접적으로 상호작용할 수 있도록 한다. 결과적으로 토큰 혼합은 아키텍처에 기존의 어텐션 메커니즘이 포함되지 않더라도 전역 공간 정보 교환(Global Spatial Communication)을 제공한다.

채널 혼합(Channel Mixing)은 각각의 공간 토큰의 특징 차원을 따라 동작한다. 공유 다층 퍼셉트론은 모든 토큰의 채널 표현(Channel Representation)을 독립적으로 변환하여 신경망이 기존 특징을 결합하고 새로운 특징 조합(Feature Combination)을 구성할 수 있도록 한다. 채널 혼합은 공간 위치 사이에서 정보를 직접적으로 교환하지 않지만, 개별 토큰 표현(Individual Token Representation)의 표현 용량(Expressive Capacity)을 증가시킴으로써 토큰 혼합을 보완한다.

토큰 혼합과 채널 혼합 사이의 분리는 서로 다른 표현 축(Representation Axis)에 대한 변환의 분해(Factorization)로 이해할 수 있다. 모든 토큰-채널 조합(Token-channel Combination)에 단일 밀집 변환(Single Dense Transformation)을 적용하는 대신, MLP-Mixer는 개별 차원을 따라 구조화된 변환(Structured Transformation)을 수행한다. 이러한 배치는 전체 표현에 대한 제한 없는 완전 연결 처리(Unrestricted Fully Connected Processing)와 비교하여 매개변수 요구사항을 상당히 감소시킨다.

토큰 혼합 MLP와 채널 혼합 MLP는 일반적으로 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU)과 같은 비선형 활성화 함수에 의해 분리된 두 개의 완전 연결 계층을 포함한다. 중간 은닉 차원(Intermediate Hidden Dimension)은 입력 차원(Input Dimension)과 다를 수 있으며, 이를 통해 확장 단계(Expansion Stage) 또는 압축 단계(Compression Stage)가 도입된다. 이러한 차원 변환(Dimensional Transformation)은 추가적인 표현 유연성을 제공하는 동시에 아키텍처 하이퍼파라미터(Architectural Hyperparameter)를 통해 계산 복잡도(Computational Complexity)를 제어할 수 있도록 한다.

잔차 연결(Residual Connection)은 믹서 블록의 기본적인 구성 요소이다. 각각의 토큰 혼합 및 채널 혼합 변환은 원소별 덧셈(Element-wise Addition)을 통해 원래 입력(Original Input)과 결합된다. 이러한 배치는 직접적인 정보 전달 경로(Direct Information Pathway)를 보존하고 개별 모듈이 기존 표현에 대한 수정값(Modification)을 학습할 수 있도록 한다. 잔차 학습(Residual Learning)은 기울기 전파(Gradient Propagation)를 지원하며, 다수의 믹서 블록을 포함하는 아키텍처의 안정적인 최적화(Stable Optimization)에도 기여한다.

계층 정규화(Layer Normalization)는 일반적으로 토큰 혼합 및 채널 혼합 변환 이전에 적용된다. 이러한 사전 정규화 구성(Pre-normalization Configuration)은 중간 표현(Intermediate Representation)의 통계적 특성(Statistical Property)을 조절하고 안정적인 활성화 값의 크기(Activation Magnitude)를 유지하는 데 도움이 된다. 정규화(Normalization), 잔차 연결, 구조화된 MLP 변환(Structured MLP Transformation)의 결합은 합성곱과 어텐션이 제거되더라도 기존에 확립된 신경망 설계 원리(Neural Network Design Principle)가 여전히 중요하다는 것을 보여준다.

단순화된 믹서 블록(Simplified Mixer Block)은 두 개의 연속적인 변환(Successive Transformation)을 사용하여 표현할 수 있다. 토큰 혼합 단계(Token-mixing Stage)는 U = X + MLPₜ(LN(X))를 생성하며, 여기서 MLP는 토큰 차원을 따라 동작한다. 이후 채널 혼합 단계(Channel-mixing Stage)는 Y = U + MLP꜀(LN(U))를 생성하며, 여기서 MLP는 채널 차원을 따라 동작한다. 이러한 수식은 각각의 변환을 의도된 표현 축에 정렬하기 위한 적절한 텐서 전치(Tensor Transposition) 또는 이에 상응하는 연산(Equivalent Operation)을 가정한다.

MLP-Mixer의 계산 동작(Computational Behavior)은 자기 어텐션(Self-attention)의 계산 동작과 다르다. 자기 어텐션은 질의(Query)와 키(Key)를 비교하여 입력 의존적 상호작용 가중치(Input-dependent Interaction Weight)를 생성하는 반면, 토큰 혼합 MLP는 추론(Inference) 과정에서 고정된 상태로 유지되는 학습된 가중치 행렬(Learned Weight Matrix)을 사용한다. 비선형 활성화(Nonlinear Activation)가 입력 의존적 출력(Input-dependent Output)을 생성하더라도 기본적인 혼합 매개변수(Mixing Parameter)는 여러 입력에 걸쳐 공유된다. 이러한 차이는 두 아키텍처의 적응성(Adaptability)과 문맥 모델링 능력(Contextual Modeling Capability)에 영향을 미친다.

MLP-Mixer는 공간 관계(Spatial Relationship)를 처리하는 방식에서도 합성곱 신경망과 다르다. 합성곱 계층(Convolutional Layer)은 일반적으로 국소 수용 영역(Local Receptive Field)과 공간적으로 공유되는 커널(Spatially Shared Kernel)을 활용하여 영상 구조(Image Structure)와 관련된 강한 귀납적 편향(Inductive Bias)을 도입한다. 토큰 혼합 MLP는 전역 공간 상호작용(Global Spatial Interaction)을 직접적으로 형성할 수 있지만, 동일한 국소성(Locality)이나 평행이동 등변성(Translation Equivariance)을 본질적으로 가지지는 않는다. 결과적으로 학습 동작(Learning Behavior)은 학습 데이터(Training Data)와 아키텍처 구성(Architectural Configuration)에 더욱 강하게 의존한다.

MLP-Mixer의 상대적으로 약한 공간적 귀납적 편향(Spatial Inductive Bias)은 데이터 요구사항(Data Requirement)에 영향을 미칠 수 있다. 크고 다양한 학습 데이터셋(Large and Diverse Training Dataset)은 합성곱 신경망이 구조적 가정(Structural Assumption)을 통해 반영하는 유용한 공간 관계를 아키텍처가 학습할 수 있도록 한다. 그러나 학습 데이터가 제한된 경우에는 더 강한 귀납적 편향을 가진 아키텍처가 더 우수한 일반화(Generalization)를 달성할 수 있다. 따라서 데이터 증강(Data Augmentation)과 규제(Regularization)는 현대적인 MLP 학습(Modern MLP Training)에서 중요한 역할을 수행한다.

기존 MLP-Mixer의 한 가지 한계는 사전에 결정된 공간 토큰 수(Predetermined Number of Spatial Tokens)에 의존한다는 것이다. 토큰 혼합 가중치 행렬(Token-mixing Weight Matrix)은 아키텍처 구성(Architecture Construction) 과정에서 사용되는 토큰 차원과 관련된다. 따라서 영상 해상도(Image Resolution)나 패치 크기(Patch Size)를 변경하면 토큰 혼합 구성 요소에 대한 수정이 필요할 수 있다. 이러한 특성은 유연한 입력 해상도(Flexible Input Resolution) 또는 가변 길이 표현(Variable-length Representation)을 요구하는 응용 분야에서 배포(Deployment)를 복잡하게 만들 수 있다.

현대적인 MLP 아키텍처는 대안적인 공간 혼합 메커니즘(Spatial Mixing Mechanism), 게이팅 함수(Gating Function), 계층적 처리 구조(Hierarchical Processing Structure)를 통해 기존 믹서 개념(Original Mixer Concept)을 확장한다. 공통적인 목적은 표현 품질(Representational Quality), 계산 효율성(Computational Efficiency), 입력 유연성(Input Flexibility)을 향상시키면서 MLP 기반 계산(MLP-based Computation)의 단순성을 유지하는 것이다. 이러한 발전은 MLP 아키텍처가 단일 고정 계산 구조(Fixed Computational Structure)가 아니라 더욱 광범위한 설계 패턴(Design Pattern)의 집합을 포괄한다는 것을 보여준다.

ResMLP는 공간 정보 교환, 채널별 MLP 변환(Channel-wise MLP Transformation), 잔차 연결을 결합한 대표적인 아키텍처이다. 공간 혼합 연산(Spatial Mixing Operation)은 영상 패치 전반에 걸쳐 학습된 선형 변환(Learned Linear Transformation)을 사용하며, 채널 혼합 모듈(Channel-mixing Module)은 비선형 특징 처리(Nonlinear Feature Processing)를 수행한다. ResMLP는 정규화 및 공간 상호작용 메커니즘(Spatial Interaction Mechanism)을 단순화함으로써 상대적으로 간단한 계산 구성 요소(Computational Component)가 효과적인 시각적 표현 학습(Visual Representation Learning)을 어떻게 지원할 수 있는지를 탐구한다.

gMLP 아키텍처(gMLP Architecture)는 서로 다른 토큰 표현(Token Representation) 사이의 상호작용을 조절하는 공간 게이팅 유닛(Spatial Gating Unit)을 도입한다. 중간 특징(Intermediate Feature)은 별도의 구성 요소로 분할되며, 하나의 구성 요소는 원소별 곱셈(Element-wise Multiplication)을 통해 다른 구성 요소를 조절하는 공간적으로 변환된 게이팅 신호(Spatially Transformed Gating Signal)를 생성한다. 이러한 메커니즘은 기존의 질의-키-값 어텐션(Query-Key-Value Attention)에 의존하지 않고도 곱셈적 상호작용(Multiplicative Interaction)과 입력 의존적 특징 조절(Input-dependent Feature Regulation)을 도입한다.

공간 이동 MLP(Spatially Shifted MLP)와 축별 혼합 신경망(Axial Mixing Network)을 포함하는 다른 현대적인 MLP 아키텍처는 계산 효율성을 향상시키기 위해 추가적인 구조적 제약조건(Structural Constraint)을 도입한다. 공간 이동(Spatial Shifting)은 계산 비용이 낮은 재배열 연산(Rearrangement Operation)을 통해 인접 토큰(Neighboring Token)이 정보를 교환할 수 있도록 하며, 축별 혼합(Axial Mixing)은 서로 다른 공간 차원을 개별적으로 처리한다. 이러한 접근 방식은 전역 토큰 변환(Global Token Transformation)의 비용을 감소시키고 유용한 공간적 귀납적 편향을 도입할 수 있다.

계층적 MLP 아키텍처(Hierarchical MLP Architecture)는 공간 해상도(Spatial Resolution)와 채널 차원이 점진적으로 변화하는 여러 처리 단계(Processing Stage)로 표현을 구성한다. 초기 단계(Early Stage)는 세부적인 공간 정보(Detailed Spatial Information)를 보존할 수 있으며, 후기 단계(Later Stage)는 더욱 압축되고 의미론적으로 풍부한 표현(Semantically Rich Representation)을 처리한다. 이러한 구성은 계층적 합성곱 아키텍처(Hierarchical Convolutional Architecture)와 유사하며, 객체 검출(Object Detection)과 의미론적 분할(Semantic Segmentation)을 포함하는 다중 스케일 특징 추출(Multi-scale Feature Extraction)이 필요한 응용 분야를 지원한다.

현대적인 MLP 모듈(Modern MLP Module)은 하이브리드 신경망 아키텍처(Hybrid Neural Architecture) 내부에서도 광범위하게 사용된다. 트랜스포머 순방향 신경망(Transformer Feedforward Network), 합성곱 병목 블록(Convolutional Bottleneck Block), 예측 헤드(Prediction Head), 어댑터 모듈(Adapter Module)은 구조화된 MLP 변환을 자주 포함한다. MLP 기반 특징 처리(MLP-based Feature Processing)를 합성곱이나 어텐션과 결합하면 설계자는 서로 다른 계산 메커니즘(Computational Mechanism) 중 하나만을 배타적으로 선택하는 대신 상호 보완적인 아키텍처 특성(Complementary Architectural Characteristic)을 활용할 수 있다.

MLP 기반 아키텍처(MLP-based Architecture)의 효율성은 토큰 수(Token Count), 채널 너비(Channel Width), 중간 확장 비율(Intermediate Expansion Ratio), 하드웨어 구현(Hardware Implementation)에 의존한다. 밀집 행렬 곱셈(Dense Matrix Multiplication)은 현대적인 GPU와 인공지능 가속기(AI Accelerator)에서 고도로 최적화될 수 있지만, 공간 해상도가 증가함에 따라 전역 토큰 혼합(Global Token Mixing)의 계산 비용이 높아질 수 있다. 따라서 실질적인 평가(Practical Evaluation)는 이론적인 연산량(Theoretical Operation Count)과 함께 메모리 사용량(Memory Consumption), 추론 지연시간(Inference Latency), 처리량(Throughput), 하드웨어 활용률(Hardware Utilization)을 고려해야 한다.

산업 인공지능(Industrial AI)과 엣지 컴퓨팅(Edge Computing) 응용 분야에서 현대적인 MLP 모듈은 영상 검사(Visual Inspection), 센서 처리(Sensor Processing), 로봇 인식(Robotic Perception)을 위한 효율적인 특징 변환(Efficient Feature Transformation)을 제공할 수 있다. 이러한 모듈의 규칙적인 계산 구조(Regular Computational Structure)는 구현(Implementation)과 하드웨어 가속(Hardware Acceleration)을 단순화할 수 있다. 그러나 자원이 제한된 배포 환경(Resource-constrained Deployment)을 위한 MLP 기반 아키텍처를 선택하기 전에 입력 해상도 제약조건(Input Resolution Constraint), 학습 데이터 요구사항(Training Data Requirement), 시스템 수준 지연시간(System-level Latency)을 신중하게 평가해야 한다.

궁극적으로 MLP-Mixer와 현대적인 MLP 아키텍처는 효과적인 신경망 설계(Effective Neural Network Design)가 합성곱이나 어텐션에만 배타적으로 의존하지 않는다는 것을 보여준다. 구조화된 토큰 혼합(Structured Token Mixing), 채널 혼합, 잔차 연결, 정규화, 게이팅(Gating), 계층적 구성(Hierarchical Organization)은 표현 학습을 위한 대안적인 메커니즘(Alternative Mechanism)을 제공한다. 이러한 구성 요소를 모듈형 신경망 아키텍처(Modular Neural Architecture)에 통합함으로써 높은 표현 능력(Expressive Capability), 확장성(Scalability), 계산 효율성을 갖춘 학습 시스템(Learning System)을 개발하기 위한 가용 설계 공간(Available Design Space)을 확장할 수 있다.
