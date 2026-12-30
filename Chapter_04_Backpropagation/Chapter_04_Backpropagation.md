**Volume 18. Neural Networks**


# 04. Backpropagation

## 04.00 Why Backpropagation Matters

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

Backpropagation is one of the most fundamental mechanisms underlying the learning capability of artificial neural networks. While the forward pass enables a network to transform input data into predictions, backpropagation determines how its internal parameters should be adjusted to improve those predictions. It establishes a mathematical connection between prediction errors and the individual weights and biases responsible for producing them.

Without backpropagation or another effective gradient estimation mechanism, training multilayer neural networks would become extremely difficult. Modern neural networks often contain millions or billions of interconnected parameters, making independent parameter evaluation computationally impractical. Backpropagation addresses this challenge by systematically calculating gradients throughout the network using a computationally efficient application of the chain rule of differentiation.

The fundamental purpose of neural network training is to minimize an objective function that measures the discrepancy between desired outcomes and actual predictions. During the forward pass, input data travels through successive layers, undergoing mathematical transformations and nonlinear activation operations. The resulting prediction is evaluated using a loss function, which provides a numerical measurement of the current model\'s performance.

However, calculating the loss alone does not provide sufficient information for learning. A neural network must determine how changes in individual parameters influence the overall loss. Backpropagation provides this information by calculating the partial derivative of the loss function with respect to each trainable parameter. These derivatives collectively form gradients that describe the local sensitivity of the objective function to parameter changes.

A gradient indicates both the direction and magnitude of the local change in the loss associated with a parameter. A positive gradient indicates that increasing the parameter would locally increase the loss, whereas a negative gradient suggests that increasing the parameter would locally decrease it. Gradient-based optimization algorithms utilize this information to determine appropriate parameter updates that are intended to improve network performance.

The importance of backpropagation becomes particularly apparent when considering hidden layers within multilayer neural networks. Unlike output neurons, hidden neurons generally do not receive explicit target values during supervised learning. Their contributions to prediction errors must therefore be determined indirectly. Backpropagation solves this credit assignment problem by propagating gradient information backward through successive computational operations.

The mathematical foundation of backpropagation is the chain rule of calculus. Neural networks represent compositions of multiple mathematical functions, where the output of one operation becomes the input of another. The chain rule enables the derivative of a composite function to be calculated by combining the derivatives of its constituent operations, allowing gradients to be propagated systematically from the output toward earlier layers.

Computational graphs provide a structured representation of the mathematical operations performed within a neural network. Each node represents an operation or intermediate value, while connections describe computational dependencies. During backpropagation, the graph is traversed in reverse dependency order, allowing previously calculated derivatives to be reused and contributions from multiple computational paths to be accumulated.

This reuse of intermediate gradient calculations makes backpropagation substantially more efficient than independently estimating derivatives for every parameter. For a scalar loss function, reverse-mode automatic differentiation can calculate gradients for a large number of parameters at a computational cost generally comparable to a small multiple of the forward computation, although actual performance depends on the network architecture and implementation.

An alternative approach to gradient estimation involves numerical differentiation, where individual parameters are perturbed and corresponding changes in the loss are measured. Although this method is conceptually straightforward, its computational requirements increase with the number of parameters. Backpropagation avoids repeated forward evaluations for each parameter by analytically propagating derivatives through the existing computational structure.

The relationship between backpropagation and optimization must be clearly distinguished. Backpropagation calculates gradients, whereas optimization algorithms determine how those gradients are used to modify parameters. Gradient descent, stochastic gradient descent, momentum-based methods, and adaptive optimizers such as Adam all depend on gradient information but apply different strategies for controlling the direction and magnitude of parameter updates.

Backpropagation also enables neural networks to perform hierarchical representation learning. Earlier layers can learn relatively fundamental patterns, while deeper layers can develop increasingly abstract representations. In image recognition, these representations may progress from edges and textures to object components and semantic categories. Gradient propagation allows these different representational levels to be optimized jointly toward a common learning objective.

The ability to optimize interconnected layers simultaneously distinguishes modern deep learning from many traditional machine learning approaches that rely heavily on manually engineered features. Instead of separately designing feature extraction and prediction mechanisms, developers can construct differentiable architectures that learn task-specific representations directly from training data through repeated forward and backward computations.

Activation functions play an essential role in determining the effectiveness of backpropagation. Their derivatives influence how gradient information travels through the network. Activation functions with very small derivatives can weaken gradient signals, particularly in deep architectures. Consequently, selecting suitable activation functions is important not only for representational capacity but also for maintaining effective gradient propagation during training.

One major challenge associated with backpropagation is the vanishing gradient problem. When gradients are repeatedly multiplied by small derivative values across many layers, their magnitudes can become extremely small. Earlier layers may consequently receive insufficient learning signals, causing their parameters to change slowly and preventing the network from effectively learning complex hierarchical representations.

The opposite phenomenon, known as the exploding gradient problem, occurs when repeated derivative transformations produce excessively large gradient magnitudes. Such gradients can generate unstable parameter updates, numerical overflow, or divergence during training. Appropriate weight initialization, normalization, residual connections, learning rate control, and gradient clipping help mitigate these problems in practical neural network systems.

Backpropagation is not restricted to fully connected neural networks. Convolutional neural networks utilize it to optimize shared convolutional filters, recurrent neural networks extend it through temporal dependencies using backpropagation through time, and transformer architectures employ it to optimize attention mechanisms, feedforward layers, embeddings, and other differentiable components within complex computational graphs.

Modern deep learning frameworks automate much of the mathematical complexity associated with backpropagation. PyTorch, TensorFlow, and JAX provide automatic differentiation mechanisms that calculate gradients directly from supported computational operations. These capabilities allow developers to concentrate on architecture design, objective formulation, and experimentation without manually deriving every mathematical expression required for gradient computation.

Nevertheless, understanding the underlying principles remains essential for reliable neural network engineering. Incorrect tensor operations, unintended gradient detachment, inappropriate loss functions, and improperly implemented custom layers can disrupt gradient propagation. Developers who understand backpropagation are better equipped to identify these problems, interpret training behavior, and distinguish mathematical implementation errors from optimization difficulties.

Gradient checking provides an important validation mechanism for backpropagation implementations. By comparing analytically or automatically calculated gradients against numerical approximations, developers can identify errors in derivative calculations. Although numerical differentiation is unsuitable for routine large-scale training, it remains valuable for testing small computational components and verifying newly implemented neural network operations.

Backpropagation also introduces significant computational and memory requirements. Intermediate activations generated during the forward pass are frequently retained because they are required for backward derivative calculations. Large networks and high-resolution inputs can therefore consume substantial accelerator memory. Techniques such as activation checkpointing reduce memory consumption by recomputing selected intermediate values during the backward pass.

In distributed deep learning environments, backpropagation becomes closely associated with gradient communication and synchronization. Multiple accelerators can independently process different portions of a training batch and subsequently aggregate their gradients before updating shared model parameters. The efficiency of this process depends on computational throughput, communication bandwidth, synchronization overhead, and the distribution of model components.

The practical significance of backpropagation extends beyond conventional supervised learning. Self-supervised learning, generative modeling, deep reinforcement learning, transfer learning, and foundation model training all rely extensively on gradient-based optimization. Although their learning objectives and data structures differ, backpropagation provides a common mechanism for optimizing differentiable components according to task-specific objectives.

Backpropagation does not guarantee that a neural network will discover a globally optimal solution or generalize effectively to unseen data. Its gradients describe local properties of the objective function, while successful learning also depends on data quality, architectural suitability, initialization, optimization strategies, regularization, and evaluation methodology. Effective training requires these elements to operate together within a coherent engineering workflow.

A comprehensive understanding of backpropagation therefore begins with the chain rule, computational graphs, backward traversal, and the derivatives of common neural network layers. Manual derivation and NumPy-based implementation establish mathematical intuition, while automatic differentiation and gradient checking connect theoretical principles with practical framework-based development. These foundations support increasingly advanced neural network engineering.

Ultimately, backpropagation transforms neural networks from static mathematical structures into adaptive computational systems. By connecting learning objectives with internal parameter sensitivities, it enables networks to refine their representations through repeated experience. Its mathematical efficiency, architectural flexibility, and compatibility with modern computing infrastructure make it a central foundation of contemporary deep learning and artificial intelligence.

역전파(Backpropagation)는 인공 신경망(Artificial Neural Network)의 학습 능력을 뒷받침하는 가장 근본적인 메커니즘 중 하나이다. 순전파(Forward Pass)가 신경망을 통해 입력 데이터(Input Data)를 예측값(Prediction)으로 변환하는 과정이라면, 역전파는 이러한 예측을 개선하기 위해 내부 매개변수(Internal Parameter)를 어떻게 조정해야 하는지를 결정한다. 역전파는 예측 오차(Prediction Error)와 이를 발생시키는 개별 가중치(Weight) 및 편향(Bias) 사이의 수학적 연결 관계를 확립한다.

역전파 또는 다른 효과적인 기울기 추정 메커니즘(Gradient Estimation Mechanism)이 없다면 다층 신경망(Multilayer Neural Network)의 학습은 극도로 어려워질 것이다. 현대 신경망은 수백만 개에서 수십억 개에 이르는 상호 연결된 매개변수를 포함하는 경우가 많으므로 개별 매개변수를 독립적으로 평가하는 것은 계산적으로 비현실적이다. 역전파는 미분의 연쇄 법칙(Chain Rule)을 계산적으로 효율적으로 적용하여 신경망 전체의 기울기(Gradient)를 체계적으로 계산함으로써 이러한 문제를 해결한다.

신경망 학습(Neural Network Training)의 근본적인 목적은 목표 결과(Desired Outcome)와 실제 예측값(Actual Prediction) 사이의 차이를 측정하는 목적 함수(Objective Function)를 최소화하는 것이다. 순전파 과정에서 입력 데이터는 연속적인 계층(Layer)을 통과하면서 수학적 변환(Mathematical Transformation)과 비선형 활성화 연산(Nonlinear Activation Operation)을 수행한다. 이렇게 생성된 예측값은 손실 함수(Loss Function)를 통해 평가되며, 손실 함수는 현재 모델의 성능을 수치적으로 측정한다.

그러나 손실(Loss)을 계산하는 것만으로는 학습에 필요한 충분한 정보를 얻을 수 없다. 신경망은 개별 매개변수의 변화가 전체 손실에 어떠한 영향을 미치는지 파악해야 한다. 역전파는 각 학습 가능 매개변수(Trainable Parameter)에 대한 손실 함수의 편미분(Partial Derivative)을 계산하여 이러한 정보를 제공한다. 이러한 편미분값은 종합적으로 기울기를 구성하며, 매개변수 변화에 대한 목적 함수의 국소적 민감도(Local Sensitivity)를 나타낸다.

기울기는 특정 매개변수와 관련된 손실의 국소적 변화 방향(Direction)과 크기(Magnitude)를 모두 나타낸다. 양의 기울기(Positive Gradient)는 매개변수를 증가시키면 국소적으로 손실이 증가한다는 것을 의미하며, 음의 기울기(Negative Gradient)는 매개변수를 증가시키면 국소적으로 손실이 감소한다는 것을 의미한다. 기울기 기반 최적화 알고리즘(Gradient-based Optimization Algorithm)은 이러한 정보를 활용하여 신경망의 성능을 개선하기 위한 적절한 매개변수 갱신(Parameter Update)을 결정한다.

역전파의 중요성은 다층 신경망 내부의 은닉층(Hidden Layer)을 고려할 때 특히 명확해진다. 출력 뉴런(Output Neuron)과 달리 은닉 뉴런(Hidden Neuron)은 일반적으로 지도 학습(Supervised Learning) 과정에서 명시적인 목표값(Target Value)을 전달받지 않는다. 따라서 예측 오차에 대한 은닉 뉴런의 기여도를 간접적으로 결정해야 한다. 역전파는 연속적인 계산 연산을 통해 기울기 정보를 역방향으로 전달함으로써 이러한 기여도 할당 문제(Credit Assignment Problem)를 해결한다.

역전파의 수학적 기반은 미적분학(Calculus)의 연쇄 법칙(Chain Rule)이다. 신경망은 여러 수학적 함수가 합성된 구조(Composition of Functions)로 표현되며, 하나의 연산에서 생성된 출력은 다음 연산의 입력으로 사용된다. 연쇄 법칙은 합성 함수(Composite Function)를 구성하는 개별 연산의 도함수(Derivative)를 결합하여 전체 함수의 미분값을 계산할 수 있도록 하며, 이를 통해 출력에서 이전 계층으로 기울기를 체계적으로 전달할 수 있다.

계산 그래프(Computational Graph)는 신경망 내부에서 수행되는 수학적 연산을 구조적으로 표현하는 방법을 제공한다. 각각의 노드(Node)는 연산(Operation) 또는 중간값(Intermediate Value)을 나타내며, 노드 사이의 연결은 계산 의존성(Computational Dependency)을 표현한다. 역전파 과정에서는 계산 그래프를 의존 관계의 역순으로 탐색하여 이전에 계산된 미분값을 재사용하고, 여러 계산 경로에서 발생하는 기여도를 누적할 수 있도록 한다.

이러한 중간 기울기 계산(Intermediate Gradient Computation)의 재사용은 각각의 매개변수에 대한 미분값을 독립적으로 추정하는 방식보다 역전파를 훨씬 효율적으로 만든다. 스칼라 손실 함수(Scalar Loss Function)의 경우 역방향 자동 미분(Reverse-mode Automatic Differentiation)은 일반적으로 순전파 계산 비용의 몇 배 정도에 해당하는 계산 비용으로 대규모 매개변수의 기울기를 계산할 수 있다. 다만 실제 성능은 신경망 아키텍처(Neural Network Architecture)와 구현 방식(Implementation)에 따라 달라진다.

기울기를 추정하는 대안적인 접근 방식으로는 수치 미분(Numerical Differentiation)이 있다. 수치 미분은 개별 매개변수에 작은 변화(Perturbation)를 적용하고 그에 따른 손실의 변화를 측정하는 방식이다. 이러한 방법은 개념적으로 단순하지만 매개변수의 수가 증가함에 따라 계산 요구량도 증가한다. 역전파는 기존 계산 구조를 통해 미분값을 해석적으로 전달함으로써 각각의 매개변수에 대해 순전파 평가를 반복적으로 수행해야 하는 문제를 방지한다.

역전파와 최적화(Optimization)의 관계는 명확하게 구분되어야 한다. 역전파는 기울기를 계산하는 역할을 수행하는 반면, 최적화 알고리즘(Optimization Algorithm)은 이러한 기울기를 활용하여 매개변수를 어떻게 수정할 것인지를 결정한다. 경사 하강법(Gradient Descent), 확률적 경사 하강법(Stochastic Gradient Descent, SGD), 모멘텀 기반 방법(Momentum-based Method), 그리고 Adam과 같은 적응형 최적화 알고리즘(Adaptive Optimizer)은 모두 기울기 정보에 의존하지만 매개변수 갱신의 방향과 크기를 제어하는 방식은 서로 다르다.

역전파는 신경망이 계층적 표현 학습(Hierarchical Representation Learning)을 수행할 수 있도록 한다. 초기 계층(Early Layer)은 상대적으로 기본적인 패턴을 학습할 수 있으며, 더 깊은 계층(Deeper Layer)은 점차 추상적인 표현(Abstract Representation)을 형성할 수 있다. 영상 인식(Image Recognition)에서는 이러한 표현이 경계선(Edge)과 질감(Texture)에서 객체 구성 요소(Object Component) 및 의미적 범주(Semantic Category)로 발전할 수 있다. 기울기 전달(Gradient Propagation)은 서로 다른 표현 수준을 공통의 학습 목적에 맞추어 공동으로 최적화할 수 있도록 한다.

상호 연결된 여러 계층을 동시에 최적화할 수 있는 능력은 수작업으로 설계된 특징(Handcrafted Feature)에 크게 의존하는 많은 전통적 기계 학습(Traditional Machine Learning) 접근 방식과 현대 심층 학습(Deep Learning)을 구분하는 중요한 특성이다. 개발자는 특징 추출(Feature Extraction)과 예측 메커니즘(Prediction Mechanism)을 별도로 설계하는 대신, 반복적인 순전파 및 역전파 계산을 통해 학습 데이터로부터 작업 특화 표현(Task-specific Representation)을 직접 학습하는 미분 가능한 아키텍처(Differentiable Architecture)를 구성할 수 있다.

활성화 함수(Activation Function)는 역전파의 효과를 결정하는 데 필수적인 역할을 수행한다. 활성화 함수의 도함수는 기울기 정보가 신경망을 통해 전달되는 방식에 영향을 미친다. 매우 작은 미분값을 갖는 활성화 함수는 특히 심층 아키텍처(Deep Architecture)에서 기울기 신호(Gradient Signal)를 약화시킬 수 있다. 따라서 적절한 활성화 함수를 선택하는 것은 표현 능력(Representational Capacity)뿐만 아니라 학습 과정에서 효과적인 기울기 전달을 유지하기 위해서도 중요하다.

역전파와 관련된 주요 문제 중 하나는 기울기 소실 문제(Vanishing Gradient Problem)이다. 여러 계층에 걸쳐 기울기에 작은 미분값이 반복적으로 곱해지면 기울기의 크기가 극도로 작아질 수 있다. 그 결과 초기 계층은 충분한 학습 신호(Learning Signal)를 전달받지 못하게 되며, 해당 계층의 매개변수가 매우 느리게 변화할 수 있다. 이러한 현상은 신경망이 복잡한 계층적 표현(Hierarchical Representation)을 효과적으로 학습하는 것을 방해한다.

반대 현상인 기울기 폭발 문제(Exploding Gradient Problem)는 반복적인 미분 변환으로 인해 기울기의 크기가 지나치게 커질 때 발생한다. 이러한 기울기는 불안정한 매개변수 갱신(Unstable Parameter Update), 수치적 오버플로(Numerical Overflow), 또는 학습 과정의 발산(Divergence)을 발생시킬 수 있다. 적절한 가중치 초기화(Weight Initialization), 정규화(Normalization), 잔차 연결(Residual Connection), 학습률 제어(Learning Rate Control), 기울기 클리핑(Gradient Clipping)은 실제 신경망 시스템에서 이러한 문제를 완화하는 데 도움이 된다.

역전파는 완전 연결 신경망(Fully Connected Neural Network)에만 제한되지 않는다. 합성곱 신경망(Convolutional Neural Network, CNN)은 공유 합성곱 필터(Shared Convolutional Filter)를 최적화하기 위해 역전파를 활용한다. 순환 신경망(Recurrent Neural Network, RNN)은 시간 역전파(Backpropagation Through Time, BPTT)를 통해 시간적 의존성(Temporal Dependency)으로 역전파를 확장한다. 트랜스포머 아키텍처(Transformer Architecture)는 복잡한 계산 그래프 내부의 어텐션 메커니즘(Attention Mechanism), 순방향 신경망 계층(Feedforward Layer), 임베딩(Embedding) 및 기타 미분 가능한 구성 요소를 최적화하기 위해 역전파를 사용한다.

현대 심층 학습 프레임워크(Deep Learning Framework)는 역전파와 관련된 수학적 복잡성의 상당 부분을 자동화한다. PyTorch, TensorFlow, JAX는 지원되는 계산 연산으로부터 기울기를 직접 계산하는 자동 미분(Automatic Differentiation) 메커니즘을 제공한다. 이러한 기능을 통해 개발자는 기울기 계산에 필요한 모든 수학적 표현을 수작업으로 유도하지 않고도 아키텍처 설계(Architecture Design), 목적 함수 구성(Objective Formulation), 실험(Experimentation)에 집중할 수 있다.

그럼에도 불구하고 신뢰성 높은 신경망 엔지니어링(Neural Network Engineering)을 위해서는 역전파의 기본 원리를 이해하는 것이 필수적이다. 잘못된 텐서 연산(Tensor Operation), 의도하지 않은 기울기 분리(Gradient Detachment), 부적절한 손실 함수, 잘못 구현된 사용자 정의 계층(Custom Layer)은 기울기 전달을 방해할 수 있다. 역전파를 이해하는 개발자는 이러한 문제를 보다 효과적으로 식별하고, 학습 동작(Training Behavior)을 해석하며, 수학적 구현 오류(Mathematical Implementation Error)와 최적화 문제(Optimization Difficulty)를 구분할 수 있다.

기울기 검증(Gradient Checking)은 역전파 구현을 검증하기 위한 중요한 메커니즘을 제공한다. 해석적으로 계산되거나 자동 미분을 통해 계산된 기울기를 수치적 근삿값(Numerical Approximation)과 비교함으로써 개발자는 미분 계산 과정의 오류를 식별할 수 있다. 수치 미분은 일상적인 대규모 학습(Large-scale Training)에는 적합하지 않지만, 소규모 계산 구성 요소(Computational Component)를 시험하고 새롭게 구현된 신경망 연산의 정확성을 검증하는 데 여전히 중요한 가치를 지닌다.

역전파는 상당한 계산 및 메모리 요구사항(Computational and Memory Requirement)을 발생시키기도 한다. 순전파 과정에서 생성된 중간 활성화값(Intermediate Activation)은 역방향 미분 계산에 필요하기 때문에 메모리에 유지되는 경우가 많다. 따라서 대규모 신경망과 고해상도 입력(High-resolution Input)은 상당한 가속기 메모리(Accelerator Memory)를 소비할 수 있다. 활성화 체크포인팅(Activation Checkpointing)과 같은 기술은 역전파 과정에서 선택된 중간값을 재계산(Recomputation)함으로써 메모리 사용량을 감소시킨다.

분산 심층 학습 환경(Distributed Deep Learning Environment)에서 역전파는 기울기 통신(Gradient Communication) 및 동기화(Synchronization)와 밀접하게 관련된다. 여러 가속기(Accelerator)는 학습 배치(Training Batch)의 서로 다른 부분을 독립적으로 처리한 후, 공유 모델 매개변수(Shared Model Parameter)를 갱신하기 전에 각각의 기울기를 집계할 수 있다. 이러한 과정의 효율성은 계산 처리량(Computational Throughput), 통신 대역폭(Communication Bandwidth), 동기화 오버헤드(Synchronization Overhead), 모델 구성 요소의 분산 방식에 따라 달라진다.

역전파의 실질적인 중요성은 전통적인 지도 학습의 범위를 넘어 확장된다. 자기 지도 학습(Self-supervised Learning), 생성 모델링(Generative Modeling), 심층 강화 학습(Deep Reinforcement Learning), 전이 학습(Transfer Learning), 기반 모델 학습(Foundation Model Training)은 모두 기울기 기반 최적화에 광범위하게 의존한다. 각각의 학습 목적과 데이터 구조는 서로 다르지만, 역전파는 작업 특화 목적 함수에 따라 미분 가능한 구성 요소를 최적화하기 위한 공통 메커니즘을 제공한다.

역전파가 신경망의 전역 최적해(Global Optimal Solution) 탐색이나 관측하지 않은 데이터(Unseen Data)에 대한 효과적인 일반화(Generalization)를 보장하는 것은 아니다. 역전파를 통해 계산된 기울기는 목적 함수의 국소적 특성(Local Property)을 나타내며, 성공적인 학습은 데이터 품질(Data Quality), 아키텍처 적합성(Architectural Suitability), 초기화(Initialization), 최적화 전략(Optimization Strategy), 규제화(Regularization), 평가 방법론(Evaluation Methodology)에도 의존한다. 효과적인 학습을 위해서는 이러한 요소들이 일관된 엔지니어링 작업 흐름(Engineering Workflow) 내에서 함께 작동해야 한다.

따라서 역전파에 대한 종합적인 이해는 연쇄 법칙, 계산 그래프, 역방향 탐색(Backward Traversal), 일반적인 신경망 계층의 미분값에 대한 이해에서 시작된다. 수작업 유도(Manual Derivation)와 NumPy 기반 구현(NumPy-based Implementation)은 수학적 직관(Mathematical Intuition)을 확립하며, 자동 미분과 기울기 검증은 이론적 원리를 실제 프레임워크 기반 개발(Framework-based Development)과 연결한다. 이러한 기초는 더욱 발전된 신경망 엔지니어링을 수행하기 위한 기반을 제공한다.

궁극적으로 역전파는 신경망을 정적인 수학적 구조(Static Mathematical Structure)에서 적응형 계산 시스템(Adaptive Computational System)으로 변화시키는 핵심 메커니즘이다. 학습 목적(Learning Objective)과 내부 매개변수의 민감도(Parameter Sensitivity)를 연결함으로써 신경망이 반복적인 경험을 통해 내부 표현을 개선할 수 있도록 한다. 역전파의 수학적 효율성(Mathematical Efficiency), 아키텍처 유연성(Architectural Flexibility), 현대 컴퓨팅 인프라(Computing Infrastructure)와의 호환성(Compatibility)은 역전파를 현대 심층 학습과 인공지능(Artificial Intelligence)의 핵심 기반으로 자리 잡게 한다.

## 04.01 Chain Rule for Neural Networks

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

The chain rule is a fundamental principle of differential calculus that provides the mathematical foundation for backpropagation in neural networks. Because neural networks consist of multiple interconnected mathematical operations, their outputs depend on compositions of functions rather than isolated transformations. The chain rule enables the calculation of derivatives through these compositions, establishing how changes in individual parameters influence the final learning objective.

In elementary calculus, the chain rule describes how to differentiate a composite function. If a variable y depends on an intermediate variable u, and u depends on another variable x, the derivative of y with respect to x is obtained by multiplying the derivative of y with respect to u by the derivative of u with respect to x. This relationship allows complex differentiation problems to be decomposed into simpler local derivative calculations.

A neural network can be interpreted as a nested composition of mathematical functions. Each layer receives an input, applies a transformation involving weights and biases, and typically processes the result through a nonlinear activation function. The output of one layer becomes the input of the next layer. Consequently, the final prediction represents the combined effect of numerous successive transformations distributed throughout the network architecture.

During the forward pass, information flows from the input layer toward the output layer, producing intermediate activations and final predictions. A loss function subsequently evaluates the difference between these predictions and the desired outcomes. The chain rule establishes a mathematical relationship between this final loss and the intermediate operations responsible for generating it, allowing the influence of individual parameters to be evaluated.

Consider a simple artificial neuron that calculates a weighted sum of its inputs, adds a bias, and applies an activation function. The resulting activation contributes to a prediction that is evaluated by a loss function. Calculating the derivative of the loss with respect to a weight requires combining the derivative of the loss with respect to the activation, the derivative of the activation function, and the derivative of the weighted sum with respect to that weight.

Each component of this derivative calculation represents a local sensitivity within the computational process. The derivative of the loss describes how prediction changes influence the objective, while the activation derivative describes how changes in the weighted sum affect the neuron output. The derivative of the weighted sum describes how an individual parameter influences the neuron input. Their combination determines the overall parameter sensitivity.

The chain rule becomes particularly important in multilayer neural networks because parameters in earlier layers influence the final loss indirectly through subsequent layers. A weight located near the input may affect several intermediate representations before influencing the output prediction. The chain rule systematically accounts for these dependencies, enabling gradients to be calculated even when parameters are separated from the loss by numerous computational operations.

For a multilayer perceptron, the derivative of the loss with respect to an early-layer parameter involves the successive derivatives of downstream transformations. These transformations include affine operations, activation functions, and potentially other differentiable components. By combining their local derivatives in the appropriate order, the chain rule establishes a complete mathematical connection between the early-layer parameter and the final objective function.

In practical neural networks, mathematical operations frequently involve vectors, matrices, and multidimensional tensors rather than individual scalar values. The multivariable chain rule extends scalar differentiation principles to these structures. It accounts for relationships in which multiple input variables influence multiple output variables, allowing derivatives to represent the interconnected dependencies characteristic of modern neural network architectures.

The Jacobian matrix provides a mathematical representation of derivatives for vector-valued functions. Each element of a Jacobian describes the partial derivative of a particular output component with respect to a particular input component. When multiple vector-valued transformations are composed, their derivatives can be combined through appropriately ordered Jacobian matrix multiplication, extending the chain rule to complex multidimensional computations.

Although Jacobian matrices provide a useful theoretical representation, explicitly constructing complete Jacobians is often computationally expensive. Neural network training typically involves a scalar loss function and a large number of parameters. Backpropagation exploits this structure by computing vector-Jacobian products, propagating gradient information backward without explicitly materializing every intermediate Jacobian matrix required by the full mathematical formulation.

Computational graphs provide a structured framework for applying the chain rule systematically. Nodes represent mathematical operations or intermediate values, while edges represent computational dependencies. During the forward pass, the graph evaluates operations according to these dependencies. During the backward pass, the chain rule combines local derivatives with incoming gradients to determine how each intermediate value contributes to the final loss.

When an intermediate variable influences multiple downstream operations, its total derivative must account for contributions from every relevant computational path. The multivariable chain rule requires these individual contributions to be summed. This gradient accumulation principle is particularly important in architectures containing branching structures, residual connections, shared parameters, and multiple objectives that depend on common intermediate representations.

The recursive application of the chain rule enables backpropagation to reuse previously calculated gradient information. Instead of independently deriving the complete relationship between every parameter and the loss function, the backward pass calculates intermediate gradients once and distributes them to preceding operations. This computational reuse significantly reduces redundant calculations and makes gradient evaluation practical for large-scale neural networks.

The effectiveness of gradient propagation depends strongly on the derivatives of activation functions. Sigmoid and hyperbolic tangent functions can produce very small derivatives in their saturated regions, reducing the magnitude of backward-propagated gradients. Rectified linear units provide a derivative of one for positive inputs and zero for negative inputs, allowing gradient information to pass through active neurons while blocking it through inactive neurons.

Repeated application of the chain rule also explains the vanishing and exploding gradient problems encountered in deep neural networks. When successive derivative transformations consistently reduce gradient magnitudes, gradients reaching earlier layers may become extremely small. Conversely, repeated amplification can produce excessively large gradients. In multidimensional networks, these effects depend on the properties of successive Jacobian transformations and their interactions.

Architectural and training strategies can improve the stability of derivative propagation. Appropriate weight initialization helps control the initial scale of activations and gradients, while normalization techniques can improve numerical conditioning. Residual connections introduce additional computational paths through which gradients can propagate. These techniques do not replace the chain rule but modify the computational conditions under which it operates.

The chain rule also supports neural network architectures involving shared parameters. In convolutional neural networks, the same filter weights are applied at multiple spatial locations. In recurrent neural networks, parameters are reused across successive time steps. Because a shared parameter influences the loss through multiple computational paths, its gradient must accumulate the derivative contributions associated with every relevant application of that parameter.

Modern automatic differentiation systems implement the chain rule through reusable derivative definitions associated with supported mathematical operations. Frameworks such as PyTorch, TensorFlow, and JAX construct, record, or transform computational representations and automatically propagate derivatives through them. This capability allows developers to create sophisticated neural network architectures without manually deriving complete gradient expressions for every possible combination of operations.

Automatic differentiation should be distinguished from numerical differentiation and symbolic differentiation. Numerical differentiation approximates derivatives by measuring changes in function values after small input perturbations. Symbolic differentiation manipulates mathematical expressions to produce derivative formulas. Automatic differentiation applies the chain rule directly to elementary computational operations, evaluating derivatives accurately within the limitations of floating-point arithmetic.

The practical application of the chain rule requires attention to differentiability. Certain operations, including discrete comparisons, hard thresholding, and integer-valued selection decisions, may not provide useful ordinary derivatives with respect to their inputs. Other operations, such as the rectified linear unit, are differentiable almost everywhere. Frameworks commonly adopt specified derivative conventions at nondifferentiable points to support gradient-based training.

Understanding the chain rule is essential when implementing custom neural network layers and loss functions. Developers must ensure that local derivative expressions are mathematically correct, tensor dimensions remain consistent, and gradients are accumulated appropriately across computational dependencies. Even a small error in one local derivative can propagate backward through the network, affecting numerous parameters and potentially preventing successful model convergence.

Gradient checking provides a practical method for verifying derivatives obtained through the chain rule. By comparing calculated gradients with finite-difference approximations, developers can identify discrepancies in backward computations. Such verification is especially valuable when implementing neural networks manually with NumPy, developing custom automatic differentiation operations, or investigating unexpected behavior within complex training pipelines.

The chain rule ultimately connects the mathematical structure of a neural network with its ability to learn from data. It enables local derivative information to be combined into global parameter sensitivities, supporting efficient backpropagation across interconnected layers and computational paths. A thorough understanding of this principle provides the foundation for backward-pass implementation, automatic differentiation, gradient diagnostics, and reliable neural network engineering.

연쇄 법칙(Chain Rule)은 신경망(Neural Network)에서 역전파(Backpropagation)의 수학적 기반을 제공하는 미분학(Differential Calculus)의 근본적인 원리이다. 신경망은 여러 개의 상호 연결된 수학적 연산(Mathematical Operation)으로 구성되므로, 신경망의 출력은 독립적인 변환이 아니라 함수의 합성(Composition of Functions)에 의존한다. 연쇄 법칙은 이러한 합성 함수의 미분값을 계산할 수 있도록 하며, 개별 매개변수(Parameter)의 변화가 최종 학습 목적(Learning Objective)에 어떠한 영향을 미치는지 규명한다.

기초 미적분학(Elementary Calculus)에서 연쇄 법칙은 합성 함수(Composite Function)를 미분하는 방법을 설명한다. 변수 y가 중간 변수(Intermediate Variable) u에 의존하고, u가 또 다른 변수 x에 의존한다면, x에 대한 y의 미분값은 u에 대한 y의 미분값과 x에 대한 u의 미분값을 곱하여 얻을 수 있다. 이러한 관계를 통해 복잡한 미분 문제(Differentiation Problem)를 보다 단순한 국소 미분 계산(Local Derivative Computation)으로 분해할 수 있다.

신경망은 여러 수학적 함수가 중첩된 합성 구조(Nested Composition)로 해석할 수 있다. 각 계층(Layer)은 입력을 전달받아 가중치(Weight)와 편향(Bias)을 포함하는 변환을 수행하고, 일반적으로 비선형 활성화 함수(Nonlinear Activation Function)를 통해 그 결과를 처리한다. 한 계층의 출력은 다음 계층의 입력으로 사용된다. 따라서 최종 예측값(Prediction)은 신경망 아키텍처(Neural Network Architecture) 전체에 분포된 수많은 연속적인 변환의 결합 효과를 나타낸다.

순전파(Forward Pass) 과정에서 정보는 입력층(Input Layer)에서 출력층(Output Layer)으로 전달되며, 중간 활성화값(Intermediate Activation)과 최종 예측값을 생성한다. 이후 손실 함수(Loss Function)는 이러한 예측값과 목표 결과(Desired Outcome) 사이의 차이를 평가한다. 연쇄 법칙은 최종 손실(Final Loss)과 이를 생성하는 중간 연산(Intermediate Operation) 사이의 수학적 관계를 확립하여 개별 매개변수의 영향력을 평가할 수 있도록 한다.

입력값의 가중합(Weighted Sum)을 계산하고 편향을 더한 후 활성화 함수를 적용하는 단순한 인공 뉴런(Artificial Neuron)을 고려할 수 있다. 이렇게 생성된 활성화값은 손실 함수에 의해 평가되는 예측값에 기여한다. 특정 가중치에 대한 손실의 미분값을 계산하려면 활성화값에 대한 손실의 미분값, 활성화 함수의 미분값, 그리고 해당 가중치에 대한 가중합의 미분값을 결합해야 한다.

이러한 미분 계산의 각 구성 요소는 계산 과정 내부의 국소적 민감도(Local Sensitivity)를 나타낸다. 손실의 미분값은 예측값의 변화가 목적 함수(Objective Function)에 어떠한 영향을 미치는지 설명하며, 활성화 함수의 미분값은 가중합의 변화가 뉴런 출력(Neuron Output)에 어떠한 영향을 미치는지 설명한다. 가중합의 미분값은 개별 매개변수가 뉴런 입력(Neuron Input)에 미치는 영향을 나타낸다. 이러한 미분값의 결합을 통해 전체적인 매개변수 민감도(Parameter Sensitivity)가 결정된다.

연쇄 법칙은 다층 신경망(Multilayer Neural Network)에서 특히 중요하다. 초기 계층(Early Layer)의 매개변수가 후속 계층(Subsequent Layer)을 통해 최종 손실에 간접적으로 영향을 미치기 때문이다. 입력에 가까운 위치의 가중치는 출력 예측값에 영향을 미치기 전에 여러 중간 표현(Intermediate Representation)에 영향을 줄 수 있다. 연쇄 법칙은 이러한 의존 관계(Dependency)를 체계적으로 고려함으로써 매개변수와 손실 사이에 수많은 계산 연산이 존재하는 경우에도 기울기(Gradient)를 계산할 수 있도록 한다.

다층 퍼셉트론(Multilayer Perceptron, MLP)에서 초기 계층의 매개변수에 대한 손실의 미분값은 후속 변환(Downstream Transformation)의 연속적인 미분값을 포함한다. 이러한 변환에는 아핀 연산(Affine Operation), 활성화 함수, 그리고 기타 미분 가능한 구성 요소(Differentiable Component)가 포함될 수 있다. 연쇄 법칙은 이러한 국소 미분값(Local Derivative)을 적절한 순서로 결합하여 초기 계층의 매개변수와 최종 목적 함수 사이의 완전한 수학적 연결 관계를 확립한다.

실제 신경망에서 수학적 연산은 개별 스칼라값(Scalar Value)보다는 벡터(Vector), 행렬(Matrix), 다차원 텐서(Multidimensional Tensor)를 포함하는 경우가 많다. 다변수 연쇄 법칙(Multivariable Chain Rule)은 스칼라 미분(Scalar Differentiation)의 원리를 이러한 구조로 확장한다. 여러 입력 변수가 여러 출력 변수에 영향을 미치는 관계를 고려함으로써 현대 신경망 아키텍처의 특징인 상호 연결된 의존 관계를 미분값으로 표현할 수 있도록 한다.

야코비안 행렬(Jacobian Matrix)은 벡터값 함수(Vector-valued Function)의 미분값을 수학적으로 표현하는 방법을 제공한다. 야코비안 행렬의 각 원소(Element)는 특정 입력 성분(Input Component)에 대한 특정 출력 성분(Output Component)의 편미분(Partial Derivative)을 나타낸다. 여러 벡터값 변환(Vector-valued Transformation)이 합성되는 경우, 각각의 미분값은 적절한 순서의 야코비안 행렬 곱셈(Jacobian Matrix Multiplication)을 통해 결합될 수 있으며, 이를 통해 연쇄 법칙을 복잡한 다차원 계산(Multidimensional Computation)으로 확장할 수 있다.

야코비안 행렬은 유용한 이론적 표현(Theoretical Representation)을 제공하지만, 전체 야코비안 행렬을 명시적으로 구성하는 것은 계산 비용이 매우 높은 경우가 많다. 신경망 학습(Neural Network Training)은 일반적으로 스칼라 손실 함수(Scalar Loss Function)와 대규모 매개변수를 포함한다. 역전파는 이러한 구조를 활용하여 벡터-야코비안 곱(Vector-Jacobian Product, VJP)을 계산하고, 전체 수학적 표현에 필요한 모든 중간 야코비안 행렬을 명시적으로 생성하지 않고도 기울기 정보를 역방향으로 전달한다.

계산 그래프(Computational Graph)는 연쇄 법칙을 체계적으로 적용하기 위한 구조화된 프레임워크(Structured Framework)를 제공한다. 노드(Node)는 수학적 연산 또는 중간값을 나타내며, 간선(Edge)은 계산 의존성(Computational Dependency)을 표현한다. 순전파 과정에서 계산 그래프는 이러한 의존 관계에 따라 연산을 수행한다. 역전파 과정에서는 연쇄 법칙을 통해 국소 미분값과 전달받은 기울기(Incoming Gradient)를 결합하여 각각의 중간값이 최종 손실에 어떠한 영향을 미치는지 결정한다.

하나의 중간 변수가 여러 후속 연산(Downstream Operation)에 영향을 미치는 경우, 해당 변수의 전체 미분값은 관련된 모든 계산 경로(Computational Path)의 기여도를 고려해야 한다. 다변수 연쇄 법칙은 이러한 개별 기여도를 합산하도록 요구한다. 이러한 기울기 누적 원리(Gradient Accumulation Principle)는 분기 구조(Branching Structure), 잔차 연결(Residual Connection), 공유 매개변수(Shared Parameter), 그리고 공통의 중간 표현에 의존하는 다중 목적 함수(Multiple Objective)를 포함하는 아키텍처에서 특히 중요하다.

연쇄 법칙의 재귀적 적용(Recursive Application)은 역전파가 이전에 계산된 기울기 정보를 재사용할 수 있도록 한다. 모든 매개변수와 손실 함수 사이의 전체 관계를 독립적으로 유도하는 대신, 역전파 과정에서는 중간 기울기(Intermediate Gradient)를 한 번 계산하고 이를 이전 연산으로 전달한다. 이러한 계산 재사용(Computational Reuse)은 중복 계산(Redundant Computation)을 크게 감소시키며, 대규모 신경망(Large-scale Neural Network)에서도 기울기 계산을 실용적으로 수행할 수 있도록 한다.

기울기 전달(Gradient Propagation)의 효과는 활성화 함수의 미분값에 크게 의존한다. 시그모이드 함수(Sigmoid Function)와 쌍곡 탄젠트 함수(Hyperbolic Tangent Function, Tanh)는 포화 영역(Saturated Region)에서 매우 작은 미분값을 생성할 수 있으며, 이로 인해 역방향으로 전달되는 기울기의 크기가 감소한다. 정류 선형 유닛(Rectified Linear Unit, ReLU)은 양의 입력에 대해 1의 미분값을 제공하고 음의 입력에 대해 0의 미분값을 제공함으로써 활성 뉴런(Active Neuron)을 통해 기울기 정보가 전달되도록 하는 동시에 비활성 뉴런(Inactive Neuron)에서는 이를 차단한다.

연쇄 법칙의 반복적인 적용은 심층 신경망(Deep Neural Network)에서 발생하는 기울기 소실 문제(Vanishing Gradient Problem)와 기울기 폭발 문제(Exploding Gradient Problem)를 설명하기도 한다. 연속적인 미분 변환(Derivative Transformation)이 지속적으로 기울기의 크기를 감소시키면 초기 계층에 도달하는 기울기가 극도로 작아질 수 있다. 반대로 반복적인 증폭(Amplification)은 지나치게 큰 기울기를 생성할 수 있다. 다차원 신경망에서는 이러한 효과가 연속적인 야코비안 변환(Jacobian Transformation)의 특성과 상호작용에 따라 결정된다.

아키텍처 및 학습 전략(Architectural and Training Strategy)은 미분값 전달(Derivative Propagation)의 안정성을 향상시킬 수 있다. 적절한 가중치 초기화(Weight Initialization)는 활성화값과 기울기의 초기 크기를 제어하는 데 도움이 되며, 정규화 기법(Normalization Technique)은 수치적 조건(Numerical Conditioning)을 개선할 수 있다. 잔차 연결은 기울기가 전달될 수 있는 추가적인 계산 경로를 제공한다. 이러한 기술은 연쇄 법칙을 대체하는 것이 아니라 연쇄 법칙이 적용되는 계산 조건(Computational Condition)을 개선한다.

연쇄 법칙은 공유 매개변수를 포함하는 신경망 아키텍처도 지원한다. 합성곱 신경망(Convolutional Neural Network, CNN)에서는 동일한 필터 가중치(Filter Weight)가 여러 공간적 위치(Spatial Location)에 적용된다. 순환 신경망(Recurrent Neural Network, RNN)에서는 매개변수가 연속적인 시간 단계(Time Step)에 걸쳐 재사용된다. 공유 매개변수는 여러 계산 경로를 통해 손실에 영향을 미치므로, 해당 매개변수의 기울기는 그 매개변수가 사용되는 모든 관련 연산의 미분 기여도(Derivative Contribution)를 누적해야 한다.

현대 자동 미분 시스템(Automatic Differentiation System)은 지원되는 수학적 연산과 관련된 재사용 가능한 미분 정의(Derivative Definition)를 통해 연쇄 법칙을 구현한다. PyTorch, TensorFlow, JAX와 같은 프레임워크(Framework)는 계산 표현(Computational Representation)을 구성하거나 기록 또는 변환하고, 이를 통해 미분값을 자동으로 전달한다. 이러한 기능은 개발자가 가능한 모든 연산 조합에 대한 완전한 기울기 표현(Gradient Expression)을 수작업으로 유도하지 않고도 복잡한 신경망 아키텍처를 개발할 수 있도록 한다.

자동 미분(Automatic Differentiation)은 수치 미분(Numerical Differentiation) 및 기호 미분(Symbolic Differentiation)과 구분되어야 한다. 수치 미분은 입력값에 작은 변화(Perturbation)를 적용한 후 함수값의 변화를 측정하여 미분값을 근사한다. 기호 미분은 수학적 표현(Mathematical Expression)을 조작하여 미분 공식을 생성한다. 자동 미분은 기본적인 계산 연산(Elementary Computational Operation)에 연쇄 법칙을 직접 적용하여 부동소수점 연산(Floating-point Arithmetic)의 한계 내에서 정확하게 미분값을 계산한다.

연쇄 법칙을 실제로 적용하려면 미분 가능성(Differentiability)에 주의를 기울여야 한다. 이산 비교(Discrete Comparison), 경성 임계값 처리(Hard Thresholding), 정수값 선택 결정(Integer-valued Selection Decision)과 같은 특정 연산은 입력값에 대해 유용한 일반적인 미분값을 제공하지 못할 수 있다. 정류 선형 유닛과 같은 다른 연산은 거의 모든 지점에서 미분 가능하다(Differentiable Almost Everywhere). 프레임워크는 일반적으로 기울기 기반 학습(Gradient-based Training)을 지원하기 위해 미분 불가능 지점(Nondifferentiable Point)에 대해 정해진 미분값 처리 규칙(Derivative Convention)을 적용한다.

사용자 정의 신경망 계층(Custom Neural Network Layer)과 손실 함수를 구현할 때 연쇄 법칙을 이해하는 것은 필수적이다. 개발자는 국소 미분 표현(Local Derivative Expression)이 수학적으로 정확하고, 텐서 차원(Tensor Dimension)이 일관성을 유지하며, 계산 의존 관계 전반에서 기울기가 적절하게 누적되는지 확인해야 한다. 하나의 국소 미분값에서 발생한 작은 오류도 신경망을 통해 역방향으로 전파되어 수많은 매개변수에 영향을 미칠 수 있으며, 잠재적으로 모델의 성공적인 수렴(Model Convergence)을 방해할 수 있다.

기울기 검증(Gradient Checking)은 연쇄 법칙을 통해 얻어진 미분값을 검증하기 위한 실용적인 방법을 제공한다. 계산된 기울기와 유한 차분 근사(Finite-difference Approximation)를 비교함으로써 개발자는 역방향 계산(Backward Computation)에서 발생하는 불일치(Discrepancy)를 식별할 수 있다. 이러한 검증은 NumPy를 사용하여 신경망을 직접 구현하거나, 사용자 정의 자동 미분 연산(Custom Automatic Differentiation Operation)을 개발하거나, 복잡한 학습 파이프라인(Training Pipeline)에서 예상하지 못한 동작을 조사할 때 특히 유용하다.

궁극적으로 연쇄 법칙은 신경망의 수학적 구조(Mathematical Structure)와 데이터로부터 학습할 수 있는 능력을 연결한다. 연쇄 법칙은 국소 미분 정보를 전체 목적 함수에 대한 매개변수 민감도(Global Parameter Sensitivity)로 결합할 수 있도록 하며, 상호 연결된 계층과 계산 경로 전반에서 효율적인 역전파를 지원한다. 이러한 원리에 대한 철저한 이해는 역전파 구현(Backward-pass Implementation), 자동 미분, 기울기 진단(Gradient Diagnostics), 그리고 신뢰성 높은 신경망 엔지니어링(Reliable Neural Network Engineering)을 위한 핵심 기반을 제공한다.

## 04.02 Computation Graph Backward Pass

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

A computational graph is a structured representation of the mathematical operations and dependencies involved in a neural network. It provides a systematic framework for organizing both forward computations and backward gradient calculations. During the forward pass, the graph transforms input data into predictions and evaluates a loss function. During the backward pass, it propagates derivative information in reverse dependency order to determine how individual variables influence the final loss.

The computational graph decomposes a complex mathematical expression into a collection of elementary operations. Each operation receives one or more input values, performs a mathematical transformation, and produces an output value. These outputs may become inputs to subsequent operations, establishing dependencies throughout the graph. This decomposition makes complex neural network computations easier to evaluate, differentiate, analyze, and implement within modern deep learning systems.

Nodes within a computational graph represent variables, intermediate values, or mathematical operations, depending on the representation convention. Directed edges describe the relationships between computational components and indicate how information flows through the network. Trainable parameters, input tensors, activation functions, and loss calculations can all be represented within this unified structure, allowing their mathematical dependencies to be explicitly identified.

A typical feedforward neural network can be represented as a directed acyclic graph. Information travels through successive computational operations without forming cyclic dependencies within a single forward evaluation. Even recurrent neural networks can be represented using acyclic computational graphs when their operations are unfolded across a finite sequence of time steps. This property enables operations to be evaluated in a valid dependency order.

During the forward pass, computational operations are evaluated according to their dependencies. Input values and trainable parameters are combined through matrix multiplication, addition, activation functions, and other mathematical transformations. Intermediate results are generated and passed to subsequent operations until the final prediction and loss value are obtained. Selected intermediate values are retained because they may be required during backward differentiation.

The backward pass begins after the forward computation has produced a scalar loss function. The derivative of the loss with respect to itself is initialized to one, establishing the starting point for gradient propagation. The computational graph is then traversed in reverse dependency order, allowing each operation to receive gradient information from downstream computations and determine its contribution to the gradients of preceding variables.

The mathematical foundation of this process is the chain rule of differentiation. Each computational operation possesses a local derivative that describes how its output changes in response to changes in its inputs. During the backward pass, incoming gradient information is combined with these local derivatives. This procedure transforms the gradient associated with an operation\'s output into gradient contributions associated with its input variables.

Consider a simple computational graph in which two variables are multiplied and the resulting value is passed through an activation function before contributing to a loss. The backward pass first evaluates the sensitivity of the loss to the activation output. It then propagates this sensitivity through the activation derivative and the multiplication operation, ultimately calculating the derivative of the loss with respect to each original variable.

Different mathematical operations require different local backward rules. An addition operation distributes its incoming gradient to both inputs, subject to any necessary shape adjustments. A multiplication operation scales the incoming gradient by the value of the opposite input. An activation function modifies the incoming gradient according to its derivative. These elementary rules form the building blocks of more complex neural network differentiation.

Matrix multiplication introduces additional considerations because its inputs and outputs contain multiple interconnected numerical components. During backward propagation, gradients are calculated using appropriately ordered matrix multiplications and transpositions. The resulting gradient tensors must match the dimensions of their corresponding input tensors or trainable parameters. Correct dimensional relationships are essential for ensuring mathematical consistency throughout the backward computation.

When an intermediate variable contributes to multiple downstream operations, its gradient cannot be determined from only one computational path. Instead, the backward pass must accumulate derivative contributions from every relevant path. This gradient accumulation mechanism follows directly from the multivariable chain rule and ensures that the total gradient accurately reflects all dependencies between the intermediate variable and the final objective.

Branching computational graphs are common in modern neural network architectures. Residual networks, attention mechanisms, multi-task learning systems, and feature fusion modules frequently contain operations whose outputs are reused by multiple subsequent components. During the backward pass, gradient contributions from these branches must be combined before propagation continues toward earlier operations, preserving the mathematical integrity of the overall differentiation process.

Shared parameters introduce a related form of gradient accumulation. A single weight tensor may participate in multiple operations within the same computational graph. Convolutional filters are reused across spatial locations, while recurrent network parameters are reused across time steps. The backward pass calculates the contribution from each use and accumulates these contributions into the total gradient associated with the shared parameter.

Reverse-mode automatic differentiation provides the computational strategy underlying most neural network backward passes. Rather than independently calculating the derivative of every output with respect to every input, it propagates sensitivities backward from the selected objective. For a scalar loss and a large number of parameters, this approach efficiently calculates the complete parameter gradient without explicitly constructing large intermediate Jacobian matrices.

The efficiency of the backward pass results partly from the reuse of intermediate computations. Once the gradient associated with a particular variable has been calculated, it can be used to evaluate the gradients of all preceding variables on which it depends. This reuse avoids redundant derivative evaluations and enables the computational cost of gradient calculation to remain generally comparable to a small multiple of the forward-pass cost.

Memory management is an important consideration in computational graph execution. Many backward operations require access to intermediate values generated during the forward pass. Activation derivatives, multiplication gradients, and normalization gradients may depend on these stored values. Consequently, training generally requires more memory than inference, particularly when processing large batches, high-dimensional inputs, or deep neural network architectures.

Activation checkpointing provides a mechanism for reducing the memory requirements of backward computation. Instead of retaining every intermediate activation, selected values are stored while others are discarded. During the backward pass, missing intermediate values are recomputed from available checkpoints. This strategy exchanges additional computational effort for reduced memory consumption, enabling larger neural networks or training batches to operate within limited accelerator memory.

Computational graphs can be represented and executed using different approaches. Dynamic computational graphs are constructed or recorded as operations execute, providing flexibility for input-dependent control flow. Static or traced computational representations describe operations before their compiled execution. Modern frameworks frequently combine these approaches to balance programming flexibility, automatic differentiation, graph optimization, and computational performance.

In PyTorch, automatic differentiation records supported operations involving tensors that require gradients and constructs the corresponding backward dependencies. TensorFlow provides gradient recording through mechanisms such as GradientTape, while JAX applies differentiation transformations to functions. Although their programming interfaces and execution strategies differ, these frameworks fundamentally rely on the chain rule to propagate derivative information through computational dependencies.

The backward pass must distinguish between trainable parameters, intermediate tensors, and variables that do not require gradients. Some tensors may participate in forward computation without requiring their own gradients to be retained. Gradient tracking can also be deliberately disabled or interrupted to control differentiation boundaries. These capabilities are useful for transfer learning, frozen feature extractors, inference, and specialized optimization workflows.

Gradient accumulation across separate backward executions must also be distinguished from accumulation across branches within a single computational graph. Certain frameworks accumulate newly calculated gradients into existing parameter gradient buffers. This behavior enables effective training with multiple smaller batches but requires careful management. If gradients are unintentionally retained between optimization steps, parameter updates may incorporate incorrect or outdated gradient information.

Numerical stability remains a critical concern during backward computation. Repeated multiplication by small derivatives can produce vanishing gradients, while excessive amplification can generate exploding gradients. Limited numerical precision may additionally cause underflow, overflow, or invalid numerical values. Appropriate initialization, normalization, gradient clipping, and mixed-precision training techniques help maintain stable gradient propagation under practical computational constraints.

Debugging the backward pass requires examining both computational dependencies and numerical behavior. Unexpectedly missing gradients may indicate detached tensors, disabled gradient tracking, or nondifferentiable operations. Incorrect gradient shapes can reveal broadcasting or tensor transformation errors. Extremely large or small gradient magnitudes may indicate unstable mathematical operations, unsuitable activation functions, or poorly conditioned network architectures.

Gradient checking provides a systematic method for validating backward computations. Analytical or automatically calculated gradients can be compared with numerical approximations obtained by perturbing individual input values or parameters. Such comparisons are particularly valuable when implementing custom computational operations or developing neural networks from scratch. Verification on small computational graphs helps establish correctness before scaling to more complex architectures.

The backward pass calculates gradients but does not independently determine how trainable parameters should be updated. Once gradient computation is complete, an optimization algorithm uses the resulting parameter gradients to perform updates according to its learning rate and internal rules. Maintaining this distinction between gradient calculation and parameter optimization is essential for understanding the complete neural network training workflow.

Ultimately, the computational graph backward pass transforms a complex neural network into a systematically differentiable computational system. By organizing mathematical dependencies, applying local derivative rules, accumulating contributions across computational paths, and reusing intermediate results, it enables efficient gradient calculation. Understanding this process provides the foundation for implementing backpropagation manually, developing custom layers, utilizing automatic differentiation, and engineering reliable deep learning systems.

계산 그래프(Computational Graph)는 신경망(Neural Network)에 포함된 수학적 연산(Mathematical Operation)과 의존 관계(Dependency)를 구조적으로 표현하는 방법이다. 계산 그래프는 순방향 계산(Forward Computation)과 역방향 기울기 계산(Backward Gradient Computation)을 체계적으로 구성하기 위한 프레임워크(Framework)를 제공한다. 순전파(Forward Pass) 과정에서 계산 그래프는 입력 데이터를 예측값으로 변환하고 손실 함수(Loss Function)를 평가한다. 역전파(Backward Pass) 과정에서는 미분 정보를 의존 관계의 역순으로 전달하여 개별 변수가 최종 손실에 어떠한 영향을 미치는지 결정한다.

계산 그래프는 복잡한 수학적 표현(Mathematical Expression)을 기본 연산(Elementary Operation)의 집합으로 분해한다. 각각의 연산은 하나 이상의 입력값을 전달받아 수학적 변환(Mathematical Transformation)을 수행하고 출력값을 생성한다. 이러한 출력값은 후속 연산(Subsequent Operation)의 입력으로 사용될 수 있으며, 이를 통해 계산 그래프 전체에 의존 관계가 형성된다. 이러한 분해 방식은 현대 심층 학습 시스템(Deep Learning System)에서 복잡한 신경망 계산을 보다 쉽게 평가하고, 미분하고, 분석하고, 구현할 수 있도록 한다.

계산 그래프 내부의 노드(Node)는 표현 방식(Representation Convention)에 따라 변수(Variable), 중간값(Intermediate Value), 또는 수학적 연산을 나타낸다. 방향성 간선(Directed Edge)은 계산 구성 요소 사이의 관계를 설명하고 정보가 신경망을 통해 전달되는 방향을 나타낸다. 학습 가능 매개변수(Trainable Parameter), 입력 텐서(Input Tensor), 활성화 함수(Activation Function), 손실 계산(Loss Computation)은 모두 이러한 통합 구조(Unified Structure) 내에서 표현될 수 있으며, 각각의 수학적 의존 관계를 명시적으로 식별할 수 있도록 한다.

일반적인 순방향 신경망(Feedforward Neural Network)은 방향성 비순환 그래프(Directed Acyclic Graph, DAG)로 표현할 수 있다. 정보는 한 번의 순전파 평가 과정에서 순환 의존성(Cyclic Dependency)을 형성하지 않고 연속적인 계산 연산을 통과한다. 순환 신경망(Recurrent Neural Network, RNN)도 유한한 시간 단계(Time Step)에 걸쳐 연산을 펼치는 방식(Unfolding)을 적용하면 비순환 계산 그래프로 표현할 수 있다. 이러한 특성은 연산이 유효한 의존 관계 순서(Dependency Order)에 따라 평가될 수 있도록 한다.

순전파 과정에서 계산 연산은 각각의 의존 관계에 따라 평가된다. 입력값과 학습 가능 매개변수는 행렬 곱셈(Matrix Multiplication), 덧셈(Addition), 활성화 함수, 그리고 기타 수학적 변환을 통해 결합된다. 중간 결과(Intermediate Result)는 생성된 후 후속 연산으로 전달되며, 이러한 과정은 최종 예측값(Final Prediction)과 손실값(Loss Value)이 얻어질 때까지 지속된다. 선택된 중간값은 역방향 미분(Backward Differentiation) 과정에서 필요할 수 있으므로 메모리에 유지된다.

역전파 과정은 순방향 계산을 통해 스칼라 손실 함수(Scalar Loss Function)의 값이 생성된 이후에 시작된다. 손실 자체에 대한 손실의 미분값은 1로 초기화되며, 이는 기울기 전달(Gradient Propagation)의 시작점을 확립한다. 이후 계산 그래프는 의존 관계의 역순(Reverse Dependency Order)으로 탐색된다. 이를 통해 각 연산은 후속 계산(Downstream Computation)으로부터 기울기 정보를 전달받고, 이전 변수의 기울기에 대한 자신의 기여도를 결정할 수 있다.

이러한 과정의 수학적 기반은 미분의 연쇄 법칙(Chain Rule of Differentiation)이다. 각각의 계산 연산은 입력값의 변화에 따라 출력값이 어떻게 변화하는지를 설명하는 국소 미분값(Local Derivative)을 갖는다. 역전파 과정에서 전달받은 기울기 정보(Incoming Gradient Information)는 이러한 국소 미분값과 결합된다. 이러한 절차는 특정 연산의 출력값과 관련된 기울기를 해당 연산의 입력 변수(Input Variable)에 대한 기울기 기여도(Gradient Contribution)로 변환한다.

두 변수를 곱한 후 그 결과를 활성화 함수에 전달하고, 최종적으로 손실에 기여하도록 구성된 단순한 계산 그래프를 고려할 수 있다. 역전파는 먼저 활성화 출력값(Activation Output)에 대한 손실의 민감도(Sensitivity)를 평가한다. 이후 이러한 민감도를 활성화 함수의 미분값(Activation Derivative)과 곱셈 연산(Multiplication Operation)을 통해 역방향으로 전달하여 궁극적으로 각각의 원래 변수에 대한 손실의 미분값을 계산한다.

서로 다른 수학적 연산에는 서로 다른 국소 역전파 규칙(Local Backward Rule)이 필요하다. 덧셈 연산(Addition Operation)은 필요한 형태 조정(Shape Adjustment)을 적용하면서 전달받은 기울기를 두 입력으로 분배한다. 곱셈 연산은 반대편 입력값을 곱하여 전달받은 기울기의 크기를 조정한다. 활성화 함수는 자신의 미분값에 따라 전달받은 기울기를 수정한다. 이러한 기본 규칙(Elementary Rule)은 더욱 복잡한 신경망 미분(Neural Network Differentiation)을 구성하는 기본 요소(Building Block)가 된다.

행렬 곱셈은 입력과 출력이 상호 연결된 여러 수치적 구성 요소(Numerical Component)를 포함하기 때문에 추가적인 고려사항을 발생시킨다. 역방향 전달 과정에서 기울기는 적절한 순서의 행렬 곱셈과 전치 연산(Transpose Operation)을 통해 계산된다. 이렇게 생성된 기울기 텐서(Gradient Tensor)는 대응하는 입력 텐서 또는 학습 가능 매개변수의 차원(Dimension)과 일치해야 한다. 정확한 차원 관계(Dimensional Relationship)는 역방향 계산 전체의 수학적 일관성(Mathematical Consistency)을 보장하는 데 필수적이다.

하나의 중간 변수(Intermediate Variable)가 여러 후속 연산에 기여하는 경우, 해당 변수의 기울기는 단일 계산 경로(Computational Path)만으로 결정될 수 없다. 대신 역전파 과정에서는 관련된 모든 경로의 미분 기여도(Derivative Contribution)를 누적해야 한다. 이러한 기울기 누적 메커니즘(Gradient Accumulation Mechanism)은 다변수 연쇄 법칙(Multivariable Chain Rule)으로부터 직접 도출되며, 전체 기울기가 중간 변수와 최종 목적 함수(Final Objective Function) 사이의 모든 의존 관계를 정확하게 반영하도록 한다.

분기형 계산 그래프(Branching Computational Graph)는 현대 신경망 아키텍처(Neural Network Architecture)에서 일반적으로 사용된다. 잔차 신경망(Residual Network), 어텐션 메커니즘(Attention Mechanism), 다중 작업 학습 시스템(Multi-task Learning System), 특징 융합 모듈(Feature Fusion Module)은 하나의 연산 출력이 여러 후속 구성 요소에서 재사용되는 구조를 빈번하게 포함한다. 역전파 과정에서는 이전 연산으로 기울기 전달을 계속하기 전에 이러한 분기 경로의 기울기 기여도를 결합해야 하며, 이를 통해 전체 미분 과정의 수학적 무결성(Mathematical Integrity)을 유지한다.

공유 매개변수(Shared Parameter)는 이와 관련된 또 다른 형태의 기울기 누적을 발생시킨다. 하나의 가중치 텐서(Weight Tensor)는 동일한 계산 그래프 내부의 여러 연산에 참여할 수 있다. 합성곱 필터(Convolutional Filter)는 여러 공간적 위치(Spatial Location)에서 재사용되며, 순환 신경망의 매개변수는 여러 시간 단계에 걸쳐 재사용된다. 역전파는 각각의 사용에서 발생하는 기여도를 계산하고 이를 공유 매개변수와 관련된 전체 기울기(Total Gradient)에 누적한다.

역방향 자동 미분(Reverse-mode Automatic Differentiation)은 대부분의 신경망 역전파 과정의 기반이 되는 계산 전략(Computational Strategy)을 제공한다. 모든 입력에 대한 모든 출력의 미분값을 독립적으로 계산하는 대신, 선택된 목적 함수로부터 민감도 정보를 역방향으로 전달한다. 스칼라 손실과 대규모 매개변수를 포함하는 경우 이러한 접근 방식은 대규모 중간 야코비안 행렬(Intermediate Jacobian Matrix)을 명시적으로 구성하지 않고도 전체 매개변수 기울기(Parameter Gradient)를 효율적으로 계산할 수 있도록 한다.

역전파의 효율성은 부분적으로 중간 계산(Intermediate Computation)의 재사용에서 비롯된다. 특정 변수와 관련된 기울기가 한 번 계산되면, 해당 변수가 의존하는 모든 이전 변수의 기울기를 평가하는 데 이를 활용할 수 있다. 이러한 재사용(Reuse)은 중복 미분 계산(Redundant Derivative Evaluation)을 방지하며, 기울기 계산의 전체 계산 비용(Computational Cost)을 일반적으로 순전파 계산 비용의 몇 배 정도에 해당하는 수준으로 유지할 수 있도록 한다.

메모리 관리(Memory Management)는 계산 그래프 실행(Computational Graph Execution)에서 중요한 고려사항이다. 많은 역전파 연산은 순전파 과정에서 생성된 중간값에 접근해야 한다. 활성화 함수의 미분값, 곱셈 기울기(Multiplication Gradient), 정규화 기울기(Normalization Gradient)는 이러한 저장된 값에 의존할 수 있다. 따라서 학습(Training)은 일반적으로 추론(Inference)보다 더 많은 메모리를 요구하며, 특히 대규모 배치(Large Batch), 고차원 입력(High-dimensional Input), 또는 심층 신경망 아키텍처(Deep Neural Network Architecture)를 처리할 때 이러한 특성이 두드러진다.

활성화 체크포인팅(Activation Checkpointing)은 역방향 계산의 메모리 요구사항(Memory Requirement)을 감소시키기 위한 메커니즘을 제공한다. 모든 중간 활성화값을 유지하는 대신 선택된 값만 저장하고 나머지 값은 제거한다. 역전파 과정에서 필요한 중간값이 존재하지 않는 경우, 사용 가능한 체크포인트(Checkpoint)로부터 해당 값을 재계산(Recomputation)한다. 이러한 전략은 추가적인 계산 비용을 감수하는 대신 메모리 사용량(Memory Consumption)을 감소시켜 제한된 가속기 메모리(Accelerator Memory) 내에서 더 큰 신경망이나 학습 배치를 처리할 수 있도록 한다.

계산 그래프는 서로 다른 접근 방식을 사용하여 표현하고 실행할 수 있다. 동적 계산 그래프(Dynamic Computational Graph)는 연산이 실행되는 동안 구성되거나 기록되며, 입력 의존적 제어 흐름(Input-dependent Control Flow)에 대한 유연성을 제공한다. 정적 또는 추적 기반 계산 표현(Static or Traced Computational Representation)은 컴파일된 실행(Compiled Execution) 이전에 연산을 기술한다. 현대 프레임워크는 프로그래밍 유연성(Programming Flexibility), 자동 미분(Automatic Differentiation), 그래프 최적화(Graph Optimization), 계산 성능(Computational Performance) 사이의 균형을 확보하기 위해 이러한 접근 방식을 결합하는 경우가 많다.

PyTorch에서 자동 미분은 기울기 계산이 필요한 텐서와 관련된 지원 연산을 기록하고 이에 대응하는 역방향 의존 관계(Backward Dependency)를 구성한다. TensorFlow는 GradientTape와 같은 메커니즘을 통해 기울기 기록(Gradient Recording) 기능을 제공하며, JAX는 함수에 미분 변환(Differentiation Transformation)을 적용한다. 이러한 프레임워크의 프로그래밍 인터페이스(Programming Interface)와 실행 전략(Execution Strategy)은 서로 다르지만, 근본적으로 모두 연쇄 법칙에 의존하여 계산 의존 관계를 통해 미분 정보를 전달한다.

역전파 과정에서는 학습 가능 매개변수, 중간 텐서(Intermediate Tensor), 그리고 기울기 계산이 필요하지 않은 변수(Non-gradient Variable)를 구분해야 한다. 일부 텐서는 순방향 계산에 참여하더라도 자체 기울기를 별도로 유지할 필요가 없을 수 있다. 또한 미분 경계(Differentiation Boundary)를 제어하기 위해 기울기 추적(Gradient Tracking)을 의도적으로 비활성화하거나 중단할 수 있다. 이러한 기능은 전이 학습(Transfer Learning), 동결된 특징 추출기(Frozen Feature Extractor), 추론, 그리고 특수한 최적화 작업 흐름(Specialized Optimization Workflow)에서 유용하다.

서로 다른 역전파 실행(Backward Execution) 사이에서 발생하는 기울기 누적은 단일 계산 그래프 내부의 분기 경로에서 발생하는 기울기 누적과 구분되어야 한다. 일부 프레임워크는 새롭게 계산된 기울기를 기존 매개변수 기울기 버퍼(Parameter Gradient Buffer)에 누적한다. 이러한 동작은 여러 개의 작은 배치를 활용한 효과적인 학습을 가능하게 하지만 신중한 관리가 필요하다. 최적화 단계(Optimization Step) 사이에서 기울기가 의도하지 않게 유지되면 매개변수 갱신(Parameter Update)에 잘못되거나 오래된 기울기 정보가 포함될 수 있다.

수치적 안정성(Numerical Stability)은 역방향 계산에서 여전히 중요한 고려사항이다. 작은 미분값을 반복적으로 곱하면 기울기 소실(Vanishing Gradient)이 발생할 수 있으며, 지나친 증폭(Amplification)은 기울기 폭발(Exploding Gradient)을 발생시킬 수 있다. 제한된 수치 정밀도(Numerical Precision)는 추가적으로 언더플로(Underflow), 오버플로(Overflow), 또는 유효하지 않은 수치값(Invalid Numerical Value)을 발생시킬 수 있다. 적절한 초기화(Initialization), 정규화(Normalization), 기울기 클리핑(Gradient Clipping), 혼합 정밀도 학습(Mixed-precision Training) 기술은 실제 계산 제약 조건에서 안정적인 기울기 전달을 유지하는 데 도움이 된다.

역전파 디버깅(Backward Pass Debugging)은 계산 의존 관계와 수치적 동작(Numerical Behavior)을 모두 조사해야 한다. 예상과 달리 기울기가 존재하지 않는 경우 분리된 텐서(Detached Tensor), 비활성화된 기울기 추적(Disabled Gradient Tracking), 또는 미분 불가능 연산(Non-differentiable Operation)이 원인일 수 있다. 잘못된 기울기 형태(Gradient Shape)는 브로드캐스팅(Broadcasting) 또는 텐서 변환(Tensor Transformation)의 오류를 나타낼 수 있다. 지나치게 크거나 작은 기울기의 크기는 불안정한 수학적 연산, 부적절한 활성화 함수, 또는 수치적 조건이 좋지 않은 신경망 아키텍처(Poorly Conditioned Network Architecture)를 나타낼 수 있다.

기울기 검증(Gradient Checking)은 역방향 계산의 정확성을 검증하기 위한 체계적인 방법을 제공한다. 해석적으로 계산되거나 자동으로 계산된 기울기는 개별 입력값 또는 매개변수에 작은 변화(Perturbation)를 적용하여 얻어진 수치적 근삿값(Numerical Approximation)과 비교할 수 있다. 이러한 비교는 사용자 정의 계산 연산(Custom Computational Operation)을 구현하거나 신경망을 처음부터 개발(Neural Network Development from Scratch)할 때 특히 유용하다. 소규모 계산 그래프에 대한 검증은 더욱 복잡한 아키텍처로 확장하기 전에 구현의 정확성(Correctness)을 확립하는 데 도움이 된다.

역전파는 기울기를 계산하지만 학습 가능 매개변수를 어떻게 갱신해야 하는지를 독립적으로 결정하지는 않는다. 기울기 계산이 완료되면 최적화 알고리즘(Optimization Algorithm)은 계산된 매개변수 기울기를 활용하여 학습률(Learning Rate)과 내부 갱신 규칙(Internal Update Rule)에 따라 매개변수를 갱신한다. 기울기 계산(Gradient Computation)과 매개변수 최적화(Parameter Optimization) 사이의 이러한 구분을 명확하게 유지하는 것은 전체 신경망 학습 작업 흐름(Neural Network Training Workflow)을 이해하는 데 필수적이다.

궁극적으로 계산 그래프의 역전파 과정은 복잡한 신경망을 체계적으로 미분 가능한 계산 시스템(Differentiable Computational System)으로 변환한다. 수학적 의존 관계를 구성하고, 국소 미분 규칙(Local Derivative Rule)을 적용하며, 계산 경로 전반의 기여도를 누적하고, 중간 결과를 재사용함으로써 효율적인 기울기 계산을 가능하게 한다. 이러한 과정에 대한 이해는 역전파의 수동 구현(Manual Backpropagation Implementation), 사용자 정의 계층(Custom Layer) 개발, 자동 미분 활용, 그리고 신뢰성 높은 심층 학습 시스템 엔지니어링(Reliable Deep Learning System Engineering)을 위한 핵심 기반을 제공한다.

## 04.03 Derivatives of Common Layers

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

Understanding the derivatives of common neural network layers is essential for explaining how backpropagation operates within practical deep learning architectures. Each layer performs a mathematical transformation during the forward pass and must provide a corresponding derivative calculation during the backward pass. These local derivatives determine how incoming gradient information is transformed into gradients associated with input values, trainable weights, and biases.

A neural network layer can generally be represented as a mathematical function that maps input tensors and optional trainable parameters to output tensors. During backward propagation, the layer receives the gradient of the loss with respect to its output. By applying the chain rule, it calculates the gradient of the loss with respect to its inputs and parameters, allowing derivative information to propagate systematically through the computational graph.

The fully connected layer, also known as a dense layer or linear layer, is one of the most fundamental components of neural networks. It performs an affine transformation by multiplying an input vector or matrix by a weight matrix and adding a bias vector. Because this transformation consists of matrix multiplication and addition, its derivatives can be expressed using relatively straightforward linear algebra operations during the backward pass.

For a batch of input samples represented by a matrix X, a fully connected layer can be expressed as Z = XW + b, where W represents the weight matrix and b represents the bias vector. If G denotes the gradient of the loss with respect to Z, the weight gradient is calculated by multiplying the transpose of X by G. This operation aggregates the contribution of each input sample to the gradient of every trainable weight.

The gradient with respect to the input matrix of a fully connected layer is obtained by multiplying the incoming gradient G by the transpose of the weight matrix W. This calculation determines how changes in the original input features influence the final loss. The resulting gradient has the same dimensions as the input matrix and can therefore be propagated to the preceding layer for further derivative calculations.

The bias gradient of a fully connected layer is calculated by summing the incoming gradient across the batch dimension because the same bias vector is applied to every input sample. This operation illustrates the importance of gradient accumulation when parameters are shared across multiple computational instances. The resulting bias gradient must match the original bias dimensions to ensure mathematically consistent parameter updates.

Activation functions introduce nonlinear transformations into neural networks, enabling them to represent complex relationships between inputs and outputs. Their backward computations generally involve multiplying incoming gradients by local activation derivatives. For element-wise activation functions, each input component is transformed independently, allowing the corresponding gradient calculation to be performed efficiently through element-wise multiplication.

The sigmoid activation function maps real-valued inputs into the interval between zero and one. Its derivative can be expressed using its output value as sigmoid(x) multiplied by one minus sigmoid(x). This relationship allows the backward pass to reuse activation values calculated during the forward pass. However, the derivative becomes very small when the input lies in either saturated region, potentially weakening gradient propagation.

The hyperbolic tangent activation function maps real-valued inputs into the interval between negative one and positive one. Its derivative is equal to one minus the square of its output value. Compared with sigmoid, hyperbolic tangent produces zero-centered activations, which can be beneficial in certain architectures. Nevertheless, its derivative approaches zero for inputs with large absolute magnitudes, creating similar gradient saturation challenges.

The rectified linear unit, commonly referred to as ReLU, applies a simple threshold operation that returns the input when it is positive and zero otherwise. Its derivative is one for positive inputs and zero for negative inputs. At zero, where the ordinary derivative is undefined, frameworks typically adopt a predefined convention. During backpropagation, ReLU allows gradients to pass through positive activations while blocking gradients associated with negative inputs.

Leaky ReLU modifies the standard rectified linear unit by introducing a small nonzero slope for negative inputs. Its derivative is one in the positive region and equal to the predefined negative-region slope in the negative region. This modification allows some gradient information to propagate through neurons with negative inputs, reducing the risk of permanently inactive neurons and improving gradient flow under certain training conditions.

More advanced activation functions, including ELU, GELU, and SiLU, provide alternative derivative characteristics that can influence optimization behavior. Their derivatives may involve exponential functions, probability distribution functions, or sigmoid-based transformations. Although their mathematical expressions are more complex than those of ReLU, modern automatic differentiation frameworks efficiently calculate the corresponding backward operations using supported numerical primitives.

The softmax function differs from element-wise activation functions because each output component depends on every input component. It transforms a vector of logits into a normalized probability distribution. Consequently, its derivative is represented by a Jacobian matrix containing both diagonal and off-diagonal terms. These terms describe how changes in one logit influence its corresponding probability and the probabilities assigned to other classes.

When softmax is combined with categorical cross-entropy loss, the gradient calculation can be substantially simplified. For a single sample with a normalized target distribution, the derivative of the loss with respect to the logits is the predicted probability vector minus the target vector. This combined derivative avoids explicitly constructing the complete softmax Jacobian and supports efficient, numerically stable classification training when implemented appropriately.

Convolutional layers extend linear transformations by applying shared filters across spatial or temporal input regions. Their backward computations calculate gradients with respect to the input feature maps, convolutional kernels, and optional biases. Because the same kernel parameters are reused at multiple locations, the kernel gradient must accumulate contributions from all receptive fields and input samples involved in the forward convolution operation.

The input gradient of a convolutional layer distributes incoming gradient values through the corresponding kernel weights to the input locations that contributed to each output. The precise calculation depends on stride, padding, dilation, grouping, and the convolution convention used by the framework. Implementations frequently express this operation through transposed convolution or equivalent optimized routines that preserve the required input dimensions.

Pooling layers reduce the spatial dimensions of feature maps and generally contain no trainable parameters. Max pooling selects the largest value within each pooling region, while average pooling calculates the mean value of that region. Although these operations do not require parameter gradients, their backward rules remain essential because they determine how gradient information is distributed to the input features used during the forward computation.

During the backward pass of max pooling, the incoming gradient is routed to the input position selected as the maximum during the forward pass. Other positions within that pooling region receive no contribution from that output. Average pooling instead distributes the incoming gradient across contributing input positions according to the averaging rule. When pooling regions overlap, gradient contributions associated with shared input positions must be accumulated.

Normalization layers introduce additional dependencies because their outputs may depend on statistical properties calculated from multiple input elements. Batch normalization uses batch-dependent statistics during training, while layer normalization computes statistics across selected feature dimensions. Their derivatives must account for the direct input transformation and the indirect effects of input changes on the calculated mean and variance used by the normalization process.

Many normalization layers also include trainable scale and shift parameters. The scale gradient is obtained by accumulating incoming gradients multiplied by normalized input values, while the shift gradient is obtained by accumulating incoming gradients directly. The input gradient is more complex because it must incorporate the derivatives of normalization statistics. Correct backward implementation is essential for maintaining stable training behavior and consistent tensor dimensions.

Dropout introduces stochastic behavior during training by selectively suppressing activation values according to a randomly generated mask. In inverted dropout, retained activations are additionally scaled to preserve their expected magnitude. During the backward pass, the same mask and scaling factor used in the forward computation are applied to incoming gradients. This ensures that suppressed activations do not contribute gradients through the corresponding dropout operation.

Residual connections provide alternative computational paths by adding the output of a transformation to its original input or a projected representation. During backpropagation, the incoming gradient is distributed across both branches. For an identity shortcut, one contribution passes directly to the original input, while another propagates through the transformation. These contributions are accumulated, supporting improved gradient transmission in deep architectures.

Tensor reshaping, transposition, concatenation, and broadcasting operations also require appropriate backward rules. Reshaping restores gradients to the original tensor dimensions, while transposition applies the inverse axis permutation. Concatenation divides incoming gradients according to the original input segments. Broadcasting requires gradient summation across expanded dimensions so that each resulting gradient matches the shape of its corresponding original input.

Embedding layers perform indexed retrieval from a trainable embedding matrix rather than conventional dense matrix multiplication. During the backward pass, gradient contributions are accumulated into the rows associated with the selected indices. Repeated indices require their contributions to be summed. Although the embedding weights are differentiable, discrete lookup indices generally do not receive ordinary gradients, illustrating the distinction between trainable values and indexing operations.

The derivatives of individual layers must ultimately be combined through the chain rule to calculate gradients across an entire neural network. Each layer receives gradient information from downstream operations, applies its local backward rule, and passes the resulting input gradients to preceding layers. Understanding these derivatives enables developers to implement backpropagation manually, validate custom layers through gradient checking, interpret automatic differentiation behavior, and construct mathematically reliable deep learning systems.

일반적인 신경망 계층의 미분값(Derivatives of Common Neural Network Layers)을 이해하는 것은 실제 심층 학습 아키텍처(Deep Learning Architecture)에서 역전파(Backpropagation)가 어떻게 작동하는지를 설명하는 데 필수적이다. 각 계층(Layer)은 순전파(Forward Pass) 과정에서 수학적 변환(Mathematical Transformation)을 수행하며, 역전파(Backward Pass) 과정에서는 이에 대응하는 미분 계산(Derivative Computation)을 제공해야 한다. 이러한 국소 미분값(Local Derivative)은 전달받은 기울기 정보(Incoming Gradient Information)가 입력값, 학습 가능 가중치(Trainable Weight), 편향(Bias)에 대한 기울기로 어떻게 변환되는지를 결정한다.

신경망 계층(Neural Network Layer)은 일반적으로 입력 텐서(Input Tensor)와 선택적인 학습 가능 매개변수(Trainable Parameter)를 출력 텐서(Output Tensor)로 매핑하는 수학적 함수(Mathematical Function)로 표현할 수 있다. 역방향 전달(Backward Propagation) 과정에서 계층은 자신의 출력에 대한 손실의 기울기를 전달받는다. 이후 연쇄 법칙(Chain Rule)을 적용하여 입력과 매개변수에 대한 손실의 기울기를 계산함으로써 계산 그래프(Computational Graph) 전체에 미분 정보가 체계적으로 전달될 수 있도록 한다.

완전 연결 계층(Fully Connected Layer)은 밀집 계층(Dense Layer) 또는 선형 계층(Linear Layer)이라고도 하며, 신경망의 가장 기본적인 구성 요소 중 하나이다. 완전 연결 계층은 입력 벡터(Input Vector) 또는 입력 행렬(Input Matrix)에 가중치 행렬(Weight Matrix)을 곱하고 편향 벡터(Bias Vector)를 더하는 아핀 변환(Affine Transformation)을 수행한다. 이러한 변환은 행렬 곱셈(Matrix Multiplication)과 덧셈(Addition)으로 구성되므로 역전파 과정에서 비교적 단순한 선형대수 연산(Linear Algebra Operation)을 사용하여 미분값을 표현할 수 있다.

행렬 X로 표현되는 입력 샘플 배치(Input Sample Batch)에 대해 완전 연결 계층은 Z = XW + b로 표현할 수 있으며, 여기서 W는 가중치 행렬을 나타내고 b는 편향 벡터를 나타낸다. G가 Z에 대한 손실의 기울기를 나타낸다면, 가중치 기울기(Weight Gradient)는 X의 전치 행렬(Transposed Matrix)에 G를 곱하여 계산된다. 이러한 연산은 모든 학습 가능 가중치의 기울기에 대한 각각의 입력 샘플의 기여도(Contribution)를 집계한다.

완전 연결 계층의 입력 행렬에 대한 기울기(Input Gradient)는 전달받은 기울기 G에 가중치 행렬 W의 전치 행렬을 곱하여 얻을 수 있다. 이러한 계산은 원래 입력 특징(Input Feature)의 변화가 최종 손실(Final Loss)에 어떠한 영향을 미치는지를 결정한다. 이렇게 생성된 기울기는 입력 행렬과 동일한 차원(Dimension)을 가지므로 추가적인 미분 계산을 위해 이전 계층(Preceding Layer)으로 전달될 수 있다.

완전 연결 계층의 편향 기울기(Bias Gradient)는 동일한 편향 벡터가 모든 입력 샘플에 적용되기 때문에 전달받은 기울기를 배치 차원(Batch Dimension)에 걸쳐 합산하여 계산한다. 이러한 연산은 매개변수가 여러 계산 인스턴스(Computational Instance)에서 공유될 때 기울기 누적(Gradient Accumulation)이 중요하다는 것을 보여준다. 계산된 편향 기울기는 수학적으로 일관된 매개변수 갱신(Parameter Update)을 보장하기 위해 원래 편향의 차원과 일치해야 한다.

활성화 함수(Activation Function)는 신경망에 비선형 변환(Nonlinear Transformation)을 도입하여 입력과 출력 사이의 복잡한 관계를 표현할 수 있도록 한다. 활성화 함수의 역방향 계산(Backward Computation)은 일반적으로 전달받은 기울기에 국소 활성화 함수의 미분값(Local Activation Derivative)을 곱하는 방식으로 이루어진다. 원소별 활성화 함수(Element-wise Activation Function)의 경우 각 입력 성분(Input Component)이 독립적으로 변환되므로 대응하는 기울기 계산은 원소별 곱셈(Element-wise Multiplication)을 통해 효율적으로 수행할 수 있다.

시그모이드 활성화 함수(Sigmoid Activation Function)는 실수값 입력(Real-valued Input)을 0과 1 사이의 구간으로 매핑한다. 시그모이드 함수의 미분값은 출력값을 활용하여 sigmoid(x)와 1에서 sigmoid(x)를 뺀 값의 곱으로 표현할 수 있다. 이러한 관계를 통해 역전파 과정에서 순전파 중에 계산된 활성화값(Activation Value)을 재사용할 수 있다. 그러나 입력값이 양쪽 포화 영역(Saturated Region) 중 하나에 위치하면 미분값이 매우 작아져 기울기 전달(Gradient Propagation)이 약화될 수 있다.

쌍곡 탄젠트 활성화 함수(Hyperbolic Tangent Activation Function, Tanh)는 실수값 입력을 -1과 1 사이의 구간으로 매핑한다. 이 함수의 미분값은 1에서 출력값의 제곱을 뺀 값과 같다. 시그모이드 함수와 비교하여 쌍곡 탄젠트 함수는 0 중심 활성화값(Zero-centered Activation)을 생성하므로 특정 아키텍처에서 유리할 수 있다. 그럼에도 불구하고 입력값의 절댓값이 커지면 미분값이 0에 가까워지므로 유사한 기울기 포화 문제(Gradient Saturation Problem)가 발생한다.

정류 선형 유닛(Rectified Linear Unit, ReLU)은 입력값이 양수이면 해당 입력값을 반환하고 그렇지 않으면 0을 반환하는 단순한 임계값 연산(Threshold Operation)을 적용한다. 미분값은 양의 입력에 대해 1이고 음의 입력에 대해 0이다. 일반적인 미분값이 정의되지 않는 0에서는 프레임워크(Framework)가 일반적으로 사전에 정의된 처리 규칙(Predefined Convention)을 적용한다. 역전파 과정에서 ReLU는 양의 활성화값을 통해 기울기가 전달되도록 하는 반면, 음의 입력과 관련된 기울기는 차단한다.

누설 정류 선형 유닛(Leaky Rectified Linear Unit, Leaky ReLU)은 음의 입력에 대해 0이 아닌 작은 기울기(Slope)를 도입하여 표준 정류 선형 유닛을 수정한 활성화 함수이다. 미분값은 양의 영역(Positive Region)에서 1이며, 음의 영역(Negative Region)에서는 사전에 정의된 음의 영역 기울기(Negative-region Slope)와 같다. 이러한 수정은 음의 입력을 갖는 뉴런(Neuron)을 통해서도 일부 기울기 정보가 전달되도록 하며, 영구적으로 비활성화된 뉴런(Permanently Inactive Neuron)이 발생할 위험을 감소시키고 특정 학습 조건에서 기울기 흐름(Gradient Flow)을 개선한다.

지수 선형 유닛(Exponential Linear Unit, ELU), 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU), 시그모이드 선형 유닛(Sigmoid Linear Unit, SiLU)을 포함하는 보다 발전된 활성화 함수는 최적화 동작(Optimization Behavior)에 영향을 미칠 수 있는 다양한 미분 특성(Derivative Characteristic)을 제공한다. 이러한 함수의 미분값은 지수 함수(Exponential Function), 확률 분포 함수(Probability Distribution Function), 또는 시그모이드 기반 변환(Sigmoid-based Transformation)을 포함할 수 있다. 수학적 표현은 ReLU보다 복잡하지만 현대 자동 미분 프레임워크(Automatic Differentiation Framework)는 지원되는 기본 수치 연산(Numerical Primitive)을 활용하여 대응하는 역방향 연산을 효율적으로 계산한다.

소프트맥스 함수(Softmax Function)는 각 출력 성분(Output Component)이 모든 입력 성분에 의존한다는 점에서 원소별 활성화 함수와 구별된다. 소프트맥스 함수는 로짓 벡터(Logit Vector)를 정규화된 확률 분포(Normalized Probability Distribution)로 변환한다. 따라서 소프트맥스 함수의 미분값은 대각 항(Diagonal Term)과 비대각 항(Off-diagonal Term)을 모두 포함하는 야코비안 행렬(Jacobian Matrix)로 표현된다. 이러한 항은 하나의 로짓(Logit) 변화가 대응하는 확률과 다른 클래스(Class)에 할당된 확률에 어떠한 영향을 미치는지를 설명한다.

소프트맥스 함수가 범주형 교차 엔트로피 손실(Categorical Cross-entropy Loss)과 결합되면 기울기 계산을 상당히 단순화할 수 있다. 정규화된 목표 분포(Normalized Target Distribution)를 갖는 단일 샘플의 경우 로짓에 대한 손실의 미분값은 예측 확률 벡터(Predicted Probability Vector)에서 목표 벡터(Target Vector)를 뺀 값이다. 이러한 결합 미분(Combined Derivative)은 전체 소프트맥스 야코비안 행렬을 명시적으로 구성할 필요성을 제거하며, 적절하게 구현되는 경우 효율적이고 수치적으로 안정적인 분류 학습(Classification Training)을 지원한다.

합성곱 계층(Convolutional Layer)은 공간적 또는 시간적 입력 영역(Spatial or Temporal Input Region)에 공유 필터(Shared Filter)를 적용함으로써 선형 변환(Linear Transformation)을 확장한다. 합성곱 계층의 역방향 계산은 입력 특징 맵(Input Feature Map), 합성곱 커널(Convolutional Kernel), 선택적인 편향에 대한 기울기를 계산한다. 동일한 커널 매개변수(Kernel Parameter)가 여러 위치에서 재사용되므로 커널 기울기(Kernel Gradient)는 순방향 합성곱 연산(Forward Convolution Operation)에 참여하는 모든 수용 영역(Receptive Field)과 입력 샘플의 기여도를 누적해야 한다.

합성곱 계층의 입력 기울기는 각각의 출력에 기여한 입력 위치(Input Location)에 대응하는 커널 가중치(Kernel Weight)를 통해 전달받은 기울기값을 분배한다. 정확한 계산 방식은 스트라이드(Stride), 패딩(Padding), 팽창(Dilation), 그룹화(Grouping), 그리고 프레임워크에서 사용하는 합성곱 연산 규칙(Convolution Convention)에 따라 달라진다. 실제 구현에서는 필요한 입력 차원(Input Dimension)을 유지하는 전치 합성곱(Transposed Convolution) 또는 이에 상응하는 최적화된 연산 루틴(Optimized Routine)을 통해 이러한 연산을 표현하는 경우가 많다.

풀링 계층(Pooling Layer)은 특징 맵(Feature Map)의 공간적 차원(Spatial Dimension)을 감소시키며 일반적으로 학습 가능 매개변수를 포함하지 않는다. 최대 풀링(Max Pooling)은 각각의 풀링 영역(Pooling Region)에서 가장 큰 값을 선택하는 반면, 평균 풀링(Average Pooling)은 해당 영역의 평균값(Mean Value)을 계산한다. 이러한 연산은 매개변수 기울기(Parameter Gradient)를 필요로 하지 않지만, 순방향 계산에 사용된 입력 특징에 기울기 정보가 어떻게 분배되는지를 결정하므로 역전파 규칙(Backward Rule)은 여전히 필수적이다.

최대 풀링의 역전파 과정에서 전달받은 기울기는 순전파 중 최댓값(Maximum Value)으로 선택된 입력 위치로 전달된다. 해당 풀링 영역 내부의 다른 위치는 그 출력으로부터 어떠한 기울기 기여도도 전달받지 않는다. 반면 평균 풀링은 평균 계산 규칙(Averaging Rule)에 따라 전달받은 기울기를 기여한 입력 위치 전체에 분배한다. 풀링 영역이 중첩(Overlap)되는 경우 공유 입력 위치(Shared Input Location)와 관련된 기울기 기여도(Gradient Contribution)를 누적해야 한다.

정규화 계층(Normalization Layer)은 출력이 여러 입력 원소(Input Element)로부터 계산된 통계적 특성(Statistical Property)에 의존할 수 있기 때문에 추가적인 의존 관계(Dependency)를 도입한다. 배치 정규화(Batch Normalization)는 학습 과정에서 배치 의존적 통계값(Batch-dependent Statistics)을 사용하며, 계층 정규화(Layer Normalization)는 선택된 특징 차원(Feature Dimension)에 걸쳐 통계값을 계산한다. 이러한 계층의 미분값은 직접적인 입력 변환뿐만 아니라 입력값의 변화가 정규화 과정에 사용되는 평균(Mean)과 분산(Variance)에 미치는 간접적인 영향도 고려해야 한다.

많은 정규화 계층은 학습 가능한 크기 조정 매개변수(Scale Parameter)와 이동 매개변수(Shift Parameter)를 포함한다. 크기 조정 매개변수의 기울기(Scale Gradient)는 전달받은 기울기에 정규화된 입력값(Normalized Input Value)을 곱한 결과를 누적하여 얻으며, 이동 매개변수의 기울기(Shift Gradient)는 전달받은 기울기를 직접 누적하여 얻는다. 입력 기울기는 정규화 통계값(Normalization Statistics)의 미분값을 포함해야 하므로 더욱 복잡하다. 정확한 역전파 구현(Backward Implementation)은 안정적인 학습 동작(Stable Training Behavior)과 일관된 텐서 차원(Tensor Dimension)을 유지하는 데 필수적이다.

드롭아웃(Dropout)은 무작위로 생성된 마스크(Randomly Generated Mask)에 따라 활성화값을 선택적으로 억제함으로써 학습 과정에 확률적 동작(Stochastic Behavior)을 도입한다. 역방식 드롭아웃(Inverted Dropout)에서는 유지된 활성화값의 기댓값(Expected Value)을 보존하기 위해 추가적인 크기 조정(Scaling)을 수행한다. 역전파 과정에서는 순방향 계산에 사용된 것과 동일한 마스크(Mask)와 크기 조정 계수(Scaling Factor)를 전달받은 기울기에 적용한다. 이를 통해 억제된 활성화값(Suppressed Activation)이 해당 드롭아웃 연산을 통해 기울기에 기여하지 않도록 한다.

잔차 연결(Residual Connection)은 변환 결과를 원래 입력 또는 투영된 표현(Projected Representation)에 더함으로써 대안적인 계산 경로(Alternative Computational Path)를 제공한다. 역전파 과정에서 전달받은 기울기는 두 분기 경로(Branch)에 걸쳐 분배된다. 항등 단축 연결(Identity Shortcut)의 경우 하나의 기울기 기여도는 원래 입력으로 직접 전달되고, 다른 기여도는 변환 연산을 통해 전달된다. 이러한 기여도는 누적되며, 이를 통해 심층 아키텍처(Deep Architecture)에서 향상된 기울기 전달(Gradient Transmission)을 지원한다.

텐서 형태 변경(Tensor Reshaping), 전치(Transposition), 연결(Concatenation), 브로드캐스팅(Broadcasting) 연산도 적절한 역전파 규칙을 필요로 한다. 형태 변경 연산은 기울기를 원래 텐서 차원으로 복원하며, 전치 연산은 역방향 축 순열(Inverse Axis Permutation)을 적용한다. 연결 연산은 원래 입력 구간(Input Segment)에 따라 전달받은 기울기를 분할한다. 브로드캐스팅 연산은 각각의 결과 기울기가 대응하는 원래 입력의 형태(Shape)와 일치하도록 확장된 차원(Expanded Dimension)에 걸쳐 기울기를 합산해야 한다.

임베딩 계층(Embedding Layer)은 전통적인 밀집 행렬 곱셈(Dense Matrix Multiplication) 대신 학습 가능한 임베딩 행렬(Trainable Embedding Matrix)로부터 인덱스 기반 검색(Indexed Retrieval)을 수행한다. 역전파 과정에서 기울기 기여도는 선택된 인덱스(Selected Index)에 대응하는 행(Row)에 누적된다. 반복적으로 사용된 인덱스(Repeated Index)는 각각의 기여도를 합산해야 한다. 임베딩 가중치(Embedding Weight)는 미분 가능하지만 이산 조회 인덱스(Discrete Lookup Index)는 일반적으로 통상적인 기울기를 전달받지 않는다. 이는 학습 가능한 값(Trainable Value)과 인덱싱 연산(Indexing Operation) 사이의 차이를 보여준다.

궁극적으로 개별 계층의 미분값은 전체 신경망에 걸쳐 기울기를 계산하기 위해 연쇄 법칙을 통해 결합되어야 한다. 각각의 계층은 후속 연산(Downstream Operation)으로부터 기울기 정보를 전달받고, 자신의 국소 역전파 규칙(Local Backward Rule)을 적용한 후 계산된 입력 기울기를 이전 계층으로 전달한다. 이러한 미분값에 대한 이해는 개발자가 역전파를 수동으로 구현하고, 기울기 검증(Gradient Checking)을 통해 사용자 정의 계층(Custom Layer)을 검증하며, 자동 미분 동작(Automatic Differentiation Behavior)을 해석하고, 수학적으로 신뢰할 수 있는 심층 학습 시스템(Mathematically Reliable Deep Learning System)을 구축할 수 있도록 한다.

## 04.04 Backpropagation by Hand

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

Performing backpropagation by hand provides a fundamental understanding of how neural networks calculate gradients and learn from prediction errors. Although modern deep learning frameworks automate derivative calculations, manual computation reveals the mathematical relationships between input values, weights, biases, activation functions, and loss functions. This understanding is particularly valuable when studying neural network fundamentals and diagnosing unexpected training behavior.

Manual backpropagation begins with a clearly defined neural network architecture and a mathematical description of its forward operations. A small network containing an input layer, a hidden layer, and an output layer provides a suitable learning environment. By limiting the number of neurons and trainable parameters, every intermediate calculation can be examined individually without introducing excessive mathematical complexity.

Before calculating gradients, the input values, initial weights, biases, activation functions, and target output must be specified. These quantities establish the initial computational state of the network. The objective is to determine how each trainable parameter contributes to the prediction error and how its value should subsequently be adjusted. A complete manual example therefore includes forward computation, loss evaluation, backward differentiation, and parameter updates.

Consider a simple neural network containing two input values, one hidden neuron, and one output neuron. The input values are x1 = 1 and x2 = 2, while the hidden-layer weights are w1 = 0.1 and w2 = 0.2. The hidden-layer bias is b1 = 0.1. The output-layer weight is w3 = 0.5, and its bias is b2 = 0.1. Both neurons use sigmoid activation functions, and the desired target output is t = 1.

The forward pass begins by calculating the weighted sum associated with the hidden neuron. This value is expressed as z1 = x1 × w1 + x2 × w2 + b1. Substituting the specified numerical values produces z1 = 1 × 0.1 + 2 × 0.2 + 0.1 = 0.6. This intermediate result represents the pre-activation value of the hidden neuron and establishes the input to its nonlinear activation function.

The sigmoid activation function transforms the hidden neuron\'s pre-activation value into a numerical output between zero and one. The function is defined as sigmoid(z) = 1 / (1 + exp(-z)). Applying this function to z1 = 0.6 produces a hidden activation of approximately h = 0.645656. This activation becomes the input to the output neuron and must be retained for subsequent backward calculations.

The output neuron performs another affine transformation using the hidden activation, its associated weight, and its bias. Its pre-activation value is calculated as z2 = h × w3 + b2. Substituting the numerical values produces z2 = 0.645656 × 0.5 + 0.1 = 0.422828. Applying the sigmoid activation function again generates a final predicted output of approximately y = 0.604160.

The prediction error is evaluated using a squared error loss function defined as L = 0.5 × (y - t)². The factor of one-half simplifies the subsequent derivative calculation without changing the location of the minimum. Substituting the predicted output and target value produces L = 0.5 × (0.604160 - 1)², resulting in a loss of approximately 0.078345. This value measures the current prediction error.

The backward pass begins by calculating the derivative of the loss with respect to the predicted output. For the selected squared error loss function, this derivative is dL/dy = y - t. Substituting the numerical values produces dL/dy = 0.604160 - 1 = -0.395840. The negative derivative indicates that a small increase in the predicted output would locally decrease the loss, bringing the prediction closer to the desired target.

The next calculation determines the derivative of the output activation with respect to its pre-activation value. The derivative of the sigmoid function can be expressed as sigmoid(z) × (1 - sigmoid(z)). Consequently, dy/dz2 = y × (1 - y), which produces approximately 0.239151. This derivative describes the local sensitivity of the output activation to changes in the weighted sum calculated by the output neuron.

Applying the chain rule combines the loss derivative and the output activation derivative. The resulting output-layer error signal is expressed as delta2 = dL/dz2 = (dL/dy) × (dy/dz2). Multiplying -0.395840 by 0.239151 produces approximately -0.094665. This intermediate gradient represents the sensitivity of the final loss to changes in the output neuron\'s pre-activation value.

The gradient of the output-layer weight w3 is calculated by multiplying the output-layer error signal by the hidden activation. Because z2 = h × w3 + b2, the derivative of z2 with respect to w3 is h. Therefore, dL/dw3 = delta2 × h, producing approximately -0.061121. The bias gradient is simpler because the derivative of z2 with respect to b2 is one, resulting in dL/db2 = -0.094665.

Backpropagation must subsequently determine how the hidden activation influences the final loss. Since the output pre-activation depends on the hidden activation through weight w3, the derivative of z2 with respect to h is w3. Applying the chain rule produces dL/dh = delta2 × w3 = -0.094665 × 0.5, which is approximately -0.047333. This gradient transfers the output-layer error information toward the hidden neuron.

The derivative of the hidden activation function is calculated using the same sigmoid derivative rule. Because h = 0.645656, the derivative dh/dz1 is calculated as h × (1 - h), producing approximately 0.228784. Multiplying this derivative by the gradient associated with the hidden activation produces the hidden-layer error signal, delta1 = dL/dz1, which is approximately -0.010829.

The gradients of the hidden-layer weights are obtained by multiplying the hidden-layer error signal by their corresponding input values. For weight w1, the gradient is dL/dw1 = delta1 × x1, producing approximately -0.010829. For weight w2, the gradient is dL/dw2 = delta1 × x2, producing approximately -0.021658. The hidden-layer bias gradient is dL/db1 = delta1, which is approximately -0.010829.

At this stage, the gradients of all five trainable parameters have been calculated through successive applications of the chain rule. Each gradient represents the local sensitivity of the final loss to changes in its corresponding parameter. The difference between the two hidden-layer weight gradients illustrates how input magnitudes influence parameter sensitivities, even when both weights contribute to the same neuron.

Once all gradients have been calculated, gradient descent can be applied to update the network parameters. The general update rule subtracts the product of the learning rate and the corresponding gradient from the current parameter value. Using a learning rate of 0.1, the updated output-layer weight becomes approximately 0.506112, while the updated output-layer bias becomes approximately 0.109467.

Applying the same update rule to the hidden-layer parameters produces an updated weight w1 of approximately 0.101083, an updated weight w2 of approximately 0.202166, and an updated bias b1 of approximately 0.101083. All parameter values increase because their calculated gradients are negative. Importantly, every gradient must be calculated using the original parameter values before any parameter update is performed.

A second forward pass using the updated parameters can verify whether the optimization step has improved the prediction. The updated hidden pre-activation is approximately 0.606497, producing a hidden activation of approximately 0.647141. The updated output pre-activation is approximately 0.436993, resulting in a predicted output of approximately 0.607543. The corresponding squared error loss decreases to approximately 0.077011.

The reduction in loss demonstrates how manually calculated gradients can guide a neural network toward improved predictions. However, a single successful update does not guarantee continued improvement or convergence. The effectiveness of subsequent updates depends on the learning rate, activation functions, network architecture, objective function, and local characteristics of the optimization landscape. Repeated training iterations gradually refine the network parameters.

Manual backpropagation also illustrates the importance of retaining intermediate values from the forward pass. Hidden activations, pre-activation values, and original weights are frequently required during derivative calculations. Incorrectly replacing these values before completing the backward pass can produce inconsistent gradients. Maintaining a clear separation between forward computation, backward differentiation, and parameter updates is therefore essential.

When extending manual backpropagation to networks containing multiple hidden neurons, each neuron may influence the loss through several downstream connections. The corresponding gradient must accumulate contributions from every relevant computational path. Matrix and vector representations provide a more efficient way to organize these calculations, while the underlying mathematical principles remain identical to those demonstrated in the scalar example.

The accuracy of manually calculated gradients can be evaluated through numerical gradient checking. A selected parameter is perturbed slightly in positive and negative directions, and the resulting loss difference is divided by twice the perturbation magnitude. Comparing this numerical approximation with the analytical gradient helps identify incorrect derivatives, missing computational dependencies, sign errors, and premature parameter updates.

Ultimately, performing backpropagation by hand establishes a direct connection between mathematical differentiation and neural network learning. It demonstrates how local derivatives are combined, how prediction errors influence hidden layers, and how gradients guide parameter optimization. This foundation supports subsequent NumPy-based implementation, automatic differentiation, gradient verification, and the development of reliable neural network training systems.

수작업으로 역전파를 수행하는 것(Backpropagation by Hand)은 신경망(Neural Network)이 기울기(Gradient)를 계산하고 예측 오차(Prediction Error)로부터 학습하는 방식에 대한 근본적인 이해를 제공한다. 현대 심층 학습 프레임워크(Deep Learning Framework)는 미분 계산(Derivative Computation)을 자동화하지만, 수동 계산(Manual Computation)은 입력값(Input Value), 가중치(Weight), 편향(Bias), 활성화 함수(Activation Function), 손실 함수(Loss Function) 사이의 수학적 관계를 명확하게 보여준다. 이러한 이해는 신경망의 기본 원리를 학습하고 예상하지 못한 학습 동작(Training Behavior)을 진단할 때 특히 중요하다.

수동 역전파(Manual Backpropagation)는 명확하게 정의된 신경망 아키텍처(Neural Network Architecture)와 순방향 연산(Forward Operation)에 대한 수학적 설명에서 시작된다. 입력층(Input Layer), 은닉층(Hidden Layer), 출력층(Output Layer)을 포함하는 소규모 신경망(Small Neural Network)은 적절한 학습 환경을 제공한다. 뉴런(Neuron)과 학습 가능 매개변수(Trainable Parameter)의 수를 제한함으로써 지나치게 복잡한 수학적 계산을 도입하지 않고도 각각의 중간 계산(Intermediate Computation)을 개별적으로 검토할 수 있다.

기울기를 계산하기 전에 입력값, 초기 가중치(Initial Weight), 편향, 활성화 함수, 목표 출력값(Target Output)을 지정해야 한다. 이러한 값은 신경망의 초기 계산 상태(Initial Computational State)를 확립한다. 목적은 각각의 학습 가능 매개변수가 예측 오차에 어떻게 기여하며, 이후 해당 매개변수의 값을 어떻게 조정해야 하는지를 결정하는 것이다. 따라서 완전한 수동 계산 예제(Manual Computation Example)는 순방향 계산(Forward Computation), 손실 평가(Loss Evaluation), 역방향 미분(Backward Differentiation), 매개변수 갱신(Parameter Update)을 포함한다.

두 개의 입력값, 하나의 은닉 뉴런(Hidden Neuron), 하나의 출력 뉴런(Output Neuron)을 포함하는 단순한 신경망을 고려할 수 있다. 입력값은 x1 = 1과 x2 = 2이며, 은닉층 가중치(Hidden-layer Weight)는 w1 = 0.1과 w2 = 0.2이다. 은닉층 편향(Hidden-layer Bias)은 b1 = 0.1이다. 출력층 가중치(Output-layer Weight)는 w3 = 0.5이며, 출력층 편향(Output-layer Bias)은 b2 = 0.1이다. 두 뉴런은 모두 시그모이드 활성화 함수(Sigmoid Activation Function)를 사용하며, 목표 출력값은 t = 1이다.

순전파(Forward Pass)는 은닉 뉴런과 관련된 가중합(Weighted Sum)을 계산하는 것에서 시작된다. 이 값은 z1 = x1 × w1 + x2 × w2 + b1으로 표현된다. 지정된 수치값(Numerical Value)을 대입하면 z1 = 1 × 0.1 + 2 × 0.2 + 0.1 = 0.6이 된다. 이러한 중간 결과(Intermediate Result)는 은닉 뉴런의 활성화 이전 값(Pre-activation Value)을 나타내며, 비선형 활성화 함수(Nonlinear Activation Function)에 전달되는 입력값을 확립한다.

시그모이드 활성화 함수는 은닉 뉴런의 활성화 이전 값을 0과 1 사이의 수치적 출력값(Numerical Output)으로 변환한다. 이 함수는 sigmoid(z) = 1 / (1 + exp(-z))로 정의된다. 해당 함수를 z1 = 0.6에 적용하면 약 h = 0.645656의 은닉 활성화값(Hidden Activation)을 얻을 수 있다. 이러한 활성화값은 출력 뉴런의 입력값으로 사용되며, 이후 역방향 계산(Backward Computation)을 위해 유지되어야 한다.

출력 뉴런은 은닉 활성화값, 이에 대응하는 가중치, 편향을 사용하여 또 다른 아핀 변환(Affine Transformation)을 수행한다. 출력 뉴런의 활성화 이전 값은 z2 = h × w3 + b2로 계산된다. 수치값을 대입하면 z2 = 0.645656 × 0.5 + 0.1 = 0.422828이 된다. 시그모이드 활성화 함수를 다시 적용하면 약 y = 0.604160의 최종 예측 출력값(Final Predicted Output)이 생성된다.

예측 오차는 L = 0.5 × (y - t)²으로 정의되는 제곱 오차 손실 함수(Squared Error Loss Function)를 사용하여 평가한다. 0.5의 계수(Factor)는 최솟값(Minimum)의 위치를 변경하지 않으면서 이후의 미분 계산을 단순화한다. 예측 출력값과 목표값(Target Value)을 대입하면 L = 0.5 × (0.604160 - 1)²이 되며, 약 0.078345의 손실값(Loss Value)을 얻을 수 있다. 이러한 값은 현재 신경망의 예측 오차를 측정한다.

역전파(Backward Pass)는 예측 출력값에 대한 손실의 미분값을 계산하는 것에서 시작된다. 선택된 제곱 오차 손실 함수에서 이러한 미분값은 dL/dy = y - t로 표현된다. 수치값을 대입하면 dL/dy = 0.604160 - 1 = -0.395840이 된다. 음의 미분값(Negative Derivative)은 예측 출력값을 조금 증가시키면 국소적으로 손실이 감소하고, 예측값이 목표값에 더욱 가까워진다는 것을 나타낸다.

다음 계산은 출력 뉴런의 활성화 이전 값에 대한 출력 활성화값(Output Activation)의 미분값을 결정한다. 시그모이드 함수의 미분값은 sigmoid(z) × (1 - sigmoid(z))로 표현할 수 있다. 따라서 dy/dz2 = y × (1 - y)가 되며, 약 0.239151의 값을 얻는다. 이러한 미분값은 출력 뉴런에서 계산된 가중합의 변화에 대한 출력 활성화값의 국소적 민감도(Local Sensitivity)를 설명한다.

연쇄 법칙(Chain Rule)을 적용하면 손실의 미분값(Loss Derivative)과 출력 활성화 함수의 미분값(Output Activation Derivative)을 결합할 수 있다. 이렇게 생성된 출력층 오차 신호(Output-layer Error Signal)는 delta2 = dL/dz2 = (dL/dy) × (dy/dz2)로 표현된다. -0.395840과 0.239151을 곱하면 약 -0.094665의 값을 얻는다. 이러한 중간 기울기(Intermediate Gradient)는 출력 뉴런의 활성화 이전 값의 변화에 대한 최종 손실의 민감도(Sensitivity)를 나타낸다.

출력층 가중치 w3의 기울기는 출력층 오차 신호에 은닉 활성화값을 곱하여 계산한다. z2 = h × w3 + b2이므로 w3에 대한 z2의 미분값은 h이다. 따라서 dL/dw3 = delta2 × h가 되며, 약 -0.061121의 값을 얻는다. 편향 기울기(Bias Gradient)는 b2에 대한 z2의 미분값이 1이기 때문에 더욱 단순하게 계산되며, dL/db2 = -0.094665가 된다.

이후 역전파는 은닉 활성화값이 최종 손실에 어떠한 영향을 미치는지를 결정해야 한다. 출력 뉴런의 활성화 이전 값은 가중치 w3를 통해 은닉 활성화값에 의존하므로 h에 대한 z2의 미분값은 w3이다. 연쇄 법칙을 적용하면 dL/dh = delta2 × w3 = -0.094665 × 0.5가 되며, 약 -0.047333의 값을 얻는다. 이러한 기울기는 출력층의 오차 정보(Error Information)를 은닉 뉴런 방향으로 전달한다.

은닉 활성화 함수의 미분값(Hidden Activation Derivative)은 동일한 시그모이드 미분 규칙(Sigmoid Derivative Rule)을 사용하여 계산한다. h = 0.645656이므로 미분값 dh/dz1은 h × (1 - h)로 계산되며, 약 0.228784의 값을 얻는다. 이러한 미분값에 은닉 활성화값과 관련된 기울기를 곱하면 은닉층 오차 신호(Hidden-layer Error Signal)인 delta1 = dL/dz1을 얻을 수 있으며, 그 값은 약 -0.010829이다.

은닉층 가중치의 기울기(Hidden-layer Weight Gradient)는 은닉층 오차 신호에 각각의 대응하는 입력값을 곱하여 얻는다. 가중치 w1의 경우 기울기는 dL/dw1 = delta1 × x1이며, 약 -0.010829의 값을 얻는다. 가중치 w2의 경우 기울기는 dL/dw2 = delta1 × x2이며, 약 -0.021658의 값을 얻는다. 은닉층 편향 기울기(Hidden-layer Bias Gradient)는 dL/db1 = delta1이며, 약 -0.010829이다.

이 단계에서는 연쇄 법칙의 연속적인 적용을 통해 다섯 개의 학습 가능 매개변수에 대한 모든 기울기가 계산되었다. 각각의 기울기는 대응하는 매개변수의 변화에 대한 최종 손실(Final Loss)의 국소적 민감도를 나타낸다. 두 은닉층 가중치 기울기 사이의 차이는 두 가중치가 동일한 뉴런에 기여하는 경우에도 입력값의 크기(Input Magnitude)가 매개변수 민감도(Parameter Sensitivity)에 어떠한 영향을 미치는지를 보여준다.

모든 기울기가 계산되면 경사 하강법(Gradient Descent)을 적용하여 신경망의 매개변수를 갱신할 수 있다. 일반적인 갱신 규칙(Update Rule)은 현재 매개변수 값에서 학습률(Learning Rate)과 대응하는 기울기의 곱을 빼는 방식이다. 학습률을 0.1로 설정하면 갱신된 출력층 가중치(Updated Output-layer Weight)는 약 0.506112가 되며, 갱신된 출력층 편향(Updated Output-layer Bias)은 약 0.109467이 된다.

동일한 갱신 규칙을 은닉층 매개변수(Hidden-layer Parameter)에 적용하면 갱신된 가중치 w1은 약 0.101083, 갱신된 가중치 w2는 약 0.202166, 갱신된 편향 b1은 약 0.101083이 된다. 계산된 기울기가 모두 음수이므로 모든 매개변수의 값은 증가한다. 여기서 중요한 점은 어떠한 매개변수 갱신도 수행하기 전에 모든 기울기를 원래 매개변수 값(Original Parameter Value)을 사용하여 계산해야 한다는 것이다.

갱신된 매개변수를 사용하여 두 번째 순전파(Second Forward Pass)를 수행하면 최적화 단계(Optimization Step)가 예측 성능을 개선했는지 검증할 수 있다. 갱신된 은닉 뉴런의 활성화 이전 값은 약 0.606497이며, 약 0.647141의 은닉 활성화값을 생성한다. 갱신된 출력 뉴런의 활성화 이전 값은 약 0.436993이며, 이에 따라 약 0.607543의 예측 출력값을 얻는다. 대응하는 제곱 오차 손실(Squared Error Loss)은 약 0.077011로 감소한다.

손실의 감소(Loss Reduction)는 수동으로 계산된 기울기(Manually Calculated Gradient)가 신경망의 예측을 개선하는 방향으로 학습을 유도할 수 있음을 보여준다. 그러나 한 번의 성공적인 매개변수 갱신이 지속적인 성능 개선이나 수렴(Convergence)을 보장하지는 않는다. 이후 갱신의 효과는 학습률, 활성화 함수, 신경망 아키텍처, 목적 함수(Objective Function), 최적화 지형(Optimization Landscape)의 국소적 특성(Local Characteristic)에 따라 달라진다. 반복적인 학습 단계(Training Iteration)는 신경망 매개변수를 점진적으로 개선한다.

수동 역전파는 순전파 과정에서 생성된 중간값(Intermediate Value)을 유지하는 것의 중요성도 보여준다. 은닉 활성화값, 활성화 이전 값, 원래 가중치(Original Weight)는 미분 계산 과정에서 빈번하게 필요하다. 역전파가 완료되기 전에 이러한 값을 잘못 변경하면 일관되지 않은 기울기(Inconsistent Gradient)가 생성될 수 있다. 따라서 순방향 계산, 역방향 미분, 매개변수 갱신 사이의 명확한 분리(Clear Separation)를 유지하는 것이 필수적이다.

수동 역전파를 여러 은닉 뉴런을 포함하는 신경망으로 확장하면 각각의 뉴런은 여러 후속 연결(Downstream Connection)을 통해 손실에 영향을 미칠 수 있다. 대응하는 기울기는 관련된 모든 계산 경로(Computational Path)에서 발생하는 기여도(Contribution)를 누적해야 한다. 행렬 표현(Matrix Representation)과 벡터 표현(Vector Representation)은 이러한 계산을 더욱 효율적으로 구성하는 방법을 제공하지만, 기본적인 수학적 원리(Mathematical Principle)는 스칼라 예제(Scalar Example)에서 설명한 것과 동일하게 유지된다.

수동으로 계산된 기울기의 정확성(Accuracy)은 수치적 기울기 검증(Numerical Gradient Checking)을 통해 평가할 수 있다. 선택된 매개변수에 양의 방향과 음의 방향으로 각각 작은 변화(Perturbation)를 적용하고, 그 결과로 얻어진 손실의 차이를 변화량 크기(Perturbation Magnitude)의 두 배로 나눈다. 이러한 수치적 근삿값(Numerical Approximation)을 해석적 기울기(Analytical Gradient)와 비교하면 잘못된 미분값, 누락된 계산 의존 관계(Computational Dependency), 부호 오류(Sign Error), 조기 매개변수 갱신(Premature Parameter Update)을 식별하는 데 도움이 된다.

궁극적으로 수작업으로 역전파를 수행하는 것은 수학적 미분(Mathematical Differentiation)과 신경망 학습(Neural Network Learning) 사이의 직접적인 연결 관계를 확립한다. 이러한 과정은 국소 미분값(Local Derivative)이 어떻게 결합되는지, 예측 오차가 은닉층에 어떠한 영향을 미치는지, 그리고 기울기가 매개변수 최적화(Parameter Optimization)를 어떻게 유도하는지를 보여준다. 이러한 기초는 이후의 NumPy 기반 구현(NumPy-based Implementation), 자동 미분(Automatic Differentiation), 기울기 검증(Gradient Verification), 신뢰성 높은 신경망 학습 시스템(Reliable Neural Network Training System)의 개발을 지원한다.

## 04.05 Backpropagation with NumPy [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

Implementing backpropagation with NumPy provides a practical transition from mathematical derivation to computational neural network development. Unlike modern deep learning frameworks that automatically calculate gradients, NumPy requires developers to explicitly implement forward operations, local derivatives, gradient propagation, and parameter updates. This approach establishes a detailed understanding of the mathematical and computational mechanisms underlying neural network training.

NumPy is particularly suitable for educational neural network implementation because it provides efficient multidimensional array operations, matrix multiplication, broadcasting, and element-wise mathematical functions. These capabilities allow developers to express neural network computations using compact mathematical operations rather than extensive scalar loops. Vectorized implementation also demonstrates how theoretical differentiation rules can be translated into efficient numerical algorithms.

A basic implementation can begin with a fully connected neural network containing an input layer, a hidden layer, and an output layer. The hidden layer applies an affine transformation followed by a nonlinear activation function, while the output layer generates predictions appropriate for the selected learning task. Each layer maintains its own weight matrix and bias vector, which constitute the trainable parameters optimized during the learning process.

Input data should be represented as a two-dimensional NumPy array in which each row corresponds to an individual sample and each column corresponds to an input feature. For a batch containing N samples and D input features, the input matrix X has the shape (N, D). If the hidden layer contains H neurons, its weight matrix W1 has the shape (D, H), while its bias vector b1 can be represented with the shape (1, H).

The output layer follows the same dimensional conventions. If the network generates K output values for each input sample, its weight matrix W2 has the shape (H, K), and its bias vector b2 has the shape (1, K). Maintaining consistent tensor dimensions throughout the implementation is essential because incorrect matrix orientations, broadcasting operations, or reduction dimensions can produce mathematically incorrect gradients.

Weight initialization establishes the initial numerical conditions under which backpropagation operates. Initializing every weight to the same value can prevent neurons from developing distinct representations because their gradients may remain identical. Random initialization breaks this symmetry, while Xavier or He initialization can help maintain suitable activation and gradient magnitudes according to the selected activation function and network architecture.

The forward pass of the hidden layer is implemented through matrix multiplication and bias addition. Using NumPy, the operation can be expressed as Z1 = X @ W1 + b1, where the matrix multiplication operator combines input features with trainable weights. NumPy broadcasting automatically expands the bias vector across the batch dimension, allowing every sample to receive the same hidden-layer bias values without explicitly duplicating the vector.

A nonlinear activation function is subsequently applied to the hidden-layer pre-activation matrix. For a sigmoid-based implementation, the activation can be expressed as A1 = 1 / (1 + np.exp(-Z1)). NumPy evaluates this expression element by element across the entire matrix. The resulting activation matrix has the shape (N, H) and represents the intermediate features learned by the hidden layer.

The output layer receives the hidden activation matrix and performs another affine transformation, expressed as Z2 = A1 @ W2 + b2. For a simple sigmoid-based prediction task, the output activation is calculated as A2 = sigmoid(Z2). The resulting prediction matrix has the shape (N, K), enabling the network to process multiple samples simultaneously through a sequence of vectorized mathematical operations.

A loss function evaluates the discrepancy between the predicted outputs and the corresponding target values. One educational choice is the half-squared error averaged across samples, expressed as L = 0.5 × np.sum((A2 - Y) \\\*\\\* 2) / N. Here, Y represents the target matrix. The averaging operation ensures that the overall gradient scale does not increase directly with the number of samples in the batch.

Backpropagation begins by calculating the derivative of the loss with respect to the output activation matrix. For the specified loss function, this derivative is dA2 = (A2 - Y) / N. The division by N incorporates the averaging operation into the gradient calculation. Maintaining consistency between the mathematical definition of the loss and its derivative is essential for obtaining correct parameter gradients.

The output activation derivative is calculated using the element-wise sigmoid derivative, expressed as A2 × (1 - A2). Combining this derivative with the incoming loss gradient produces dZ2 = dA2 \\\* A2 \\\* (1 - A2). In NumPy, the multiplication operator performs element-wise multiplication, whereas the matrix multiplication operator performs linear algebra operations. Distinguishing these operators is fundamental to correct backpropagation implementation.

The gradient of the output-layer weight matrix is calculated as dW2 = A1.T @ dZ2, where A1.T represents the transpose of the hidden activation matrix. This matrix multiplication accumulates gradient contributions from every sample in the batch. The resulting gradient matrix has the shape (H, K), matching the dimensions of W2 and allowing each output-layer weight to be updated independently.

The output-layer bias gradient is obtained by summing the pre-activation gradient across the batch dimension. In NumPy, this operation can be expressed as db2 = np.sum(dZ2, axis=0, keepdims=True). The keepdims argument preserves the two-dimensional structure of the resulting bias gradient, ensuring that its shape remains consistent with the original bias vector and simplifying subsequent parameter update operations.

The backward computation continues by propagating gradient information from the output layer toward the hidden layer. The derivative of the loss with respect to the hidden activation matrix is calculated as dA1 = dZ2 @ W2.T. This operation distributes output-layer gradient information across the hidden neurons according to the original output-layer weights, producing a gradient matrix with the shape (N, H).

The hidden-layer activation derivative is calculated using the activation values retained during the forward pass. For a sigmoid activation function, the hidden pre-activation gradient is expressed as dZ1 = dA1 \\\* A1 \\\* (1 - A1). This element-wise calculation applies the chain rule to every hidden neuron and every input sample simultaneously, eliminating the need for individual scalar derivative calculations.

The hidden-layer weight gradient is subsequently calculated as dW1 = X.T @ dZ1, while the hidden-layer bias gradient is calculated as db1 = np.sum(dZ1, axis=0, keepdims=True). These operations aggregate the contributions of all input samples to the hidden-layer parameters. If input gradients are required, they can additionally be calculated as dX = dZ1 @ W1.T using the same mathematical principles.

After all parameter gradients have been calculated, gradient descent can be implemented through direct NumPy array operations. Each parameter is updated by subtracting the product of the learning rate and its corresponding gradient. For example, the output-layer weight update is expressed as W2 = W2 - learning_rate \\\* dW2. Equivalent operations are applied to W1, b1, and b2 to complete the optimization step.

Parameter updates must occur only after the entire backward pass has been completed. Updating W2 before calculating dA1 would cause the hidden-layer gradient to depend on modified weights rather than those used during the original forward computation. Such premature updates violate the mathematical consistency of backpropagation and may introduce subtle errors that are difficult to identify from training loss alone.

A complete NumPy training loop repeatedly performs forward propagation, loss evaluation, backward propagation, and parameter updates. Each iteration calculates predictions using the current parameter values and adjusts those parameters according to the resulting gradients. Recording the loss at regular intervals allows developers to monitor optimization progress and determine whether the implemented network is learning effectively from the available training data.

Mini-batch training extends this implementation by dividing the training dataset into smaller groups of samples. NumPy indexing and slicing can be used to select each mini-batch, while random permutations can shuffle sample order between epochs. The loss and gradient calculations must use the actual number of samples in each batch, particularly when the final batch contains fewer samples than the configured batch size.

Alternative activation functions can be incorporated by modifying the corresponding forward and backward operations. For ReLU, the forward computation uses np.maximum(0, Z), while its backward computation multiplies the incoming gradient by a Boolean mask representing positive pre-activation values. This modular approach demonstrates how different neural network components can be exchanged while preserving the overall backpropagation structure.

Classification networks can also employ softmax activation combined with categorical cross-entropy loss. For numerical stability, the maximum logit within each sample is subtracted before exponentiation. When targets are represented as normalized distributions and the loss is averaged across samples, the combined output gradient simplifies to dZ2 = (A2 - Y) / N, avoiding explicit construction of the softmax Jacobian matrix.

Numerical stability requires particular attention because NumPy does not automatically provide all the protective mechanisms available in specialized deep learning frameworks. Large exponential arguments can cause overflow, while extremely small values may underflow. Stable activation implementations, suitable numerical precision, appropriate initialization, and controlled learning rates help prevent invalid numerical values from disrupting forward and backward computations.

Gradient checking is an essential validation technique for manually implemented NumPy neural networks. Individual parameter values can be perturbed by a small positive and negative amount, and the corresponding loss values can be evaluated. The resulting finite-difference approximation is compared with the analytical gradient obtained through backpropagation. Agreement within a reasonable numerical tolerance provides evidence that the derivative implementation is correct.

A well-structured implementation should separate parameter initialization, forward propagation, loss calculation, backward propagation, and optimization into reusable functions or classes. Intermediate values required during differentiation can be stored in a dedicated cache. This modular organization improves readability, simplifies debugging, and provides a foundation for extending the implementation to deeper architectures, additional activation functions, and alternative optimization algorithms.

Ultimately, implementing backpropagation with NumPy connects mathematical theory with executable numerical computation. It reveals how matrix multiplication, element-wise differentiation, broadcasting, gradient accumulation, and parameter updates cooperate within a complete neural network training workflow. Mastering these operations establishes the technical foundation for understanding automatic differentiation, implementing custom neural network layers, and developing reliable deep learning systems.

NumPy를 사용한 역전파 구현(Backpropagation with NumPy)은 수학적 유도(Mathematical Derivation)에서 계산 기반 신경망 개발(Computational Neural Network Development)로 전환하기 위한 실용적인 접근 방식을 제공한다. 기울기(Gradient)를 자동으로 계산하는 현대 심층 학습 프레임워크(Deep Learning Framework)와 달리 NumPy에서는 개발자가 순방향 연산(Forward Operation), 국소 미분값(Local Derivative), 기울기 전달(Gradient Propagation), 매개변수 갱신(Parameter Update)을 명시적으로 구현해야 한다. 이러한 접근 방식은 신경망 학습(Neural Network Training)의 기반이 되는 수학적 및 계산적 메커니즘에 대한 상세한 이해를 확립한다.

NumPy는 효율적인 다차원 배열 연산(Multidimensional Array Operation), 행렬 곱셈(Matrix Multiplication), 브로드캐스팅(Broadcasting), 원소별 수학 함수(Element-wise Mathematical Function)를 제공하기 때문에 교육 목적의 신경망 구현(Educational Neural Network Implementation)에 특히 적합하다. 이러한 기능을 통해 개발자는 광범위한 스칼라 반복문(Scalar Loop)을 사용하는 대신 간결한 수학적 연산으로 신경망 계산을 표현할 수 있다. 벡터화 구현(Vectorized Implementation)은 이론적인 미분 규칙(Differentiation Rule)이 효율적인 수치 알고리즘(Numerical Algorithm)으로 어떻게 변환되는지도 보여준다.

기본적인 구현은 입력층(Input Layer), 은닉층(Hidden Layer), 출력층(Output Layer)을 포함하는 완전 연결 신경망(Fully Connected Neural Network)에서 시작할 수 있다. 은닉층은 아핀 변환(Affine Transformation)을 수행한 후 비선형 활성화 함수(Nonlinear Activation Function)를 적용하며, 출력층은 선택된 학습 작업(Learning Task)에 적합한 예측값(Prediction)을 생성한다. 각각의 계층은 자체 가중치 행렬(Weight Matrix)과 편향 벡터(Bias Vector)를 유지하며, 이러한 값은 학습 과정에서 최적화되는 학습 가능 매개변수(Trainable Parameter)를 구성한다.

입력 데이터(Input Data)는 각각의 행(Row)이 개별 샘플(Sample)에 대응하고 각각의 열(Column)이 입력 특징(Input Feature)에 대응하는 2차원 NumPy 배열(Two-dimensional NumPy Array)로 표현해야 한다. N개의 샘플과 D개의 입력 특징을 포함하는 배치(Batch)의 경우 입력 행렬(Input Matrix) X는 (N, D)의 형태(Shape)를 갖는다. 은닉층이 H개의 뉴런(Neuron)을 포함한다면 가중치 행렬 W1은 (D, H)의 형태를 가지며, 편향 벡터 b1은 (1, H)의 형태로 표현할 수 있다.

출력층은 동일한 차원 규칙(Dimensional Convention)을 따른다. 신경망이 각각의 입력 샘플에 대해 K개의 출력값(Output Value)을 생성한다면 가중치 행렬 W2는 (H, K)의 형태를 가지며, 편향 벡터 b2는 (1, K)의 형태를 갖는다. 잘못된 행렬 방향(Matrix Orientation), 브로드캐스팅 연산(Broadcasting Operation), 또는 축소 연산 차원(Reduction Dimension)은 수학적으로 잘못된 기울기를 생성할 수 있으므로 구현 전체에서 일관된 텐서 차원(Tensor Dimension)을 유지하는 것이 필수적이다.

가중치 초기화(Weight Initialization)는 역전파(Backpropagation)가 작동하는 초기 수치 조건(Initial Numerical Condition)을 확립한다. 모든 가중치를 동일한 값으로 초기화하면 뉴런의 기울기가 동일하게 유지될 수 있으므로 서로 다른 표현(Distinct Representation)을 형성하는 데 방해가 될 수 있다. 무작위 초기화(Random Initialization)는 이러한 대칭성(Symmetry)을 제거하며, 자비에 초기화(Xavier Initialization) 또는 He 초기화(He Initialization)는 선택된 활성화 함수(Activation Function)와 신경망 아키텍처(Neural Network Architecture)에 따라 적절한 활성화값 및 기울기 크기(Gradient Magnitude)를 유지하는 데 도움이 된다.

은닉층의 순전파(Forward Pass)는 행렬 곱셈과 편향 덧셈(Bias Addition)을 통해 구현된다. NumPy를 사용하면 이러한 연산은 Z1 = X @ W1 + b1로 표현할 수 있으며, 행렬 곱셈 연산자(Matrix Multiplication Operator)는 입력 특징과 학습 가능 가중치(Trainable Weight)를 결합한다. NumPy의 브로드캐스팅은 배치 차원(Batch Dimension)에 걸쳐 편향 벡터를 자동으로 확장하므로 벡터를 명시적으로 복제하지 않고도 모든 샘플에 동일한 은닉층 편향값(Hidden-layer Bias Value)을 적용할 수 있다.

이후 은닉층의 활성화 이전 행렬(Pre-activation Matrix)에 비선형 활성화 함수를 적용한다. 시그모이드 기반 구현(Sigmoid-based Implementation)의 경우 활성화 연산은 A1 = 1 / (1 + np.exp(-Z1))로 표현할 수 있다. NumPy는 전체 행렬에 걸쳐 이러한 표현을 원소별(Element-wise)로 계산한다. 이렇게 생성된 활성화 행렬(Activation Matrix)은 (N, H)의 형태를 가지며, 은닉층에서 학습되는 중간 특징(Intermediate Feature)을 나타낸다.

출력층은 은닉 활성화 행렬(Hidden Activation Matrix)을 입력으로 전달받아 Z2 = A1 @ W2 + b2로 표현되는 또 다른 아핀 변환을 수행한다. 단순한 시그모이드 기반 예측 작업(Sigmoid-based Prediction Task)의 경우 출력 활성화값(Output Activation)은 A2 = sigmoid(Z2)로 계산된다. 이렇게 생성된 예측 행렬(Prediction Matrix)은 (N, K)의 형태를 가지며, 신경망이 연속적인 벡터화 수학 연산(Vectorized Mathematical Operation)을 통해 여러 샘플을 동시에 처리할 수 있도록 한다.

손실 함수(Loss Function)는 예측 출력값(Predicted Output)과 이에 대응하는 목표값(Target Value) 사이의 차이를 평가한다. 교육 목적에 적합한 방법 중 하나는 샘플 전체에 대해 평균을 계산하는 절반 제곱 오차(Half-squared Error)이며, L = 0.5 × np.sum((A2 - Y) \\\*\\\* 2) / N으로 표현된다. 여기서 Y는 목표 행렬(Target Matrix)을 나타낸다. 평균 연산(Averaging Operation)은 전체 기울기의 크기(Gradient Scale)가 배치에 포함된 샘플 수에 직접적으로 비례하여 증가하지 않도록 한다.

역전파는 출력 활성화 행렬(Output Activation Matrix)에 대한 손실의 미분값을 계산하는 것에서 시작된다. 지정된 손실 함수의 경우 이러한 미분값은 dA2 = (A2 - Y) / N으로 표현된다. N으로 나누는 연산은 평균 연산을 기울기 계산(Gradient Computation)에 반영한다. 정확한 매개변수 기울기(Parameter Gradient)를 얻기 위해서는 손실의 수학적 정의(Mathematical Definition)와 이에 대응하는 미분값 사이의 일관성(Consistency)을 유지하는 것이 필수적이다.

출력 활성화 함수의 미분값(Output Activation Derivative)은 A2 × (1 - A2)로 표현되는 원소별 시그모이드 미분(Element-wise Sigmoid Derivative)을 사용하여 계산한다. 이러한 미분값을 전달받은 손실 기울기(Incoming Loss Gradient)와 결합하면 dZ2 = dA2 \\\* A2 \\\* (1 - A2)가 된다. NumPy에서 곱셈 연산자(Multiplication Operator)는 원소별 곱셈(Element-wise Multiplication)을 수행하는 반면, 행렬 곱셈 연산자는 선형대수 연산(Linear Algebra Operation)을 수행한다. 이러한 연산자를 구분하는 것은 정확한 역전파 구현에 필수적이다.

출력층 가중치 행렬(Output-layer Weight Matrix)의 기울기는 dW2 = A1.T @ dZ2로 계산되며, 여기서 A1.T는 은닉 활성화 행렬의 전치 행렬(Transposed Matrix)을 나타낸다. 이러한 행렬 곱셈은 배치에 포함된 모든 샘플의 기울기 기여도(Gradient Contribution)를 누적한다. 이렇게 생성된 기울기 행렬(Gradient Matrix)은 W2의 차원과 일치하는 (H, K)의 형태를 가지며, 각각의 출력층 가중치(Output-layer Weight)를 독립적으로 갱신할 수 있도록 한다.

출력층 편향 기울기(Output-layer Bias Gradient)는 배치 차원에 걸쳐 활성화 이전 기울기(Pre-activation Gradient)를 합산하여 얻는다. NumPy에서 이러한 연산은 db2 = np.sum(dZ2, axis=0, keepdims=True)로 표현할 수 있다. keepdims 인자(Argument)는 계산된 편향 기울기의 2차원 구조(Two-dimensional Structure)를 유지함으로써 원래 편향 벡터와 형태가 일치하도록 하며, 이후 매개변수 갱신 연산을 단순화한다.

역방향 계산(Backward Computation)은 출력층에서 은닉층 방향으로 기울기 정보를 전달하면서 계속된다. 은닉 활성화 행렬에 대한 손실의 미분값은 dA1 = dZ2 @ W2.T로 계산된다. 이러한 연산은 원래 출력층 가중치에 따라 출력층의 기울기 정보를 은닉 뉴런(Hidden Neuron) 전체에 분배하며, (N, H)의 형태를 갖는 기울기 행렬을 생성한다.

은닉층 활성화 함수의 미분값(Hidden-layer Activation Derivative)은 순전파 과정에서 유지된 활성화값(Activation Value)을 사용하여 계산한다. 시그모이드 활성화 함수(Sigmoid Activation Function)의 경우 은닉층의 활성화 이전 기울기는 dZ1 = dA1 \\\* A1 \\\* (1 - A1)로 표현된다. 이러한 원소별 계산(Element-wise Computation)은 모든 은닉 뉴런과 모든 입력 샘플에 연쇄 법칙(Chain Rule)을 동시에 적용하므로 개별적인 스칼라 미분 계산(Scalar Derivative Computation)의 필요성을 제거한다.

이후 은닉층 가중치 기울기(Hidden-layer Weight Gradient)는 dW1 = X.T @ dZ1로 계산되며, 은닉층 편향 기울기(Hidden-layer Bias Gradient)는 db1 = np.sum(dZ1, axis=0, keepdims=True)로 계산된다. 이러한 연산은 은닉층 매개변수(Hidden-layer Parameter)에 대한 모든 입력 샘플의 기여도를 집계한다. 입력 기울기(Input Gradient)가 필요한 경우 동일한 수학적 원리를 사용하여 dX = dZ1 @ W1.T로 추가적인 계산을 수행할 수 있다.

모든 매개변수 기울기가 계산되면 직접적인 NumPy 배열 연산(Array Operation)을 통해 경사 하강법(Gradient Descent)을 구현할 수 있다. 각각의 매개변수는 현재 값에서 학습률(Learning Rate)과 대응하는 기울기의 곱을 빼는 방식으로 갱신된다. 예를 들어 출력층 가중치 갱신(Output-layer Weight Update)은 W2 = W2 - learning_rate \\\* dW2로 표현된다. 동일한 연산을 W1, b1, b2에 적용하여 최적화 단계(Optimization Step)를 완료한다.

매개변수 갱신은 전체 역전파 과정(Backward Pass)이 완료된 이후에만 수행해야 한다. dA1을 계산하기 전에 W2를 갱신하면 은닉층 기울기가 원래 순방향 계산(Forward Computation)에 사용된 가중치가 아닌 수정된 가중치(Modified Weight)에 의존하게 된다. 이러한 조기 갱신(Premature Update)은 역전파의 수학적 일관성(Mathematical Consistency)을 위반하며, 학습 손실(Training Loss)만으로는 식별하기 어려운 미묘한 오류(Subtle Error)를 발생시킬 수 있다.

완전한 NumPy 학습 반복문(NumPy Training Loop)은 순방향 전달(Forward Propagation), 손실 평가(Loss Evaluation), 역방향 전달(Backward Propagation), 매개변수 갱신을 반복적으로 수행한다. 각각의 반복 단계(Iteration)는 현재 매개변수 값을 사용하여 예측값을 계산하고, 생성된 기울기에 따라 해당 매개변수를 조정한다. 일정한 간격으로 손실값(Loss Value)을 기록하면 개발자가 최적화 진행 상황(Optimization Progress)을 모니터링하고 구현된 신경망이 사용 가능한 학습 데이터(Training Data)로부터 효과적으로 학습하고 있는지를 판단할 수 있다.

미니 배치 학습(Mini-batch Training)은 학습 데이터세트(Training Dataset)를 더 작은 샘플 그룹으로 분할함으로써 이러한 구현을 확장한다. NumPy의 인덱싱(Indexing)과 슬라이싱(Slicing)을 사용하여 각각의 미니 배치(Mini-batch)를 선택할 수 있으며, 무작위 순열(Random Permutation)을 통해 에포크(Epoch) 사이에서 샘플 순서를 섞을 수 있다. 손실 및 기울기 계산은 각각의 배치에 포함된 실제 샘플 수를 사용해야 하며, 특히 마지막 배치(Final Batch)가 설정된 배치 크기(Batch Size)보다 적은 수의 샘플을 포함하는 경우 이러한 처리가 중요하다.

대안적인 활성화 함수(Alternative Activation Function)는 대응하는 순방향 및 역방향 연산을 수정하여 통합할 수 있다. 정류 선형 유닛(Rectified Linear Unit, ReLU)의 경우 순방향 계산은 np.maximum(0, Z)를 사용하며, 역방향 계산은 전달받은 기울기에 양의 활성화 이전 값을 나타내는 불리언 마스크(Boolean Mask)를 곱한다. 이러한 모듈형 접근 방식(Modular Approach)은 전체 역전파 구조(Backpropagation Structure)를 유지하면서 서로 다른 신경망 구성 요소(Neural Network Component)를 어떻게 교체할 수 있는지를 보여준다.

분류 신경망(Classification Neural Network)은 소프트맥스 활성화 함수(Softmax Activation Function)와 범주형 교차 엔트로피 손실(Categorical Cross-entropy Loss)을 결합하여 사용할 수도 있다. 수치적 안정성(Numerical Stability)을 확보하기 위해 지수 연산(Exponentiation)을 수행하기 전에 각각의 샘플에서 최대 로짓값(Maximum Logit)을 뺀다. 목표값이 정규화된 분포(Normalized Distribution)로 표현되고 손실이 샘플 전체에 걸쳐 평균화되는 경우, 결합된 출력 기울기(Combined Output Gradient)는 dZ2 = (A2 - Y) / N으로 단순화되므로 소프트맥스 야코비안 행렬(Softmax Jacobian Matrix)을 명시적으로 구성할 필요가 없다.

NumPy는 전문적인 심층 학습 프레임워크(Specialized Deep Learning Framework)에서 제공하는 모든 보호 메커니즘(Protective Mechanism)을 자동으로 제공하지 않기 때문에 수치적 안정성에 특별한 주의를 기울여야 한다. 지수 함수의 인자(Exponential Argument)가 지나치게 크면 오버플로(Overflow)가 발생할 수 있으며, 극도로 작은 값은 언더플로(Underflow)를 발생시킬 수 있다. 안정적인 활성화 함수 구현(Stable Activation Implementation), 적절한 수치 정밀도(Numerical Precision), 적절한 초기화(Initialization), 제어된 학습률(Controlled Learning Rate)은 유효하지 않은 수치값(Invalid Numerical Value)이 순방향 및 역방향 계산을 방해하는 것을 예방하는 데 도움이 된다.

기울기 검증(Gradient Checking)은 수동으로 구현된 NumPy 신경망을 검증하기 위한 필수적인 기술이다. 개별 매개변수 값에 작은 양의 변화와 음의 변화(Perturbation)를 적용하고, 이에 대응하는 손실값을 평가할 수 있다. 이렇게 얻어진 유한 차분 근사(Finite-difference Approximation)는 역전파를 통해 계산된 해석적 기울기(Analytical Gradient)와 비교된다. 합리적인 수치 허용 오차(Numerical Tolerance) 범위 내에서 두 값이 일치한다면 미분 구현(Derivative Implementation)이 정확하다는 근거를 제공한다.

잘 구조화된 구현(Well-structured Implementation)은 매개변수 초기화(Parameter Initialization), 순방향 전달, 손실 계산(Loss Computation), 역방향 전달, 최적화(Optimization)를 재사용 가능한 함수(Reusable Function) 또는 클래스(Class)로 분리해야 한다. 미분 과정에서 필요한 중간값(Intermediate Value)은 전용 캐시(Dedicated Cache)에 저장할 수 있다. 이러한 모듈형 구성(Modular Organization)은 가독성(Readability)을 향상시키고 디버깅(Debugging)을 단순화하며, 더욱 깊은 아키텍처(Deeper Architecture), 추가적인 활성화 함수, 대안적인 최적화 알고리즘(Alternative Optimization Algorithm)으로 구현을 확장하기 위한 기반을 제공한다.

궁극적으로 NumPy를 사용한 역전파 구현은 수학적 이론(Mathematical Theory)과 실행 가능한 수치 계산(Executable Numerical Computation)을 연결한다. 이러한 구현은 행렬 곱셈, 원소별 미분(Element-wise Differentiation), 브로드캐스팅, 기울기 누적(Gradient Accumulation), 매개변수 갱신이 완전한 신경망 학습 작업 흐름(Neural Network Training Workflow) 내부에서 어떻게 상호 협력하는지를 보여준다. 이러한 연산을 숙달하는 것은 자동 미분(Automatic Differentiation)을 이해하고, 사용자 정의 신경망 계층(Custom Neural Network Layer)을 구현하며, 신뢰성 높은 심층 학습 시스템(Reliable Deep Learning System)을 개발하기 위한 기술적 기반(Technical Foundation)을 확립한다.

## 04.06 Autograd in Modern Frameworks [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

Automatic differentiation, commonly referred to as autograd, is a fundamental capability of modern deep learning frameworks that enables neural networks to calculate gradients without requiring developers to manually implement every derivative expression. By systematically applying the chain rule to supported computational operations, automatic differentiation connects mathematical model definitions with efficient gradient-based optimization and large-scale neural network training.

Traditional manual backpropagation requires explicit implementation of forward computations, activation derivatives, parameter gradients, and gradient propagation between layers. Although this approach provides valuable mathematical insight, its complexity increases substantially as network architectures become deeper and more interconnected. Automatic differentiation addresses this challenge by automating derivative calculations while preserving the mathematical principles established through manual backpropagation.

Automatic differentiation differs fundamentally from numerical differentiation and symbolic differentiation. Numerical differentiation approximates derivatives by evaluating changes in function outputs after small input perturbations. Symbolic differentiation manipulates mathematical expressions to generate derivative formulas. Automatic differentiation instead evaluates derivatives through elementary computational operations, providing results that are accurate within the limitations of numerical arithmetic.

The mathematical foundation of automatic differentiation is the decomposition of complex functions into simpler operations with known derivative rules. Addition, multiplication, matrix multiplication, exponentiation, activation functions, and tensor transformations each possess corresponding differentiation procedures. By combining these local derivative rules through the chain rule, frameworks calculate gradients for complex neural network architectures without requiring complete symbolic derivative expressions.

Modern automatic differentiation systems generally support forward-mode differentiation, reverse-mode differentiation, or a combination of both. Forward-mode differentiation propagates derivative information alongside the original computation, while reverse-mode differentiation propagates sensitivities backward from selected outputs. The appropriate mode depends on the relationship between the number of input variables and the number of output variables involved in the differentiation problem.

Reverse-mode automatic differentiation is particularly suitable for neural network training because most learning objectives produce a scalar loss while models contain numerous trainable parameters. A single reverse differentiation procedure can calculate gradients with respect to all relevant parameters. This approach avoids independently evaluating the derivative associated with each parameter, making large-scale gradient-based learning computationally practical.

Computational graphs provide an important conceptual representation of automatic differentiation. During forward computation, mathematical operations establish dependencies between input tensors, trainable parameters, intermediate values, and outputs. Automatic differentiation systems record or transform these computational relationships, allowing backward derivative rules to be applied in an appropriate dependency order when gradient calculation is requested.

In PyTorch, the automatic differentiation mechanism is integrated into tensor operations through the autograd system. Tensors that require differentiation can be created with the requires_grad attribute enabled. Supported operations involving these tensors establish backward dependencies during execution. The resulting tensors contain information that enables PyTorch to trace their mathematical relationships and calculate gradients when the backward computation is initiated.

A simple PyTorch example can be constructed using a scalar tensor x with the value 3.0 and requires_grad=True. If the expression y = x \\\*\\\* 2 + 2 \\\* x + 1 is evaluated, the resulting value is 16.0. Calling y.backward() initiates reverse-mode differentiation. The derivative is subsequently available through x.grad, which contains the value 8.0, corresponding to the analytical derivative of the original expression.

The same mechanism extends naturally to multidimensional neural network computations. A PyTorch model defines its forward operations using supported tensor functions and trainable parameters. After calculating predictions and evaluating a scalar loss, calling loss.backward() propagates gradients through the recorded computational dependencies. Each participating trainable parameter receives its corresponding gradient, eliminating the need for manually implemented layer-specific backward calculations.

PyTorch generally accumulates gradients into the gradient buffers associated with leaf tensors. Consequently, repeatedly calling backward without clearing existing parameter gradients can produce accumulated values from multiple computations. During conventional training, optimizer.zero_grad() is typically called before the next backward computation. Intentional gradient accumulation, however, can support training with multiple smaller batches under limited memory conditions.

The optimizer remains conceptually separate from the automatic differentiation mechanism. Autograd calculates gradients, while an optimizer such as stochastic gradient descent or Adam determines how those gradients modify trainable parameters. A typical training iteration therefore includes clearing existing gradients, performing the forward pass, calculating the loss, invoking backward differentiation, and executing optimizer.step() to update the model parameters.

TensorFlow provides automatic differentiation through its GradientTape mechanism, which records supported operations performed within a designated computational context. Trainable variables are generally watched automatically when accessed by the tape. After the forward computation and loss evaluation are completed, the tape.gradient() method calculates derivatives with respect to selected variables, providing a flexible interface for implementing customized training procedures.

For example, a TensorFlow variable x can be initialized with the value 3.0. Within a GradientTape context, the expression y = x \\\*\\\* 2 + 2 \\\* x + 1 is evaluated. Calling tape.gradient(y, x) returns the derivative value 8.0. Unlike PyTorch\'s conventional backward interface, this procedure directly returns the requested gradient rather than relying on accumulation into a persistent parameter gradient buffer.

TensorFlow also integrates automatic differentiation into higher-level Keras training workflows. When a model is configured with an appropriate loss function and optimizer, the model.fit() interface manages forward computation, gradient calculation, and parameter updates internally. Developers can nevertheless implement custom training loops with GradientTape when specialized objectives, multiple models, or unconventional optimization strategies require more explicit computational control.

JAX approaches automatic differentiation through transformations applied to numerical functions. Rather than primarily exposing gradient tracking through mutable tensor attributes, JAX provides functional interfaces such as jax.grad, jax.value_and_grad, and jax.vjp. These transformations construct derivative computations from compatible functions, supporting a programming model that emphasizes explicit inputs, outputs, parameter structures, and composable numerical transformations.

A simple JAX example defines a function f(x) = x \\\*\\\* 2 + 2 \\\* x + 1. Applying jax.grad(f) creates another function that evaluates the derivative of f with respect to its input. Evaluating this derivative function at x = 3.0 returns 8.0. The jax.value_and_grad transformation can additionally return both the original function value and its gradient, making it particularly useful for loss evaluation during neural network training.

JAX integrates automatic differentiation with transformations for just-in-time compilation and vectorized computation. The jax.jit transformation can compile compatible numerical functions, while jax.vmap can apply functions across batched inputs. Combining these transformations with differentiation enables efficient execution of complex learning algorithms, although developers must respect the functional programming and tracing constraints associated with the selected execution strategy.

Modern automatic differentiation frameworks differ in how they represent and execute computational dependencies. PyTorch commonly records backward relationships during eager execution, TensorFlow supports both eager execution and traced computational functions, and JAX relies extensively on function transformations and tracing. Despite these implementation differences, all three frameworks fundamentally apply differentiation rules to mathematical operations and their associated computational dependencies.

Gradient tracking does not need to remain active for every computation. During inference, evaluation, or frozen feature extraction, disabling unnecessary differentiation can reduce memory consumption and computational overhead. PyTorch provides mechanisms such as torch.no_grad() and tensor detachment, TensorFlow provides tf.stop_gradient(), and JAX provides jax.lax.stop_gradient(). These mechanisms establish explicit boundaries within the differentiation process.

Unintentional interruption of gradient tracking is a common source of neural network implementation errors. Converting differentiable tensors into ordinary numerical arrays, detaching intermediate representations, or performing unsupported operations can disconnect parameters from the final loss. Consequently, developers must understand which operations preserve differentiation dependencies and which operations deliberately or unintentionally prevent gradients from propagating through the computational structure.

Automatic differentiation also requires careful management of intermediate values. Many backward rules depend on activations, inputs, or other quantities generated during the forward pass. Retaining these values increases memory consumption during training. Activation checkpointing and rematerialization techniques reduce memory requirements by recomputing selected intermediate operations during differentiation, exchanging additional computational effort for improved memory efficiency.

Advanced automatic differentiation interfaces support vector-Jacobian products, Jacobian-vector products, and higher-order derivatives. These capabilities are useful for sensitivity analysis, second-order optimization, meta-learning, physics-informed neural networks, and scientific machine learning. However, differentiating gradient computations themselves can introduce substantial memory and computational requirements, making appropriate differentiation strategies important for practical implementation.

Custom differentiation rules allow developers to extend automatic differentiation beyond standard framework operations. PyTorch supports custom autograd functions, TensorFlow provides custom gradient mechanisms, and JAX supports custom vector-Jacobian and Jacobian-vector product definitions. These interfaces are particularly valuable when integrating specialized numerical algorithms, external computational kernels, or mathematically optimized backward procedures into differentiable neural network architectures.

Automatic differentiation does not guarantee that a model\'s gradients are useful, numerically stable, or mathematically appropriate for its intended learning objective. Incorrect loss definitions, unstable operations, saturated activation functions, and unintended gradient accumulation can still compromise training. Gradient inspection, numerical gradient checking, and comparisons with manually derived results remain important techniques for validating differentiation behavior and diagnosing implementation problems.

Ultimately, automatic differentiation transforms neural network development by separating mathematical model specification from routine derivative implementation. PyTorch, TensorFlow, and JAX provide different programming interfaces but share the fundamental principles of computational decomposition, local derivative evaluation, and chain rule propagation. Understanding these mechanisms enables developers to use modern frameworks effectively while retaining the mathematical insight required for reliable neural network engineering.

자동 미분(Automatic Differentiation)은 일반적으로 오토그래드(Autograd)라고 불리며, 개발자가 모든 미분 표현식(Derivative Expression)을 수동으로 구현하지 않고도 신경망(Neural Network)의 기울기(Gradient)를 계산할 수 있도록 하는 현대 심층 학습 프레임워크(Deep Learning Framework)의 핵심 기능이다. 지원되는 계산 연산(Computational Operation)에 연쇄 법칙(Chain Rule)을 체계적으로 적용함으로써 자동 미분은 수학적 모델 정의(Mathematical Model Definition)를 효율적인 기울기 기반 최적화(Gradient-based Optimization) 및 대규모 신경망 학습(Large-scale Neural Network Training)과 연결한다.

전통적인 수동 역전파(Manual Backpropagation)는 순방향 계산(Forward Computation), 활성화 함수의 미분값(Activation Derivative), 매개변수 기울기(Parameter Gradient), 계층 간 기울기 전달(Gradient Propagation)을 명시적으로 구현해야 한다. 이러한 접근 방식은 중요한 수학적 통찰(Mathematical Insight)을 제공하지만, 신경망 아키텍처(Neural Network Architecture)가 더욱 깊어지고 상호 연결 구조가 복잡해짐에 따라 구현 복잡성(Implementation Complexity)이 크게 증가한다. 자동 미분은 수동 역전파를 통해 확립된 수학적 원리를 유지하면서 미분 계산(Derivative Computation)을 자동화함으로써 이러한 문제를 해결한다.

자동 미분은 수치 미분(Numerical Differentiation) 및 기호 미분(Symbolic Differentiation)과 근본적으로 다르다. 수치 미분은 입력값에 작은 변화(Input Perturbation)를 적용한 후 함수 출력값의 변화를 평가하여 미분값을 근사한다. 기호 미분은 수학적 표현식(Mathematical Expression)을 조작하여 미분 공식(Derivative Formula)을 생성한다. 반면 자동 미분은 기본 계산 연산(Elementary Computational Operation)을 통해 미분값을 계산하며, 수치 연산(Numerical Arithmetic)의 한계 범위 내에서 정확한 결과를 제공한다.

자동 미분의 수학적 기반(Mathematical Foundation)은 복잡한 함수(Complex Function)를 알려진 미분 규칙(Differentiation Rule)을 갖는 단순한 연산으로 분해하는 것이다. 덧셈(Addition), 곱셈(Multiplication), 행렬 곱셈(Matrix Multiplication), 지수 연산(Exponentiation), 활성화 함수(Activation Function), 텐서 변환(Tensor Transformation)은 각각 대응하는 미분 절차(Differentiation Procedure)를 갖는다. 프레임워크는 이러한 국소 미분 규칙(Local Derivative Rule)을 연쇄 법칙을 통해 결합함으로써 완전한 기호 미분 표현식(Symbolic Derivative Expression)을 필요로 하지 않고도 복잡한 신경망 아키텍처의 기울기를 계산한다.

현대 자동 미분 시스템(Automatic Differentiation System)은 일반적으로 순방향 모드 미분(Forward-mode Differentiation), 역방향 모드 미분(Reverse-mode Differentiation), 또는 두 가지 방식의 조합을 지원한다. 순방향 모드 미분은 원래 계산과 함께 미분 정보를 전달하는 반면, 역방향 모드 미분은 선택된 출력값으로부터 민감도(Sensitivity)를 역방향으로 전달한다. 적절한 미분 모드(Differentiation Mode)는 미분 문제(Differentiation Problem)에 포함된 입력 변수(Input Variable)의 수와 출력 변수(Output Variable)의 수 사이의 관계에 따라 결정된다.

역방향 모드 자동 미분(Reverse-mode Automatic Differentiation)은 대부분의 학습 목적 함수(Learning Objective)가 스칼라 손실(Scalar Loss)을 생성하는 반면 모델은 다수의 학습 가능 매개변수(Trainable Parameter)를 포함하기 때문에 신경망 학습에 특히 적합하다. 단일 역방향 미분 절차(Reverse Differentiation Procedure)를 통해 관련된 모든 매개변수에 대한 기울기를 계산할 수 있다. 이러한 접근 방식은 각각의 매개변수와 관련된 미분값을 독립적으로 계산할 필요성을 제거하여 대규모 기울기 기반 학습(Large-scale Gradient-based Learning)을 계산적으로 실현 가능하게 한다.

계산 그래프(Computational Graph)는 자동 미분에 대한 중요한 개념적 표현(Conceptual Representation)을 제공한다. 순방향 계산 과정에서 수학적 연산은 입력 텐서(Input Tensor), 학습 가능 매개변수, 중간값(Intermediate Value), 출력값(Output Value) 사이의 의존 관계(Dependency)를 형성한다. 자동 미분 시스템은 이러한 계산 관계(Computational Relationship)를 기록하거나 변환함으로써 기울기 계산이 요청될 때 적절한 의존 관계 순서(Dependency Order)에 따라 역방향 미분 규칙(Backward Derivative Rule)을 적용할 수 있도록 한다.

PyTorch에서는 자동 미분 메커니즘(Automatic Differentiation Mechanism)이 오토그래드 시스템(Autograd System)을 통해 텐서 연산(Tensor Operation)에 통합되어 있다. 미분이 필요한 텐서는 requires_grad 속성(Attribute)을 활성화하여 생성할 수 있다. 이러한 텐서를 포함하는 지원 연산은 실행 과정에서 역방향 의존 관계(Backward Dependency)를 형성한다. 생성된 텐서는 PyTorch가 수학적 관계를 추적하고 역방향 계산(Backward Computation)이 시작될 때 기울기를 계산할 수 있도록 하는 정보를 포함한다.

간단한 PyTorch 예제는 3.0의 값을 가지며 requires_grad=True로 설정된 스칼라 텐서(Scalar Tensor) x를 사용하여 구성할 수 있다. 표현식 y = x \\\*\\\* 2 + 2 \\\* x + 1을 계산하면 결과값은 16.0이 된다. y.backward()를 호출하면 역방향 모드 미분이 시작된다. 이후 미분값은 x.grad를 통해 확인할 수 있으며, 해당 속성에는 원래 표현식의 해석적 미분값(Analytical Derivative)에 대응하는 8.0이 저장된다.

동일한 메커니즘은 다차원 신경망 계산(Multidimensional Neural Network Computation)으로 자연스럽게 확장된다. PyTorch 모델은 지원되는 텐서 함수(Tensor Function)와 학습 가능 매개변수를 사용하여 순방향 연산(Forward Operation)을 정의한다. 예측값(Prediction)을 계산하고 스칼라 손실을 평가한 후 loss.backward()를 호출하면 기록된 계산 의존 관계(Computational Dependency)를 통해 기울기가 전달된다. 계산에 참여한 각각의 학습 가능 매개변수는 대응하는 기울기를 전달받으므로 계층별 역방향 계산(Layer-specific Backward Computation)을 수동으로 구현할 필요가 없다.

PyTorch는 일반적으로 리프 텐서(Leaf Tensor)와 관련된 기울기 버퍼(Gradient Buffer)에 기울기를 누적한다. 따라서 기존 매개변수 기울기를 초기화하지 않고 backward를 반복적으로 호출하면 여러 계산에서 생성된 기울기가 누적될 수 있다. 일반적인 학습 과정에서는 다음 역방향 계산을 수행하기 전에 optimizer.zero_grad()를 호출한다. 그러나 의도적인 기울기 누적(Gradient Accumulation)은 제한된 메모리 조건(Limited Memory Condition)에서 여러 개의 작은 배치(Batch)를 사용한 학습을 지원할 수 있다.

최적화 알고리즘(Optimizer)은 개념적으로 자동 미분 메커니즘과 분리되어 있다. 오토그래드는 기울기를 계산하는 반면, 확률적 경사 하강법(Stochastic Gradient Descent, SGD)이나 Adam과 같은 최적화 알고리즘은 이러한 기울기를 사용하여 학습 가능 매개변수를 어떻게 수정할 것인지 결정한다. 따라서 일반적인 학습 반복 단계(Training Iteration)는 기존 기울기 초기화, 순전파(Forward Pass), 손실 계산(Loss Computation), 역방향 미분 호출, 모델 매개변수 갱신을 위한 optimizer.step() 실행으로 구성된다.

TensorFlow는 지정된 계산 컨텍스트(Computational Context) 내부에서 수행되는 지원 연산을 기록하는 기울기 테이프(GradientTape) 메커니즘을 통해 자동 미분을 제공한다. 학습 가능 변수(Trainable Variable)는 일반적으로 테이프에서 접근할 때 자동으로 추적된다. 순방향 계산과 손실 평가(Loss Evaluation)가 완료되면 tape.gradient() 메서드(Method)는 선택된 변수에 대한 미분값을 계산하며, 사용자 정의 학습 절차(Customized Training Procedure)를 구현하기 위한 유연한 인터페이스(Flexible Interface)를 제공한다.

예를 들어 TensorFlow 변수 x를 3.0의 값으로 초기화할 수 있다. GradientTape 컨텍스트 내부에서 표현식 y = x \\\*\\\* 2 + 2 \\\* x + 1을 계산한다. tape.gradient(y, x)를 호출하면 미분값 8.0이 반환된다. PyTorch의 일반적인 역전파 인터페이스(Backward Interface)와 달리 이러한 절차는 지속적으로 유지되는 매개변수 기울기 버퍼(Persistent Parameter Gradient Buffer)에 기울기를 누적하는 방식에 의존하지 않고 요청된 기울기를 직접 반환한다.

TensorFlow는 자동 미분을 상위 수준의 Keras 학습 작업 흐름(Keras Training Workflow)에도 통합한다. 모델이 적절한 손실 함수(Loss Function)와 최적화 알고리즘으로 구성되면 model.fit() 인터페이스는 순방향 계산, 기울기 계산(Gradient Computation), 매개변수 갱신(Parameter Update)을 내부적으로 관리한다. 그러나 특수한 목적 함수(Specialized Objective), 다중 모델(Multiple Model), 또는 비전통적인 최적화 전략(Unconventional Optimization Strategy)이 더욱 명시적인 계산 제어(Computational Control)를 요구하는 경우 개발자는 GradientTape를 사용하여 사용자 정의 학습 반복문(Custom Training Loop)을 구현할 수 있다.

JAX는 수치 함수(Numerical Function)에 적용되는 변환(Transformation)을 통해 자동 미분에 접근한다. 변경 가능한 텐서 속성(Mutable Tensor Attribute)을 통해 기울기 추적(Gradient Tracking)을 주로 제공하는 대신 JAX는 jax.grad, jax.value_and_grad, jax.vjp와 같은 함수형 인터페이스(Functional Interface)를 제공한다. 이러한 변환은 호환 가능한 함수(Compatible Function)로부터 미분 계산을 구성하며, 명시적인 입력과 출력, 매개변수 구조(Parameter Structure), 조합 가능한 수치 변환(Composable Numerical Transformation)을 강조하는 프로그래밍 모델(Programming Model)을 지원한다.

간단한 JAX 예제에서는 함수 f(x) = x \\\*\\\* 2 + 2 \\\* x + 1을 정의한다. jax.grad(f)를 적용하면 입력값에 대한 함수 f의 미분값을 계산하는 또 다른 함수가 생성된다. 이러한 미분 함수(Derivative Function)에 x = 3.0을 입력하여 계산하면 8.0이 반환된다. jax.value_and_grad 변환은 원래 함수의 값과 기울기를 함께 반환할 수도 있으므로 신경망 학습 과정에서 손실 평가를 수행할 때 특히 유용하다.

JAX는 자동 미분을 적시 컴파일(Just-in-time Compilation, JIT) 및 벡터화 계산(Vectorized Computation)을 위한 변환과 통합한다. jax.jit 변환은 호환 가능한 수치 함수를 컴파일할 수 있으며, jax.vmap은 배치 형태의 입력값(Batched Input)에 걸쳐 함수를 적용할 수 있다. 이러한 변환을 미분과 결합하면 복잡한 학습 알고리즘(Learning Algorithm)을 효율적으로 실행할 수 있다. 다만 개발자는 선택된 실행 전략(Execution Strategy)과 관련된 함수형 프로그래밍(Functional Programming) 및 추적 제약 조건(Tracing Constraint)을 준수해야 한다.

현대 자동 미분 프레임워크(Automatic Differentiation Framework)는 계산 의존 관계를 표현하고 실행하는 방식에서 차이를 보인다. PyTorch는 일반적으로 즉시 실행(Eager Execution) 과정에서 역방향 관계(Backward Relationship)를 기록하며, TensorFlow는 즉시 실행과 추적된 계산 함수(Traced Computational Function)를 모두 지원한다. JAX는 함수 변환(Function Transformation)과 추적(Tracing)을 광범위하게 활용한다. 이러한 구현 방식의 차이에도 불구하고 세 프레임워크는 모두 근본적으로 수학적 연산과 이에 관련된 계산 의존 관계에 미분 규칙을 적용한다.

모든 계산에서 기울기 추적을 활성화된 상태로 유지할 필요는 없다. 추론(Inference), 평가(Evaluation), 또는 동결된 특징 추출(Frozen Feature Extraction) 과정에서는 불필요한 미분을 비활성화함으로써 메모리 사용량(Memory Consumption)과 계산 오버헤드(Computational Overhead)를 감소시킬 수 있다. PyTorch는 torch.no_grad()와 텐서 분리(Tensor Detachment)와 같은 메커니즘을 제공하며, TensorFlow는 tf.stop_gradient()를 제공하고, JAX는 jax.lax.stop_gradient()를 제공한다. 이러한 메커니즘은 미분 과정(Differentiation Process) 내부에 명시적인 경계(Explicit Boundary)를 설정한다.

의도하지 않은 기울기 추적 중단(Unintentional Interruption of Gradient Tracking)은 신경망 구현 오류(Neural Network Implementation Error)의 일반적인 원인이다. 미분 가능한 텐서(Differentiable Tensor)를 일반적인 수치 배열(Numerical Array)로 변환하거나, 중간 표현(Intermediate Representation)을 계산 그래프로부터 분리하거나, 지원되지 않는 연산(Unsupported Operation)을 수행하면 매개변수와 최종 손실(Final Loss) 사이의 연결이 끊어질 수 있다. 따라서 개발자는 어떤 연산이 미분 의존 관계(Differentiation Dependency)를 유지하며, 어떤 연산이 의도적 또는 비의도적으로 계산 구조(Computational Structure)를 통한 기울기 전달을 차단하는지 이해해야 한다.

자동 미분은 중간값에 대한 신중한 관리도 요구한다. 많은 역방향 규칙(Backward Rule)은 순전파 과정에서 생성된 활성화값(Activation Value), 입력값(Input Value), 또는 기타 계산값에 의존한다. 이러한 값을 유지하면 학습 과정의 메모리 사용량이 증가한다. 활성화 체크포인팅(Activation Checkpointing)과 재구체화(Rematerialization) 기술은 미분 과정에서 선택된 중간 연산(Intermediate Operation)을 다시 계산함으로써 메모리 요구량(Memory Requirement)을 감소시킨다. 이는 추가적인 계산 비용(Computational Cost)을 감수하는 대신 향상된 메모리 효율성(Memory Efficiency)을 확보하는 방식이다.

고급 자동 미분 인터페이스(Advanced Automatic Differentiation Interface)는 벡터-야코비안 곱(Vector-Jacobian Product, VJP), 야코비안-벡터 곱(Jacobian-vector Product, JVP), 고차 미분(Higher-order Derivative)을 지원한다. 이러한 기능은 민감도 분석(Sensitivity Analysis), 2차 최적화(Second-order Optimization), 메타 학습(Meta-learning), 물리 정보 기반 신경망(Physics-informed Neural Network, PINN), 과학적 기계 학습(Scientific Machine Learning)에 유용하다. 그러나 기울기 계산 자체를 다시 미분하면 상당한 메모리 및 계산 요구량이 발생할 수 있으므로 실제 구현에서는 적절한 미분 전략(Differentiation Strategy)을 선택하는 것이 중요하다.

사용자 정의 미분 규칙(Custom Differentiation Rule)은 개발자가 표준 프레임워크 연산(Standard Framework Operation)을 넘어 자동 미분 기능을 확장할 수 있도록 한다. PyTorch는 사용자 정의 오토그래드 함수(Custom Autograd Function)를 지원하며, TensorFlow는 사용자 정의 기울기 메커니즘(Custom Gradient Mechanism)을 제공하고, JAX는 사용자 정의 벡터-야코비안 곱과 야코비안-벡터 곱의 정의를 지원한다. 이러한 인터페이스는 특수 수치 알고리즘(Specialized Numerical Algorithm), 외부 계산 커널(External Computational Kernel), 또는 수학적으로 최적화된 역방향 절차(Optimized Backward Procedure)를 미분 가능한 신경망 아키텍처(Differentiable Neural Network Architecture)에 통합할 때 특히 유용하다.

자동 미분은 모델의 기울기가 유용하거나 수치적으로 안정적이며, 의도된 학습 목적에 수학적으로 적합하다는 것을 보장하지 않는다. 잘못된 손실 정의(Incorrect Loss Definition), 불안정한 연산(Unstable Operation), 포화된 활성화 함수(Saturated Activation Function), 의도하지 않은 기울기 누적(Unintended Gradient Accumulation)은 여전히 학습 성능을 저하시킬 수 있다. 기울기 검사(Gradient Inspection), 수치적 기울기 검증(Numerical Gradient Checking), 수동으로 유도된 결과(Manually Derived Result)와의 비교는 미분 동작(Differentiation Behavior)을 검증하고 구현 문제(Implementation Problem)를 진단하기 위한 중요한 기술로 유지된다.

궁극적으로 자동 미분은 수학적 모델 명세(Mathematical Model Specification)를 반복적인 미분 구현(Routine Derivative Implementation)으로부터 분리함으로써 신경망 개발(Neural Network Development) 방식을 변화시킨다. PyTorch, TensorFlow, JAX는 서로 다른 프로그래밍 인터페이스(Programming Interface)를 제공하지만, 계산 분해(Computational Decomposition), 국소 미분값 평가(Local Derivative Evaluation), 연쇄 법칙 기반 전달(Chain Rule Propagation)이라는 근본적인 원리를 공유한다. 이러한 메커니즘을 이해하면 개발자는 신뢰성 높은 신경망 공학(Reliable Neural Network Engineering)에 필요한 수학적 통찰을 유지하면서 현대 심층 학습 프레임워크를 효과적으로 활용할 수 있다.

## 04.07 Gradient Checking [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

Gradient checking is a numerical verification technique used to determine whether the gradients calculated by backpropagation are mathematically consistent with the underlying loss function. It provides an independent method for validating analytical derivatives, manually implemented backward operations, and automatic differentiation procedures. This technique is particularly important when developing custom neural network components or investigating unexpected training behavior.

The fundamental principle of gradient checking is to compare an analytical gradient with a numerical approximation of the same derivative. Analytical gradients are obtained through the chain rule and backpropagation, while numerical gradients are estimated by observing how small changes in parameter values influence the loss. Agreement between these independently calculated quantities provides evidence that the differentiation procedure has been implemented correctly.

Consider a neural network whose trainable parameters are collectively represented by a vector theta and whose objective is defined by a scalar loss function L(theta). The derivative associated with an individual parameter describes the local sensitivity of the loss to changes in that parameter. Gradient checking estimates this sensitivity by temporarily modifying one parameter while keeping all other parameters and computational conditions unchanged.

The simplest numerical differentiation method is the forward finite-difference approximation. For a parameter theta_i and a small positive perturbation epsilon, the derivative is approximated as (L(theta_i + epsilon) - L(theta_i)) / epsilon. Although this method is straightforward to implement, its approximation error is generally proportional to epsilon for sufficiently smooth functions, making it less accurate than alternative numerical differentiation methods.

A more reliable approach is the central finite-difference approximation, which evaluates the loss after perturbing a parameter in both positive and negative directions. The numerical gradient is calculated as (L(theta_i + epsilon) - L(theta_i - epsilon)) / (2 × epsilon). For sufficiently smooth functions, the leading approximation error is proportional to the square of epsilon, providing improved accuracy compared with the forward difference method.

The central difference method can be illustrated using a simple scalar function defined as f(x) = x² + 2x + 1. At x = 3, the analytical derivative is f\'(x) = 2x + 2 = 8. Using a perturbation of epsilon = 0.0001, the function is evaluated at x = 3.0001 and x = 2.9999. Dividing the difference between these function values by 0.0002 produces a numerical derivative of approximately 8.

The agreement between the analytical and numerical derivatives in this example demonstrates the basic verification principle. In neural networks, the same procedure is applied to weights, biases, or other differentiable parameters. Unlike symbolic differentiation, gradient checking does not require explicit knowledge of the internal derivative expressions because it estimates gradients directly from changes in the evaluated objective function.

Implementing gradient checking with NumPy requires a function that calculates the loss from a fixed input batch, target values, and a specified collection of model parameters. A separate backward function calculates the analytical gradients using the same inputs and parameters. Both functions must represent the same mathematical objective, including identical activation functions, loss reductions, regularization terms, and numerical conventions.

Neural network parameters are commonly stored as multidimensional weight matrices and bias vectors. To simplify numerical gradient checking, these arrays can be flattened and concatenated into a single parameter vector. The analytical gradients are flattened using exactly the same ordering. A corresponding reconstruction procedure restores the original parameter shapes before each forward evaluation, ensuring consistency between parameter positions and gradient positions.

For each selected parameter, its original value is first recorded. The parameter is temporarily increased by epsilon, and the resulting loss is stored as L_plus. The parameter is then decreased from its original value by epsilon, producing another loss value called L_minus. The numerical gradient is calculated from these two evaluations, after which the original parameter value must be restored before checking another parameter.

In a NumPy implementation, the central difference calculation can be expressed as numerical_grad[i] = (loss_plus - loss_minus) / (2 \\\* epsilon). The index i identifies the parameter being examined. Repeating this procedure across the parameter vector generates a numerical gradient vector that can be compared directly with the analytical gradient vector obtained through manual backpropagation or automatic differentiation.

Restoring parameter values after each numerical evaluation is essential because gradient checking assumes that all derivatives are calculated at the same point in parameter space. Accidentally retaining a perturbed parameter changes the conditions for subsequent evaluations. Using independent parameter copies or carefully restoring original values prevents unintended modifications from introducing misleading differences between analytical and numerical gradients.

The selection of the perturbation magnitude epsilon significantly influences numerical gradient accuracy. If epsilon is excessively large, the finite-difference approximation may fail to represent the local derivative accurately. If epsilon is excessively small, the difference between the evaluated loss values may become comparable to floating-point rounding errors, resulting in numerical cancellation and unreliable gradient estimates.

For double-precision floating-point calculations, perturbation values between approximately 0.00001 and 0.000001 often provide a useful starting point. However, the appropriate value depends on parameter magnitudes, loss scales, function curvature, and numerical precision. Evaluating several perturbation magnitudes can help distinguish genuine differentiation errors from inaccuracies introduced by the numerical approximation itself.

Comparing analytical and numerical gradients requires an appropriate error measurement. Absolute error measures the magnitude of the difference between the two values, but it does not account for their relative scales. A difference of 0.0001 may be insignificant for a gradient with a magnitude of 100, while the same difference may be substantial for a gradient whose expected magnitude is approximately 0.00001.

Relative error provides a scale-aware comparison between analytical and numerical gradients. A commonly used vector-level measurement divides the Euclidean norm of their difference by the sum of their individual Euclidean norms. A small positive constant can be included in the denominator to prevent division by zero. This normalized measurement provides a convenient summary of agreement across multiple parameters.

For smooth, deterministic computations performed using double precision, relative errors below approximately 0.000001 may indicate strong agreement. Larger discrepancies require further investigation, although no universal acceptance threshold applies to every neural network. Individual absolute errors, parameter-level relative errors, numerical precision, and the mathematical properties of the tested operations should also be considered when interpreting verification results.

Gradient checking can reveal numerous implementation errors that may remain undetected during ordinary neural network training. Common examples include incorrect activation derivatives, missing chain rule factors, reversed matrix multiplication orders, incorrect transpositions, and improperly accumulated bias gradients. Errors involving loss normalization and regularization are also frequently identified because they introduce systematic differences between analytical and numerical derivatives.

Loss reduction conventions deserve particular attention during gradient verification. A loss averaged across all output elements produces different gradient scaling from a loss averaged only across input samples. If the forward computation uses a mean reduction while the backward implementation assumes a sum reduction, the resulting gradients will differ by a predictable scaling factor. Both computations must follow precisely the same mathematical definition.

Regularization introduces additional dependencies between trainable parameters and the objective function. For example, an L2 regularization term contributes a derivative proportional to the associated parameter value. If the regularization penalty is included in the evaluated loss but omitted from the analytical backward computation, gradient checking will reveal the discrepancy. The complete objective function must therefore be considered during verification.

Nondifferentiable activation functions introduce special challenges for numerical gradient checking. The rectified linear unit is not differentiable at zero, although frameworks commonly assign a conventional derivative value at this point. If positive and negative perturbations cross the activation boundary, the numerical approximation may differ from the analytical gradient even when the backward implementation follows the intended differentiation convention.

Similar difficulties occur in operations involving maximum selection, absolute values, clipping, and certain pooling functions. Small parameter perturbations can change which computational branch is selected during the forward pass. Gradient checking should therefore avoid nondifferentiable boundaries whenever possible or interpret discrepancies near such boundaries separately from errors occurring within smooth regions of the objective function.

Stochastic operations must also be controlled during gradient verification. Dropout, random data augmentation, and other randomized computations can produce different loss values even when model parameters remain unchanged. Such variations invalidate the assumptions of finite-difference approximation. Disabling stochastic operations or reproducing identical random states across analytical and numerical evaluations helps establish deterministic verification conditions.

Normalization layers require careful handling because their behavior may depend on batch statistics and persistent running estimates. When checking batch normalization gradients in training mode, the same input batch must be used throughout the verification procedure, and unintended updates to running statistics must be prevented or reversed. Analytical and numerical calculations must evaluate the same computational function under equivalent internal conditions.

Gradient checking should generally be performed using higher numerical precision than ordinary neural network training. Single-precision and mixed-precision computations can introduce rounding errors that obscure small differences in loss values. Converting the model parameters, input data, and relevant computations to double precision improves the reliability of finite-difference approximations, particularly when examining small gradient magnitudes.

The computational cost of gradient checking increases with the number of trainable parameters. Central finite-difference verification requires two forward evaluations for each checked parameter. A network containing one million parameters would therefore require two million forward evaluations for exhaustive verification. Consequently, gradient checking is primarily a development and debugging technique rather than a routine operation performed during every training iteration.

For large neural networks, selective gradient checking provides a more practical alternative. Developers can randomly sample parameters from different layers, examine representative weight matrices, or independently verify newly implemented operations. Directional derivative checking offers another efficient approach by perturbing the parameter vector along a selected direction and comparing the numerical result with the inner product of that direction and the analytical gradient.

Modern deep learning frameworks provide specialized utilities for verifying automatic differentiation behavior. PyTorch offers torch.autograd.gradcheck for comparing analytical and numerical derivatives of differentiable functions. TensorFlow provides tf.test.compute_gradient, while JAX includes gradient testing utilities such as jax.test_util.check_grads. These mechanisms are particularly useful when implementing custom differentiation rules and specialized computational operations.

When gradient checking identifies a discrepancy, debugging should proceed by isolating individual computational components. Verifying a single affine transformation, activation function, or loss operation is generally easier than examining an entire network simultaneously. Once individual components have been validated, progressively combining them helps identify errors involving computational dependencies, gradient accumulation, or interactions between layers.

Successful gradient checking establishes local consistency between the implemented backward computation and the evaluated forward objective. However, it does not prove that the objective function is appropriate, that the training dataset is representative, or that optimization will converge successfully. A mathematically correct gradient can still be associated with an unsuitable loss function, poorly conditioned architecture, or ineffective learning strategy.

Ultimately, gradient checking provides an essential connection between mathematical differentiation, numerical verification, and reliable neural network implementation. Together with manual backpropagation, NumPy-based development, and automatic differentiation, it establishes a systematic foundation for validating gradient computations. Applying this technique during development improves implementation reliability and reduces the risk of hidden mathematical errors propagating into complex deep learning systems.

기울기 검증(Gradient Checking)은 역전파(Backpropagation)를 통해 계산된 기울기(Gradient)가 기반이 되는 손실 함수(Loss Function)와 수학적으로 일관성을 갖는지를 판단하기 위한 수치적 검증 기술(Numerical Verification Technique)이다. 이는 해석적 미분값(Analytical Derivative), 수동으로 구현된 역방향 연산(Manually Implemented Backward Operation), 자동 미분 절차(Automatic Differentiation Procedure)를 검증하기 위한 독립적인 방법을 제공한다. 이러한 기술은 사용자 정의 신경망 구성 요소(Custom Neural Network Component)를 개발하거나 예상하지 못한 학습 동작(Training Behavior)을 조사할 때 특히 중요하다.

기울기 검증의 기본 원리(Fundamental Principle)는 해석적 기울기(Analytical Gradient)를 동일한 미분값에 대한 수치적 근삿값(Numerical Approximation)과 비교하는 것이다. 해석적 기울기는 연쇄 법칙(Chain Rule)과 역전파를 통해 얻는 반면, 수치적 기울기(Numerical Gradient)는 매개변수 값의 작은 변화가 손실에 어떠한 영향을 미치는지를 관찰하여 추정한다. 독립적으로 계산된 이러한 두 값의 일치(Agreement)는 미분 절차(Differentiation Procedure)가 올바르게 구현되었다는 근거를 제공한다.

학습 가능 매개변수(Trainable Parameter)가 벡터 theta로 통합되어 표현되고, 목적 함수(Objective Function)가 스칼라 손실 함수(Scalar Loss Function) L(theta)로 정의되는 신경망(Neural Network)을 고려할 수 있다. 개별 매개변수와 관련된 미분값은 해당 매개변수의 변화에 대한 손실의 국소적 민감도(Local Sensitivity)를 설명한다. 기울기 검증은 다른 모든 매개변수와 계산 조건(Computational Condition)을 변경하지 않은 상태에서 하나의 매개변수를 일시적으로 수정하여 이러한 민감도를 추정한다.

가장 단순한 수치 미분 방법(Numerical Differentiation Method)은 전방 유한 차분 근사(Forward Finite-difference Approximation)이다. 매개변수 theta_i와 작은 양의 변화량(Positive Perturbation) epsilon에 대해 미분값은 (L(theta_i + epsilon) - L(theta_i)) / epsilon으로 근사된다. 이러한 방법은 구현하기 쉽지만, 충분히 매끄러운 함수(Smooth Function)의 경우 근사 오차(Approximation Error)가 일반적으로 epsilon에 비례하므로 다른 수치 미분 방법보다 정확도가 낮다.

더욱 신뢰성 높은 접근 방식은 중앙 유한 차분 근사(Central Finite-difference Approximation)이며, 이는 매개변수를 양의 방향과 음의 방향으로 각각 변화시킨 후 손실을 평가한다. 수치적 기울기는 (L(theta_i + epsilon) - L(theta_i - epsilon)) / (2 × epsilon)으로 계산된다. 충분히 매끄러운 함수의 경우 주요 근사 오차(Leading Approximation Error)는 epsilon의 제곱에 비례하므로 전방 차분법(Forward Difference Method)보다 향상된 정확도를 제공한다.

중앙 차분법(Central Difference Method)은 f(x) = x² + 2x + 1로 정의되는 단순한 스칼라 함수(Scalar Function)를 사용하여 설명할 수 있다. x = 3에서 해석적 미분값은 f\'(x) = 2x + 2 = 8이다. epsilon = 0.0001의 변화량(Perturbation)을 사용하면 함수는 x = 3.0001과 x = 2.9999에서 각각 평가된다. 이러한 두 함수값(Function Value)의 차이를 0.0002로 나누면 약 8의 수치적 미분값(Numerical Derivative)을 얻을 수 있다.

이 예제에서 해석적 미분값과 수치적 미분값이 일치하는 것은 기본적인 검증 원리(Verification Principle)를 보여준다. 신경망에서는 동일한 절차가 가중치(Weight), 편향(Bias), 또는 기타 미분 가능한 매개변수(Differentiable Parameter)에 적용된다. 기호 미분(Symbolic Differentiation)과 달리 기울기 검증은 평가된 목적 함수(Evaluated Objective Function)의 변화로부터 기울기를 직접 추정하기 때문에 내부 미분 표현식(Internal Derivative Expression)에 대한 명시적인 지식을 요구하지 않는다.

NumPy를 사용하여 기울기 검증을 구현하려면 고정된 입력 배치(Fixed Input Batch), 목표값(Target Value), 지정된 모델 매개변수(Model Parameter)의 집합으로부터 손실을 계산하는 함수가 필요하다. 별도의 역방향 함수(Backward Function)는 동일한 입력값과 매개변수를 사용하여 해석적 기울기를 계산한다. 두 함수는 동일한 활성화 함수(Activation Function), 손실 축소 연산(Loss Reduction), 정규화 항(Regularization Term), 수치적 규칙(Numerical Convention)을 포함하여 동일한 수학적 목적 함수(Mathematical Objective)를 표현해야 한다.

신경망 매개변수는 일반적으로 다차원 가중치 행렬(Multidimensional Weight Matrix)과 편향 벡터(Bias Vector)로 저장된다. 수치적 기울기 검증을 단순화하기 위해 이러한 배열(Array)을 평탄화(Flattening)하고 연결(Concatenation)하여 하나의 매개변수 벡터(Parameter Vector)로 구성할 수 있다. 해석적 기울기도 정확히 동일한 순서를 사용하여 평탄화한다. 이에 대응하는 재구성 절차(Reconstruction Procedure)는 각각의 순방향 평가(Forward Evaluation) 이전에 원래 매개변수의 형태(Shape)를 복원하여 매개변수 위치와 기울기 위치 사이의 일관성을 보장한다.

선택된 각각의 매개변수에 대해 먼저 원래 값(Original Value)을 기록한다. 매개변수를 일시적으로 epsilon만큼 증가시키고, 이에 따라 생성된 손실을 L_plus로 저장한다. 이후 매개변수를 원래 값에서 epsilon만큼 감소시켜 L_minus라는 또 다른 손실값(Loss Value)을 생성한다. 이러한 두 평가 결과로부터 수치적 기울기를 계산하며, 다음 매개변수를 검증하기 전에 반드시 원래 매개변수 값을 복원해야 한다.

NumPy 구현에서 중앙 차분 계산(Central Difference Computation)은 numerical_grad[i] = (loss_plus - loss_minus) / (2 \\\* epsilon)으로 표현할 수 있다. 인덱스(Index) i는 검증 대상 매개변수를 식별한다. 매개변수 벡터 전체에 걸쳐 이러한 절차를 반복하면 수치적 기울기 벡터(Numerical Gradient Vector)가 생성되며, 이를 수동 역전파(Manual Backpropagation) 또는 자동 미분(Automatic Differentiation)을 통해 얻어진 해석적 기울기 벡터(Analytical Gradient Vector)와 직접 비교할 수 있다.

각각의 수치적 평가(Numerical Evaluation) 이후 매개변수 값을 복원하는 것은 필수적이다. 기울기 검증은 모든 미분값이 매개변수 공간(Parameter Space)의 동일한 지점에서 계산된다고 가정하기 때문이다. 변화가 적용된 매개변수(Perturbed Parameter)를 실수로 유지하면 이후 평가의 조건이 변경된다. 독립적인 매개변수 복사본(Parameter Copy)을 사용하거나 원래 값을 신중하게 복원하면 의도하지 않은 수정(Unintended Modification)으로 인해 해석적 기울기와 수치적 기울기 사이에 잘못된 차이가 발생하는 것을 방지할 수 있다.

변화량의 크기(Perturbation Magnitude) epsilon을 선택하는 것은 수치적 기울기의 정확도(Numerical Gradient Accuracy)에 상당한 영향을 미친다. epsilon이 지나치게 크면 유한 차분 근사(Finite-difference Approximation)가 국소 미분값(Local Derivative)을 정확하게 표현하지 못할 수 있다. 반대로 epsilon이 지나치게 작으면 평가된 손실값 사이의 차이가 부동소수점 반올림 오차(Floating-point Rounding Error)와 유사한 수준이 되어 수치적 상쇄(Numerical Cancellation)와 신뢰하기 어려운 기울기 추정값(Gradient Estimate)을 발생시킬 수 있다.

배정밀도 부동소수점 계산(Double-precision Floating-point Computation)의 경우 약 0.00001에서 0.000001 사이의 변화량이 유용한 초기 설정값(Starting Value)이 될 수 있다. 그러나 적절한 값은 매개변수 크기(Parameter Magnitude), 손실 규모(Loss Scale), 함수의 곡률(Function Curvature), 수치 정밀도(Numerical Precision)에 따라 달라진다. 여러 변화량의 크기를 평가하면 실제 미분 오류(Differentiation Error)와 수치적 근사 자체에서 발생하는 부정확성(Inaccuracy)을 구분하는 데 도움이 된다.

해석적 기울기와 수치적 기울기를 비교하려면 적절한 오차 측정 방법(Error Measurement Method)이 필요하다. 절대 오차(Absolute Error)는 두 값 사이의 차이 크기를 측정하지만, 각각의 상대적 규모(Relative Scale)는 고려하지 않는다. 예를 들어 0.0001의 차이는 크기가 100인 기울기에 대해서는 중요하지 않을 수 있지만, 예상 크기가 약 0.00001인 기울기에 대해서는 상당한 차이가 될 수 있다.

상대 오차(Relative Error)는 해석적 기울기와 수치적 기울기 사이에서 규모를 고려한 비교(Scale-aware Comparison)를 제공한다. 일반적으로 사용되는 벡터 수준 측정 방법(Vector-level Measurement)은 두 기울기 벡터 차이의 유클리드 노름(Euclidean Norm)을 각각의 유클리드 노름의 합으로 나누는 것이다. 분모(Denominator)가 0이 되는 것을 방지하기 위해 작은 양의 상수(Positive Constant)를 추가할 수 있다. 이러한 정규화된 측정값(Normalized Measurement)은 여러 매개변수에 걸친 기울기 일치 수준을 편리하게 요약한다.

배정밀도(Double Precision)를 사용하여 수행되는 매끄럽고 결정론적인 계산(Smooth and Deterministic Computation)의 경우 약 0.000001 미만의 상대 오차는 높은 일치 수준(Strong Agreement)을 나타낼 수 있다. 더 큰 불일치(Discrepancy)는 추가적인 조사가 필요하지만, 모든 신경망에 적용할 수 있는 보편적인 허용 임계값(Universal Acceptance Threshold)은 존재하지 않는다. 검증 결과(Verification Result)를 해석할 때는 개별 절대 오차, 매개변수 수준 상대 오차(Parameter-level Relative Error), 수치 정밀도, 검증 대상 연산의 수학적 특성(Mathematical Property)도 함께 고려해야 한다.

기울기 검증은 일반적인 신경망 학습 과정에서 발견되지 않을 수 있는 다양한 구현 오류(Implementation Error)를 식별할 수 있다. 대표적인 예로는 잘못된 활성화 함수 미분값(Incorrect Activation Derivative), 누락된 연쇄 법칙 인자(Missing Chain Rule Factor), 잘못된 행렬 곱셈 순서(Matrix Multiplication Order), 부정확한 전치 연산(Incorrect Transposition), 부적절하게 누적된 편향 기울기(Bias Gradient)가 있다. 손실 정규화(Loss Normalization) 및 정규화(Regularization)와 관련된 오류도 해석적 미분값과 수치적 미분값 사이에 체계적인 차이(Systematic Difference)를 발생시키기 때문에 빈번하게 식별된다.

손실 축소 연산 규칙(Loss Reduction Convention)은 기울기 검증 과정에서 특별한 주의가 필요하다. 모든 출력 원소(Output Element)에 대해 평균을 계산하는 손실은 입력 샘플(Input Sample)에 대해서만 평균을 계산하는 손실과 서로 다른 기울기 스케일링(Gradient Scaling)을 생성한다. 순방향 계산(Forward Computation)이 평균 축소 연산(Mean Reduction)을 사용하는 반면 역방향 구현(Backward Implementation)이 합계 축소 연산(Sum Reduction)을 가정한다면, 생성된 기울기는 예측 가능한 스케일링 인자(Scaling Factor)만큼 차이가 발생한다. 두 계산은 정확히 동일한 수학적 정의(Mathematical Definition)를 따라야 한다.

정규화(Regularization)는 학습 가능 매개변수와 목적 함수 사이에 추가적인 의존 관계(Additional Dependency)를 도입한다. 예를 들어 L2 정규화 항(L2 Regularization Term)은 관련 매개변수 값에 비례하는 미분값을 추가한다. 정규화 페널티(Regularization Penalty)가 평가된 손실에는 포함되지만 해석적 역방향 계산(Analytical Backward Computation)에서 누락된다면 기울기 검증은 이러한 불일치를 식별할 수 있다. 따라서 검증 과정에서는 전체 목적 함수(Complete Objective Function)를 고려해야 한다.

미분 불가능한 활성화 함수(Nondifferentiable Activation Function)는 수치적 기울기 검증에 특별한 어려움을 발생시킨다. 정류 선형 유닛(Rectified Linear Unit, ReLU)은 0에서 미분할 수 없지만, 프레임워크는 일반적으로 이 지점에 관례적인 미분값(Conventional Derivative Value)을 할당한다. 양의 변화와 음의 변화가 활성화 경계(Activation Boundary)를 통과하면 역방향 구현이 의도된 미분 규칙(Differentiation Convention)을 따르는 경우에도 수치적 근삿값이 해석적 기울기와 다를 수 있다.

최댓값 선택(Maximum Selection), 절댓값(Absolute Value), 클리핑(Clipping), 특정 풀링 함수(Pooling Function)를 포함하는 연산에서도 유사한 어려움이 발생한다. 작은 매개변수 변화(Parameter Perturbation)는 순전파(Forward Pass) 과정에서 선택되는 계산 분기(Computational Branch)를 변경할 수 있다. 따라서 기울기 검증은 가능한 경우 미분 불가능한 경계(Nondifferentiable Boundary)를 피해야 하며, 이러한 경계 근처에서 발생하는 불일치는 목적 함수의 매끄러운 영역(Smooth Region)에서 발생하는 오류와 구분하여 해석해야 한다.

확률적 연산(Stochastic Operation)도 기울기 검증 과정에서 제어되어야 한다. 드롭아웃(Dropout), 무작위 데이터 증강(Random Data Augmentation), 기타 무작위화된 계산(Randomized Computation)은 모델 매개변수가 변경되지 않은 경우에도 서로 다른 손실값을 생성할 수 있다. 이러한 변동(Variation)은 유한 차분 근사의 가정(Assumption)을 무효화한다. 확률적 연산을 비활성화하거나 해석적 평가와 수치적 평가 전체에서 동일한 난수 상태(Random State)를 재현하면 결정론적 검증 조건(Deterministic Verification Condition)을 확립하는 데 도움이 된다.

정규화 계층(Normalization Layer)은 배치 통계량(Batch Statistics)과 지속적으로 유지되는 이동 추정값(Running Estimate)에 따라 동작이 달라질 수 있으므로 신중하게 처리해야 한다. 학습 모드(Training Mode)에서 배치 정규화(Batch Normalization)의 기울기를 검증할 때는 전체 검증 절차에서 동일한 입력 배치를 사용해야 하며, 이동 통계량(Running Statistics)의 의도하지 않은 갱신을 방지하거나 복원해야 한다. 해석적 계산과 수치적 계산은 동일한 내부 조건(Internal Condition)에서 동일한 계산 함수(Computational Function)를 평가해야 한다.

기울기 검증은 일반적인 신경망 학습보다 높은 수치 정밀도를 사용하여 수행하는 것이 바람직하다. 단정밀도(Single Precision) 및 혼합 정밀도(Mixed Precision) 계산은 손실값 사이의 작은 차이를 불분명하게 만드는 반올림 오차(Rounding Error)를 발생시킬 수 있다. 모델 매개변수, 입력 데이터(Input Data), 관련 계산을 배정밀도로 변환하면 유한 차분 근사의 신뢰성(Reliability)을 향상시킬 수 있으며, 특히 작은 크기의 기울기(Gradient Magnitude)를 검증할 때 효과적이다.

기울기 검증의 계산 비용(Computational Cost)은 학습 가능 매개변수의 수에 따라 증가한다. 중앙 유한 차분 검증(Central Finite-difference Verification)은 검증 대상 매개변수마다 두 번의 순방향 평가를 요구한다. 따라서 100만 개의 매개변수를 포함하는 신경망은 전체 검증(Exhaustive Verification)을 위해 200만 번의 순방향 평가가 필요하다. 이러한 이유로 기울기 검증은 모든 학습 반복 단계(Training Iteration)에서 수행되는 일상적인 연산이 아니라 주로 개발 및 디버깅 기술(Development and Debugging Technique)로 활용된다.

대규모 신경망(Large-scale Neural Network)의 경우 선택적 기울기 검증(Selective Gradient Checking)이 더욱 실용적인 대안을 제공한다. 개발자는 서로 다른 계층에서 매개변수를 무작위로 샘플링(Random Sampling)하거나, 대표적인 가중치 행렬을 검사하거나, 새롭게 구현된 연산을 독립적으로 검증할 수 있다. 방향 미분 검증(Directional Derivative Checking)은 매개변수 벡터를 선택된 방향으로 변화시킨 후 수치적 결과를 해당 방향 벡터와 해석적 기울기의 내적(Inner Product)과 비교하는 또 다른 효율적인 접근 방식을 제공한다.

현대 심층 학습 프레임워크(Deep Learning Framework)는 자동 미분 동작(Automatic Differentiation Behavior)을 검증하기 위한 특화된 유틸리티(Specialized Utility)를 제공한다. PyTorch는 미분 가능한 함수(Differentiable Function)의 해석적 미분값과 수치적 미분값을 비교하기 위한 torch.autograd.gradcheck를 제공한다. TensorFlow는 tf.test.compute_gradient를 제공하며, JAX는 jax.test_util.check_grads와 같은 기울기 테스트 유틸리티(Gradient Testing Utility)를 포함한다. 이러한 메커니즘은 사용자 정의 미분 규칙(Custom Differentiation Rule)과 특수 계산 연산(Specialized Computational Operation)을 구현할 때 특히 유용하다.

기울기 검증에서 불일치가 발견되면 개별 계산 구성 요소(Computational Component)를 분리하여 디버깅(Debugging)을 진행해야 한다. 단일 아핀 변환(Affine Transformation), 활성화 함수, 또는 손실 연산(Loss Operation)을 검증하는 것은 일반적으로 전체 신경망을 동시에 검사하는 것보다 쉽다. 개별 구성 요소의 검증이 완료되면 이러한 구성 요소를 점진적으로 결합함으로써 계산 의존 관계(Computational Dependency), 기울기 누적(Gradient Accumulation), 또는 계층 간 상호작용(Interaction Between Layers)과 관련된 오류를 식별할 수 있다.

성공적인 기울기 검증(Successful Gradient Checking)은 구현된 역방향 계산과 평가된 순방향 목적 함수(Forward Objective) 사이의 국소적 일관성(Local Consistency)을 확립한다. 그러나 목적 함수가 적절한지, 학습 데이터세트(Training Dataset)가 충분한 대표성(Representativeness)을 갖는지, 또는 최적화(Optimization)가 성공적으로 수렴(Convergence)할 것인지를 증명하지는 않는다. 수학적으로 정확한 기울기도 부적절한 손실 함수(Unsuitable Loss Function), 수치적 조건이 좋지 않은 아키텍처(Poorly Conditioned Architecture), 또는 비효율적인 학습 전략(Ineffective Learning Strategy)과 관련될 수 있다.

궁극적으로 기울기 검증은 수학적 미분(Mathematical Differentiation), 수치적 검증(Numerical Verification), 신뢰성 높은 신경망 구현(Reliable Neural Network Implementation) 사이의 필수적인 연결 관계를 제공한다. 수동 역전파, NumPy 기반 개발(NumPy-based Development), 자동 미분과 함께 기울기 계산(Gradient Computation)을 검증하기 위한 체계적인 기반(Systematic Foundation)을 확립한다. 개발 과정에서 이러한 기술을 적용하면 구현 신뢰성(Implementation Reliability)을 향상시키고 숨겨진 수학적 오류(Hidden Mathematical Error)가 복잡한 심층 학습 시스템(Complex Deep Learning System)으로 확산될 위험을 감소시킬 수 있다.
