**Volume 18. Neural Networks**

# 06. Optimization for Neural Networks

## 06.00 Optimization Problem in Deep Learning

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

최적화(Optimization)는 신경망(Neural Network)이 무작위로 초기화된 매개변수(Randomly Initialized Parameters)를 복잡한 학습 과제를 해결할 수 있는 기능적 모델(Functional Model)로 변환하는 근본적인 과정이다. 딥러닝(Deep Learning)에서 최적화는 예측 출력(Predicted Outputs)과 목표 결과(Desired Outcomes) 사이의 차이를 측정하는 목적 함수(Objective Function)를 최소화하기 위해 가중치(Weights)와 편향(Biases)을 체계적으로 조정하는 과정이다. 효과적인 최적화가 이루어지지 않으면 정교한 신경망 아키텍처(Neural Network Architecture)도 의미 있는 표현(Representation)을 획득할 수 없다.

딥러닝의 최적화 문제(Optimization Problem)는 데이터 분포(Data Distribution)에 대한 기대 손실(Expected Loss)을 최소화하는 매개변수 구성(Parameter Configuration)을 탐색하는 문제로 정식화할 수 있다. 실제 데이터 분포는 일반적으로 알려져 있지 않으므로, 학습은 사용 가능한 학습 샘플(Training Samples)을 이용하여 목적 함수를 평가하는 경험적 위험 최소화(Empirical Risk Minimization)에 의존한다. 이러한 최적화 문제는 일반화 능력(Generalization Capability)을 유지하면서 충분히 정확한 예측을 생성하는 매개변수를 찾는 것을 목표로 한다.

신경망은 일반적으로 상호 연결된 다수의 계층(Layers)으로 구성되며, 각 계층에는 최종 예측에 영향을 미치는 학습 가능한 매개변수(Trainable Parameters)가 존재한다. 이러한 매개변수는 전체적으로 고차원 매개변수 공간(High-Dimensional Parameter Space)을 정의하며, 가능한 모든 매개변수 구성은 특정한 모델 동작(Model Behavior)에 대응한다. 최적화는 이러한 매개변수 공간을 효율적으로 탐색하여 목적 함수가 상대적으로 낮은 값을 가지면서 유용한 예측 성능(Predictive Performance)을 제공하는 영역을 식별하는 과정이다.

많은 전통적인 최적화 문제와 달리 딥러닝의 목적 함수는 신경망이 여러 비선형 변환(Nonlinear Transformations)을 결합하기 때문에 일반적으로 비볼록(Non-Convex) 특성을 가진다. 비볼록 목적 함수(Non-Convex Objective Function)는 수많은 지역 최솟값(Local Minima), 안장점(Saddle Points), 평탄 영역(Flat Regions), 급경사 골짜기(Steep Valleys)를 포함할 수 있다. 따라서 기존의 해석적 기법(Analytical Techniques)으로는 직접적인 해를 구하기 어려우며, 반복적 수치 최적화(Iterative Numerical Optimization)가 적절한 매개변수 구성을 탐색하는 주요 메커니즘이 된다.

목적 함수(Objective Function)는 학습 알고리즘(Learning Algorithm)이 달성해야 하는 목표를 정의함으로써 신경망 최적화의 수학적 기반(Mathematical Foundation)을 제공한다. 분류 모델(Classification Model)은 일반적으로 교차 엔트로피 손실(Cross-Entropy Loss)을 최소화하며, 회귀 모델(Regression Model)은 평균 제곱 오차(Mean Squared Error) 또는 이와 관련된 목적 함수를 사용한다. 더욱 정교한 응용 분야에서는 여러 손실 구성 요소(Loss Components)와 정규화 항(Regularization Terms)을 결합할 수 있으며, 최적화 알고리즘은 서로 경쟁하는 여러 학습 요구사항 사이의 균형을 동시에 유지해야 한다.

기울기 정보(Gradient Information)는 학습 과정에서 신경망 매개변수를 어떻게 수정해야 하는지를 결정하는 핵심 메커니즘이다. 기울기(Gradient)는 개별 매개변수에 대한 목적 함수의 국소적인 변화율(Local Rate of Change)과 변화 방향(Direction of Change)을 나타낸다. 기울기 기반 최적화 알고리즘(Gradient-Based Optimization Algorithm)은 일반적으로 목적 함수의 값을 감소시키는 방향으로 매개변수를 이동시킴으로써 반복적인 수치 갱신(Numerical Updates)을 통해 모델의 성능을 점진적으로 향상시킨다.

역전파(Backpropagation)는 신경망의 계산 그래프(Computational Graph)를 따라 미분 정보(Derivative Information)를 역방향으로 전달함으로써 효율적인 기울기 계산(Gradient Computation)을 가능하게 한다. 그러나 역전파 자체가 매개변수를 어떻게 갱신할 것인지를 결정하는 것은 아니다. 최적화 알고리즘(Optimization Algorithm)은 계산된 기울기를 해석하고 갱신 규칙(Update Rule)을 적용하여 전체 학습 과정에서 매개변수 수정의 방향(Direction), 크기(Magnitude), 시간적 변화 특성(Temporal Behavior)을 제어한다.

경사 하강법(Gradient Descent)은 목적 함수의 기울기와 반대 방향으로 매개변수를 반복적으로 갱신함으로써 신경망 최적화의 기본적인 접근 방식을 제공한다. 개념적으로는 단순하지만 실제 적용 효과는 최적화 지형(Optimization Landscape)의 특성과 선택된 학습률(Learning Rate)에 크게 의존한다. 대규모 신경망(Large-Scale Neural Networks)은 적절한 수렴 속도(Convergence Speed)와 계산 효율성(Computational Efficiency)을 확보하기 위해 더욱 발전된 경사 하강법의 변형 기법(Variants)을 필요로 하는 경우가 많다.

수백만 개의 샘플과 매개변수가 포함된 환경에서 전체 학습 데이터셋(Training Dataset)에 대한 기울기를 계산하는 것은 지나치게 높은 계산 비용(Computational Cost)을 발생시킬 수 있다. 확률적 경사 하강법(Stochastic Gradient Descent, SGD)은 개별 샘플 또는 학습 데이터의 작은 부분집합(Subset)을 이용하여 기울기를 추정함으로써 이러한 한계를 해결한다. 미니배치 최적화(Mini-Batch Optimization)는 계산 효율성과 기울기 추정 정확도(Gradient Estimation Accuracy) 사이의 실용적인 절충안을 제공하면서 최신 가속기(Accelerators)에서 효과적인 병렬 처리(Parallel Processing)를 가능하게 한다.

학습률(Learning Rate)은 매개변수 갱신의 크기를 결정하며, 최적화 과정에서 가장 영향력이 큰 하이퍼파라미터(Hyperparameter) 중 하나이다. 지나치게 높은 학습률은 진동(Oscillation), 수치적 불안정성(Numerical Instability), 발산(Divergence)을 발생시킬 수 있으며, 지나치게 낮은 학습률은 수렴(Convergence)을 크게 지연시킬 수 있다. 따라서 효과적인 최적화를 위해서는 목적 함수의 국소적 기하 구조(Local Geometry)를 반영하는 적절한 갱신 크기(Update Magnitude)를 선택해야 한다.

모멘텀 기반 최적화(Momentum-Based Optimization)는 이전 매개변수 갱신 정보를 활용함으로써 기존 경사 하강법을 개선한다. 모멘텀(Momentum)은 현재 기울기에만 반응하는 대신 연속적인 반복 과정(Iterations)에 걸쳐 방향 정보(Directional Information)를 누적한다. 이러한 메커니즘은 지속적으로 유리한 방향으로의 이동을 가속하는 동시에 목적 함수가 매개변수 차원(Parameter Dimensions)에 따라 상당한 곡률 차이(Curvature Differences)를 나타내는 영역에서 발생하는 진동을 감소시킬 수 있다.

적응형 최적화 알고리즘(Adaptive Optimization Algorithm)은 개별 매개변수의 유효 학습률(Effective Learning Rate)을 조정함으로써 기울기 크기의 변화에 대응한다. AdaGrad, RMSProp, Adam과 같은 기법은 과거 기울기 통계(Historical Gradient Statistics)를 활용하여 적절한 갱신 크기를 결정한다. AdamW는 추가적으로 가중치 감쇠(Weight Decay)를 기울기 기반 매개변수 갱신(Gradient-Based Parameter Updates)으로부터 분리하며, 현대적인 신경망 학습에서 널리 사용되는 차별화된 정규화(Regularization) 접근 방식을 제공한다.

학습률 스케줄링(Learning Rate Scheduling)은 전체 최적화 과정에서 학습률을 제어된 방식으로 변화시키는 기법이다. 상대적으로 높은 학습률은 적절한 학습 단계에서 탐색(Exploration)을 촉진할 수 있으며, 낮은 학습률은 더욱 정밀한 매개변수 조정(Parameter Refinement)을 지원한다. 학습률 준비 단계(Learning Rate Warmup), 코사인 어닐링(Cosine Annealing), 원사이클 스케줄링(OneCycle Scheduling)과 같은 기법은 탐색, 수렴 속도, 학습 안정성(Training Stability) 사이의 균형을 유지하기 위한 체계적인 메커니즘을 제공한다.

심층 신경망(Deep Neural Network)의 최적화 지형(Optimization Landscape)은 아키텍처 설계(Architectural Design), 활성화 함수(Activation Functions), 매개변수 초기화(Parameter Initialization), 정규화(Normalization), 학습 데이터의 특성에 영향을 받는다. 조건이 불량한 최적화 지형(Ill-Conditioned Optimization Landscape)은 곡률이 크게 다른 여러 방향을 포함할 수 있으며, 이로 인해 균일한 매개변수 갱신(Uniform Parameter Updates)의 효율성이 저하될 수 있다. 이러한 기하학적 특성(Geometric Properties)을 이해하면 동일한 최적화 알고리즘이 서로 다른 신경망 아키텍처에서 상이한 동작을 나타내는 이유를 설명할 수 있다.

안장점(Saddle Point)은 현재 매개변수 구성이 지역 최솟값(Local Minimum)이 아님에도 불구하고 기울기가 매우 작아질 수 있다는 점에서 고차원 최적화(High-Dimensional Optimization)의 중요한 문제를 나타낸다. 이러한 영역은 일시적으로 학습 속도를 저하시키고 최적화 과정이 수렴한 것처럼 보이게 할 수 있다. 확률적 기울기 잡음(Stochastic Gradient Noise), 모멘텀(Momentum), 적응형 최적화 메커니즘(Adaptive Optimization Mechanism)은 신경망이 특정 안장점 영역을 벗어나 목적 함수의 값을 지속적으로 개선하는 데 도움을 줄 수 있다.

기울기 소실(Vanishing Gradients)과 기울기 폭발(Exploding Gradients)은 심층 신경망을 최적화하는 과정에서 추가적인 어려움을 발생시킨다. 기울기 소실은 초기 계층(Earlier Layers)에 전달되는 학습 신호(Learning Signals)의 크기를 감소시키는 반면, 기울기 폭발은 지나치게 큰 매개변수 갱신을 발생시킬 수 있다. 적절한 활성화 함수, 초기화 전략(Initialization Strategies), 정규화 기법(Normalization Techniques), 잔차 연결(Residual Connections), 기울기 클리핑(Gradient Clipping)은 이러한 문제를 완화하고 최적화 안정성(Optimization Stability)을 향상시킬 수 있다.

최적화 효율성(Optimization Efficiency)은 일반화 성능(Generalization Performance)과도 구분되어야 한다. 매우 낮은 학습 손실(Training Loss)을 달성한 신경망이 이전에 관찰하지 못한 데이터(Unseen Data)에 대해서도 반드시 신뢰할 수 있는 예측을 생성하는 것은 아니다. 서로 다른 최적화 알고리즘은 유사한 학습 목적 함수 값을 가지면서도 서로 다른 일반화 특성(Generalization Characteristics)을 나타내는 매개변수 구성으로 수렴할 수 있다. 따라서 최적화 품질(Optimization Quality)을 평가할 때는 학습 손실뿐만 아니라 검증 성능(Validation Performance)도 함께 고려해야 한다.

실제 최적화 문제는 사용 가능한 메모리(Available Memory), 처리량(Processing Throughput), 학습 시간(Training Duration), 수치 정밀도(Numerical Precision)를 포함한 계산 자원의 제약 조건(Computational Constraints)도 고려해야 한다. 큰 배치 크기(Batch Size)는 하드웨어 활용률(Hardware Utilization)을 향상시킬 수 있지만 기울기 잡음(Gradient Noise)과 최적화 동역학(Optimization Dynamics)을 변화시킨다. 혼합 정밀도 연산(Mixed-Precision Computation)과 분산 학습(Distributed Training)은 계산 효율성을 향상시킬 수 있지만, 구현 과정에서 수치적 안정성과 일관된 매개변수 갱신 동작을 유지해야 한다.

성공적인 신경망 최적화를 위해서는 목적 함수(Objective Function), 기울기 계산(Gradient Computation), 최적화 알고리즘 선택(Optimizer Selection), 학습률 구성(Learning Rate Configuration), 아키텍처 특성(Architectural Characteristics)을 종합적으로 고려해야 한다. 딥러닝 공학(Deep Learning Engineering)은 최적화를 독립적인 수학적 절차(Mathematical Procedure)로 취급하기보다는 통합적인 학습 메커니즘(Integrated Training Mechanism)으로 접근한다. 궁극적인 목표는 안정성(Stability), 계산 효율성(Computational Efficiency), 재현성(Reproducibility), 일반화 능력(Generalization Capability)을 갖춘 신경망 모델을 확보하는 것이다.

## 06.01 Gradient Descent [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

경사 하강법(Gradient Descent)은 목적 함수(Objective Function)를 점진적으로 최소화함으로써 신경망(Neural Network)을 학습시키는 기본적인 수치 최적화 알고리즘(Numerical Optimization Algorithm)이다. 이 알고리즘은 학습 가능한 매개변수(Trainable Parameters)에 대한 목적 함수의 기울기(Gradient)를 계산하고, 해당 기울기와 반대 방향으로 매개변수를 갱신하는 방식으로 동작한다. 반복적인 연산(Iterations)을 통해 예측 오차(Prediction Errors)를 감소시키고 모델 성능(Model Performance)을 향상시키는 매개변수 구성(Parameter Configuration)을 탐색한다.

경사 하강법의 수학적 기반(Mathematical Foundation)은 함수의 도함수(Derivative)가 국소적인 변화율(Local Rate of Change)을 나타내는 미분학(Differential Calculus)에서 비롯된다. 여러 변수를 포함하는 함수에서 기울기는 각 변수에 대한 편미분(Partial Derivatives)을 포함하는 벡터(Vector)이다. 유클리드 거리 척도(Euclidean Distance Metric)에서 이러한 벡터는 국소적으로 가장 가파르게 증가하는 방향(Steepest Local Increase)을 가리키며, 음의 기울기(Negative Gradient)는 국소적으로 가장 가파르게 감소하는 방향(Steepest Local Decrease)을 나타낸다.

신경망 학습(Neural Network Training)에서 목적 함수는 일반적으로 예측 출력(Predicted Outputs)과 목표값(Target Values) 사이의 차이를 측정하는 손실 함수(Loss Function)를 이용하여 정의된다. 학습 가능한 모든 가중치(Weights)와 편향(Biases)은 전체적으로 하나의 매개변수 벡터(Parameter Vector)를 구성한다. 경사 하강법은 이러한 매개변수의 작은 변화가 목적 함수에 어떠한 영향을 미치는지를 평가하고, 해당 정보를 활용하여 전체 학습 손실(Training Loss)을 감소시킬 것으로 예상되는 매개변수 수정 방향을 결정한다.

표준 경사 하강법 갱신 규칙(Standard Gradient Descent Update Rule)은 현재 매개변수 벡터에서 학습률(Learning Rate)과 기울기의 곱을 차감하는 방식으로 정의된다. 매개변수를 θ, 목적 함수를 J, 학습률을 η로 표현하면 갱신 규칙은 θ(t+1) = θ(t) − η∇J(θ(t))로 나타낼 수 있다. 이러한 수식은 기울기 정보(Gradient Information), 갱신 크기(Update Magnitude), 신경망 매개변수의 반복적 변화(Iterative Evolution) 사이의 기본적인 관계를 확립한다.

학습률(Learning Rate)은 각 최적화 단계(Optimization Step)의 크기를 결정하는 핵심 하이퍼파라미터(Hyperparameter)이다. 충분히 작은 학습률은 알고리즘이 유리한 영역을 지나치게 초과하지 않으면서 국소적인 하강 방향(Local Descent Direction)을 따라 이동할 수 있도록 한다. 그러나 지나치게 작은 학습률은 비현실적으로 많은 반복 연산을 요구할 수 있다. 반대로 지나치게 높은 학습률은 진동(Oscillation), 불안정한 매개변수 갱신(Unstable Parameter Updates), 또는 완전한 최적화 발산(Optimization Divergence)을 발생시킬 수 있다.

경사 하강법은 일반적으로 매개변수 초기화 전략(Parameter Initialization Strategy)을 통해 설정된 초기 매개변수 구성(Initial Parameter Configuration)에서 시작한다. 신경망은 순전파(Forward Pass)를 수행하여 예측값을 생성하고, 이에 해당하는 손실을 계산한 후 역전파(Backpropagation)를 실행하여 기울기를 획득한다. 이후 최적화 알고리즘(Optimizer)은 이러한 기울기를 이용하여 매개변수를 갱신한다. 이러한 일련의 과정은 사전에 정의된 종료 조건(Stopping Criterion) 또는 계산 자원 한도(Computational Budget)에 도달할 때까지 반복된다.

배치 경사 하강법(Batch Gradient Descent)은 매개변수를 갱신하기 전에 전체 학습 데이터셋(Training Dataset)을 이용하여 목적 함수의 기울기를 계산한다. 모든 학습 샘플(Training Samples)이 기울기 계산에 기여하기 때문에 결과적으로 얻어지는 갱신 방향(Update Direction)은 현재 매개변수 구성에서의 경험적 목적 함수(Empirical Objective)를 정확하게 반영한다. 그러나 매번 매개변수를 갱신할 때마다 전체 데이터셋을 처리하는 것은 상당한 계산 비용(Computational Cost)과 메모리 관리(Memory Management) 문제를 발생시킬 수 있다.

확률적 경사 하강법(Stochastic Gradient Descent, SGD)은 각 반복 단계(Iteration)에서 개별 학습 샘플(Individual Training Sample)을 이용하여 기울기를 추정함으로써 기존 경사 하강법의 접근 방식을 수정한다. 이러한 전략은 개별 갱신에 필요한 계산 비용을 크게 감소시키고 매개변수를 더욱 빈번하게 수정할 수 있도록 한다. 그러나 개별 샘플에서 계산된 기울기는 상당한 분산(Variance)을 나타낼 수 있으므로, 최적화 궤적(Optimization Trajectory)이 일관되고 부드러운 하강 방향을 따르기보다는 불규칙하게 변동할 수 있다.

미니배치 경사 하강법(Mini-Batch Gradient Descent)은 상대적으로 작은 학습 샘플 그룹을 이용하여 기울기를 계산함으로써 전체 배치 최적화(Full-Batch Optimization)와 확률적 최적화(Stochastic Optimization) 사이의 실용적인 절충안을 제공한다. 이렇게 얻어진 기울기 추정값(Gradient Estimates)은 일반적으로 개별 샘플의 기울기보다 낮은 분산을 나타내면서 전체 배치 기울기보다 적은 계산량을 요구한다. 또한 미니배치 처리(Mini-Batch Processing)는 최신 그래픽 처리 장치(GPU)와 가속기 아키텍처(Accelerator Architecture)에서 효율적인 행렬 연산(Matrix Operations)과 병렬 실행(Parallel Execution)을 지원한다.

배치 크기(Batch Size)의 선택은 기울기 추정 품질(Gradient Estimation Quality), 메모리 사용량(Memory Consumption), 계산 처리량(Computational Throughput), 최적화 동역학(Optimization Dynamics)에 직접적인 영향을 미친다. 작은 배치는 일반적으로 더 큰 확률적 잡음(Stochastic Noise)을 발생시키며, 이는 매개변수 공간(Parameter Space)의 탐색에 도움이 될 수 있다. 큰 배치는 더욱 안정적인 기울기 추정값을 생성하지만 에포크(Epoch)당 수행되는 매개변수 갱신 횟수를 감소시킨다. 따라서 적절한 배치 크기를 선택하려면 통계적 특성(Statistical Characteristics)과 계산적 특성(Computational Characteristics)을 모두 고려해야 한다.

경사 하강법의 수렴 특성(Convergence Behavior)은 목적 함수의 수학적 특성(Mathematical Properties)에 의존한다. 매끄러운 볼록 함수(Smooth Convex Function)의 경우 적절하게 구성된 경사 하강법은 특정 조건에서 전역 최솟값(Global Minimum)으로 수렴할 수 있다. 그러나 심층 신경망(Deep Neural Network)은 일반적으로 비볼록 목적 함수(Non-Convex Objective Function)를 포함한다. 따라서 기존 경사 하강법은 학습 과정에서 전역적으로 최적인 매개변수 구성(Globally Optimal Parameter Configuration)을 발견한다는 보편적인 보장(Universal Guarantee)을 제공하지 않는다.

목적 함수의 곡률(Curvature)은 경사 하강법의 효율성에 상당한 영향을 미친다. 매개변수 차원(Parameter Dimensions)에 따라 곡률이 크게 달라지는 경우 최적화 지형(Optimization Landscape)은 좁은 골짜기(Narrow Valleys)와 상대적으로 평탄한 방향(Flat Directions)을 포함할 수 있다. 단일 학습률(Single Learning Rate)은 급경사 방향(Steep Directions)에서 지나치게 큰 이동을 발생시키는 반면, 평탄한 방향에서는 충분한 진전을 이루지 못할 수 있다. 이러한 조건 불량 최적화 문제(Ill-Conditioned Optimization Problem)는 느린 수렴(Slow Convergence)과 진동하는 매개변수 궤적(Oscillatory Parameter Trajectories)을 발생시키는 경우가 많다.

경사 하강법은 기울기가 0이 되거나 매우 작은 크기에 접근하는 정지점(Stationary Points)에 도달할 수도 있다. 이러한 지점은 지역 최솟값(Local Minima), 지역 최댓값(Local Maxima), 또는 안장점(Saddle Points)에 해당할 수 있다. 고차원 신경망(High-Dimensional Neural Networks)에서는 안장점 영역(Saddle Regions)과 광범위한 평탄 영역(Extended Plateaus)이 최적화 과정을 크게 지연시킬 수 있다. 따라서 작은 기울기 자체만으로는 알고리즘이 만족스러운 해(Satisfactory Solution) 또는 전역 최적해(Globally Optimal Solution)를 발견했다는 충분한 근거가 될 수 없다.

기울기 소실(Vanishing Gradients)과 기울기 폭발(Exploding Gradients)은 심층 신경망의 경사 하강법에 영향을 미치는 추가적인 문제이다. 기울기가 지나치게 작아지면 초기 계층(Earlier Layers)의 매개변수는 충분한 학습 신호(Learning Signals)를 전달받지 못하고 매우 제한적인 수정만 이루어진다. 반대로 기울기가 지나치게 커지면 매개변수 갱신으로 인해 학습 과정이 불안정해질 수 있다. 초기화(Initialization), 정규화(Normalization), 잔차 연결(Residual Connections), 기울기 클리핑(Gradient Clipping)은 이러한 문제를 완화하는 데 도움을 줄 수 있다.

경사 하강법의 실제 구현(Practical Implementation)에서는 기울기 계산(Gradient Computation)과 매개변수 갱신(Parameter Updates)을 신중하게 관리해야 한다. 현대적인 딥러닝 프레임워크(Deep Learning Frameworks)는 자동 미분(Automatic Differentiation)을 이용하여 계산 그래프(Computational Graphs)를 통해 기울기를 효율적으로 계산한다. 각 학습 반복 단계(Training Iteration)에서는 이전에 누적된 기울기를 초기화하거나 기울기 누적(Gradient Accumulation)을 위해 의도적으로 유지해야 한다. 이후 최적화 연산(Optimizer Operation)이 미분 그래프(Differentiation Graph)의 일부로 기록되지 않도록 매개변수를 갱신한다.

경사 하강법을 모니터링(Monitoring)하려면 학습 손실(Training Loss), 검증 손실(Validation Loss), 기울기 노름(Gradient Norms), 학습률(Learning Rates), 매개변수 갱신 크기(Parameter Update Magnitudes)를 검토해야 한다. 지속적으로 감소하는 학습 손실은 일반적으로 최적화가 정상적으로 진행되고 있음을 나타내지만, 미니배치 학습(Mini-Batch Training)에서는 일시적인 변동이 흔하게 발생한다. 지속적인 진동(Persistent Oscillations), 예상하지 못한 손실 증가(Unexpected Loss Increases), 비유한 수치값(Non-Finite Numerical Values), 장기간의 정체(Prolonged Stagnation)는 부적절한 하이퍼파라미터 또는 구현상의 문제를 나타낼 수 있다.

경사 하강법은 근본적으로 일반화 성능(Generalization Performance)을 직접적으로 최대화하기보다는 선택된 학습 목적 함수(Training Objective)를 최소화하는 데 중점을 둔다. 모델은 낮은 학습 손실을 달성하면서도 이전에 관찰하지 못한 데이터(Unseen Data)에 대해 낮은 성능을 나타낼 수 있다. 따라서 규제(Regularization), 검증 기반 모델 선택(Validation-Based Model Selection), 조기 종료(Early Stopping)는 중요한 보완 기법(Complementary Techniques)이다. 최적화의 성공 여부는 목적 함수 최소화(Objective Minimization)와 학습된 모델의 목표 예측 동작(Intended Predictive Behavior)을 모두 고려하여 평가해야 한다.

기존 경사 하강법(Conventional Gradient Descent)은 명확한 수학적 기반을 제공하지만, 현대적인 신경망 학습에서는 수렴(Convergence)과 안정성(Stability)을 향상시키는 확장 기법(Extensions)을 빈번하게 사용한다. 모멘텀(Momentum)과 네스테로프 가속(Nesterov Acceleration)은 과거의 방향 정보(Historical Directional Information)를 활용하는 반면, AdaGrad, RMSProp, Adam, AdamW는 적응형 매개변수 갱신 메커니즘(Adaptive Parameter Update Mechanisms)을 도입한다. 학습률 스케줄(Learning Rate Schedules)은 다양한 학습 단계(Training Stages)에 걸쳐 전역 학습률(Global Learning Rate)을 변경함으로써 최적화 성능을 추가적으로 향상시킨다.

경사 하강법(Gradient Descent)은 현대적인 신경망 최적화 알고리즘(Neural Network Optimization Algorithms)을 이해하기 위한 개념적 기반(Conceptual Foundation)으로 남아 있다. 핵심 원리는 수렴 속도(Convergence Speed), 수치적 안정성(Numerical Stability), 계산 효율성(Computational Efficiency) 사이의 균형을 유지하면서 국소적인 미분 정보(Local Derivative Information)를 반복적인 매개변수 개선(Iterative Parameter Improvements)으로 변환하는 것이다. 경사 하강법에 대한 깊이 있는 이해는 실무자들이 학습 실패(Training Failures)를 진단하고, 최적화 하이퍼파라미터(Optimization Hyperparameters)를 구성하며, 점차 복잡해지는 신경망 아키텍처(Neural Network Architectures)에 적합한 고급 최적화 전략(Advanced Optimization Strategies)을 선택할 수 있도록 한다.

## 06.02 SGD Momentum and Nesterov [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

확률적 경사 하강법(Stochastic Gradient Descent, SGD), 모멘텀(Momentum), 네스테로프 가속 기울기(Nesterov Accelerated Gradient, NAG)는 신경망(Neural Network)을 효율적으로 학습시키는 데 사용되는 기본적인 최적화 기법(Optimization Techniques)이다. 이러한 알고리즘은 계산적 한계(Computational Limitations), 잡음이 포함된 기울기 추정값(Noisy Gradient Estimates), 느린 수렴(Slow Convergence) 문제를 해결함으로써 기존 경사 하강법(Gradient Descent)의 원리를 확장한다. 주요 목적은 계산 효율성(Computational Efficiency)과 수치적 안정성(Numerical Stability)을 유지하면서 매개변수 갱신 동역학(Parameter Update Dynamics)을 개선하는 것이다.

확률적 경사 하강법(Stochastic Gradient Descent)은 전체 데이터셋(Complete Dataset)이 아닌 무작위로 선택된 학습 샘플(Randomly Selected Training Samples)을 이용하여 목적 함수(Objective Function)의 기울기를 추정함으로써 기존 경사 하강법을 수정한다. 실제 딥러닝 응용 분야(Deep Learning Applications)에서 SGD는 일반적으로 여러 샘플을 포함하는 미니배치(Mini-Batch)를 기반으로 동작한다. 이러한 접근 방식은 개별 최적화 단계(Optimization Steps)의 계산 요구사항(Computational Requirements)을 감소시키고 전체 학습 과정에서 빈번한 매개변수 갱신(Parameter Updates)을 가능하게 한다.

SGD의 수학적 갱신 규칙(Mathematical Update Rule)은 θ(t+1) = θ(t) − ηg(t)로 표현할 수 있으며, 여기서 θ(t)는 현재 매개변수 벡터(Current Parameter Vector), η는 학습률(Learning Rate), g(t)는 현재 샘플 또는 미니배치에서 추정된 확률적 기울기(Stochastic Gradient)를 나타낸다. 전체 배치 경사 하강법(Full-Batch Gradient Descent)과 달리 추정된 기울기는 정확한 경험적 목적 함수 기울기(Empirical Objective Gradient)와 다를 수 있으며, 이로 인해 최적화 궤적(Optimization Trajectory)에 확률적 변동(Stochastic Variation)이 발생한다.

SGD의 확률적 특성(Stochastic Nature)은 신경망 학습 과정에서 장점과 단점을 모두 제공한다. 기울기 추정값의 무작위 변동(Random Variations)은 최적화 알고리즘(Optimizer)이 매개변수 공간(Parameter Space)의 다양한 영역을 탐색하고 특정 안장점 영역(Saddle Regions)이나 얕은 지역 최솟값(Shallow Local Minima)에서 벗어나는 데 도움을 줄 수 있다. 그러나 지나치게 큰 기울기 잡음(Gradient Noise)은 불안정한 매개변수 궤적(Unstable Parameter Trajectories), 지속적인 진동(Persistent Oscillations), 유리한 해(Solutions) 주변에서의 정밀한 수렴(Precise Convergence) 문제를 발생시킬 수 있다.

미니배치 크기(Mini-Batch Size)는 SGD의 통계적 특성(Statistical Properties)을 결정하는 데 중요한 역할을 한다. 작은 미니배치는 일반적으로 잡음이 더 많이 포함된 기울기 추정값을 생성하고 에포크(Epoch)당 더욱 빈번한 매개변수 갱신을 가능하게 한다. 큰 미니배치는 일반적으로 기울기 분산(Gradient Variance)을 감소시키고 계산 병렬성(Computational Parallelism)을 향상시킨다. 그러나 배치 크기를 증가시키는 것이 반드시 최적화 효율성(Optimization Efficiency)이나 일반화 성능(Generalization Performance)을 향상시키는 것은 아니므로 실험적 평가(Empirical Evaluation)가 필수적이다.

기존 SGD의 주요 한계는 최적화 지형(Optimization Landscape)이 매개변수 차원(Parameter Dimensions)에 따라 상당히 다른 곡률(Curvature)을 나타낼 때 발생한다. 좁은 골짜기(Narrow Valleys)에서는 기울기가 급경사 차원(Steep Dimensions)을 따라 반복적으로 방향을 변경하는 반면, 상대적으로 평탄한 차원(Flatter Dimensions)에서는 약한 방향 정보만을 제공할 수 있다. 결과적으로 SGD는 목적 함수 값(Objective Function Values)이 더 낮은 영역으로 효율적으로 진행하기보다는 골짜기를 가로질러 반복적으로 진동할 수 있다.

모멘텀(Momentum)은 과거 기울기 정보(Historical Gradient Information)를 매개변수 갱신에 통합하는 메커니즘(Mechanism)을 도입한다. 현재 반복 단계(Current Iteration)에서 계산된 기울기에만 의존하는 대신, 모멘텀은 이전 최적화 단계(Previous Optimization Steps)를 반영하는 누적 갱신 방향(Accumulated Update Direction)을 유지한다. 이러한 메커니즘은 개념적으로 관성(Inertia)을 가지고 움직이는 물체의 물리적 동작(Physical Behavior)과 관련되지만, 최적화 알고리즘은 전적으로 수치 계산(Numerical Calculations)을 통해 동작한다.

표준 모멘텀 갱신 규칙(Standard Momentum Update)은 v(t+1) = μv(t) − ηg(t)로 표현할 수 있으며, 이후 θ(t+1) = θ(t) + v(t+1)을 적용한다. 이러한 수식에서 v(t)는 속도 벡터(Velocity Vector), μ는 모멘텀 계수(Momentum Coefficient), η는 학습률(Learning Rate)을 나타낸다. 속도 벡터는 과거 기울기의 기여분(Historical Gradient Contributions)을 누적하며, 이후 수행되는 매개변수 갱신의 방향(Direction)과 크기(Magnitude)를 결정한다.

모멘텀 계수(Momentum Coefficient)는 이전 갱신 정보(Previous Updates)가 현재 최적화 단계에 얼마나 강하게 영향을 미치는지를 제어한다. 계수가 0이면 알고리즘은 기존 SGD와 동일해지며, 더 큰 계수는 방향 정보(Directional Information)를 더욱 오랜 기간 유지하도록 한다. 일반적으로 0.9라는 값이 초기 설정(Initial Configuration)으로 자주 사용된다. 그러나 적절한 모멘텀 계수는 학습률, 기울기 특성(Gradient Characteristics), 아키텍처(Architecture), 전체적인 학습 조건(Training Conditions)에 따라 달라진다.

모멘텀은 연속적인 기울기(Successive Gradients)가 지속적으로 유사한 방향을 가리킬 때 최적화 과정을 가속한다. 과거 기울기의 기여분이 누적되면서 최적화 알고리즘은 목적 함수의 상대적으로 평탄한 영역(Flat Regions)을 더욱 빠르게 통과할 수 있다. 반대로 급경사 차원에서 기울기가 반복적으로 방향을 변경하는 경우 각각의 기여분은 부분적으로 상쇄(Partial Cancellation)되며, 이로 인해 불필요한 진동(Undesirable Oscillations)이 감소하고 최적화 궤적의 효율성이 향상된다.

이러한 장점에도 불구하고 누적 속도(Accumulated Velocity)가 목적 함수의 국소적 기하 구조(Local Geometry)에 비해 지나치게 커지면 모멘텀은 과도한 관성(Excessive Inertia)을 발생시킬 수 있다. 최적화 알고리즘은 유리한 매개변수 구성을 지나치거나 곡률이 크게 변화한 이후에도 더 이상 적절하지 않은 방향(Outdated Direction)으로 계속 이동할 수 있다. 따라서 안정적인 수렴(Stable Convergence)을 유지하려면 학습률과 모멘텀 계수 사이의 적절한 조정(Coordination)이 필요하다.

네스테로프 가속 기울기(Nesterov Accelerated Gradient, NAG)는 예상되는 미래 매개변수 위치(Anticipated Future Parameter Position)에서 기울기 정보를 평가함으로써 기존 모멘텀을 확장한다. 현재 매개변수 구성에서만 기울기를 계산하는 대신, 네스테로프는 누적 속도와 관련된 예상 이동(Expected Movement)을 고려한다. 이러한 예측적 메커니즘(Anticipatory Mechanism)은 모멘텀에 의해 발생하는 매개변수 변위(Momentum-Driven Parameter Displacement)를 완전히 실행하기 전에 최적화 알고리즘이 갱신 방향을 조정할 수 있도록 한다.

네스테로프 가속(Nesterov Acceleration)의 일반적인 수식은 먼저 예상 위치(Anticipated Position)를 θ(t) + μv(t)로 계산한다. 이후 해당 위치에서 기울기를 평가하고 v(t+1) = μv(t) − η∇J(θ(t) + μv(t))에 따라 속도를 갱신한다. 마지막으로 θ(t+1) = θ(t) + v(t+1)을 이용하여 매개변수를 갱신한다. 확률적 구현(Stochastic Implementation)에서는 현재 미니배치(Current Mini-Batch)를 이용하여 기울기를 추정한다.

기존 모멘텀과 네스테로프 가속 사이의 주요 차이점은 기울기 정보가 평가되는 위치(Gradient Evaluation Position)에 있다. 모멘텀은 현재 매개변수 위치(Current Parameter Position)에서 기울기를 계산한 후 이를 과거 속도(Historical Velocity)와 결합한다. 네스테로프는 예상 위치에서 기울기를 평가함으로써 매개변수가 이동하려는 영역에 대한 정보를 활용하여 모멘텀 기반 궤적(Momentum-Driven Trajectory)을 보정할 수 있도록 한다.

네스테로프 가속은 목적 함수가 예상 이동 방향(Anticipated Direction of Movement)을 따라 급격하게 변화할 때 수렴 특성(Convergence Behavior)을 개선할 수 있다. 사전 탐색 위치(Lookahead Position)의 기울기 정보를 통합함으로써 알고리즘은 손실이 증가하는 영역에 접근하고 있음을 감지하고 그에 따라 최적화 궤적을 조정할 수 있다. 이러한 보정 동작(Corrective Behavior)은 과도한 이동(Overshooting)을 감소시키고 최적화 안정성(Optimization Stability)을 향상시킬 수 있지만, 그 효과는 구체적인 학습 문제(Learning Problem)에 따라 달라진다.

계산적 관점(Computational Perspective)에서 기존 SGD는 지속적인 속도 통계(Persistent Velocity Statistics)를 유지하지 않으므로 추가적인 최적화 알고리즘 메모리(Optimizer Memory)를 최소한으로 요구한다. 모멘텀과 네스테로프 가속은 학습 가능한 매개변수와 연관된 추가 상태 벡터(State Vector)를 필요로 한다. 두 기법 모두 계산 부담이 비교적 낮으며 일반적으로 최적화 단계당 한 번의 기울기 평가(Gradient Evaluation)만을 요구하므로 대규모 신경망 아키텍처(Large-Scale Neural Network Architectures)의 학습에 적합하다.

SGD, 모멘텀, 네스테로프 가속의 이론적 수렴 특성(Theoretical Convergence Properties)은 볼록성(Convexity), 매끄러움(Smoothness), 기울기 분산(Gradient Variance), 학습률 구성(Learning Rate Configuration)에 관한 가정(Assumptions)에 의존한다. 네스테로프 가속은 특정 유형의 매끄러운 볼록 최적화 문제(Smooth Convex Optimization Problems)에서 향상된 수렴률(Convergence Rates)을 달성한다. 그러나 이러한 이론적 보장(Theoretical Guarantees)을 모든 비볼록 신경망 목적 함수(Non-Convex Neural Network Objectives)나 확률적 학습 환경(Stochastic Training Environments)에 직접적으로 일반화할 수는 없다.

이러한 알고리즘의 실제 구현(Practical Implementation)은 PyTorch, TensorFlow, JAX 기반 최적화 라이브러리(Optimization Libraries)를 포함한 주요 딥러닝 프레임워크(Deep Learning Frameworks)에서 제공된다. 프레임워크마다 서로 다른 수학적 관례(Mathematical Conventions) 또는 동등한 매개변수화(Equivalent Parameterizations)를 이용하여 모멘텀 버퍼(Momentum Buffers)와 네스테로프 갱신을 표현할 수 있다. 따라서 서로 다른 프레임워크에서 실험을 재현할 때는 정확한 갱신 방식(Update Semantics), 모멘텀 초기화(Momentum Initialization), 감쇠 동작(Dampening Behavior), 가중치 감쇠 설정(Weight Decay Configuration)을 검증해야 한다.

학습률 스케줄링(Learning Rate Scheduling)은 학습 성능(Training Performance)을 향상시키기 위해 SGD, 모멘텀, 네스테로프 가속과 함께 빈번하게 사용된다. 상대적으로 높은 학습률은 적절한 학습 단계에서 빠른 진행(Rapid Progress)을 촉진할 수 있으며, 점진적으로 감소하는 학습률은 더욱 정밀한 매개변수 조정(Parameter Refinement)을 지원한다. 모멘텀 스케줄링(Momentum Scheduling)은 추가적으로 과거 기울기의 영향력을 변경함으로써 전체 학습 과정에서 최적화 동역학을 제어하는 데 더욱 높은 유연성(Flexibility)을 제공한다.

SGD, 모멘텀, 네스테로프 가속의 비교 평가(Comparative Evaluation)에서는 수렴 속도(Convergence Speed), 최종 학습 손실(Final Training Loss), 검증 성능(Validation Performance), 계산 오버헤드(Computational Overhead), 하이퍼파라미터 선택에 대한 민감도(Hyperparameter Sensitivity)를 고려해야 한다. 기존 SGD는 명확한 최적화 기준선(Optimization Baseline)을 제공하고, 모멘텀은 방향 지속성(Directional Persistence)을 향상시키며, 네스테로프는 예측적 보정(Anticipatory Correction)을 도입한다. 이러한 메커니즘에 대한 이해는 AdaGrad, RMSProp, Adam, AdamW와 같은 적응형 최적화 알고리즘(Adaptive Optimization Algorithms)을 학습하기 위한 기반을 확립한다.

## 06.03 AdaGrad RMSProp Adam AdamW [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

적응형 최적화 알고리즘(Adaptive Optimization Algorithms)은 과거 기울기 정보(Historical Gradient Information)에 따라 개별 신경망 매개변수(Neural Network Parameters)의 유효 학습률(Effective Learning Rate)을 조정함으로써 기존의 기울기 기반 최적화(Gradient-Based Optimization)를 개선한다. AdaGrad, RMSProp, Adam, AdamW는 이러한 접근 방식의 중요한 발전을 나타낸다. 이러한 알고리즘은 서로 다른 기울기 크기(Heterogeneous Gradient Magnitudes), 희소 특징(Sparse Features), 복잡한 최적화 지형(Complex Optimization Landscapes), 불안정한 학습 동역학(Unstable Training Dynamics)과 관련된 문제를 해결한다.

기존의 확률적 경사 하강법(Stochastic Gradient Descent, SGD)은 일반적으로 개별 기울기 특성(Gradient Characteristics)과 관계없이 모든 학습 가능한 매개변수(Trainable Parameters)에 공통 학습률(Common Learning Rate)을 적용한다. 그러나 신경망은 크기와 발생 빈도가 상당히 다른 기울기를 전달받는 매개변수를 포함하는 경우가 많다. 적응형 최적화(Adaptive Optimization)는 이후 매개변수 갱신(Parameter Updates)의 크기에 동적으로 영향을 미치는 매개변수별 통계(Parameter-Specific Statistics)를 유지함으로써 이러한 한계를 해결한다.

AdaGrad(Adaptive Gradient Algorithm)는 개별 매개변수의 갱신 크기(Update Magnitude)를 결정하기 위해 제곱 기울기의 누적 이력(Accumulated History of Squared Gradients)을 도입한다. 지속적으로 큰 기울기를 전달받는 매개변수는 점진적으로 더 작은 유효 학습률을 적용받는 반면, 발생 빈도가 낮거나 상대적으로 작은 기울기와 관련된 매개변수는 더 큰 유효 학습률을 유지한다. 이러한 메커니즘은 희소 입력 특징(Sparse Input Features)을 포함하는 모델을 최적화할 때 특히 유용하다.

AdaGrad의 수학적 정식화(Mathematical Formulation)는 누적기(Accumulator) G(t) = G(t−1) + g(t)²를 유지하며, 여기서 g(t)는 현재 기울기(Current Gradient)를 나타내고 제곱 연산은 원소별 연산(Element-Wise Operation)으로 계산된다. 매개변수 갱신은 θ(t+1) = θ(t) − ηg(t)/(√G(t) + ε)로 표현된다. 여기서 η는 전역 학습률(Global Learning Rate)을 나타내며, ε은 0으로 나누는 연산(Division by Zero)을 방지하고 수치적 안정성(Numerical Stability)을 향상시키는 작은 수치 상수(Numerical Constant)를 나타낸다.

AdaGrad의 주요 장점은 개별 매개변수에 대해 학습률을 수동으로 지정하지 않고도 매개변수 갱신을 적응적으로 조정할 수 있다는 것이다. 빈번하게 갱신되는 매개변수(Frequently Updated Parameters)는 점진적으로 더욱 보수적인 갱신을 수행하는 반면, 드물게 갱신되는 매개변수(Rarely Updated Parameters)는 지속적으로 의미 있는 조정(Meaningful Adjustments)을 받을 수 있다. 이러한 특성으로 인해 AdaGrad는 특정 자연어 처리(Natural Language Processing, NLP), 희소 표현 학습(Sparse Representation Learning), 대규모 특징 기반 최적화(Large-Scale Feature-Based Optimization) 문제에 특히 적합하다.

AdaGrad의 중요한 한계는 전체 학습 과정에서 제곱 기울기(Squared Gradients)가 지속적으로 누적된다는 점에서 발생한다. 누적기(Accumulator)의 값은 감소하지 않기 때문에 많은 최적화 반복 단계(Optimization Iterations)가 진행된 이후에는 유효 학습률이 지나치게 작아질 수 있다. 결과적으로 모델이 만족스러운 해(Satisfactory Solution)에 도달하기 전에 매개변수 갱신 크기가 무시할 수 있을 정도로 작아질 수 있다. 이러한 한계는 장시간 수행되는 심층 신경망 학습(Deep Neural Network Training) 환경에서 AdaGrad의 효과를 감소시킨다.

RMSProp(Root Mean Square Propagation)은 누적 기울기 누적기(Cumulative Gradient Accumulator)를 제곱 기울기의 지수 가중 이동 평균(Exponentially Weighted Moving Average)으로 대체함으로써 AdaGrad의 지속적인 학습률 감소 문제를 해결한다. 이러한 접근 방식은 최근 기울기 정보(Recent Gradient Information)를 강조하는 동시에 오래된 관측값(Older Observations)의 영향력을 점진적으로 감소시킨다. 결과적으로 유효 학습률은 장기간의 학습 과정(Extended Training Periods)에서도 변화하는 최적화 조건(Optimization Conditions)에 지속적으로 대응할 수 있다.

RMSProp의 누적기는 s(t) = ρs(t−1) + (1−ρ)g(t)²로 표현되며, 여기서 ρ는 과거 제곱 기울기의 기여도를 제어하는 감쇠 계수(Decay Coefficient)를 나타낸다. 이후 매개변수는 θ(t+1) = θ(t) − ηg(t)/(√s(t) + ε)에 따라 갱신된다. AdaGrad와 달리 RMSProp은 최근 기울기 크기(Recent Gradient Magnitudes)가 작아질 경우 누적 통계(Accumulated Statistics)의 값도 감소할 수 있도록 한다.

RMSProp의 감쇠 계수(Decay Coefficient)는 적응형 학습 메커니즘(Adaptive Learning Mechanism)의 시간적 민감도(Temporal Sensitivity)를 결정한다. 상대적으로 큰 감쇠 계수는 과거 정보를 더욱 오랜 기간 유지함으로써 부드러운 기울기 통계(Smoothed Gradient Statistics)를 생성하는 반면, 작은 감쇠 계수는 최근 기울기 변화(Recent Gradient Variations)에 더욱 빠르게 반응한다. 일반적인 초기 설정(Initial Configuration)에서는 0.9 또는 0.99의 감쇠 계수를 사용하지만, 적절한 값은 학습 문제(Learning Problem)의 특성에 따라 달라진다.

Adam(Adaptive Moment Estimation)은 모멘텀(Momentum)의 방향 누적 원리(Directional Accumulation Principle)와 RMSProp의 적응형 기울기 스케일링 메커니즘(Adaptive Gradient Scaling Mechanism)을 결합한다. Adam은 제곱 기울기 통계(Squared Gradient Statistics)만을 유지하는 대신 기울기 분포(Gradient Distribution)의 1차 모멘트(First Moment)와 2차 원시 모멘트(Second Raw Moment)를 동시에 추정한다. 이러한 결합을 통해 최적화 알고리즘은 매개변수 갱신의 방향과 유효 크기(Effective Magnitude)를 모두 적응적으로 조정할 수 있다.

Adam의 1차 모멘트 추정값(First-Moment Estimate)은 m(t) = β₁m(t−1) + (1−β₁)g(t)로 계산되며, 2차 모멘트 추정값(Second-Moment Estimate)은 v(t) = β₂v(t−1) + (1−β₂)g(t)²로 계산된다. 계수 β₁과 β₂는 이러한 추정값의 지수 감쇠율(Exponential Decay Rates)을 제어한다. 1차 모멘트는 평활화된 기울기 방향(Smoothed Gradient Direction)을 제공하는 반면, 2차 모멘트는 제곱 기울기 크기(Squared Gradient Magnitudes)에 대한 평활화된 추정값을 나타낸다.

Adam의 모멘트 추정값(Moment Estimates)은 일반적으로 0으로 초기화되기 때문에 학습 초기 반복 단계(Early Training Iterations)에서는 추정값이 0에 가까운 방향으로 편향(Bias)된다. Adam은 이러한 문제를 해결하기 위해 편향 보정(Bias Correction)을 적용하며, 이는 m̂(t) = m(t)/(1−β₁ᵗ)와 v̂(t) = v(t)/(1−β₂ᵗ)로 표현된다. 이러한 보정은 특히 감쇠 계수가 상대적으로 1에 가까울 때 초기 최적화 단계(Initial Optimization Stages)에서 모멘트 추정값의 신뢰성(Reliability)을 향상시킨다.

Adam의 매개변수 갱신은 θ(t+1) = θ(t) − ηm̂(t)/(√v̂(t) + ε)로 표현된다. 일반적인 기본 하이퍼파라미터(Default Hyperparameters)에는 β₁ = 0.9, β₂ = 0.999, 그리고 ε = 10⁻⁸과 같은 작은 수치 안정성 상수(Numerical Stability Constant)가 포함된다. 학습률 0.001은 초기 기준선(Initial Baseline)으로 자주 사용되지만, 적절한 값은 모델 아키텍처(Model Architecture), 데이터셋 특성(Dataset Characteristics), 수치 정밀도(Numerical Precision), 학습 목적(Training Objectives)에 따라 달라진다.

Adam은 일반적으로 효율적인 초기 최적화 진행(Initial Optimization Progress)을 제공하고 매개변수별 기울기 크기의 변화를 효과적으로 처리하기 때문에 널리 채택되고 있다. 적응형 스케일링(Adaptive Scaling)은 복잡한 신경망(Complex Neural Networks), 희소 기울기(Sparse Gradients), 조건이 불량한 곡률(Ill-Conditioned Curvature)을 나타내는 목적 함수에서 유용하다. 그럼에도 불구하고 Adam은 모든 학습 문제에서 우수한 수렴(Convergence)이나 일반화(Generalization)를 보장하지 않으며, 그 성능은 여전히 하이퍼파라미터 구성(Hyperparameter Configuration)에 민감하게 반응한다.

AdamW는 가중치 감쇠(Weight Decay)를 적응형 기울기 기반 갱신 메커니즘(Adaptive Gradient-Based Update Mechanism)으로부터 분리함으로써 Adam을 확장한다. L2 규제(L2 Regularization)를 사용하는 기존 Adam에서는 모멘트 추정(Moment Estimation)과 적응형 스케일링을 수행하기 전에 규제 기울기(Regularization Gradient)가 목적 함수의 기울기(Objective Gradient)와 결합된다. 결과적으로 유효 규제 강도(Effective Regularization Strength)는 과거 기울기 통계에 따라 매개변수별로 달라질 수 있으며, 직접적인 가중치 감쇠(Direct Weight Decay)와는 다른 동작 특성을 나타낸다.

AdamW의 갱신 규칙은 θ(t+1) = (1−ηλ)θ(t) − ηm̂(t)/(√v̂(t) + ε)로 표현할 수 있으며, 여기서 λ는 가중치 감쇠 계수(Weight Decay Coefficient)를 나타낸다. 이러한 정식화에서 모멘트 추정값은 분리된 가중치 감쇠의 기여분(Decoupled Weight Decay Contribution)을 포함하지 않고 과제 목적 함수의 기울기(Task Objective Gradients)를 이용하여 계산된다. 따라서 매개변수 축소(Parameter Shrinkage)는 적응형 기울기 스케일링과 독립적으로 적용되며, 규제 동작(Regularization Behavior)을 더욱 직접적으로 제어할 수 있도록 한다.

분리형 가중치 감쇠(Decoupled Weight Decay)는 AdamW를 트랜스포머(Transformers)와 기반 모델(Foundation Models)을 포함하는 대규모 신경망 아키텍처(Large-Scale Neural Network Architectures)의 학습에 특히 매력적인 최적화 알고리즘으로 만든다. 그러나 AdamW 역시 학습률, 가중치 감쇠 계수, 모멘트 감쇠 매개변수(Moment Decay Parameters)를 적절하게 선택해야 한다. 실제 구현에서는 아키텍처 특성(Architectural Characteristics)과 실험 요구사항(Experimental Requirements)에 따라 편향(Biases)과 정규화 매개변수(Normalization Parameters)를 가중치 감쇠 적용 대상에서 제외하는 경우도 많다.

적응형 최적화 알고리즘의 계산 요구사항(Computational Requirements)은 각 학습 가능한 매개변수에 대해 유지되는 지속적 통계(Persistent Statistics)의 개수에 따라 달라진다. AdaGrad와 표준 RMSProp은 일반적으로 하나의 추가 누적기(Additional Accumulator)를 필요로 하는 반면, Adam과 AdamW는 1차 모멘트 추정값과 2차 모멘트 추정값을 모두 유지한다. 이러한 추가 최적화 상태(Optimizer States)는 수십억 개의 매개변수(Billions of Parameters)를 포함하는 모델을 학습할 때 메모리 사용량(Memory Consumption)을 상당히 증가시킬 수 있다.

AdaGrad, RMSProp, Adam, AdamW의 실제 평가(Practical Evaluation)에서는 수렴 속도(Convergence Speed), 검증 성능(Validation Performance), 수치적 안정성(Numerical Stability), 메모리 사용량, 하이퍼파라미터 선택에 대한 민감도(Hyperparameter Sensitivity)를 고려해야 한다. 학습률 스케줄(Learning Rate Schedules), 기울기 클리핑(Gradient Clipping), 매개변수 초기화(Parameter Initialization)는 이러한 알고리즘의 동작에 상당한 영향을 미칠 수 있다. 또한 최적화 실험(Optimization Experiments)을 재현할 때는 프레임워크별 수치 상수(Numerical Constants), 갱신 순서(Update Ordering), 규제 적용 방식(Regularization Semantics)의 차이도 고려해야 한다.

적응형 최적화(Adaptive Optimization)는 누적 기울기 스케일링(Cumulative Gradient Scaling)에서 동적 모멘트 추정(Dynamic Moment Estimation)과 분리형 규제(Decoupled Regularization)로 발전하는 체계적인 과정을 나타낸다. AdaGrad는 매개변수별 적응(Parameter-Specific Adaptation)을 확립하고, RMSProp은 시간적 대응성(Temporal Responsiveness)을 도입하며, Adam은 방향 평활화(Directional Smoothing)와 적응형 스케일링을 결합하고, AdamW는 가중치 감쇠를 기울기 최적화(Gradient Optimization)로부터 분리한다. 이러한 메커니즘에 대한 이해는 합리적인 최적화 알고리즘 선택(Optimizer Selection)을 가능하게 하고 심층 신경망 학습에서 효과적인 학습률 스케줄을 구성하기 위한 기반을 제공한다.

## 06.04 Learning Rate Schedules [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

학습률 스케줄(Learning Rate Schedules)은 신경망(Neural Networks)의 전체 학습 과정에서 학습률(Learning Rate)을 변경하는 체계적인 메커니즘(Systematic Mechanisms)이다. 모든 최적화 반복 단계(Optimization Iterations)에서 일정한 학습률을 유지하는 대신, 이러한 메커니즘은 사전에 정의된 규칙(Predefined Rules) 또는 관찰된 학습 조건(Observed Training Conditions)에 따라 매개변수 갱신 크기(Parameter Update Magnitudes)를 조정한다. 주요 목적은 수렴 속도(Convergence Speed), 최적화 안정성(Optimization Stability), 정밀한 매개변수 조정(Precise Parameter Refinement) 사이의 균형을 유지하는 것이다.

학습률은 기울기 정보(Gradient Information)가 학습 가능한 매개변수(Trainable Parameters)의 수정에 얼마나 강하게 영향을 미치는지를 결정한다. 학습 초기 단계(Early Stages of Training)에서는 상대적으로 높은 학습률이 매개변수 공간(Parameter Space)의 빠른 탐색(Rapid Exploration)을 촉진할 수 있다. 학습 후기 단계(Later Stages of Training)에서는 더 작은 학습률이 유리한 해(Favorable Solutions) 주변에서 더욱 정밀한 조정을 지원할 수 있다. 학습률 스케줄은 전체 최적화 과정에서 이러한 전환(Transition)을 관리하기 위한 구조화된 접근 방식(Structured Approach)을 제공한다.

학습률 스케줄링(Learning Rate Scheduling)과 경사 하강법(Gradient Descent) 사이의 수학적 관계(Mathematical Relationship)는 θ(t+1) = θ(t) − η(t)g(t)로 표현할 수 있다. 여기서 θ(t)는 현재 매개변수 벡터(Current Parameter Vector), g(t)는 기울기 추정값(Gradient Estimate), η(t)는 반복 단계 t에서의 학습률을 나타낸다. 고정 학습률 최적화(Constant Learning Rate Optimization)와 달리 이러한 정식화(Formulation)는 매개변수 갱신 메커니즘(Parameter Update Mechanism)에 시간 의존적 변화(Time-Dependent Variation)를 명시적으로 도입한다.

고정 학습률(Constant Learning Rate)은 기울기 기반 최적화(Gradient-Based Optimization)를 위한 가장 단순한 구성(Configuration)을 나타낸다. 이러한 접근 방식은 유용한 실험적 기준선(Experimental Baseline)을 제공하지만, 학습 과정에서 최적화 요구사항(Optimization Requirements)이 변화할 경우 비효율적일 수 있다. 빠른 초기 진행(Rapid Initial Progress)을 지원하는 학습률은 유리한 해 주변에서 지나치게 커질 수 있으며, 정밀한 수렴(Precise Convergence)에 적합한 학습률은 불필요하게 느린 초기 학습(Slow Initial Learning)을 초래할 수 있다.

단계적 감쇠(Step Decay)는 고정된 학습 간격(Training Intervals)마다 사전에 정의된 곱셈 계수(Multiplicative Factor)를 이용하여 학습률을 감소시키는 일반적인 학습률 스케줄링 전략(Learning Rate Scheduling Strategy)이다. 예를 들어, 학습률은 매 30 에포크(Epochs)마다 기존 값의 0.1배로 감소할 수 있다. 이러한 접근 방식은 최적화 알고리즘(Optimizer)이 개별 학습 단계(Training Stages)에서 일정한 학습률을 유지하면서 학습이 진행됨에 따라 점진적으로 더 작은 매개변수 갱신을 수행할 수 있도록 한다.

단계적 감쇠의 수학적 정식화(Mathematical Formulation)는 η(t) = η₀γ\^floor(t/S)로 표현할 수 있으며, 여기서 η₀는 초기 학습률(Initial Learning Rate), γ는 감쇠 계수(Decay Factor), S는 연속적인 학습률 감소 사이의 간격(Interval)을 나타낸다. 단계적 감쇠는 구현과 해석이 비교적 간단하지만, 급격한 학습률 전환(Abrupt Learning Rate Transitions)은 최적화 동역학(Optimization Dynamics)에 갑작스러운 변화를 발생시킬 수 있으므로 학습률 감소 간격(Reduction Intervals)을 신중하게 선택해야 한다.

다중 단계 감쇠(Multi-Step Decay)는 균일한 간격(Uniformly Spaced Intervals)이 아닌 명시적으로 선택된 학습 이정표(Training Milestones)에서 학습률을 감소시킬 수 있도록 기존 단계적 감쇠를 확장한다. 예를 들어, 학습 구성(Training Configuration)은 30, 60, 90 에포크 이후에 학습률을 감소시키도록 설정할 수 있다. 이러한 접근 방식은 서로 다른 학습 단계에서 상이한 지속 시간(Unequal Durations)이 필요하거나 이전 실험(Previous Experiments)을 통해 유리한 전환 시점(Favorable Transition Points)이 확인된 경우 더욱 높은 유연성(Flexibility)을 제공한다.

지수 감쇠(Exponential Decay)는 지수 함수(Exponential Function)에 따라 학습률을 지속적으로 감소시킴으로써 더욱 부드러운 학습률 감소 메커니즘(Learning Rate Reduction Mechanism)을 제공한다. 일반적인 정식화는 η(t) = η₀exp(−kt)이며, 여기서 k는 감쇠율(Decay Rate)을 나타낸다. 단계적 감쇠와 달리 지수 감쇠는 급격한 전환을 방지하고 전체 학습 과정에서 매개변수 갱신 크기를 점진적으로 감소시킴으로써 더욱 연속적인 최적화 동역학(Continuous Optimization Dynamics)을 지원한다.

다항식 감쇠(Polynomial Decay)는 학습 진행도(Training Progress)에 대한 다항 함수(Polynomial Function)에 따라 학습률을 조정한다. 일반적인 정식화는 η(t) = ηmin + (η₀ − ηmin)(1 − t/T)ᵖ이며, 여기서 T는 예정된 전체 학습 단계 수(Total Scheduled Training Steps)를 나타내고 p는 감쇠 특성(Decay Characteristics)을 제어한다. 이러한 접근 방식은 실무자가 최종 학습률(Final Learning Rate)을 명시적으로 결정하는 동시에 매개변수 갱신 크기가 점진적으로 감소하는 비율을 제어할 수 있도록 한다.

선형 감쇠(Linear Decay)는 다항식 지수(Polynomial Exponent)가 1인 다항식 감쇠의 특수한 형태를 나타낸다. 이러한 구성에서는 학습률이 초기값(Initial Value)에서 사전에 정의된 최종값(Predefined Final Value)을 향해 일정한 비율(Constant Rate)로 감소한다. 선형 감쇠는 계산적으로 단순하고 예측 가능하며, 전체 학습 기간(Total Training Duration)이 사전에 알려진 경우에 특히 유용하다. 여기에는 대규모 신경망 사전 학습(Large-Scale Neural Network Pretraining)과 미세 조정(Fine-Tuning) 환경이 포함된다.

역시간 감쇠(Inverse Time Decay)는 학습 진행도와의 역수 관계(Reciprocal Relationship)에 따라 학습률을 감소시킨다. 일반적인 정식화는 η(t) = η₀/(1 + kt)이며, 여기서 k는 감쇠 강도(Decay Strength)를 결정한다. 지수 감쇠와 비교하면 역시간 감쇠는 일반적으로 장기간의 학습 과정(Extended Training Periods)에서 더욱 느리게 감소한다. 이러한 특성은 최적화에 상대적으로 많은 반복 단계(Iterations)가 필요한 경우에도 의미 있는 매개변수 갱신(Meaningful Parameter Updates)을 유지하는 데 도움을 줄 수 있다.

코사인 어닐링(Cosine Annealing)은 코사인 함수(Cosine Function)를 기반으로 부드러운 학습률 전환(Smooth Learning Rate Transition)을 도입한다. 학습률은 사전에 정의된 최댓값(Maximum Value)에서 최솟값(Minimum Value)을 향해 점진적으로 감소하며, 스케줄의 시작 부분과 종료 부분에서 상대적으로 완만한 전환(Gentle Transitions)을 나타낸다. 이러한 접근 방식은 급격한 단계적 감소(Abrupt Step Reductions)에 대한 연속적인 대안을 제공하며, 특히 전체 최적화 기간(Total Optimization Duration)이 사전에 결정된 현대적인 신경망 학습에서 널리 사용된다.

성능 기반 학습률 스케줄링(Performance-Based Learning Rate Scheduling)은 모니터링되는 학습 또는 검증 지표(Training or Validation Metrics)에 대응하여 학습률을 조정한다는 점에서 사전 정의된 스케줄(Predefined Schedules)과 다르다. 일반적으로 사용되는 전략인 정체 기반 학습률 감소(ReduceLROnPlateau)는 선택된 성능 지표(Performance Metric)가 지정된 기간 동안 개선되지 않을 때 학습률을 감소시킨다. 이러한 접근 방식은 고정된 학습 이정표에만 의존하지 않고 관찰된 학습 진행 상황(Observed Learning Progress)에 따라 최적화 동작(Optimization Behavior)이 동적으로 대응할 수 있도록 한다.

성능 기반 스케줄링의 효과는 인내 기간(Patience), 개선 임계값(Improvement Thresholds), 감소 계수(Reduction Factors), 최소 학습률(Minimum Learning Rates)의 적절한 구성에 의존한다. 인내 기간은 스케줄러(Scheduler)가 학습률을 감소시키기 전에 얼마나 오랫동안 기다릴지를 결정하며, 개선 임계값은 의미 있는 성능 향상(Meaningful Progress)과 사소한 변동(Minor Fluctuations)을 구분한다. 지나치게 민감한 구성은 학습률을 조기에 감소시킬 수 있는 반면, 민감도가 지나치게 낮은 구성은 비효율적인 최적화(Inefficient Optimization)를 장기간 지속시킬 수 있다.

학습률 스케줄은 선택된 최적화 알고리즘(Optimization Algorithm)의 특성과 연계하여 구성해야 한다. 확률적 경사 하강법(Stochastic Gradient Descent, SGD)과 모멘텀(Momentum)은 스케줄에 따라 설정된 학습률을 이용하여 기울기 기반 갱신(Gradient-Based Updates)의 크기를 직접 조정한다. AdaGrad, RMSProp, Adam, AdamW와 같은 적응형 최적화 알고리즘(Adaptive Optimizers)은 추가적으로 매개변수별 갱신 크기(Parameter-Specific Update Magnitudes)를 수정한다. 따라서 개별 매개변수에 서로 다른 유효 학습률(Effective Learning Rates)이 적용되는 경우에도 스케줄에 따른 학습률은 전역 스케일링 메커니즘(Global Scaling Mechanism)으로 동작한다.

학습률 스케줄링과 배치 크기(Batch Size) 사이의 상호작용(Interaction)은 실제 신경망 학습에서 고려해야 하는 또 다른 중요한 요소이다. 배치 크기의 변화는 기울기 분산(Gradient Variance), 계산 처리량(Computational Throughput), 각 에포크에서 수행되는 최적화 단계 수(Number of Optimization Steps)에 영향을 미친다. 따라서 특정 배치 크기에 맞추어 구성된 스케줄은 학습 조건(Training Conditions)이 변경될 때 조정이 필요할 수 있으며, 특히 분산 최적화 환경(Distributed Optimization Environments)과 대규모 최적화 환경(Large-Scale Optimization Environments)에서 이러한 고려가 중요하다.

반복 단계 기반 스케줄링(Iteration-Based Scheduling)과 에포크 기반 스케줄링(Epoch-Based Scheduling)의 구분은 정확한 구현(Correct Implementation)을 위해 필수적이다. 반복 단계 기반 스케줄은 개별 최적화 알고리즘 갱신(Optimizer Updates) 이후에 학습률을 변경하는 반면, 에포크 기반 스케줄은 일반적으로 전체 학습 데이터셋(Complete Training Dataset)을 처리한 이후에 학습률을 조정한다. 스케줄링 간격(Scheduling Intervals)을 잘못 해석하면 의도된 학습률 궤적(Learning Rate Trajectory)이 크게 달라질 수 있으며, 특히 기울기 누적(Gradient Accumulation)이나 분산 학습(Distributed Training)으로 인해 최적화 알고리즘의 갱신 횟수가 변경되는 경우 이러한 문제가 더욱 중요해진다.

현대적인 딥러닝 프레임워크(Deep Learning Frameworks)는 최적화 알고리즘 및 학습 워크플로(Training Workflows)와 통합되는 학습률 스케줄링 인터페이스(Learning Rate Scheduling Interfaces)를 제공한다. 이러한 인터페이스는 일반적으로 사전 정의된 감쇠 함수(Predefined Decay Functions), 성능 기반 조정(Performance-Based Adjustments), 사용자 정의 스케줄링 메커니즘(Customized Scheduling Mechanisms)을 지원한다. 정확한 구현을 위해서는 재현 가능한 최적화 동작(Reproducible Optimization Behavior)을 보장하도록 최적화 알고리즘 갱신, 스케줄러 갱신(Scheduler Updates), 체크포인트 복원(Checkpoint Restoration), 학습 진행 상황 기록(Recording of Training Progress) 사이의 일관된 연계가 필요하다.

학습률 스케줄의 평가(Evaluation)에서는 학습 손실(Training Loss), 검증 성능(Validation Performance), 수렴 속도(Convergence Speed), 기울기 안정성(Gradient Stability), 전체 계산 비용(Total Computational Cost)을 고려해야 한다. 동등한 실험 조건(Equivalent Experimental Conditions)에서 서로 다른 스케줄을 비교하면 관찰된 성능 향상이 스케줄링 메커니즘에서 비롯된 것인지, 아니면 다른 학습 변수(Training Variables)에서 비롯된 것인지를 판단하는 데 도움이 된다. 또한 신뢰할 수 있는 실험 재현(Experiment Reproduction)을 지원하기 위해 학습률 이력(Learning Rate Histories)을 모델 체크포인트(Model Checkpoints) 및 최적화 알고리즘 상태(Optimizer States)와 함께 기록해야 한다.

학습률 스케줄링(Learning Rate Scheduling)은 최적화 이론(Optimization Theory)과 실제 신경망 학습(Practical Neural Network Training) 사이의 중요한 연결 관계를 확립한다. 고정 학습률 스케줄(Constant Learning Rate Schedules), 단계 기반 스케줄(Step-Based Schedules), 지수 스케줄(Exponential Schedules), 다항식 스케줄(Polynomial Schedules), 코사인 스케줄(Cosine Schedules), 성능 기반 스케줄(Performance-Based Schedules)은 매개변수 갱신 크기를 제어하기 위한 서로 다른 메커니즘을 제공한다. 이러한 특성에 대한 이해는 실무자가 효과적인 최적화 전략(Optimization Strategies)을 구성할 수 있도록 하며, 학습률 웜업(Learning Rate Warmup), 코사인 어닐링(Cosine Annealing), 원사이클 스케줄링(OneCycle Scheduling)과 같은 더욱 발전된 접근 방식을 학습하기 위한 기반을 확립한다.

## 06.05 Warmup Cosine and OneCycle [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

학습률 웜업(Learning Rate Warmup), 코사인 어닐링(Cosine Annealing), 원사이클 스케줄링(OneCycle Scheduling)은 신경망 학습(Neural Network Training)의 효율성과 안정성을 향상시키기 위해 설계된 고급 학습률 관리 기법(Advanced Learning Rate Management Techniques)이다. 이러한 접근 방식은 서로 다른 최적화 단계(Optimization Stages) 사이에 구조화된 전환(Structured Transitions)을 도입함으로써 기존의 학습률 감쇠(Learning Rate Decay)를 확장한다. 주요 목적은 초기 학습 안정성(Early Training Stability), 매개변수 공간(Parameter Space)의 빠른 탐색(Rapid Exploration), 정밀한 수렴(Precise Convergence) 사이의 균형을 유지하는 것이다.

학습률 웜업(Learning Rate Warmup)은 학습 초기 단계(Early Stages of Training)에서 상대적으로 작은 초기 학습률(Initial Learning Rate)을 사전에 정의된 목표 학습률(Target Learning Rate)까지 점진적으로 증가시키는 기법이다. 최대 학습률(Maximum Learning Rate)에서 즉시 시작하는 기존 스케줄링 전략(Conventional Scheduling Strategies)과 달리, 웜업은 더욱 적극적인 최적화(Aggressive Optimization)로 전환하는 과정을 제어한다. 이러한 접근 방식은 신경망 매개변수(Neural Network Parameters)와 최적화 알고리즘 통계(Optimizer Statistics)가 초기 단계에서 불안정한 경우에 특히 유용하다.

초기 학습 반복 단계(Initial Training Iterations)에서 무작위로 초기화된 신경망(Randomly Initialized Neural Networks)은 크기와 방향의 변동성이 매우 높은 기울기(Gradients)를 생성할 수 있다. 적응형 최적화 알고리즘(Adaptive Optimizers) 역시 신뢰할 수 있는 기울기 통계(Gradient Statistics)를 추정하기 위한 과거 정보(Historical Information)가 충분하지 않을 수 있다. 이러한 조건에서 높은 학습률을 적용하면 과도한 매개변수 갱신(Excessive Parameter Updates), 수치적 불안정성(Numerical Instability), 최적화 발산(Optimization Divergence)이 발생할 수 있다. 웜업은 초기 갱신 크기(Early Update Magnitudes)를 제한함으로써 이러한 위험을 감소시킨다.

선형 웜업(Linear Warmup)은 가장 일반적으로 사용되는 웜업 전략(Warmup Strategies) 중 하나이다. 학습률은 η(t) = ηstart + (ηmax − ηstart)t/Tw에 따라 일정한 비율(Constant Rate)로 증가한다. 여기서 ηstart는 초기 학습률(Initial Learning Rate), ηmax는 목표 학습률(Target Learning Rate), Tw는 웜업 기간(Warmup Duration)을 나타낸다. 웜업 기간이 완료되면 최적화 알고리즘(Optimizer)은 이후의 학습률 스케줄링 메커니즘(Learning Rate Scheduling Mechanism)으로 전환된다.

웜업 기간(Warmup Duration)은 최적화 안정성(Optimization Stability)과 계산 효율성(Computational Efficiency)에 모두 영향을 미치는 중요한 하이퍼파라미터(Hyperparameter)이다. 지나치게 짧은 웜업 기간은 불안정한 매개변수 갱신(Unstable Parameter Updates)을 방지하지 못할 수 있으며, 지나치게 긴 웜업 기간은 효과적인 학습(Effective Learning)을 불필요하게 지연시킬 수 있다. 적절한 웜업 기간은 모델 아키텍처(Model Architecture), 배치 크기(Batch Size), 최적화 알고리즘 구성(Optimizer Configuration), 매개변수 초기화(Parameter Initialization), 전체 학습 반복 횟수(Total Number of Training Iterations)에 따라 달라진다.

학습률 웜업은 트랜스포머(Transformers), 기반 모델(Foundation Models), 분산 최적화(Distributed Optimization)를 포함하는 대규모 신경망 학습(Large-Scale Neural Network Training)에서 특히 중요하다. 큰 배치 크기(Large Batch Sizes)는 높은 목표 학습률(Increased Target Learning Rates)과 관련되는 경우가 많으며, 이러한 학습률은 초기 최적화 과정(Initial Optimization Process)을 불안정하게 만들 수 있다. 웜업은 이러한 학습률을 점진적으로 도입할 수 있도록 함으로써 여러 계산 장치(Computational Devices)와 복잡한 모델 아키텍처(Complex Model Architectures)에서 더욱 안정적인 학습을 지원한다.

코사인 어닐링(Cosine Annealing)은 코사인 함수(Cosine Function)의 수학적 특성(Mathematical Properties)을 기반으로 부드러운 학습률 감소 메커니즘(Smooth Learning Rate Reduction Mechanism)을 제공한다. 사전에 정의된 이정표(Predefined Milestones)에서 급격한 전환(Abrupt Transitions)을 통해 학습률을 감소시키는 대신, 코사인 어닐링은 예정된 전체 학습 기간(Scheduled Training Period)에 걸쳐 학습률을 연속적으로 조정한다. 이러한 점진적 감소(Gradual Reduction)는 최적화 알고리즘이 상대적으로 큰 매개변수 갱신에서 점차 정밀한 매개변수 조정(Precise Parameter Adjustments)으로 전환할 수 있도록 한다.

표준 코사인 어닐링 스케줄(Standard Cosine Annealing Schedule)은 η(t) = ηmin + 0.5(ηmax − ηmin)(1 + cos(πt/T))로 표현할 수 있다. 여기서 ηmax와 ηmin은 각각 최대 학습률(Maximum Learning Rate)과 최소 학습률(Minimum Learning Rate)을 나타내며, T는 전체 어닐링 기간(Total Annealing Duration)을 나타낸다. 학습률은 최댓값(Maximum Value)에서 최솟값(Minimum Value)을 향해 점진적으로 감소하며, 스케줄링 구간(Scheduling Interval)의 시작 부분과 종료 부분에서 상대적으로 완만한 변화(Gentle Changes)를 나타낸다.

코사인 함수의 형태(Shape of the Cosine Function)는 전체 학습 과정에서 서로 다른 학습률 감소 특성(Learning Rate Reduction Characteristics)을 생성한다. 초기 어닐링 단계(Initial Annealing Stage)에서는 학습률이 상대적으로 최댓값에 가까운 상태를 유지함으로써 지속적인 탐색(Continued Exploration)을 지원한다. 중간 단계(Intermediate Stage)에서는 학습률 감소가 더욱 뚜렷해지며, 최종 단계(Final Stage)에 가까워질수록 감소 속도가 점진적으로 느려진다. 이러한 동작은 탐색(Exploration)과 매개변수 정밀 조정(Parameter Refinement) 사이의 구조화된 전환(Structured Transition)을 지원한다.

코사인 어닐링은 완전한 최적화 스케줄(Complete Optimization Schedule)을 구성하기 위해 학습률 웜업과 함께 사용되는 경우가 많다. 웜업 단계(Warmup Stage)는 사전에 정의된 최대 학습률에 도달할 때까지 학습률을 점진적으로 증가시키며, 이후 코사인 어닐링은 학습률을 최솟값을 향해 점진적으로 감소시킨다. 이러한 결합 방식(Combined Approach)은 초기 학습 불안정성(Early Training Instability)과 최적화 후기 단계(Later Optimization Stages)에서 점차 보수적인 매개변수 갱신(Conservative Parameter Updates)이 필요하다는 두 가지 문제를 모두 해결한다.

웜 재시작을 적용한 코사인 어닐링(Cosine Annealing with Warm Restarts)은 하나의 어닐링 주기(Annealing Cycle)가 완료된 이후 학습률을 주기적으로 증가시킴으로써 기존 코사인 어닐링을 확장한다. 웜 재시작을 적용한 확률적 경사 하강법(Stochastic Gradient Descent with Warm Restarts, SGDR)과 관련된 이러한 접근 방식은 모델 매개변수(Model Parameters)를 다시 초기화하지 않고도 최적화 알고리즘이 더 큰 매개변수 갱신을 재개할 수 있도록 한다. 연속적인 주기(Successive Cycles)는 고정된 기간(Fixed Durations) 또는 점진적으로 증가하는 기간(Progressively Increasing Durations)을 사용하여 최적화 지형(Optimization Landscape)에 대한 새로운 탐색을 촉진할 수 있다.

웜 재시작(Warm Restarts)은 최적화 과정에서 대안적인 매개변수 구성(Alternative Parameter Configurations)을 탐색하는 데 도움을 줄 수 있지만, 유리한 해(Favorable Solutions) 주변에서 진행 중인 최적화를 방해할 수도 있다. 따라서 재시작 빈도(Restart Frequency), 최대 학습률(Maximum Learning Rate), 최소 학습률(Minimum Learning Rate), 주기 지속 시간(Cycle Duration)을 신중하게 구성해야 한다. 웜 재시작의 효과는 목적 함수(Objective Function)의 특성, 사용 가능한 계산 자원 한도(Computational Budget), 목표로 하는 최종 수렴 특성(Final Convergence Behavior)에 따라 달라진다.

원사이클 스케줄링(OneCycle Scheduling)은 학습률이 초기에 사전에 정의된 최댓값을 향해 증가한 이후 상당히 작은 최종값(Final Value)을 향해 감소하는 구조화된 학습률 정책(Structured Learning Rate Policy)을 도입한다. 반복적인 순환 학습률 스케줄(Cyclical Learning Rate Schedules)과 달리 원사이클은 일반적으로 전체 학습 과정에서 하나의 주요 주기(Single Major Cycle)를 완료한다. 이러한 전략은 사전에 결정된 학습 반복 횟수(Predetermined Number of Training Iterations) 내에서 효율적인 최적화(Efficient Optimization)를 달성하는 것을 목표로 한다.

원사이클 스케줄링의 증가 단계(Increasing Phase)는 최적화 알고리즘이 점진적으로 더 큰 매개변수 갱신을 수행할 수 있도록 한다. 상대적으로 높은 학습률(Relatively High Learning Rates)은 최적화 지형에 대한 더욱 광범위한 탐색(Broader Exploration)을 촉진할 수 있으며, 적절한 학습 조건(Training Conditions)에서는 규제 효과(Regularizing Effect)를 발생시킬 수 있다. 그러나 최대 학습률은 지속적인 수치적 불안정성(Persistent Numerical Instability), 과도한 손실 변동(Excessive Loss Fluctuations), 완전한 최적화 발산(Complete Optimization Divergence)을 방지할 수 있는 범위 내에서 유지되어야 한다.

원사이클 스케줄링의 감소 단계(Decreasing Phase)에서는 학습률이 최댓값에서 작은 최종값을 향해 점진적으로 감소한다. 이러한 감소는 최적화 알고리즘이 이전에 발견된 매개변수 구성(Previously Discovered Parameter Configurations)을 정밀하게 조정하고 학습 과정(Training Process)을 안정화할 수 있도록 한다. 선택된 구현 방식(Selected Implementation)과 최적화 요구사항(Optimization Requirements)에 따라 선형 함수(Linear Function) 또는 코사인 함수(Cosine Function)가 스케줄링 단계(Scheduling Phases) 사이의 전환을 제어하는 데 일반적으로 사용된다.

원사이클 스케줄링은 모멘텀 계수(Momentum Coefficient)가 학습률과 반대 방향으로 변화하는 모멘텀 스케줄링(Momentum Scheduling)과 함께 사용되는 경우가 많다. 학습률이 증가함에 따라 과거 기울기 정보(Historical Gradient Information)의 과도한 누적(Excessive Accumulation)을 감소시키기 위해 모멘텀을 낮출 수 있다. 학습률이 감소함에 따라 방향 일관성(Directional Consistency)을 지원하기 위해 모멘텀을 높일 수 있다. 일부 구현에서는 적응형 최적화 알고리즘의 1차 모멘트 감쇠 계수(First-Moment Decay Coefficient)에 대해서도 유사한 조정(Analogous Adjustment)을 적용한다.

초고속 수렴(Super-Convergence)은 특정 신경망이 적절하게 구성된 높은 학습률과 원사이클 스케줄링을 사용하여 상당히 적은 최적화 반복 횟수(Optimization Iterations) 내에서 경쟁력 있는 예측 성능(Competitive Predictive Performance)을 달성하는 학습 현상(Training Phenomenon)을 의미한다. 높은 학습률의 규제 효과(Regularizing Influence)는 이러한 동작에 기여할 수 있다. 그럼에도 불구하고 초고속 수렴은 모든 아키텍처(Architectures), 데이터셋(Datasets), 최적화 알고리즘(Optimizers), 계산 환경(Computational Environments)에서 보장되는 것은 아니다.

적절한 최대 학습률을 선택하는 것은 원사이클 스케줄링을 구성할 때 특히 중요하다. 학습률 범위 테스트(Learning Rate Range Test)는 짧은 예비 학습 실행(Preliminary Training Run) 동안 학습률을 점진적으로 증가시키면서 손실 동작(Loss Behavior)을 모니터링함으로써 실험적 지침(Empirical Guidance)을 제공할 수 있다. 이러한 관찰 결과(Observations)는 효과적인 최적화 진행(Effective Optimization Progress)과 관련된 학습률을 식별하고, 학습이 불안정해지거나 발산하기 시작하는 영역을 탐지하는 데 도움을 준다.

웜업, 코사인 어닐링, 원사이클 스케줄링의 실제 구현(Practical Implementation)은 최적화 알고리즘 갱신(Optimizer Updates) 및 전체 학습 단계 수(Total Number of Training Steps)와의 일관된 연계를 요구한다. 기울기 누적(Gradient Accumulation), 분산 학습(Distributed Training), 체크포인트 복원(Checkpoint Restoration), 배치 크기 변경(Changes in Batch Size)은 처리된 샘플(Processed Samples)과 최적화 알고리즘 반복 단계(Optimizer Iterations) 사이의 관계를 변화시킬 수 있다. 잘못된 스케줄링 간격(Scheduling Intervals)은 의도된 학습률 궤적(Learning Rate Trajectory)을 상당히 왜곡하고 실험 재현성(Experimental Reproducibility)을 저하시킬 수 있다.

웜업(Warmup), 코사인 어닐링(Cosine Annealing), 원사이클 스케줄링(OneCycle Scheduling)은 신경망 최적화(Neural Network Optimization)를 제어하기 위한 상호 보완적 메커니즘(Complementary Mechanisms)을 제공한다. 웜업은 초기 학습 안정성을 강조하고, 코사인 어닐링은 부드러운 학습률 감소를 제공하며, 원사이클은 통합된 학습 정책(Unified Training Policy) 내에서 학습률 증가 단계와 감소 단계를 결합한다. 이러한 기법의 효과는 비교 가능한 실험 조건(Comparable Experimental Conditions)에서 수렴 속도(Convergence Speed), 검증 성능(Validation Performance), 수치적 안정성(Numerical Stability), 계산 효율성(Computational Efficiency)을 통해 평가해야 한다.

## 06.06 Gradient Clipping [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

기울기 클리핑(Gradient Clipping)은 신경망 학습(Neural Network Training) 과정에서 매개변수 갱신(Parameter Updates)이 수행되기 전에 지나치게 큰 기울기(Gradients)를 제한하기 위해 사용되는 수치적 안정화 기법(Numerical Stabilization Technique)이다. 주요 목적은 기울기 크기(Gradient Magnitude)의 갑작스러운 증가로 인해 발생하는 불안정한 최적화 동작(Unstable Optimization Behavior)을 방지하는 것이다. 기울기 값(Gradient Values) 또는 기울기 노름(Gradient Norms)에 제어된 제약을 적용함으로써 신경망 아키텍처(Network Architecture)를 근본적으로 변경하지 않고도 안정적인 학습(Stable Learning)을 유지할 수 있도록 한다.

기울기 클리핑의 필요성은 주로 역전파(Backpropagation) 과정에서 기울기가 지나치게 커지는 기울기 폭발 문제(Exploding Gradient Problem)에서 비롯된다. 심층 신경망(Deep Neural Networks)에서 기울기는 반복적인 수학적 변환(Mathematical Transformations)을 포함하는 여러 계층(Layers)을 통해 전파된다. 이러한 변환이 기울기 크기를 증폭(Amplification)시키면 결과적으로 매개변수 갱신 크기가 불균형적으로 커질 수 있으며, 이로 인해 최적화 과정(Optimization Process)이 불안정해질 수 있다.

기울기 폭발(Exploding Gradients)은 시간 역전파(Backpropagation Through Time, BPTT)가 연속적인 시간 단계(Sequential Time Steps)에 걸쳐 야코비안 행렬(Jacobian Matrices)의 반복적인 곱셈을 포함하는 순환 신경망(Recurrent Neural Networks, RNNs)에서 특히 심각한 문제가 된다. 유사한 문제는 심층 순방향 신경망(Deep Feedforward Networks), 트랜스포머(Transformers), 강화학습 아키텍처(Reinforcement Learning Architectures)에서도 발생할 수 있다. 지나치게 큰 기울기 크기는 급격한 손실 증가(Abrupt Loss Increases), 수치적 오버플로(Numerical Overflow), 비유한 매개변수 값(Non-Finite Parameter Values), 완전한 학습 발산(Training Divergence)을 초래할 수 있다.

기울기 클리핑은 역전파를 통해 획득한 기울기가 최적화 알고리즘(Optimization Algorithm)에 전달되기 전에 이를 수정한다. 정상적인 학습 조건(Normal Training Conditions)에서는 기울기 크기가 사전에 정의된 제약 조건(Predefined Constraints)을 만족하는 경우 기울기가 변경되지 않는다. 기울기가 이러한 제약 조건을 초과하면 클리핑 메커니즘(Clipping Mechanism)이 기울기 크기를 감소시킨다. 이러한 조건부 개입(Conditional Intervention)은 극단적인 기울기 관측값(Extreme Gradient Observations)의 영향을 제한하면서 최적화가 정상적으로 진행될 수 있도록 한다.

값 기반 기울기 클리핑(Gradient Clipping by Value)은 가장 단순한 클리핑 전략(Clipping Strategies) 중 하나이다. 각 개별 기울기 성분(Individual Gradient Component)은 사전에 정의된 수치 구간(Predefined Numerical Interval)으로 제한되며, 일반적으로 −c에서 +c까지의 범위를 사용한다. 여기서 c는 클리핑 임계값(Clipping Threshold)을 나타낸다. 상한 경계(Upper Boundary)를 초과하는 기울기 성분은 +c로 대체되며, 하한 경계(Lower Boundary)보다 작은 성분은 −c로 대체된다. 허용 구간(Permitted Interval) 내에 존재하는 성분은 변경되지 않는다.

값 기반 기울기 클리핑의 수학적 정식화(Mathematical Formulation)는 g′ᵢ = max(−c, min(c, gᵢ))로 표현할 수 있다. 여기서 gᵢ는 개별 기울기 성분(Individual Gradient Component)을 나타내며, g′ᵢ는 클리핑된 기울기 값(Clipped Gradient Value)을 나타낸다. 이러한 접근 방식은 계산적으로 단순하지만, 기울기 성분을 독립적으로 수정(Independent Modification)하면 전체 기울기 벡터(Overall Gradient Vector)의 방향이 변경될 수 있으며, 결과적으로 의도된 최적화 궤적(Optimization Trajectory)에 영향을 미칠 수 있다.

노름 기반 기울기 클리핑(Gradient Clipping by Norm)은 개별 기울기 성분을 독립적으로 제한하는 대신 기울기 벡터(Gradient Vector)의 전체 크기(Overall Magnitude)를 제한하는 대안적인 메커니즘(Alternative Mechanism)을 제공한다. 선택된 매개변수 집합(Selected Collection of Parameters)에 대해 기울기 노름(Gradient Norm)을 계산하며, 해당 노름이 사전에 정의된 임계값(Predefined Threshold)을 초과하면 기울기 벡터의 크기를 재조정(Rescaling)한다. 이러한 접근 방식은 기울기 크기를 감소시키면서 원래의 기울기 방향(Original Gradient Direction)을 유지한다.

전역 노름 클리핑(Global Norm Clipping)의 수학적 정식화는 0이 아닌 기울기 벡터에 대해 g′ = g × min(1, c/‖g‖₂)로 표현할 수 있다. 여기서 g는 원본 기울기 벡터(Original Gradient Vector), c는 최대 허용 노름(Maximum Permitted Norm), ‖g‖₂는 유클리드 노름(Euclidean Norm)을 나타낸다. 기울기 노름이 임계값 이하로 유지되는 경우에는 어떠한 수정도 발생하지 않는다. 반대로 임계값을 초과하면 모든 기울기 성분이 동일한 비율로 감소한다(Proportional Reduction).

전역 노름 클리핑은 선택된 학습 가능한 매개변수(Trainable Parameters) 전체에서 기울기 성분의 상대적 기여도(Relative Contributions)를 유지하기 때문에 널리 사용된다. 값 기반 클리핑(Value-Based Clipping)과 달리 비례적 크기 재조정(Proportional Rescaling)은 최적화 알고리즘별 변환(Optimizer-Specific Transformations)이 적용되기 전에 원래의 기울기 방향을 유지한다. 이러한 특성은 최적화가 여러 신경망 계층(Neural Network Layers)에 분산된 매개변수의 조화로운 갱신(Coordinated Parameter Updates)에 의존하는 경우에 특히 유용하다.

계층별 기울기 클리핑(Layer-Wise Gradient Clipping)은 개별 신경망 계층(Individual Neural Network Layers) 또는 매개변수 그룹(Parameter Groups)에 클리핑 제약 조건(Clipping Constraints)을 독립적으로 적용한다. 이러한 접근 방식은 서로 다른 아키텍처 구성요소(Architectural Components) 사이에서 발생하는 상당한 기울기 크기 차이를 수용할 수 있다. 그러나 매개변수 그룹의 크기를 독립적으로 재조정하면 전체 기울기 방향이 변경될 수 있으므로, 실제 학습에서는 계층별 임계값(Layer-Specific Thresholds)의 선택이 중요한 고려사항이 된다.

클리핑 임계값(Clipping Threshold)은 기울기 수정(Gradient Modification)이 발생하는 시점을 결정하는 핵심 하이퍼파라미터(Hyperparameter)이다. 노름 기반 클리핑의 일반적인 실험 구성(Experimental Configurations)에는 0.5, 1.0, 5.0과 같은 임계값이 포함된다. 그러나 기울기 크기는 모델 아키텍처(Model Architecture), 손실 함수 스케일링(Loss Function Scaling), 배치 크기(Batch Size), 최적화 알고리즘 구성(Optimizer Configuration), 학습 데이터셋의 통계적 특성(Statistical Characteristics)에 따라 달라지므로 보편적으로 최적인 임계값(Universally Optimal Threshold)은 존재하지 않는다.

지나치게 작은 클리핑 임계값은 의미 있는 기울기 정보(Meaningful Gradient Information)를 억제하고 최적화 진행(Optimization Progress)을 상당히 저하시킬 수 있다. 거의 모든 학습 반복 단계(Training Iterations)에서 클리핑이 발생하면 최적화 알고리즘은 원래의 기울기 크기와 관계없이 지속적으로 제한된 기울기(Restricted Gradients)를 전달받을 수 있다. 반대로 지나치게 큰 임계값은 기울기 폭발에 대한 충분한 보호(Protection)를 제공하지 못하여 불안정한 매개변수 갱신(Unstable Parameter Updates)이 지속되도록 할 수 있다.

기울기 클리핑과 학습률(Learning Rate)은 모두 매개변수 갱신 크기에 영향을 미치므로 서로 직접적으로 상호작용(Interaction)한다. 추가적인 최적화 알고리즘 변환이 없는 기존 경사 하강법(Conventional Gradient Descent)의 경우, 노름 기반 클리핑은 기울기 기반 갱신 크기(Gradient-Based Update Magnitude)를 학습률과 클리핑 임계값의 곱으로 제한한다. 그러나 모멘텀(Momentum)과 적응형 최적화 알고리즘(Adaptive Optimization Algorithms)은 추가적인 변환(Additional Transformations)을 도입하므로, 기울기 클리핑이 반드시 최종 매개변수 변위(Final Parameter Displacement)에 동일한 크기 제한을 적용하는 것은 아니다.

기울기 클리핑이 모멘텀과 결합되면 클리핑된 기울기(Clipped Gradients)는 이후 최적화 단계에서 사용되는 누적 속도 통계(Accumulated Velocity Statistics)에 기여한다. Adam 또는 AdamW와 결합되는 경우 클리핑된 기울기는 1차 모멘트 추정값(First-Moment Estimates)과 2차 모멘트 추정값(Second-Moment Estimates)에 모두 영향을 미친다. 이러한 통계를 갱신하기 전에 극단적인 기울기(Extreme Gradients)를 클리핑하면 개별적인 기울기 급증(Gradient Spikes)이 여러 학습 반복 단계에 걸쳐 최적화 알고리즘 상태(Optimizer State)에 지나치게 큰 영향을 미치는 것을 방지할 수 있다.

혼합 정밀도 학습(Mixed-Precision Training)은 수치 표현 가능성(Numerical Representability)을 향상시키기 위해 기울기에 손실 스케일링 계수(Loss Scaling Factor)를 일시적으로 곱할 수 있으므로 추가적인 구현 고려사항(Implementation Considerations)을 발생시킨다. 기울기 클리핑은 일반적으로 기울기의 스케일링이 해제(Unscaling)된 이후, 최적화 알고리즘이 매개변수 갱신을 실행하기 전에 수행해야 한다. 스케일링된 기울기(Scaled Gradients)에 직접 클리핑을 적용하면 의도하지 않은 제약(Unintended Restrictions)이 발생하여 유효 클리핑 임계값(Effective Clipping Threshold)과 최적화 동작(Optimization Behavior)이 왜곡될 수 있다.

기울기 누적(Gradient Accumulation) 역시 기울기 클리핑과의 신중한 연계(Coordination)를 필요로 한다. 여러 미니배치(Mini-Batches)가 단일 최적화 알고리즘 갱신(Single Optimizer Update)에 기여하는 경우, 클리핑은 일반적으로 누적된 기울기(Accumulated Gradients)가 적절하게 정규화(Normalization)된 이후에 적용된다. 각 미니배치에 독립적으로 클리핑을 적용하면 서로 다른 수학적 결과(Mathematical Results)가 생성되며, 의도된 최적화 방향(Optimization Direction)이 변경될 수 있다. 따라서 클리핑 전략은 기울기 누적 메커니즘(Gradient Accumulation Mechanism)과 일관성을 유지해야 한다.

분산 신경망 학습(Distributed Neural Network Training)은 기울기 동기화(Gradient Synchronization)와 전역 노름 계산(Global Norm Calculation)에 관련된 문제를 발생시킨다. 모델 매개변수 또는 기울기가 여러 계산 장치(Computational Devices)에 분산되어 있는 경우, 각 장치에서 독립적으로 클리핑 노름(Clipping Norms)을 계산하면 의도된 전역 클리핑 동작(Global Clipping Behavior)을 재현하지 못할 수 있다. 분산된 매개변수 표현(Distributed Parameter Representations) 전체에 클리핑 제약 조건을 일관되게 적용하기 위해서는 적절한 통신(Communication) 및 집계 메커니즘(Aggregation Mechanisms)이 필요하다.

현대적인 딥러닝 프레임워크(Deep Learning Frameworks)는 값 기반 및 노름 기반 기울기 클리핑을 위한 내장 인터페이스(Built-In Interfaces)를 제공한다. PyTorch에서는 clip_grad_value\\_ 및 clip_grad_norm_과 같은 함수가 최적화 알고리즘 갱신 이전에 기울기를 수정한다. TensorFlow와 JAX 기반 최적화 라이브러리(JAX-Based Optimization Libraries)는 최적화 알고리즘 구성(Optimizer Configurations) 또는 기울기 변환(Gradient Transformations)을 통해 유사한 메커니즘을 제공한다. 정확한 구현을 위해서는 연산 순서(Operation Ordering), 매개변수 선택(Parameter Selection), 수치 정밀도(Numerical Precision)를 신중하게 고려해야 한다.

기울기 클리핑 모니터링(Gradient Clipping Monitoring)은 원본 기울기 노름(Original Gradient Norms), 클리핑된 기울기 노름(Clipped Gradient Norms), 클리핑 빈도(Clipping Frequency), 관련 학습 지표(Training Metrics)를 기록하는 과정을 포함한다. 간헐적인 클리핑(Occasional Clipping)은 해당 메커니즘이 개별적인 기울기 급증을 성공적으로 제어하고 있음을 나타낼 수 있다. 그러나 지속적인 클리핑(Persistent Clipping)은 부적절한 학습률, 불안정한 손실 스케일링(Unstable Loss Scaling), 초기화 문제(Problematic Initialization), 아키텍처상의 문제(Architectural Difficulties)를 나타낼 수 있다. 기울기 클리핑은 체계적인 학습 진단(Systematic Training Diagnostics)을 대체하기보다는 이를 보완해야 한다.

기울기 클리핑(Gradient Clipping)은 심층 신경망 학습(Deep Neural Network Training)에서 기울기 기반 최적화(Gradient-Based Optimization)와 수치적 안정성(Numerical Stability) 사이의 중요한 연결 관계를 제공한다. 값 기반 클리핑(Value-Based Clipping)은 개별 기울기 성분을 제한하는 반면, 노름 기반 클리핑(Norm-Based Clipping)은 비례적 크기 재조정(Proportional Rescaling)을 통해 전체 기울기 크기를 제어한다. 클리핑 임계값(Clipping Thresholds), 최적화 알고리즘 상호작용(Optimizer Interactions), 구현 요구사항(Implementation Requirements)에 대한 이해는 실무자가 의미 있는 기울기 정보와 효과적인 최적화 동역학(Effective Optimization Dynamics)을 유지하면서 학습 강건성(Training Robustness)을 향상시킬 수 있도록 한다.

## 06.07 Optimization Landscape

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

최적화 지형(Optimization Landscape)은 신경망 매개변수(Neural Network Parameters)와 학습 과정에서 최소화하려는 목적 함수(Objective Function) 사이의 수학적 관계(Mathematical Relationship)를 나타낸다. 가능한 각각의 매개변수 구성(Parameter Configuration)은 특정 목적 함수 값(Objective Function Value)에 대응하며, 매개변수 공간(Parameter Space) 내에서 고차원 표면(High-Dimensional Surface)을 형성한다. 이러한 최적화 지형에 대한 이해는 수렴 특성(Convergence Behavior), 최적화의 어려움(Optimization Difficulties), 다양한 학습 전략(Training Strategies)의 효과에 대한 통찰력을 제공한다.

신경망 최적화(Neural Network Optimization)에서 매개변수 공간은 모델 아키텍처(Model Architecture)와 관련된 모든 학습 가능한 가중치(Trainable Weights)와 편향(Biases)으로 구성된다. 따라서 수백만 개의 매개변수를 포함하는 신경망은 수백만 개의 차원(Dimensions)을 가진 최적화 지형을 정의한다. 이러한 지형 전체를 직접 시각화(Visualization)할 수는 없지만, 수학적 분석(Mathematical Analysis)과 계산적 근사(Computational Approximations)를 통해 학습에 영향을 미치는 중요한 구조적 특성(Structural Characteristics)을 파악할 수 있다.

최적화 지형은 신경망 아키텍처(Network Architecture), 활성화 함수(Activation Functions), 손실 함수(Loss Functions), 학습 데이터(Training Data), 규제 메커니즘(Regularization Mechanisms)을 포함하는 여러 상호작용 요소(Interacting Factors)에 의해 결정된다. 이러한 구성요소 중 어느 하나라도 변경되면 목적 함수의 기하학적 구조(Geometry)가 달라질 수 있다. 따라서 최적화의 어려움을 선택된 최적화 알고리즘(Optimizer)에만 전적으로 귀속시킬 수는 없으며, 기반 모델(Underlying Model)과 목적 함수 정식화(Objective Formulation) 역시 학습 동작(Training Behavior)에 영향을 미친다.

볼록 최적화 지형(Convex Optimization Landscapes)은 전역 최적해(Globally Optimal Solutions)의 식별을 단순화하는 수학적 특성(Mathematical Properties)을 가진다. 볼록 목적 함수(Convex Objective Function)에서는 모든 지역 최솟값(Local Minimum)이 전역 최솟값(Global Minimum)이 되지만, 여러 개의 전역 최소화 해(Global Minimizers)가 존재할 수도 있다. 적절한 조건에서 기울기 기반 최적화 알고리즘(Gradient-Based Optimization Algorithms)은 이러한 해를 향해 안정적으로 수렴할 수 있다. 그러나 심층 신경망의 목적 함수(Deep Neural Network Objectives)는 일반적으로 볼록성 요구사항(Convexity Requirements)을 만족하지 않는다.

비볼록 최적화 지형(Non-Convex Optimization Landscapes)은 지역 최솟값(Local Minima), 지역 최댓값(Local Maxima), 안장점(Saddle Points), 좁은 골짜기(Narrow Valleys), 상대적으로 평탄한 영역(Flat Regions)을 포함하는 복잡한 기하학적 구조(Complex Geometric Structures)를 가진다. 이러한 구조는 기울기 기반 매개변수 갱신(Gradient-Based Parameter Updates)의 방향과 크기에 영향을 미칠 수 있다. 비볼록성(Non-Convexity)의 존재로 인해 기존 최적화 알고리즘은 전역 최적성(Global Optimality)을 보편적으로 보장할 수 없지만, 실제로는 만족스러운 해(Satisfactory Solutions)가 빈번하게 획득된다.

지역 최솟값(Local Minimum)은 목적 함수 값이 충분히 가까운 주변 매개변수 구성의 목적 함수 값보다 크지 않은 매개변수 구성에 해당한다. 전역 최솟값(Global Minimum)은 전체 매개변수 공간에서 달성 가능한 가장 낮은 목적 함수 값(Lowest Achievable Objective Function Value)에 해당한다. 신경망은 서로 다른 목적 함수 값을 가지는 수많은 지역 최솟값을 포함할 수 있지만, 서로 다른 다수의 매개변수 구성이 유사하게 효과적인 예측(Similarly Effective Predictions)과 비교 가능한 학습 성능(Comparable Training Performance)을 생성할 수도 있다.

안장점(Saddle Points)은 목적 함수가 특정 방향에서는 증가하고 다른 방향에서는 감소하는 특성을 나타내는 정지점(Stationary Points)이다. 안장점에서는 기울기(Gradient)가 0이 될 수 있지만, 해당 매개변수 구성이 반드시 지역 최솟값을 나타내는 것은 아니다. 고차원 최적화 지형(High-Dimensional Optimization Landscapes)에서 안장점과 그 주변 영역(Surrounding Regions)은 약하거나 모호한 기울기 정보(Weak or Ambiguous Gradient Information)를 생성함으로써 학습 과정을 상당히 지연시킬 수 있다.

평탄 영역(Plateaus)은 매개변수 구성의 변화에 따라 목적 함수 값이 느리게 변화하는 최적화 지형의 상대적으로 평평한 영역(Relatively Flat Regions)을 나타낸다. 이러한 영역 내에서는 기울기가 극도로 작아질 수 있으며, 결과적으로 제한적인 매개변수 갱신(Limited Parameter Updates)과 느린 최적화 진행(Slow Optimization Progress)이 발생한다. 포화 활성화 함수(Saturating Activation Functions), 부적절한 초기화(Unfavorable Initialization), 특정 아키텍처 구조(Architectural Structures)는 평탄 영역 또는 약한 기울기 정보가 장기간 지속되는 영역의 형성에 기여할 수 있다.

최적화 지형의 곡률(Curvature)은 모델 매개변수가 수정됨에 따라 기울기가 얼마나 빠르게 변화하는지를 설명한다. 2차 도함수(Second-Order Derivatives)는 헤시안 행렬(Hessian Matrix)을 통해 이러한 곡률에 대한 수학적 정보를 제공한다. 양의 곡률(Positive Curvature)은 국소적으로 기울기가 증가하는 특성을 나타내는 반면, 음의 곡률(Negative Curvature)은 국소적인 오목 동작(Locally Concave Behavior)과 관련된 방향을 나타낸다. 0에 가까운 곡률(Near-Zero Curvature)은 목적 함수가 상대적으로 느리게 변화하는 방향을 식별한다.

헤시안 행렬의 고윳값(Eigenvalues)은 최적화 지형의 국소적 기하 구조(Local Geometry)에 대한 추가적인 통찰력을 제공한다. 큰 양의 고윳값(Large Positive Eigenvalues)은 상당한 양의 곡률을 가지는 방향에 해당하며, 음의 고윳값(Negative Eigenvalues)은 음의 곡률을 가지는 방향을 나타낸다. 양의 고윳값과 음의 고윳값이 혼재하는 경우 안장점 영역(Saddle Regions)의 특성을 나타낼 수 있으며, 양의 고윳값 사이에 상당한 차이가 존재하는 경우 조건 불량 최적화 문제(Ill-Conditioned Optimization Problems)를 나타낼 수 있다.

조건 불량 최적화 지형(Ill-Conditioned Optimization Landscapes)은 매개변수 차원(Parameter Dimensions)에 따라 곡률이 상당히 다를 때 발생한다. 이러한 지형은 특정 방향에서는 목적 함수가 빠르게 변화하지만 다른 방향에서는 느리게 변화하는 좁은 골짜기(Narrow Valleys)를 포함하는 경우가 많다. 경사 하강법(Gradient Descent)은 급경사 차원(Steep Dimensions)을 가로질러 진동하는 동시에 상대적으로 평탄한 차원(Flatter Dimensions)에서는 충분한 진전을 이루지 못할 수 있다. 결과적으로 비효율적인 최적화 궤적(Inefficient Optimization Trajectories)과 장기간의 수렴 시간(Prolonged Convergence Times)이 발생한다.

모멘텀 기반 최적화 알고리즘(Momentum-Based Optimization Algorithms)은 과거 기울기 정보(Historical Gradient Information)를 누적함으로써 복잡한 최적화 지형의 기하학적 구조와 관련된 특정 문제를 해결한다. 일관된 기울기 방향(Consistent Gradient Directions)은 상대적으로 평탄한 영역을 통과하는 이동을 가속할 수 있으며, 교대로 변화하는 기울기 방향(Alternating Gradient Directions)은 서로 부분적으로 상쇄될 수 있다. 네스테로프 가속(Nesterov Acceleration)은 추가적으로 예측적 기울기 평가(Anticipatory Gradient Evaluation)를 도입하여 최적화 알고리즘이 변화하는 곡률(Changing Curvature)에 직면했을 때 최적화 궤적 보정(Trajectory Correction)을 향상시킬 수 있다.

AdaGrad, RMSProp, Adam, AdamW와 같은 적응형 최적화 알고리즘(Adaptive Optimization Algorithms)은 매개변수별 갱신 크기(Parameter-Specific Update Magnitudes)를 수정함으로써 서로 다른 기울기 특성(Heterogeneous Gradient Characteristics)에 대응한다. 이러한 적응형 스케일링 메커니즘(Adaptive Scaling Mechanisms)은 서로 다른 매개변수 차원이 상당히 상이한 기울기 통계(Gradient Statistics)를 나타낼 때 최적화 효율성(Optimization Efficiency)을 향상시킬 수 있다. 그럼에도 불구하고 이러한 알고리즘은 비볼록성을 제거하거나 전역적으로 최적인 매개변수 구성(Globally Optimal Configurations)으로의 수렴을 보장하지 않는다.

급경사 최솟값(Sharp Minima)과 평탄한 최솟값(Flat Minima)의 구분은 신경망 일반화(Neural Network Generalization)와 관련하여 빈번하게 논의된다. 급경사 최솟값은 매개변수에 교란(Perturbation)이 가해질 때 목적 함수 값이 상대적으로 빠르게 증가하는 특성을 나타내는 반면, 평탄한 최솟값은 주변 매개변수 구성에서 비교적 안정적인 목적 함수 값(Stable Objective Values)을 유지한다. 평탄한 해(Flat Solutions)는 때때로 향상된 일반화 성능(Improved Generalization)과 관련되지만, 이러한 관계는 매개변수화(Parameterization), 교란의 정의(Perturbation Definitions), 기타 학습 조건(Training Conditions)에 따라 달라진다.

과매개변수화(Overparameterization)는 현대적인 신경망 최적화 지형의 기하학적 구조에 상당한 영향을 미친다. 모델이 학습 데이터를 표현하는 데 필요한 것보다 훨씬 많은 학습 가능한 매개변수를 포함하는 경우, 여러 매개변수 구성이 유사하게 낮은 학습 손실(Training Losses)을 달성할 수 있다. 이러한 구성은 유리한 해의 확장된 영역(Extended Regions) 또는 연결된 집합(Connected Sets)을 형성할 수 있으며, 이로 인해 유일한 전역 최소화 해(Unique Global Minimizer)를 발견하는 것의 실질적인 중요성이 감소할 수 있다.

매개변수 대칭성(Parameter Symmetries)은 신경망 최적화 지형에 추가적인 구조적 복잡성(Structural Complexity)을 도입한다. 예를 들어, 은닉 뉴런(Hidden Neurons)의 위치를 교환하고 관련 연결(Associated Connections)을 일관되게 순열 변환(Permutation)하면 서로 다른 매개변수 구성을 생성하면서도 신경망의 기능적 동작(Functional Behavior)을 유지할 수 있다. 특정 활성화 함수는 동등한 매개변수 크기 재조정(Equivalent Parameter Rescaling)도 허용한다. 이러한 대칭성은 매개변수 공간 내의 서로 다른 위치가 기능적으로 동등한 모델(Functionally Equivalent Models)을 나타낼 수 있음을 보여준다.

확률적 기울기 추정(Stochastic Gradient Estimation)은 최적화 궤적에 잡음(Noise)을 도입함으로써 신경망이 복잡한 최적화 지형을 탐색하는 방식에 영향을 미친다. 미니배치 기울기(Mini-Batch Gradients)는 전체 학습 목적 함수(Complete Training Objective)의 정확한 기울기와 다를 수 있으며, 이로 인해 매개변수 갱신에 변동(Fluctuations)이 발생한다. 적절한 조건에서 이러한 변동은 최적화 과정이 특정 안장점 영역이나 얕은 지역 최솟값(Shallow Minima)에서 벗어나는 데 도움을 줄 수 있지만, 지나치게 큰 잡음은 정밀한 수렴(Precise Convergence)을 방해할 수도 있다.

학습률 스케줄링(Learning Rate Scheduling)과 기울기 클리핑(Gradient Clipping)은 최적화 지형에서의 이동을 관리하기 위한 상호 보완적 메커니즘(Complementary Mechanisms)을 제공한다. 높은 학습률(Larger Learning Rates)은 더욱 광범위한 탐색(Broader Exploration)을 지원할 수 있으며, 낮은 학습률(Smaller Learning Rates)은 유리한 매개변수 구성 주변에서 더욱 정밀한 조정(Precise Adjustments)을 가능하게 한다. 기울기 클리핑은 급경사 영역(Steep Regions)에서 발생하는 지나치게 큰 기울기를 제한함으로써 기반 목적 함수(Underlying Objective Function)를 직접 수정하지 않고도 불안정한 매개변수 갱신을 방지하는 데 도움을 준다.

최적화 지형의 실제 분석(Practical Analysis)은 저차원 투영(Low-Dimensional Projections), 매개변수 보간(Parameter Interpolation), 기울기 노름 측정(Gradient Norm Measurements), 근사 헤시안 스펙트럼 분석(Approximate Hessian Spectral Analysis)에 빈번하게 의존한다. 이러한 기법은 국소 곡률(Local Curvature), 해 사이의 연결성(Connectivity Between Solutions), 매개변수 교란에 대한 민감도(Sensitivity to Parameter Perturbations)에 관한 부분적인 정보를 제공한다. 그러나 저차원 표현(Low-Dimensional Representations)은 중요한 고차원 구조(High-Dimensional Structures)를 드러내지 못할 수 있으므로 신중하게 해석해야 한다.

최적화 지형(Optimization Landscape)에 대한 이해는 경사 하강법(Gradient Descent), 모멘텀(Momentum), 적응형 최적화 알고리즘(Adaptive Optimizers), 학습률 스케줄(Learning Rate Schedules), 기울기 클리핑(Gradient Clipping)에 대한 통합적인 관점(Unified Perspective)을 확립한다. 이러한 기법은 수렴 속도(Convergence Speed), 수치적 안정성(Numerical Stability), 계산 효율성(Computational Efficiency) 사이의 균형을 유지하면서 신경망이 복잡한 목적 함수의 기하학적 구조(Complex Objective Function Geometry)를 탐색하는 방식에 영향을 미친다. 또한 최적화 지형 분석(Landscape Analysis)은 매개변수 초기화(Parameter Initialization), 정규화(Normalization), 아키텍처 설계(Architectural Design), 일반화 전략(Generalization Strategies)에 관한 합리적인 의사결정(Informed Decisions)을 지원한다.
