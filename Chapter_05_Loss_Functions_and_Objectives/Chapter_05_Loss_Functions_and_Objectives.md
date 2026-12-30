**Volume 18. Neural Networks**


# 05. Loss Functions and Objectives

## 05.00 Objective Function Concept

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

An objective function is a mathematical expression that defines what a neural network is expected to achieve during learning. It converts the desired behavior of a model into a measurable numerical quantity that can be optimized through computational methods. Without an objective function, a neural network has no explicit criterion for determining whether its predictions are correct, its parameters are appropriate, or its performance is improving.

The fundamental purpose of an objective function is to establish a connection between the learning problem and mathematical optimization. A neural network transforms input data into predictions through successive computational layers, while the objective function evaluates the quality of those predictions. This evaluation provides a quantitative learning signal that guides the adjustment of weights and biases throughout the network.

Although the terms loss function, cost function, and objective function are frequently used interchangeably, they can represent different levels of mathematical abstraction. A loss function typically measures the error associated with an individual prediction, whereas a cost function aggregates losses across multiple samples. An objective function may additionally incorporate regularization terms, constraints, and other optimization requirements.

In supervised learning, the objective function is commonly constructed by comparing predicted outputs with corresponding ground-truth labels. The difference between these values is transformed into a scalar quantity representing prediction error. The network attempts to minimize this quantity by adjusting its internal parameters, gradually discovering relationships between input features and expected outputs through repeated training iterations.

A general supervised learning objective can be expressed as the average loss over a collection of training samples, optionally combined with a regularization term. The prediction loss measures how accurately the network reproduces the expected outputs, while regularization discourages undesirable parameter configurations. A weighting coefficient determines the relative importance of regularization within the overall optimization process.

The objective function operates as a function of the trainable parameters of the neural network. Although training inputs and target outputs are generally fixed for a particular optimization step, the predictions change whenever weights and biases are modified. Consequently, the objective value changes with the parameter configuration, creating a multidimensional optimization landscape that represents possible learning outcomes.

During the forward pass, input data propagates through the network to produce predictions, which are subsequently evaluated by the objective function. During the backward pass, backpropagation computes the derivatives of the objective with respect to trainable parameters. These derivatives indicate how local parameter changes influence the objective value and provide the information required for gradient-based optimization.

The optimizer uses the calculated gradients to update network parameters in a direction intended to improve the objective. Gradient descent and its variants generally seek to minimize the objective by moving against its gradient. When a learning problem is formulated as maximization, such as maximizing likelihood or expected reward, it can often be converted into minimization by changing the sign of the corresponding function.

The selection of an objective function depends fundamentally on the characteristics of the learning task. Regression problems require objectives that measure discrepancies between continuous numerical predictions and target values. Classification problems require objectives that evaluate predicted class probabilities or classification scores. Other learning tasks may require objectives based on similarity, reconstruction quality, or distributional consistency.

For regression tasks, Mean Squared Error measures the average squared difference between predicted and actual values, assigning greater importance to large prediction errors. Mean Absolute Error measures the average absolute difference and is generally less sensitive to extreme observations. Huber Loss combines quadratic and linear error behavior, providing a balance between smooth optimization and robustness against outliers.

Classification objectives commonly employ cross-entropy to measure the discrepancy between target labels and predicted probability distributions. Binary Cross-Entropy is appropriate for binary classification and independent binary labels, while Categorical Cross-Entropy is widely used for mutually exclusive multiclass classification. These objectives encourage neural networks to assign higher probabilities to correct classes while penalizing incorrect predictions.

Objective functions also have important connections with probability theory and statistical inference. Negative Log-Likelihood transforms the maximization of observed data likelihood into a minimization problem. Under suitable probabilistic assumptions, familiar loss functions such as Mean Squared Error and Cross-Entropy can be derived from likelihood-based formulations, providing a statistical interpretation of neural network training.

Information theory provides another foundation for objective function design. Kullback-Leibler Divergence measures the discrepancy between two probability distributions and is closely related to cross-entropy. Distribution-based objectives are particularly useful when learning involves probabilistic predictions, knowledge distillation, representation learning, or matching the behavior of a model to a reference probability distribution.

An effective objective function should provide meaningful gradients across relevant regions of the parameter space. Differentiability is particularly valuable because most neural network training algorithms depend on gradient information. However, strict differentiability at every point is not always necessary, since certain nondifferentiable functions can be optimized using subgradients or other suitable computational techniques.

The mathematical shape of an objective function influences the stability and efficiency of training. Smooth regions generally support predictable parameter updates, whereas steep gradients, flat regions, and irregular curvature can complicate optimization. Deep neural networks typically produce nonconvex objective landscapes containing saddle points, local minima, and numerous parameter configurations with similar objective values.

The numerical scale of an objective function also affects training behavior. Multiplying an objective by a positive constant does not change its theoretical minimizers, but it changes gradient magnitudes and may influence practical optimization dynamics. Appropriate normalization, reduction methods, learning rate selection, and numerical precision are therefore important considerations when implementing objective functions in deep learning systems.

Modern neural networks are commonly trained using mini-batches rather than evaluating the entire training dataset during every optimization step. Each mini-batch provides an estimate of the empirical training objective and its gradient. Although individual estimates contain statistical variability, repeated updates allow the network to approximate improvements in the overall objective while maintaining computational efficiency.

A distinction must be established between the empirical training objective and the expected objective over the underlying data distribution. Minimizing training loss does not necessarily guarantee accurate predictions on previously unseen samples. The broader purpose of learning is to achieve generalization, meaning that the relationships captured during optimization remain useful beyond the particular examples encountered during training.

Regularization extends the objective function by incorporating additional mathematical preferences. L1 regularization encourages sparse parameter configurations, while L2 regularization penalizes large parameter magnitudes. These penalties can help control model complexity and reduce overfitting, although their effectiveness depends on the architecture, dataset, optimization algorithm, and strength of the regularization applied.

Class imbalance presents another important challenge in objective function design. When certain classes occur much more frequently than others, an unweighted objective may become dominated by majority-class examples. Class weighting and Focal Loss modify the contribution of individual samples, allowing training to place greater emphasis on underrepresented classes or difficult predictions when appropriate.

Complex neural networks frequently employ composite objective functions containing multiple loss components. An object detection network, for example, may simultaneously optimize classification accuracy, bounding box localization, and object confidence. Each component represents a different learning requirement, and weighting coefficients determine how these requirements contribute to the combined objective used during parameter optimization.

Multi-task learning extends this principle by training a shared neural network to perform several related tasks. The objective may combine classification, regression, reconstruction, or other task-specific losses. Because individual components can have different numerical scales and conflicting gradient directions, balancing their contributions is essential for achieving satisfactory performance across the intended tasks.

Objective functions should also be distinguished from evaluation metrics. An evaluation metric measures performance according to a particular application requirement, whereas a training objective must provide a practical optimization signal. Accuracy, F1-score, and certain detection metrics may be unsuitable for direct gradient-based optimization, making differentiable surrogate objectives necessary during neural network training.

In industrial applications, objective function design must reflect the operational consequences of prediction errors. Missing a manufacturing defect may be considerably more costly than incorrectly rejecting an acceptable product. Similarly, large estimation errors in robotic perception may have more serious consequences than small deviations. Cost-sensitive objectives can incorporate such differences into the learning process.

Custom objective functions allow developers to introduce domain-specific requirements that conventional losses cannot adequately represent. These requirements may include physical consistency, geometric relationships, temporal continuity, or asymmetric error penalties. However, every additional objective component should be mathematically justified and evaluated to ensure that it produces meaningful gradients and supports the intended model behavior.

Ultimately, the objective function defines the mathematical direction of neural network learning. Network architecture determines what relationships a model can represent, backpropagation determines how gradients are calculated, and optimization algorithms determine how parameters are updated. The objective function establishes what these mechanisms collectively attempt to achieve, making its design a fundamental requirement for reliable deep learning systems.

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

Mean Squared Error (MSE), Mean Absolute Error (MAE), and Huber Loss are fundamental loss functions used to train neural networks for regression problems. These functions quantify the discrepancy between predicted numerical values and corresponding ground-truth targets. Although all three objectives seek to reduce prediction errors, their mathematical properties differ significantly in terms of error sensitivity, gradient behavior, and robustness against outliers.

In regression tasks, a neural network learns a mapping from input features to continuous output values. The difference between a predicted value and its corresponding target is commonly referred to as a residual or prediction error. A regression loss function transforms these residuals into nonnegative numerical quantities, which are aggregated across training samples to establish an objective that can be minimized through gradient-based optimization.

Mean Squared Error calculates the average of the squared differences between predicted and actual values. For a dataset containing N samples, MSE is defined as the sum of the squared residuals divided by N. Squaring the residuals ensures that positive and negative errors do not cancel each other and causes larger prediction errors to contribute disproportionately to the overall loss. This characteristic strongly encourages the reduction of substantial deviations.

For example, consider three predictions with absolute errors of 1, 2, and 6 units. Their squared errors are 1, 4, and 36, respectively, producing an MSE of approximately 13.67. The largest prediction error contributes most of the total loss, despite representing only one-third of the observations. This behavior illustrates why MSE is particularly suitable when large prediction errors must be penalized more severely than smaller deviations.

The derivative of the squared error with respect to the predicted value is proportional to the residual. Consequently, larger prediction errors generate larger gradient magnitudes, encouraging stronger corrective parameter updates during training. As predictions approach their target values, the gradients become progressively smaller. This continuous gradient behavior makes MSE mathematically convenient for backpropagation and numerical optimization.

Mean Squared Error also has a statistical interpretation based on maximum likelihood estimation. When prediction errors are assumed to follow an independent Gaussian distribution with constant variance, minimizing MSE is equivalent to maximizing the likelihood of the observed targets. Under the squared-error criterion, the optimal population-level prediction for a given input corresponds to the conditional mean of the target distribution.

Despite its mathematical advantages, MSE is highly sensitive to outliers and corrupted training labels. A small number of extreme residuals can dominate the objective function and redirect optimization toward unusual observations. In datasets containing measurement errors, sensor failures, or unreliable annotations, this sensitivity may reduce predictive accuracy for typical samples and negatively affect the generalization capability of the trained model.

Mean Absolute Error measures the average absolute difference between predicted and actual values. Unlike MSE, MAE does not square the residuals, meaning that prediction errors contribute linearly to the overall loss. A prediction error of ten units contributes exactly ten times as much as an error of one unit. This linear penalty reduces the influence of extreme observations and provides greater robustness when training data contains unusually large errors.

Using the same prediction errors of 1, 2, and 6 units, MAE produces an average loss of 3 units. The largest residual remains important, but its relative contribution is considerably smaller than under MSE. Another practical advantage of MAE is that its numerical value is expressed in the same measurement units as the target variable, making the resulting error easier to interpret in engineering and operational applications.

The gradient of the absolute error with respect to the prediction is positive when the prediction exceeds the target and negative when it falls below the target. Its magnitude remains constant for nonzero residuals. Although MAE is not differentiable at zero, modern deep learning frameworks typically use an appropriate subgradient convention, allowing the function to participate effectively in automatic differentiation and neural network training.

The constant gradient magnitude of MAE provides consistent corrective signals regardless of residual size. However, this property can also make precise convergence more challenging because gradients do not gradually decrease as predictions approach their targets. Depending on the optimizer and learning rate, parameter updates may oscillate near an optimal solution. Appropriate learning rate schedules can help mitigate this behavior during later training stages.

From a statistical perspective, minimizing MAE corresponds to maximum likelihood estimation under an independent Laplace error distribution with constant scale. The optimal population-level prediction under absolute error is a conditional median rather than a conditional mean. This distinction becomes particularly important when target distributions are asymmetric or contain extreme values, because the median is generally less sensitive to unusual observations.

Huber Loss combines the quadratic behavior of MSE with the linear behavior of MAE. It introduces a positive threshold parameter, commonly denoted by delta, that determines the transition between these two error regimes. When the absolute residual is smaller than or equal to delta, the loss follows a quadratic expression. When the residual exceeds delta, the loss increases linearly, limiting the influence of exceptionally large prediction errors.

For residuals within the threshold, Huber Loss is defined as one-half of the squared residual. For larger residuals, it is defined as delta multiplied by the difference between the absolute residual and one-half of delta. These expressions are constructed so that both the loss value and its first derivative remain continuous at the transition boundary, providing a smooth connection between quadratic and linear error penalties.

The gradient of Huber Loss is proportional to the residual within the quadratic region and is limited to a magnitude of delta outside that region. This gradient behavior combines the fine-grained corrective capability of squared error near accurate predictions with the robustness of absolute error for extreme deviations. Unlike MSE, unusually large residuals cannot generate arbitrarily large gradients with respect to the predicted output.

The threshold parameter plays a central role in determining the behavior of Huber Loss. A sufficiently large delta causes most residuals to remain within the quadratic region, producing behavior similar to squared error. A smaller delta places more residuals within the linear region, making the objective more robust against outliers. After appropriate scaling, Huber Loss approaches absolute error behavior as delta becomes increasingly small.

Selecting an appropriate delta requires consideration of target units, expected measurement noise, residual distributions, and operational error tolerances. A threshold that is suitable for temperature prediction may be inappropriate for weight estimation or spatial localization. In practice, developers can examine residual statistics from baseline models and compare several threshold values using validation data to identify an effective balance between accuracy and robustness.

The numerical scales of MSE, MAE, and Huber Loss must also be considered when comparing training results. MSE is expressed in squared target units, whereas MAE retains the original measurement units. Root Mean Squared Error (RMSE) restores the original units by taking the square root of MSE. However, RMSE remains more sensitive to large errors than MAE, reflecting the underlying squared-error formulation.

In practical neural network implementations, these loss functions are readily available through frameworks such as PyTorch, TensorFlow, and Keras. Developers must ensure that predicted outputs and target tensors have compatible shapes, numerical types, and measurement scales. Incorrect tensor broadcasting or unintended reduction across dimensions can produce misleading loss values even when the training process appears to execute successfully.

Loss reduction determines how individual prediction errors are aggregated into the final scalar objective. Mean reduction calculates the average loss across relevant elements, while sum reduction accumulates their total contribution. Unreduced loss values can support sample weighting, masking, and detailed error analysis. Consistent reduction methods are essential when comparing experiments involving different batch sizes, output dimensions, or numbers of valid observations.

In multi-output regression, target variables may have substantially different numerical ranges and physical units. Without appropriate normalization or weighting, variables with larger residual magnitudes can dominate the objective, particularly when MSE is used. Standardizing target variables or assigning task-specific loss weights helps establish balanced learning signals and prevents the optimization process from disproportionately emphasizing a particular output dimension.

Industrial regression applications demonstrate the practical importance of selecting an appropriate loss function. In weight estimation, dimensional inspection, temperature forecasting, and robotic localization, measurements may contain both ordinary noise and occasional extreme deviations. MSE is useful when large errors carry substantial operational costs, while MAE and Huber Loss can improve robustness when unusual observations result from unreliable measurements rather than meaningful events.

The selection of a regression loss should not be based exclusively on the lowest training loss. Different loss functions have different mathematical scales, making their raw values unsuitable for direct comparison. Models should instead be evaluated using consistent validation metrics, residual distributions, maximum errors, and application-specific performance requirements. Error analysis should also distinguish genuine difficult samples from corrupted or incorrectly labeled observations.

Ultimately, MSE, MAE, and Huber Loss represent different mathematical approaches to defining acceptable regression behavior. MSE emphasizes the reduction of large errors, MAE provides interpretable and robust linear penalties, and Huber Loss balances smooth optimization with controlled sensitivity to outliers. Understanding these differences enables developers to select objectives that align with data characteristics, statistical assumptions, optimization requirements, and real-world engineering constraints.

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

Binary Cross-Entropy (BCE) is a fundamental loss function used to train neural networks for binary classification and independent multi-label classification problems. It measures the discrepancy between target labels and predicted probabilities, providing a quantitative objective for learning. Unlike regression losses that primarily measure numerical distances, BCE evaluates how effectively a model assigns probability to the correct outcome.

Binary classification involves determining whether an input sample belongs to one of two possible categories. Typical examples include defect detection, spam identification, equipment failure prediction, and object presence recognition. The target label is conventionally represented as either zero or one, while the neural network produces a probability indicating the estimated likelihood that the input belongs to the positive class.

The predicted probability in binary classification is commonly obtained by applying the sigmoid activation function to the raw output of a neural network. This raw output is referred to as a logit and can take any real numerical value. The sigmoid function transforms the logit into a value between zero and one, allowing the prediction to be interpreted as the estimated probability of a positive outcome under the model.

For an individual training sample, Binary Cross-Entropy is defined as the negative sum of two logarithmic terms. If y represents the target label and p represents the predicted probability, the loss is expressed as BCE = −[y log(p) + (1 − y) log(1 − p)]. The first term evaluates the probability assigned to the positive outcome, while the second evaluates the probability assigned to the negative outcome.

When the target label is one, the second term becomes zero, and the loss reduces to the negative logarithm of the predicted probability. When the target label is zero, the first term becomes zero, and the loss becomes the negative logarithm of one minus the predicted probability. This mathematical formulation ensures that the objective penalizes the model according to the probability assigned to the correct class.

For example, when the target label is one and the predicted probability is 0.9, the resulting BCE loss is approximately 0.105. If the predicted probability decreases to 0.5, the loss increases to approximately 0.693. When the predicted probability is only 0.1, the loss reaches approximately 2.303. These values demonstrate how BCE increasingly penalizes predictions that assign low probabilities to correct outcomes.

An important characteristic of Binary Cross-Entropy is its asymmetric penalty with respect to the probability assigned to the correct outcome. Confident and correct predictions produce small losses, whereas confident and incorrect predictions produce substantially larger losses. As the probability assigned to the correct outcome approaches zero, the theoretical loss increases without bound, strongly discouraging incorrect confidence.

Binary Cross-Entropy has a direct statistical interpretation based on the Bernoulli probability distribution. A binary target can be modeled as a Bernoulli random variable whose probability parameter is estimated by a neural network. Maximizing the likelihood of observed binary labels is equivalent to minimizing their negative log-likelihood, which produces the BCE objective under the assumption of conditionally independent observations.

The relationship between BCE and maximum likelihood estimation provides a theoretical foundation for probabilistic classification. Under suitable conditions, minimizing the expected BCE encourages a model to estimate the true conditional probability of the positive class. However, finite training datasets, model limitations, regularization, and distribution shifts can prevent the resulting predictions from being perfectly calibrated in practical applications.

The gradient behavior of Binary Cross-Entropy is particularly advantageous when combined with sigmoid activation. The derivative of the combined loss with respect to the output logit simplifies to the predicted probability minus the target label. This expression provides a direct corrective learning signal and avoids the additional sigmoid derivative factor that appears when squared-error loss is applied to sigmoid-based binary classification.

When a model confidently predicts an incorrect class, the BCE gradient with respect to the logit can remain substantial even when the sigmoid function operates near saturation. In contrast, combining sigmoid activation with Mean Squared Error may produce very small gradients in these regions. This difference helps explain why BCE is generally preferred over squared-error objectives for training probabilistic binary classifiers.

Numerical stability is an essential consideration when implementing Binary Cross-Entropy. Directly calculating logarithms of predicted probabilities can produce numerical errors when probabilities become extremely close to zero or one. Finite-precision arithmetic may round these values to exact boundary values, resulting in undefined logarithms, infinite losses, or invalid gradients that interrupt the training process.

Modern deep learning frameworks address this problem by providing numerically stable implementations that combine sigmoid activation and Binary Cross-Entropy into a single operation. These implementations calculate the loss directly from logits using stable mathematical transformations, such as the softplus function. This approach avoids explicitly computing logarithms of potentially saturated probabilities and improves reliability during training.

In PyTorch, BCELoss expects probability values that have already been transformed into the appropriate numerical range. BCEWithLogitsLoss instead accepts raw logits and internally combines sigmoid activation with Binary Cross-Entropy. The latter is generally preferred for training because of its numerical stability. Applying sigmoid activation before BCEWithLogitsLoss would incorrectly transform the predictions twice and alter the intended objective.

TensorFlow and Keras provide BinaryCrossentropy with a configurable from_logits parameter. When this parameter is enabled, the loss expects raw logits and performs the required stable transformation internally. When it is disabled, the loss expects predicted probabilities. Maintaining consistency between the output layer configuration and the loss function is essential for obtaining mathematically correct training behavior.

Binary Cross-Entropy is also widely used in multi-label classification, where an input sample may simultaneously belong to several categories. Instead of producing a single mutually exclusive class distribution, the neural network generates an independent logit for each label. BCE is calculated separately for every label, and the resulting losses are aggregated to establish the overall optimization objective.

For example, an industrial inspection image may simultaneously contain scratches, dents, discoloration, and contamination. Each defect category can be represented by an independent binary target. Applying sigmoid activation and BCE to each output allows the model to predict multiple defects within the same image. Unlike softmax-based classification, this formulation does not require the probabilities of different categories to sum to one.

Loss reduction determines how Binary Cross-Entropy values are aggregated across samples and output labels. Mean reduction produces an average loss, while sum reduction accumulates individual contributions. Unreduced losses allow developers to implement sample weighting, label-specific weighting, or masking of unavailable annotations. The selected reduction method influences gradient magnitudes and must remain consistent across comparative experiments.

Class imbalance presents a significant challenge in binary classification because positive and negative samples may occur at substantially different frequencies. In industrial anomaly detection, for example, defective products may represent only a small proportion of the available training data. Standard BCE may become dominated by negative samples, allowing a model to achieve a relatively low average loss while failing to identify important positive cases.

Weighted Binary Cross-Entropy addresses this limitation by assigning different importance to positive and negative observations. Increasing the contribution of positive examples can encourage the model to detect underrepresented classes more effectively. However, excessive weighting may increase false-positive predictions or distort probability calibration. Weighting coefficients should therefore be selected using validation results and application-specific error costs.

The probability threshold used to convert predicted probabilities into binary decisions must be distinguished from the BCE training objective. Although a threshold of 0.5 is commonly used, it is not necessarily optimal for every application. Threshold selection should consider the relative consequences of false positives and false negatives, class prevalence, and operational requirements, independently of the mathematical process used to minimize training loss.

Evaluating a BCE-trained model requires more than monitoring its training and validation losses. Accuracy, precision, recall, F1-score, ROC-AUC, and precision-recall curves provide complementary information about classification performance. Probability calibration should also be examined when predicted probabilities influence downstream decisions. A model with lower BCE does not necessarily achieve better performance under every classification metric or decision threshold.

Ultimately, Binary Cross-Entropy provides a mathematically grounded and computationally effective objective for binary and multi-label classification. Its connection to Bernoulli likelihood, informative gradient behavior, and compatibility with stable logit-based implementations make it a fundamental component of neural network training. Appropriate weighting, probability interpretation, numerical stability, and evaluation practices are essential for reliable real-world classification systems.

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

Categorical Cross-Entropy (CCE) is a fundamental loss function used to train neural networks for multiclass classification problems. It measures the discrepancy between a target probability distribution and the probability distribution predicted by a model. By penalizing incorrect probability assignments, CCE provides an effective optimization objective that encourages neural networks to distinguish among multiple mutually exclusive categories.

In multiclass classification, each input sample is generally associated with exactly one category from a predefined collection of classes. Examples include handwritten digit recognition, image classification, industrial product identification, and document categorization. Unlike binary classification, which distinguishes between two possible outcomes, multiclass classification requires the model to evaluate several competing alternatives simultaneously.

The output layer of a multiclass classification network typically contains one computational unit for each possible class. These units produce raw numerical scores known as logits, which represent the relative preference of the model for different categories. Since logits are not normalized probabilities, an additional mathematical transformation is required before they can be interpreted as a categorical probability distribution.

The softmax activation function transforms a collection of logits into a normalized probability distribution. It calculates the exponential of each logit and divides the resulting value by the sum of the exponentials across all classes. Consequently, every predicted probability is nonnegative, and the probabilities collectively sum to one. Increasing the relative score of one class reduces the probability assigned to competing classes.

Target labels in multiclass classification are frequently represented using one-hot encoding. For a classification problem containing five categories, the target vector contains five elements, with a value of one at the position corresponding to the correct class and zero at all other positions. This representation expresses the expected categorical distribution and enables direct comparison with the probability distribution generated by softmax.

For an individual training sample, Categorical Cross-Entropy is defined as the negative sum of the target probabilities multiplied by the logarithms of their corresponding predicted probabilities. If K represents the number of classes, y represents the target distribution, and p represents the predicted distribution, the loss is expressed as CCE = −Σ yᵢ log(pᵢ), where the summation extends across all K classes.

When the target distribution is represented by a one-hot vector, only the term corresponding to the correct class contributes directly to the loss. Therefore, Categorical Cross-Entropy simplifies to the negative logarithm of the probability assigned to the correct category. Although the remaining terms become zero, incorrect classes still influence the loss indirectly through the normalization performed by the softmax function.

For example, consider a three-class classification problem in which the correct category is the second class. If the predicted probabilities are 0.1, 0.8, and 0.1, the CCE loss is approximately 0.223. If the probability assigned to the correct class decreases to 0.2, the loss increases to approximately 1.609. This behavior encourages the model to allocate greater probability to the correct category during training.

The logarithmic formulation of Categorical Cross-Entropy creates a substantial penalty for confident but incorrect predictions. When the probability assigned to the correct category approaches one, the loss approaches zero. Conversely, when that probability approaches zero, the theoretical loss increases without bound. This property discourages incorrect confidence and provides a strong corrective signal for severely misclassified samples.

Categorical Cross-Entropy has a direct statistical interpretation through maximum likelihood estimation. A multiclass target can be modeled as an observation drawn from a categorical probability distribution whose parameters are estimated by the neural network. Assuming conditional independence among training observations, maximizing the likelihood of the observed class labels is equivalent to minimizing their categorical negative log-likelihood.

From an information-theoretic perspective, Categorical Cross-Entropy measures the expected negative logarithm of predicted probabilities under the target distribution. It represents the additional uncertainty associated with describing outcomes using the model distribution rather than the target distribution, together with the inherent entropy of the targets. Minimizing this quantity encourages the predicted distribution to approximate the desired distribution.

The combination of softmax activation and Categorical Cross-Entropy produces a particularly convenient gradient expression. The derivative of the combined loss with respect to each output logit equals the predicted probability for that class minus its corresponding target probability. This simplified relationship provides an informative learning signal for every output unit and supports efficient backpropagation through the network.

For the correct class, the gradient is generally negative when its predicted probability is below one, encouraging an increase in the corresponding logit through gradient descent. For incorrect classes, positive gradients encourage their logits to decrease. These simultaneous corrections establish competition among categories and progressively improve the ability of the network to assign higher probabilities to appropriate classes.

Numerical stability is an important consideration when implementing Categorical Cross-Entropy. Direct computation of the softmax function involves exponentiation, which can produce numerical overflow for large positive logits. Similarly, extremely small predicted probabilities may cause underflow or undefined logarithmic calculations. Such numerical problems can generate infinite losses or invalid gradients and compromise the reliability of neural network training.

Stable implementations address these issues by using the log-sum-exp transformation. Subtracting the maximum logit before exponentiation preserves the mathematical result while reducing the risk of numerical overflow. Combining logarithmic softmax and cross-entropy calculations further avoids explicitly evaluating logarithms of rounded probability values. These techniques are particularly important in large-scale and mixed-precision training environments.

In PyTorch, CrossEntropyLoss accepts raw logits and combines log-softmax with negative log-likelihood calculations internally. For standard hard-label classification, target values are supplied as integer class indices rather than requiring explicit one-hot vectors. Applying softmax before passing predictions to CrossEntropyLoss is generally incorrect because the function expects unnormalized scores and performs the necessary transformation itself.

TensorFlow and Keras provide CategoricalCrossentropy for targets represented as categorical probability vectors, including one-hot labels. SparseCategoricalCrossentropy provides an equivalent objective for integer-encoded class labels. Both implementations support a from_logits parameter that specifies whether the model outputs raw logits or normalized probabilities. Correct configuration ensures that the loss function receives the intended numerical representation.

Sparse categorical representations are especially useful when the number of classes is large. Explicit one-hot encoding requires a target vector containing an element for every possible category, even though only one element is nonzero. Integer class indices reduce target storage requirements and simplify data preparation. For hard labels, sparse and conventional categorical cross-entropy represent mathematically equivalent learning objectives.

Categorical Cross-Entropy can also operate on soft target distributions rather than strictly one-hot labels. Soft targets assign nonzero probabilities to multiple categories, allowing the training objective to represent uncertainty or relationships between classes. Techniques such as label smoothing, knowledge distillation, and data mixing exploit this capability to modify learning behavior and potentially improve generalization or probability calibration.

Label smoothing replaces the strict one-hot target distribution with a slightly more distributed probability representation. Instead of requiring the correct class to receive a probability of exactly one, the target assigns a small portion of probability mass to other classes. This technique can discourage excessive confidence, although its effectiveness depends on the smoothing strength, dataset characteristics, and intended probability interpretation.

Class imbalance can significantly influence multiclass learning because frequently occurring categories contribute more samples to the aggregate objective. Weighted Categorical Cross-Entropy assigns different importance to individual classes, allowing rare but operationally important categories to receive stronger learning signals. However, inappropriate weighting may distort predicted probabilities or reduce performance on common categories, making validation-based selection essential.

Loss reduction determines how individual categorical cross-entropy values are aggregated across training samples. Mean reduction typically produces an average loss, while sum reduction accumulates the total contribution of all samples. Unreduced losses enable sample weighting, annotation masking, and detailed error analysis. Reduction conventions should be carefully controlled when comparing experiments involving different batch sizes or weighting configurations.

Categorical Cross-Entropy must be distinguished from Binary Cross-Entropy when selecting an objective for classification. CCE is generally appropriate when categories are mutually exclusive and collectively form a normalized probability distribution. BCE is more suitable when multiple labels can independently apply to the same input. Choosing an incompatible objective can impose incorrect relationships among output categories and undermine the intended learning behavior.

In industrial classification systems, CCE is commonly applied to product categorization, machine operating-state recognition, material identification, and mutually exclusive defect classification. Nevertheless, low categorical cross-entropy does not guarantee that every operationally important class is recognized accurately. Confusion matrices, class-specific precision and recall, macro-averaged F1-score, and probability calibration provide complementary evidence of practical classification performance.

Ultimately, Categorical Cross-Entropy establishes a mathematically grounded connection between multiclass probability estimation and neural network optimization. Its compatibility with softmax activation, maximum likelihood estimation, efficient gradient computation, and stable logit-based implementations makes it a standard objective for multiclass classification. Appropriate target encoding, class weighting, numerical stability, and evaluation practices remain essential for reliable deployment.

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

Negative Log-Likelihood (NLL) is a fundamental objective function used in probabilistic machine learning and neural network training. It measures how poorly a statistical model explains observed data according to its predicted probability distribution. By minimizing negative log-likelihood, a neural network learns parameters that increase the likelihood of observed outcomes, establishing a mathematical connection between statistical inference and gradient-based optimization.

Likelihood describes how well a particular set of model parameters explains a collection of observed data. Unlike probability, which evaluates possible outcomes under a specified model, likelihood treats the observed outcomes as fixed and evaluates different parameter configurations. In neural network training, these parameters typically include weights and biases that determine the probability distribution generated by the model for a given input.

Maximum Likelihood Estimation (MLE) is a statistical method that identifies model parameters by maximizing the likelihood of observed training data. For supervised learning, the neural network estimates the conditional probability of each target given its corresponding input. Assuming that observations are conditionally independent, the likelihood of the complete dataset can be expressed as the product of these individual conditional probabilities.

Directly maximizing a product of probabilities presents significant computational difficulties because multiplying many small probability values can produce numerical underflow. Applying the natural logarithm transforms this product into a sum of logarithmic probabilities without changing the location of the maximum. Since logarithms are monotonically increasing functions, maximizing log-likelihood is mathematically equivalent to maximizing the original likelihood.

Neural network optimization algorithms are conventionally formulated to minimize objective functions rather than maximize them. Negative Log-Likelihood converts the maximization of log-likelihood into an equivalent minimization problem by introducing a negative sign. For N conditionally independent training samples, the objective is commonly expressed as NLL = −Σ log p(yᵢ \| xᵢ; θ), where θ represents the trainable model parameters.

For discrete classification problems, the probability assigned to an observed class determines its contribution to the negative log-likelihood. A high probability produces a small loss, whereas a low probability produces a large loss. For example, assigning a probability of 0.9 to the correct class produces a loss of approximately 0.105, while assigning a probability of 0.01 produces a substantially larger loss of approximately 4.605.

Negative Log-Likelihood therefore strongly penalizes predictions that assign very low probabilities to observed outcomes. In discrete classification, the loss approaches zero as the probability assigned to the correct outcome approaches one, while it increases without bound as that probability approaches zero. This behavior encourages models to generate probability distributions that consistently assign meaningful probability mass to actual observations.

Binary Cross-Entropy (BCE) can be derived directly from the negative log-likelihood of a Bernoulli probability distribution. When a target variable takes either zero or one, the likelihood of its observed value is expressed using the predicted probability of the positive class. Applying the negative logarithm produces the familiar BCE expression, demonstrating that binary classification loss is a specific application of the general maximum likelihood principle.

Categorical Cross-Entropy (CCE) similarly corresponds to the negative log-likelihood of a categorical probability distribution when observed targets are represented by hard class labels. A neural network generates a normalized distribution across mutually exclusive classes, and NLL evaluates the logarithmic probability assigned to the observed category. This equivalence explains the widespread use of cross-entropy in multiclass neural network classification.

The applicability of Negative Log-Likelihood extends beyond classification to continuous regression problems. In probabilistic regression, a neural network predicts parameters of a continuous probability distribution rather than producing only a deterministic numerical estimate. The objective evaluates the probability density of the observed target under the predicted distribution, allowing the model to learn both expected values and aspects of predictive uncertainty.

For regression models that assume independent Gaussian observation errors with constant variance, Negative Log-Likelihood reduces to a scaled Mean Squared Error (MSE) objective plus an additive constant. Since these transformations do not change the location of the minimum, minimizing MSE is equivalent to maximizing Gaussian likelihood under the specified assumptions. This relationship provides a statistical justification for squared-error regression.

Similarly, assuming independent errors that follow a Laplace distribution with constant scale leads to a Negative Log-Likelihood objective proportional to Mean Absolute Error (MAE), together with an additive constant. The heavier tails of the Laplace distribution provide a different statistical interpretation of prediction errors. These relationships demonstrate that the choice of loss function implicitly establishes assumptions about the underlying distribution of observations.

Probabilistic neural networks can also predict distribution parameters that vary according to the input. For example, a Gaussian regression model may produce both a conditional mean and a conditional variance for each observation. Its Negative Log-Likelihood contains a variance-weighted squared residual and a logarithmic variance term, allowing the network to represent input-dependent observation noise, commonly referred to as heteroscedastic uncertainty.

The logarithmic variance term is particularly important because it discourages a model from reducing the residual penalty simply by predicting excessively large uncertainty. Conversely, predicting an unrealistically small variance can produce a substantial loss when observations differ from the estimated mean. Practical implementations must enforce positive variance values and may introduce numerical safeguards to prevent unstable behavior near zero variance.

Unlike discrete probabilities, continuous probability densities are not restricted to values between zero and one. Consequently, Negative Log-Likelihood calculated from continuous distributions can become negative when the predicted density at an observed value exceeds one. A negative loss is therefore not necessarily an implementation error. Its interpretation depends on the assumed probability distribution, measurement units, and mathematical formulation of the objective.

The gradients of Negative Log-Likelihood depend on how the predicted probability distribution is parameterized by the neural network. During backpropagation, derivatives propagate through the distribution parameters and the preceding computational layers. For categorical distributions parameterized using softmax, the gradient with respect to each logit simplifies to the difference between the predicted probability and its corresponding target indicator.

Numerical stability is essential when calculating Negative Log-Likelihood because directly evaluating the logarithm of extremely small probabilities can produce infinite or undefined numerical results. Stable implementations operate directly on log-probabilities or logits whenever possible. Techniques such as log-sum-exp, log-softmax, and numerically stable distribution functions help preserve computational accuracy and reduce the risk of invalid gradients.

In PyTorch, NLLLoss is designed to receive log-probabilities rather than ordinary probabilities or unnormalized logits. For multiclass classification, these log-probabilities are commonly generated using LogSoftmax along the class dimension. The target tensor generally contains integer class indices, enabling the loss function to select the log-probability corresponding to each observed category and apply the required negative sign.

PyTorch also provides CrossEntropyLoss, which combines LogSoftmax and NLLLoss for conventional hard-label multiclass classification. This integrated implementation accepts raw logits and performs the necessary mathematical transformations internally. Understanding the distinction between logits, probabilities, and log-probabilities is essential because supplying an incorrect representation can produce an invalid objective even when the training code executes without errors.

Loss reduction determines how individual Negative Log-Likelihood values contribute to the overall training objective. Summing the losses corresponds directly to the negative log-likelihood of conditionally independent observations, while averaging produces a normalized objective that is less dependent on dataset or batch size. Unreduced losses support sample weighting, masking, and detailed analysis of individual observations.

Negative Log-Likelihood is also widely applied to sequential prediction problems, including language modeling, speech recognition, and time-series forecasting. In autoregressive models, the joint probability of a sequence is factorized into conditional probabilities of successive elements given their preceding context. Taking the negative logarithm transforms this factorization into a sum of conditional losses across the sequence.

In language modeling, the average token-level Negative Log-Likelihood is closely related to perplexity, a commonly used measure of probabilistic prediction performance. Perplexity is calculated by exponentiating the average NLL when natural logarithms are used. Lower perplexity indicates that the model assigns higher geometric mean probabilities to observed tokens, although it does not independently establish semantic accuracy or reasoning capability.

Regularization can be incorporated into a Negative Log-Likelihood objective to control model complexity and improve generalization. Under a Bayesian interpretation, adding a penalty corresponding to the negative logarithm of a parameter prior produces a Maximum A Posteriori (MAP) estimation objective. This formulation extends maximum likelihood estimation by incorporating prior assumptions about plausible model parameters into the optimization process.

Ultimately, Negative Log-Likelihood provides a unified mathematical foundation for probabilistic neural network training across classification, regression, and sequential prediction. Its relationship with maximum likelihood estimation explains the statistical origins of many commonly used loss functions. Appropriate distribution assumptions, stable numerical implementations, uncertainty representation, and consistent evaluation are essential for developing reliable probabilistic learning systems.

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

Kullback-Leibler Divergence (KL Divergence) and Cross-Entropy are fundamental concepts in information theory that provide mathematical foundations for probabilistic machine learning and neural network optimization. Both quantities describe relationships between probability distributions and are widely used in classification, distribution matching, knowledge distillation, generative modeling, and probabilistic inference.

A probability distribution describes how probability mass or probability density is allocated across possible outcomes. In neural network training, a target distribution represents the desired probabilistic behavior, while a predicted distribution represents the model\'s current estimation. Comparing these distributions requires mathematical measures that capture differences in probability allocation rather than merely calculating numerical distances.

Entropy is a fundamental information-theoretic quantity that measures the inherent uncertainty of a probability distribution. For a discrete distribution P, entropy is defined as H(P) = −Σ P(x) log P(x), where the summation extends across all possible outcomes. A distribution concentrated on a single outcome has zero entropy, whereas a uniform distribution has the maximum entropy among distributions over the same finite set of outcomes.

Cross-Entropy extends the concept of entropy by evaluating the expected negative logarithm of probabilities assigned by another distribution. Given a target distribution P and a predicted distribution Q, cross-entropy is defined as H(P, Q) = −Σ P(x) log Q(x). This quantity measures the expected information cost of representing observations generated according to P using the probabilistic assumptions established by Q.

Kullback-Leibler Divergence measures the discrepancy between two probability distributions by evaluating the expected logarithmic ratio of their probabilities. For discrete distributions P and Q, KL Divergence is defined as DKL(P \|\| Q) = Σ P(x) log[P(x)/Q(x)]. The expectation is calculated under the reference distribution P, making the direction of the comparison an essential component of its mathematical interpretation.

The relationship between entropy, cross-entropy, and KL Divergence is expressed as H(P, Q) = H(P) + DKL(P \|\| Q). Cross-entropy therefore consists of the inherent uncertainty of the target distribution and an additional information cost resulting from the discrepancy between the target and predicted distributions. This relationship establishes a direct connection between information theory and probabilistic learning objectives.

When the target distribution remains fixed during neural network training, its entropy is constant with respect to the trainable parameters. Consequently, minimizing cross-entropy is mathematically equivalent to minimizing KL Divergence from the target distribution to the predicted distribution. Although their numerical values may differ, both objectives produce identical gradients with respect to the model parameters under this condition.

For example, consider a target distribution P containing probabilities of 0.8 and 0.2 and a predicted distribution Q containing probabilities of 0.6 and 0.4. Using natural logarithms, the entropy of P is approximately 0.5004, while the cross-entropy between P and Q is approximately 0.5919. The resulting KL Divergence is approximately 0.0915, representing the additional information cost caused by the inaccurate predicted distribution.

KL Divergence is always nonnegative for valid probability distributions, provided that the required mathematical conditions are satisfied. Its minimum value is zero when the two distributions are identical, except possibly on sets of probability zero. This property makes KL Divergence particularly useful as an optimization objective for distribution matching, where a model attempts to reproduce the probabilistic behavior of a reference distribution.

Despite its nonnegative nature, KL Divergence is not a mathematical distance metric because it is generally asymmetric and does not satisfy the triangle inequality. Specifically, DKL(P \|\| Q) is not necessarily equal to DKL(Q \|\| P). Reversing the order of the distributions changes the expectation and the relative importance assigned to different outcomes, potentially producing substantially different optimization behavior.

The direction commonly referred to as forward KL Divergence evaluates DKL(P \|\| Q), where P represents the target distribution and Q represents the model distribution. This formulation strongly penalizes situations in which the model assigns insufficient probability to outcomes that occur under the target distribution. Under restricted model families, forward KL minimization often encourages broader coverage of the target distribution and its multiple modes.

Reverse KL Divergence evaluates DKL(Q \|\| P), using the model distribution as the reference for the expectation. It strongly penalizes probability assigned by the model to regions where the target distribution has very low probability. When the model cannot accurately represent all target modes, reverse KL minimization may concentrate probability around a limited number of high-probability regions, exhibiting behavior commonly described as mode-seeking.

These differences become particularly important when approximating complex probability distributions with simpler parametric models. A model with insufficient representational capacity may be unable to reproduce multiple distinct modes simultaneously. Depending on the direction of KL Divergence, optimization may favor covering several modes or concentrating on a dominant mode, illustrating how objective selection influences the characteristics of learned distributions.

Cross-Entropy is widely used in supervised classification because target labels can be represented as categorical probability distributions. When a target is encoded as a one-hot vector, its entropy is zero because the correct outcome is specified without uncertainty. Under this representation, categorical cross-entropy and KL Divergence from the target distribution to the predicted distribution have identical numerical values for each training sample.

Soft target distributions contain nonzero probabilities for multiple outcomes and therefore generally possess positive entropy. In this situation, cross-entropy and KL Divergence differ by the entropy of the target distribution. This distinction becomes important when interpreting loss values because even a model that perfectly reproduces a soft target distribution produces a nonzero cross-entropy equal to the target entropy.

Knowledge distillation is a prominent application of KL Divergence in neural network training. A larger or more capable teacher model generates a probability distribution over possible outputs, while a student model learns to approximate that distribution. Unlike conventional hard labels, teacher probabilities contain information about relative confidence and relationships among alternative classes, providing richer supervision for the student network.

Temperature scaling is frequently applied during knowledge distillation to modify the probability distributions generated by teacher and student models. Dividing logits by a temperature parameter before applying softmax changes the concentration of predicted probabilities. Higher temperatures produce softer distributions that expose relationships among classes, while an appropriate temperature-squared scaling factor can help compensate for changes in gradient magnitude.

KL Divergence also plays a central role in Variational Autoencoders (VAEs), which learn probabilistic representations of input data in a latent space. The training objective typically combines an expected reconstruction loss with a KL Divergence term between an approximate posterior distribution and a specified prior distribution. This regularization encourages structured latent representations that support sampling, reconstruction, and generation of new observations.

In variational inference, KL Divergence is used to approximate probability distributions that are difficult to calculate directly. A tractable distribution is optimized to approximate a complex posterior distribution over latent variables or model parameters. Because the exact posterior may be computationally inaccessible, optimization is commonly performed through the Evidence Lower Bound (ELBO), which provides an equivalent objective for the relevant reverse KL minimization.

Numerical stability is essential when implementing KL Divergence and Cross-Entropy. If the predicted distribution assigns zero probability to an outcome with positive target probability, both forward KL Divergence and cross-entropy become infinite. Terms associated with zero target probability are conventionally treated as zero. Stable logarithmic operations and careful handling of probability boundaries are therefore necessary for reliable training.

In PyTorch, KLDivLoss generally expects the model output to be expressed as log-probabilities, while the target is supplied as probabilities by default. The log_target option allows targets to be provided in logarithmic form. Developers must carefully distinguish probabilities, logits, and log-probabilities, because incorrect input representations or reversed distribution ordering can produce mathematically unintended optimization objectives.

Loss reduction is another important implementation consideration. For a batch of categorical distributions, KL Divergence is calculated by summing contributions across the outcome dimension and averaging across samples. PyTorch provides a batchmean reduction that follows this convention, whereas elementwise mean reduction may introduce an additional scaling factor related to the number of output elements and affect gradient magnitudes.

Ultimately, KL Divergence and Cross-Entropy provide complementary mathematical tools for comparing probability distributions and defining probabilistic learning objectives. Their relationship with entropy explains the statistical foundations of classification, while their broader applications extend to distribution approximation, knowledge transfer, and generative modeling. Correct distribution ordering, numerical representation, and reduction conventions are essential for effective implementation.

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

Focal Loss is a specialized classification loss function designed to address class imbalance and the disproportionate influence of easily classified samples during neural network training. It extends conventional Cross-Entropy Loss by introducing a dynamic modulation factor that reduces the contribution of well-classified observations. This mechanism encourages the model to concentrate its learning capacity on difficult, misclassified, and potentially underrepresented samples.

Class imbalance occurs when the distribution of training samples across different categories is significantly uneven. In binary classification, negative samples may substantially outnumber positive samples, while multiclass datasets may contain several dominant categories and numerous rare categories. Such imbalances can cause neural networks to favor frequently observed classes, reducing their ability to recognize minority classes despite achieving high overall accuracy.

Class imbalance is particularly common in industrial inspection, medical image analysis, fraud detection, autonomous driving, and robotic perception. For example, a manufacturing inspection dataset may contain thousands of normal products but only a small number of defective products. A classifier trained without appropriate imbalance handling may achieve high accuracy by predicting most observations as normal while failing to identify operationally significant defects.

Conventional Cross-Entropy Loss evaluates each training sample according to the probability assigned to its correct class. Although incorrectly classified samples individually produce larger losses, the accumulated contribution of numerous easily classified majority samples can still dominate the overall objective. This phenomenon becomes particularly significant when the number of negative observations is extremely large relative to the number of positive observations.

Focal Loss was originally introduced in the context of dense object detection, where detectors evaluate a large number of candidate object locations across an image. Most candidate locations correspond to background rather than actual objects, creating substantial foreground-background imbalance. The RetinaNet object detection architecture demonstrated how modifying the classification objective could reduce the influence of easy background examples and improve detector training.

The mathematical formulation of Focal Loss begins with the standard Cross-Entropy Loss, expressed as CE = −log(pₜ), where pₜ represents the predicted probability assigned to the correct class. In binary classification, pₜ equals the predicted positive probability when the target is positive and one minus that probability when the target is negative. This unified representation allows the same loss expression to be applied to both classes.

Focal Loss introduces a modulation factor expressed as (1 − pₜ) raised to the power of gamma. The resulting objective is FL = −(1 − pₜ)ᵞ log(pₜ), where gamma is a nonnegative focusing parameter. As the predicted probability of the correct class increases, the modulation factor decreases, reducing the contribution of confidently classified samples while retaining relatively greater emphasis on difficult observations.

When gamma equals zero, the modulation factor becomes one, and the unweighted Focal Loss reduces to conventional Cross-Entropy Loss. Increasing gamma strengthens the suppression of well-classified examples. However, excessively large values may reduce useful learning signals from moderately difficult samples, potentially slowing convergence or producing unstable learning behavior when combined with inappropriate optimization settings.

For example, consider a correctly classified sample with pₜ = 0.9 and another sample with pₜ = 0.2. When gamma equals two, their modulation factors become 0.01 and 0.64, respectively. The corresponding Focal Loss values are approximately 0.00105 and 1.030. This numerical difference illustrates how Focal Loss substantially reduces the relative contribution of easy examples while preserving meaningful penalties for difficult predictions.

An additional balancing parameter, commonly denoted by alpha, can be incorporated into Focal Loss to assign different importance to positive and negative classes. The alpha-balanced formulation is expressed as FL = −αₜ(1 − pₜ)ᵞ log(pₜ), where αₜ represents the weight associated with the target class. This formulation combines class-dependent weighting with prediction-dependent modulation within a single optimization objective.

The alpha and gamma parameters serve different but complementary purposes. Alpha adjusts the relative contribution of classes according to their assigned importance, whereas gamma adjusts the contribution of individual samples according to classification difficulty. Consequently, class weighting addresses differences between categories, while focal modulation addresses differences between easy and difficult observations, regardless of their class membership.

The gradient behavior of Focal Loss differs from that of standard Cross-Entropy Loss because its modulation factor depends on the model prediction. During backpropagation, differentiation must account for both the logarithmic loss term and the modulation factor. This interaction suppresses gradients associated with highly confident correct predictions while maintaining relatively stronger corrective signals for observations that remain difficult to classify.

Focal Loss provides a form of dynamic sample weighting that changes throughout the training process. A sample that initially produces an incorrect prediction may contribute substantially to the objective, but its contribution gradually decreases as the model learns to classify it correctly. This adaptive behavior differs from static class weighting, which assigns fixed importance to observations based on their class membership throughout training.

In multiclass classification, Focal Loss can be formulated using softmax probabilities by selecting the probability assigned to the correct category and applying the corresponding focal modulation. In multi-label classification, sigmoid-based Focal Loss can be calculated independently for each label. Selecting the appropriate formulation requires understanding whether the output categories are mutually exclusive or can occur simultaneously within a single input.

Dense object detection represents an important application because the number of background locations can greatly exceed the number of foreground objects. Focal Loss reduces the accumulated influence of easily recognized background regions, allowing the classification branch to concentrate more effectively on foreground objects and challenging negative examples. Localization and bounding-box regression are generally handled using separate loss functions within the overall detection objective.

Semantic segmentation can also benefit from Focal Loss when important object categories occupy relatively small portions of an image. For example, road damage, surface defects, or small obstacles may correspond to only a limited number of pixels. Pixel-level focal modulation reduces the influence of easily classified background regions, although additional objectives such as Dice Loss or Intersection-over-Union-based losses may be required to improve spatial overlap.

Class imbalance can alternatively be addressed through weighted Cross-Entropy Loss, minority-class oversampling, majority-class undersampling, and targeted data augmentation. These approaches modify either the relative importance of classes or the distribution of training observations. Focal Loss instead modifies the objective according to prediction difficulty, making it possible to combine focal modulation with complementary data-level imbalance correction strategies.

However, combining multiple imbalance correction techniques requires careful consideration because their effects can accumulate. Aggressive minority-class oversampling combined with large class weights and strong focal modulation may produce excessive emphasis on rare observations. Such configurations can increase false-positive predictions, amplify annotation errors, and reduce generalization performance on representative operational datasets.

Focal Loss does not inherently distinguish informative difficult examples from corrupted or incorrectly labeled observations. Since persistently misclassified samples retain relatively greater importance, noisy labels and ambiguous annotations may receive excessive attention during training. Effective data validation, annotation quality control, and residual error analysis are therefore important when applying Focal Loss to datasets containing substantial measurement or labeling uncertainty.

Numerically stable implementation is essential because Focal Loss contains logarithmic probability terms that can become unstable near probability boundaries. In binary classification, stable Binary Cross-Entropy calculations can be performed directly from logits before applying focal modulation. In multiclass classification, log-softmax operations provide a reliable foundation for calculating the correct-class log-probability without explicitly evaluating unstable logarithms.

In PyTorch, developers can construct Focal Loss using unreduced binary or categorical cross-entropy values, together with probabilities derived from the corresponding logits. Tensor shapes, class indices, alpha weights, and reduction methods must remain consistent throughout the calculation. Applying focal modulation after reducing all sample losses into a single scalar would eliminate the intended sample-specific weighting mechanism.

The selection of alpha and gamma should be based on validation experiments rather than assuming that a particular configuration is universally optimal. Gamma values such as zero, one, and two provide useful starting points for comparative analysis, while alpha can reflect class frequencies or operational error costs. Experiments should maintain consistent datasets, model architectures, and training conditions to isolate the effects of focal modulation.

Evaluating models trained with Focal Loss requires metrics that adequately reflect minority-class performance. Overall accuracy alone may conceal substantial failures on rare categories. Class-specific precision, recall, F1-score, macro-averaged metrics, confusion matrices, and precision-recall curves provide more informative evidence. For object detection, class-specific Average Precision and mean Average Precision help identify whether focal modulation improves recognition across different categories.

Probability calibration must also be considered because Focal Loss modifies the standard likelihood-based classification objective. Predicted confidence values may not directly correspond to observed outcome frequencies, particularly when strong focal modulation or class weighting is applied. Calibration assessment and decision-threshold optimization should therefore be performed using representative validation data whenever predicted probabilities influence downstream operational decisions.

Ultimately, Focal Loss provides an effective mechanism for reducing the dominance of easily classified observations and emphasizing difficult examples during neural network training. Its combination of class-dependent weighting and prediction-dependent modulation makes it particularly valuable for imbalanced classification, dense object detection, and semantic segmentation. Reliable application requires appropriate parameter selection, high-quality training data, stable implementation, and comprehensive class-specific evaluation.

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

Custom Loss Functions are application-specific mathematical objectives designed to guide neural network training when conventional loss functions cannot adequately represent the desired learning behavior. Although standard objectives such as Mean Squared Error, Cross-Entropy, and Focal Loss are effective for many problems, complex applications often require additional constraints, specialized penalties, or combinations of multiple optimization criteria.

The design of a custom loss function begins with a clear understanding of the relationship between model predictions and application requirements. Developers must identify which prediction errors are acceptable, which errors have significant consequences, and which characteristics should be preserved during learning. These requirements are translated into mathematical expressions that quantify undesirable model behavior and provide meaningful corrective signals.

A custom loss function must generally support gradient-based optimization because neural networks are commonly trained through backpropagation. Its mathematical operations should be differentiable or admit suitable subgradients or gradient estimators. Objectives containing discrete decisions, discontinuous thresholds, or nondifferentiable operations may require continuous approximations or differentiable surrogate functions to provide effective learning signals.

The simplest form of custom loss involves modifying an existing objective to reflect application-specific priorities. For example, Mean Squared Error can be extended by assigning different weights to individual samples or output dimensions. This modification allows important observations to contribute more strongly to parameter updates without requiring an entirely new mathematical formulation or substantial changes to the neural network architecture.

Asymmetric Loss Functions are useful when different directions of prediction error have different practical consequences. In industrial weight estimation, underestimating the weight of a transported object may create greater operational risks than overestimating it. An asymmetric objective can assign a larger penalty to negative residuals than positive residuals, assuming residuals are defined as predicted values minus observed targets.

Composite Loss Functions combine multiple mathematical objectives into a single scalar loss. A common formulation is Ltotal = λ₁L₁ + λ₂L₂ + \... + λₙLₙ, where each component represents a specific learning requirement and each coefficient controls its relative contribution. This approach enables neural networks to optimize several complementary characteristics simultaneously rather than concentrating exclusively on a single prediction error measure.

Multi-task learning frequently relies on composite loss functions because a shared neural network may perform classification, regression, segmentation, or other tasks simultaneously. Each output branch is associated with an appropriate loss function, and the individual losses are combined during training. The resulting gradients influence both task-specific layers and shared feature representations, enabling coordinated learning across related objectives.

For example, an industrial visual inspection system may simultaneously classify product categories, estimate physical dimensions, and identify defective regions. Its custom objective may combine Categorical Cross-Entropy for classification, Huber Loss for dimensional regression, and Dice Loss for segmentation. Each component contributes a different learning signal that reflects a specific functional requirement of the integrated inspection system.

Loss weighting is a critical consideration when combining multiple objectives because individual loss components may have substantially different numerical scales. A regression loss with large residual values can dominate a classification loss even when both tasks are equally important. Normalization, carefully selected weighting coefficients, and gradient-based balancing techniques can help prevent one objective from overwhelming the remaining learning requirements.

Static loss weights remain constant throughout training, whereas dynamic weighting strategies adjust coefficients according to the learning progress of individual tasks. Adaptive approaches may consider gradient magnitudes, estimated task uncertainty, or relative rates of loss reduction. These mechanisms can improve balance among competing objectives, although their effectiveness depends on the underlying assumptions and the relationships between the tasks.

Constraint-based loss functions incorporate mathematical or physical requirements directly into the optimization objective. A model may be penalized when its predictions violate known relationships, conservation principles, geometric restrictions, or acceptable operating ranges. These penalties provide additional supervision beyond observed labels and can encourage predictions that remain consistent with established domain knowledge and engineering requirements.

For example, a neural network estimating the motion of a mobile robot may include penalties for physically implausible velocity changes, excessive acceleration, or violations of kinematic constraints. Combining prediction accuracy with physical consistency can improve the usefulness of estimated trajectories. However, soft penalties do not guarantee strict constraint satisfaction, so safety-critical systems may still require independent enforcement mechanisms.

Physics-Informed Neural Networks (PINNs) represent a specialized application of constraint-based loss design. Their objectives typically combine errors associated with observed data, initial conditions, boundary conditions, and residuals of governing differential equations. Automatic differentiation enables the calculation of derivatives required by physical equations, allowing neural networks to learn solutions that approximate both experimental observations and mathematical models.

Regularization terms can also be incorporated into custom loss functions to control model complexity and improve generalization. L1 regularization penalizes the absolute magnitudes of selected parameters, while L2 regularization penalizes their squared magnitudes. Additional regularization objectives may encourage sparse representations, smooth predictions, consistent feature embeddings, or reduced sensitivity to perturbations in input data.

Metric Learning introduces specialized objectives that operate on relationships between feature representations rather than directly predicting class probabilities. Contrastive Loss encourages similar samples to occupy nearby positions in an embedding space while separating dissimilar samples. Triplet Loss compares anchor, positive, and negative representations, encouraging the distance to the positive sample to remain smaller than the distance to the negative sample by a specified margin.

Custom objectives are also important in applications where conventional evaluation metrics are difficult to optimize directly. Classification accuracy, discrete F1-score, and threshold-based detection metrics generally contain nondifferentiable operations. Differentiable surrogate losses can approximate selected properties of these metrics, allowing gradient-based optimization to improve application-relevant performance without directly differentiating discrete evaluation procedures.

In semantic segmentation, custom loss functions frequently combine pixel-level classification objectives with region-level overlap objectives. Cross-Entropy evaluates individual pixel predictions, while Dice Loss measures the degree of overlap between predicted and target regions using a differentiable formulation. Combining these objectives can improve segmentation performance when object boundaries, small foreground regions, and class imbalance are important considerations.

Sample masking is another important component of custom loss design. Real-world datasets may contain missing annotations, invalid sensor measurements, or partially labeled observations that should not contribute to the training objective. A binary or continuous mask can selectively control the contribution of individual loss elements. Normalization by the total valid weight helps maintain consistent loss scales across batches containing different numbers of usable observations.

Numerical stability must be considered throughout the implementation of custom objectives. Operations involving logarithms, divisions, square roots, and exponentials can generate infinite values or invalid gradients when their inputs approach problematic numerical ranges. Stable mathematical formulations, appropriate denominator safeguards, and suitable numerical precision help prevent training failures without unnecessarily altering the intended optimization behavior.

In PyTorch, custom loss functions can be implemented using ordinary tensor operations or by defining a module derived from the neural network module interface. Automatic differentiation calculates gradients through supported tensor operations, provided that the computational graph remains intact. Converting intermediate values into detached tensors, external numerical arrays, or ordinary scalar values can unintentionally interrupt gradient propagation.

TensorFlow and Keras support custom objectives through callable loss functions and subclasses of their loss interfaces. Developers can define mathematical relationships between target tensors and predicted outputs using differentiable framework operations. More complex objectives involving intermediate features, model parameters, or multiple output branches may require additional model-level losses or customized training loops to preserve the intended optimization structure.

Verification is essential before applying a custom loss function to large-scale training. Developers should evaluate its numerical output using small examples with known expected results, examine its behavior near boundary conditions, and confirm that correctly predicted samples receive appropriate penalties. Gradient checking and automatic differentiation tests can help identify mathematical errors, disconnected computational graphs, and unexpected gradient magnitudes.

Monitoring individual loss components is particularly important when training with composite objectives. A decreasing total loss may conceal deterioration in a specific task or indicate that one component dominates the optimization process. Recording component-level losses, gradient statistics, and task-specific validation metrics provides greater visibility into training dynamics and supports systematic adjustment of weighting coefficients.

Ultimately, Custom Loss Functions enable neural network optimization to reflect specialized statistical assumptions, physical constraints, operational priorities, and application-specific performance requirements. Their effectiveness depends on mathematically sound formulations, meaningful gradients, balanced objective components, and reliable numerical implementations. Careful verification and comprehensive evaluation ensure that customized objectives improve practical model behavior rather than merely reducing an arbitrarily defined training loss.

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
