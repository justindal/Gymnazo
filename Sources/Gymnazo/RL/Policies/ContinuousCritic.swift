import MLX
import MLXNN

/// Critic network protocol for DDPG/SAC/TD3.
///
/// Represents the action-state value function (Q-value function).
/// Takes the continuous action as input concatenated with the state
/// and outputs Q(s, a).
///
/// By default creates two critic networks for clipped Q-learning (TD3/SAC).
/// The action space must be a ``Box``.
public protocol ContinuousCritic: Model {
    /// The hidden layer sizes of each Q-network.
    var netArch: [Int] { get }
    /// The number of features from the extractor.
    var featuresDim: Int { get }
    /// The number of Q-networks.
    var nCritics: Int { get }
    /// Whether the features extractor is shared with the actor.
    var shareFeaturesExtractor: Bool { get }
    /// The Q-networks.
    var qNetworks: [Sequential] { get }

    /// Computes Q-values from all critic networks.
    ///
    /// - Parameters:
    ///   - obs: Observation tensor.
    ///   - actions: Action tensor.
    /// - Returns: Q-values from each critic network.
    func callAsFunction(obs: MLXArray, actions: MLXArray) -> [MLXArray]

    /// Computes Q-value from a single critic network.
    ///
    /// Reduces computation when only one estimate is needed
    /// (e.g., when updating the policy in TD3).
    ///
    /// - Parameters:
    ///   - obs: Observation tensor.
    ///   - actions: Action tensor.
    ///   - criticIndex: Index of the critic network to use.
    /// - Returns: Q-value from the specified critic.
    func callAsFunction(obs: MLXArray, actions: MLXArray, criticIndex: Int) -> MLXArray
}

extension ContinuousCritic {
    /// The number of Q-networks.
    public var nCritics: Int { 2 }
    /// Whether the actor and critic share one features extractor.
    public var shareFeaturesExtractor: Bool { false }

    public func callAsFunction(obs: MLXArray, actions: MLXArray) -> [MLXArray] {
        guard let extractor = featuresExtractor else {
            preconditionFailure("ContinuousCritic requires a features extractor")
        }

        let features = extractFeatures(obs: obs, featuresExtractor: extractor)
        let qvalueInput = MLX.concatenated([features, actions], axis: -1)

        return qNetworks.map { $0(qvalueInput) }
    }

    public func callAsFunction(obs: MLXArray, actions: MLXArray, criticIndex: Int) -> MLXArray {
        guard let extractor = featuresExtractor else {
            preconditionFailure("ContinuousCritic requires a features extractor")
        }

        let features = extractFeatures(obs: obs, featuresExtractor: extractor)
        let qvalueInput = MLX.concatenated([features, actions], axis: -1)

        return qNetworks[criticIndex](qvalueInput)
    }
}

/// Creates Q-networks for continuous critics.
///
/// - Parameters:
///   - featuresDim: Dimension of features from the extractor.
///   - actionDim: Dimension of the action space.
///   - netArch: Hidden layer sizes.
///   - nCritics: Number of Q-networks to create.
///   - activation: Activation function.
/// - Returns: Array of Q-network modules.
public func createQNetworks(
    featuresDim: Int,
    actionDim: Int,
    netArch: [Int],
    nCritics: Int = 2,
    activation: @escaping () -> any UnaryLayer = { ReLU() }
) -> [Sequential] {
    let inputDim = featuresDim + actionDim

    return (0..<nCritics).map { _ in
        MLPFactory.make(
            inputDim: inputDim,
            outputDim: 1,
            hiddenLayers: netArch,
            activation: activation
        )
    }
}

/// Gets the action dimension from a Box action space.
///
/// - Parameter actionSpace: The action space (must be Box).
/// - Returns: The flattened action dimension.
public func getActionDim(_ actionSpace: any Space) -> Int {
    guard let box = boxSpace(from: actionSpace) else {
        preconditionFailure(
            "ContinuousCritic requires a Box action space, got \(type(of: actionSpace))"
        )
    }
    return box.shape?.reduce(1, *) ?? 1
}
