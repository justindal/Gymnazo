import MLX
import MLXNN

/// Q-Network for DQN that outputs Q-values for all discrete actions.
final class DQNPolicy: Module, Policy {
    let observationSpace: any Space
    let actionSpace: any Space
    /// Whether image observations are divided by 255.
    let normalizeImages: Bool
    /// The number of discrete actions.
    let nActions: Int

    /// The network that extracts features from observations.
    let featuresExtractor: any FeaturesExtractor

    @ModuleInfo private var qNet: Sequential

    /// Creates a DQN policy.
    ///
    /// - Parameters:
    ///   - observationSpace: The observation space.
    ///   - nActions: Number of discrete actions.
    ///   - config: Configuration for the Q-Network.
    init(
        observationSpace: any Space,
        nActions: Int,
        config: DQNPolicyConfig = DQNPolicyConfig(),
        initializationKey: MLXArray? = nil
    ) throws {
        self.observationSpace = observationSpace
        self.actionSpace = Discrete(n: nActions)
        self.normalizeImages = config.normalizeImages
        self.nActions = nActions

        let extractor = try withInitializationKey(initializationKey) {
            try config.featuresExtractor.make(
                observationSpace: observationSpace,
                normalizeImages: config.normalizeImages
            )
        }
        self.featuresExtractor = extractor

        let featureDim = extractor.featuresDim

        let network = MLPFactory.make(
            inputDim: featureDim,
            outputDim: config.dueling ? 0 : nActions,
            hiddenLayers: config.netArch,
            activation: { config.activation.make() }
        )
        if config.dueling {
            let head = DuelingHead(
                inputDim: config.netArch.last ?? featureDim, nActions: nActions)
            self.qNet = Sequential(layers: network.layers + [head])
        } else {
            self.qNet = network
        }

        super.init()
        if var initializationKey {
            try initializeModuleWeights(self, key: &initializationKey)
        }
    }

    /// Creates a DQN policy from a Discrete action space.
    ///
    /// - Parameters:
    ///   - observationSpace: The observation space.
    ///   - actionSpace: The discrete action space.
    ///   - config: Configuration for the Q-Network.
    convenience init(
        observationSpace: any Space,
        actionSpace: Discrete,
        config: DQNPolicyConfig = DQNPolicyConfig(),
        initializationKey: MLXArray? = nil
    ) throws {
        try self.init(
            observationSpace: observationSpace,
            nActions: actionSpace.n,
            config: config,
            initializationKey: initializationKey
        )
    }

    func makeFeatureExtractor() -> any FeaturesExtractor {
        FlattenExtractor(featuresDim: observationSpace.shape?.reduce(1, *) ?? 1)
    }

    func callAsFunction(_ observation: MLXArray, deterministic: Bool) -> MLXArray {
        let qValues = qNet(observation)
        return MLX.argMax(qValues, axis: -1)
    }

    /// Computes Q-values for all actions given an observation.
    ///
    /// - Parameter obs: The observation tensor.
    /// - Returns: Q-values for all actions with shape [batch, nActions].
    func callAsFunction(obs: MLXArray) -> MLXArray {
        let features = extractFeatures(obs: obs, featuresExtractor: featuresExtractor)
        return qNet(features)
    }

    /// Computes Q-values from a Dict observation.
    ///
    /// - Parameter obs: The Dict observation.
    /// - Returns: Q-values for all actions.
    func callAsFunction(obs: [String: MLXArray]) -> MLXArray {
        guard let dictExtractor = featuresExtractor as? any DictFeaturesExtractor else {
            preconditionFailure(
                "callAsFunction(obs: [String: MLXArray]) requires a DictFeaturesExtractor")
        }
        let features = extractFeatures(obs: obs, featuresExtractor: dictExtractor)
        return qNet(features)
    }

    /// Predicts the action with the highest Q-value.
    ///
    /// - Parameters:
    ///   - observation: The observation tensor.
    ///   - deterministic: Ignored for DQN (always deterministic from Q-values).
    /// - Returns: The action index as an MLXArray.
    func predict(observation: MLXArray, deterministic: Bool = true) -> MLXArray {
        setTrainingMode(false)
        let features = extractFeatures(obs: observation, featuresExtractor: featuresExtractor)
        let qValues = qNet(features)
        return MLX.argMax(qValues, axis: -1)
    }

    /// Predicts the action from a Dict observation.
    ///
    /// - Parameters:
    ///   - observation: The Dict observation.
    ///   - deterministic: Ignored for DQN.
    /// - Returns: The action index as an MLXArray.
    func predict(observation: [String: MLXArray], deterministic: Bool = true) -> MLXArray {
        setTrainingMode(false)
        guard let dictExtractor = featuresExtractor as? any DictFeaturesExtractor else {
            preconditionFailure(
                "predict(observation: [String: MLXArray]) requires a DictFeaturesExtractor")
        }
        let features = extractFeatures(obs: observation, featuresExtractor: dictExtractor)
        let qValues = qNet(features)
        return MLX.argMax(qValues, axis: -1)
    }
}

/// The last layer of a dueling Q-network, which adds a state value to each action's advantage.
///
/// The advantages are centered on their mean, because the Q-values alone don't determine how much
/// of them belongs to the state.
final class DuelingHead: Module, UnaryLayer {
    let value: Linear
    let advantage: Linear

    init(inputDim: Int, nActions: Int) {
        self.value = Linear(inputDim, 1)
        self.advantage = Linear(inputDim, nActions)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let advantages = advantage(x)
        return value(x) + advantages - MLX.mean(advantages, axis: -1, keepDims: true)
    }
}
