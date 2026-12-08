import MLX
import MLXNN

/// Q-Network for DQN that outputs Q-values for all discrete actions.
public final class DQNPolicy: Module, Policy {
    public let observationSpace: any Space
    public let actionSpace: any Space
    /// Whether image observations are divided by 255.
    public let normalizeImages: Bool
    /// The hidden layer sizes of each network.
    public let netArch: [Int]
    /// The number of discrete actions.
    public let nActions: Int

    private let _featuresExtractor: any FeaturesExtractor

    /// The network that extracts features from observations.
    public var featuresExtractor: any FeaturesExtractor { _featuresExtractor }

    @ModuleInfo private var qNet: Sequential

    /// Creates a DQN policy.
    ///
    /// - Parameters:
    ///   - observationSpace: The observation space.
    ///   - nActions: Number of discrete actions.
    ///   - config: Configuration for the Q-Network.
    public init(
        observationSpace: any Space,
        nActions: Int,
        config: DQNPolicyConfig = DQNPolicyConfig(),
        initializationKey: MLXArray? = nil
    ) throws {
        self.observationSpace = observationSpace
        self.actionSpace = Discrete(n: nActions)
        self.normalizeImages = config.normalizeImages
        self.netArch = config.netArch
        self.nActions = nActions

        let extractor = try config.featuresExtractor.make(
            observationSpace: observationSpace,
            normalizeImages: config.normalizeImages
        )
        self._featuresExtractor = extractor

        let featureDim = extractor.featuresDim

        self.qNet = MLPFactory.make(
            inputDim: featureDim,
            outputDim: nActions,
            hiddenLayers: config.netArch,
            activation: { config.activation.make() }
        )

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
    public convenience init(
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

    /// Creates a DQN policy with explicit parameters.
    ///
    /// - Parameters:
    ///   - observationSpace: The observation space.
    ///   - nActions: Number of discrete actions.
    ///   - netArch: Hidden layer sizes.
    ///   - featuresExtractor: The features extractor to use.
    ///   - normalizeImages: Whether to normalize images.
    ///   - activation: Activation function factory.
    public init(
        observationSpace: any Space,
        nActions: Int,
        netArch: [Int] = [64, 64],
        featuresExtractor: (any FeaturesExtractor)? = nil,
        normalizeImages: Bool = true,
        activation: @escaping () -> any UnaryLayer = { ReLU() },
        initializationKey: MLXArray? = nil
    ) throws {
        self.observationSpace = observationSpace
        self.actionSpace = Discrete(n: nActions)
        self.normalizeImages = normalizeImages
        self.netArch = netArch
        self.nActions = nActions

        let extractor: any FeaturesExtractor
        if let featuresExtractor {
            extractor = featuresExtractor
        } else {
            extractor = try FeaturesExtractorConfig.auto.make(
                observationSpace: observationSpace,
                normalizeImages: normalizeImages
            )
        }
        self._featuresExtractor = extractor

        let featureDim = extractor.featuresDim

        self.qNet = MLPFactory.make(
            inputDim: featureDim,
            outputDim: nActions,
            hiddenLayers: netArch,
            activation: activation
        )

        super.init()
        if var initializationKey {
            try initializeModuleWeights(self, key: &initializationKey)
        }
    }

    public func makeFeatureExtractor() -> any FeaturesExtractor {
        FlattenExtractor(featuresDim: observationSpace.shape?.reduce(1, *) ?? 1)
    }

    public func callAsFunction(_ observation: MLXArray, deterministic: Bool) -> MLXArray {
        let qValues = qNet(observation)
        return MLX.argMax(qValues, axis: -1)
    }

    /// Computes Q-values for all actions given an observation.
    ///
    /// - Parameter obs: The observation tensor.
    /// - Returns: Q-values for all actions with shape [batch, nActions].
    public func callAsFunction(obs: MLXArray) -> MLXArray {
        let features = extractFeatures(obs: obs, featuresExtractor: featuresExtractor)
        return qNet(features)
    }

    /// Computes Q-values from a Dict observation.
    ///
    /// - Parameter obs: The Dict observation.
    /// - Returns: Q-values for all actions.
    public func callAsFunction(obs: [String: MLXArray]) -> MLXArray {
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
    public func predict(observation: MLXArray, deterministic: Bool = true) -> MLXArray {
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
    public func predict(observation: [String: MLXArray], deterministic: Bool = true) -> MLXArray {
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
