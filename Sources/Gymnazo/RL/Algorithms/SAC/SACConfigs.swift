import MLXOptimizers

/// Specifies which feature extractor to build for a policy network.
///
/// - `auto`: Selects `NatureCNN` for 3-D image observations, `FlattenExtractor` otherwise, and `CombinedExtractor` for `Dict` spaces.
/// - `flatten`: Uses a `FlattenExtractor` for `Box` observations.
/// - `natureCNN`: Uses a `NatureCNN` with the specified output dimension (image observations only).
/// - `combined`: Uses a `CombinedExtractor` for `Dict` observation spaces.
/// - `custom`: Uses the network registered with ``FeaturesExtractorRegistry`` under the given name.
///
/// `Discrete` and `MultiDiscrete` observations are one-hot encoded, except for a `custom`
/// extractor, which gets the numbers.
public enum FeaturesExtractorConfig: Sendable, Codable, Equatable {
    case auto
    case flatten
    case natureCNN(featuresDim: Int = 512)
    case combined(featuresDim: Int = 256, cnnOutputDim: Int = 256)
    case custom(String)

    /// Builds the features extractor for `observationSpace`.
    ///
    /// The extractor never divides images by 255. The model that owns it does, when its
    /// ``Model/normalizeImages`` is `true`.
    ///
    /// - Throws: ``GymnazoError`` when the extractor doesn't support `observationSpace`, or a custom
    ///   one isn't registered or returns features of the wrong shape.
    public func make(observationSpace: any Space, normalizeImages: Bool) throws
        -> any FeaturesExtractor
    {
        if let dict = observationSpace as? Dict {
            guard dict.spaces.values.allSatisfy({ boxSpace(from: $0) != nil }) else {
                throw GymnazoError.invalidFeatureExtractorConfiguration(
                    config: "combined",
                    observationSpace: "Dict with sub-spaces other than Box"
                )
            }
            switch self {
            case .auto:
                return CombinedExtractor(
                    observationSpace: dict,
                    featuresDim: 256,
                    normalizedImage: true,
                    cnnOutputDim: 256
                )
            case .combined(let featuresDim, let cnnOutputDim):
                return CombinedExtractor(
                    observationSpace: dict,
                    featuresDim: featuresDim,
                    normalizedImage: true,
                    cnnOutputDim: cnnOutputDim
                )
            case .flatten:
                return CombinedExtractor(
                    observationSpace: dict,
                    featuresDim: 256,
                    normalizedImage: true,
                    cnnOutputDim: 256
                )
            case .natureCNN:
                throw GymnazoError.invalidFeatureExtractorConfiguration(
                    config: "natureCNN",
                    observationSpace: String(describing: type(of: observationSpace))
                )
            case .custom:
                throw GymnazoError.invalidFeatureExtractorConfiguration(
                    config: "custom",
                    observationSpace: String(describing: type(of: observationSpace))
                )
            }
        }

        if let box = boxSpace(from: observationSpace) {
            let isImage = (box.shape?.count == 3)
            switch self {
            case .auto:
                if isImage {
                    try NatureCNN.requireSupportedImage(box)
                    return NatureCNN(
                        observationSpace: box,
                        featuresDim: 512,
                        normalizedImage: true
                    )
                }
                return FlattenExtractor(featuresDim: box.shape?.reduce(1, *) ?? 1)
            case .flatten:
                return FlattenExtractor(featuresDim: box.shape?.reduce(1, *) ?? 1)
            case .natureCNN(let featuresDim):
                guard isImage else {
                    throw GymnazoError.invalidFeatureExtractorConfiguration(
                        config: "natureCNN",
                        observationSpace: String(describing: type(of: observationSpace))
                    )
                }
                try NatureCNN.requireSupportedImage(box)
                return NatureCNN(
                    observationSpace: box,
                    featuresDim: featuresDim,
                    normalizedImage: true
                )
            case .combined:
                throw GymnazoError.invalidFeatureExtractorConfiguration(
                    config: "combined",
                    observationSpace: String(describing: type(of: observationSpace))
                )
            case .custom(let name):
                return try FeaturesExtractorRegistry.make(
                    name, observationSpace: box, normalizeImages: normalizeImages)
            }
        }

        if case .custom(let name) = self {
            return try FeaturesExtractorRegistry.make(
                name, observationSpace: observationSpace, normalizeImages: normalizeImages)
        }
        if let discrete = observationSpace as? Discrete {
            return OneHotExtractor(counts: [discrete.n], starts: [discrete.start])
        }
        if let multiDiscrete = observationSpace as? MultiDiscrete {
            return OneHotExtractor(
                counts: multiDiscrete.nvec.asArray(Int32.self).map(Int.init),
                starts: multiDiscrete.start.asArray(Int32.self).map(Int.init)
            )
        }

        return FlattenExtractor(featuresDim: observationSpace.shape?.reduce(1, *) ?? 1)
    }
}

/// Specifies the optimizer to build for a network.
public enum OptimizerConfig: Sendable, Codable, Equatable {
    case adam(beta1: Float = 0.9, beta2: Float = 0.999, eps: Float = 1e-8)

    /// Builds the optimizer with the given learning rate.
    public func make(learningRate: Float) -> Adam {
        switch self {
        case .adam(let beta1, let beta2, let eps):
            return Adam(
                learningRate: learningRate, betas: (beta1, beta2), eps: eps, biasCorrection: true)
        }
    }
}

/// Network and sampling configuration for the ``SAC`` actor (``SACActor``).
public struct SACActorConfig: Sendable, Codable, Equatable {
    /// MLP architecture for the actor network.
    public var netArch: NetArch
    /// Feature extractor applied before the MLP.
    public var featuresExtractor: FeaturesExtractorConfig
    /// Activation function used between MLP layers.
    public var activation: ActivationConfig
    /// Whether to use State-Dependent Exploration.
    public var useSDE: Bool
    /// Initial value for the log-standard-deviation parameter.
    public var logStdInit: Float
    /// Whether to use a full-covariance SDE noise matrix.
    public var fullStd: Bool
    /// Clipping bound applied to the mean action output.
    public var clipMean: Float
    /// Whether to normalize uint8 observations to `[0, 1]`.
    public var normalizeImages: Bool

    /// Creates a configuration. Each parameter sets the property of the same name.
    public init(
        netArch: NetArch = .shared([256, 256]),
        featuresExtractor: FeaturesExtractorConfig = .auto,
        activation: ActivationConfig = .relu,
        useSDE: Bool = false,
        logStdInit: Float = -3.0,
        fullStd: Bool = true,
        clipMean: Float = 2.0,
        normalizeImages: Bool = true
    ) {
        self.netArch = netArch
        self.featuresExtractor = featuresExtractor
        self.activation = activation
        self.useSDE = useSDE
        self.logStdInit = logStdInit
        self.fullStd = fullStd
        self.clipMean = clipMean
        self.normalizeImages = normalizeImages
    }
}

/// Network configuration for the ``SAC`` critic (``SACCritic``).
public struct SACCriticConfig: Sendable, Codable, Equatable {
    /// Optional MLP hidden-layer sizes. If `nil`, uses `[256, 256]`.
    public var netArch: [Int]?
    /// Number of Q-networks to use for the ensemble (default: 2).
    public var nCritics: Int
    /// Whether the critic shares a feature extractor with the actor.
    public var shareFeaturesExtractor: Bool
    /// Optional feature extractor override; inherits from the actor config when `nil`.
    public var featuresExtractor: FeaturesExtractorConfig?
    /// Whether to normalize uint8 observations. Inherits from actor config when `nil`.
    public var normalizeImages: Bool?
    /// Activation function override. Inherits from actor config when `nil`.
    public var activation: ActivationConfig?

    /// Creates a configuration. Each parameter sets the property of the same name.
    public init(
        netArch: [Int]? = nil,
        nCritics: Int = 2,
        shareFeaturesExtractor: Bool = false,
        featuresExtractor: FeaturesExtractorConfig? = nil,
        normalizeImages: Bool? = nil,
        activation: ActivationConfig? = nil
    ) {
        self.netArch = netArch
        self.nCritics = nCritics
        self.shareFeaturesExtractor = shareFeaturesExtractor
        self.featuresExtractor = featuresExtractor
        self.normalizeImages = normalizeImages
        self.activation = activation
    }
}

/// Combined actor and critic network configuration for ``SAC``.
public struct SACNetworksConfig: Sendable, Codable, Equatable {
    /// Actor network configuration.
    public var actor: SACActorConfig
    /// Critic network configuration.
    public var critic: SACCriticConfig

    /// Creates a configuration. Each parameter sets the property of the same name.
    public init(
        actor: SACActorConfig = SACActorConfig(), critic: SACCriticConfig = SACCriticConfig()
    ) {
        self.actor = actor
        self.critic = critic
    }
}

/// Per-network optimizer configuration for ``SAC``.
public struct SACOptimizerConfig: Sendable, Codable, Equatable {
    /// Optimizer for the actor network.
    public var actor: OptimizerConfig
    /// Optimizer for the critic network.
    public var critic: OptimizerConfig
    /// Optional optimizer for the entropy coefficient. `nil` disables auto-tuning.
    public var entropy: OptimizerConfig?

    /// Creates a configuration. Each parameter sets the property of the same name.
    public init(
        actor: OptimizerConfig = .adam(),
        critic: OptimizerConfig = .adam(),
        entropy: OptimizerConfig? = .adam()
    ) {
        self.actor = actor
        self.critic = critic
        self.entropy = entropy
    }
}

/// The entropy regularization coefficient for ``SAC``.
///
/// - `auto`: Automatically tunes the coefficient to match a target entropy.
/// - `fixed`: Uses a constant coefficient value.
public enum EntropyCoef: Sendable, Codable, Equatable {
    case auto(init: Float = 1.0)
    case fixed(Float)

    /// Whether the coefficient is tuned automatically.
    public var isAuto: Bool {
        if case .auto = self { return true }
        return false
    }

    /// The starting coefficient.
    public var initialValue: Float {
        switch self {
        case .auto(let v): return v
        case .fixed(let v): return v
        }
    }
}
