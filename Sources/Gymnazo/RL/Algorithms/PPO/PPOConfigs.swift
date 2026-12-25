import Foundation

/// Hyper-parameter configuration for ``PPO``.
///
/// Creating or loading a ``PPO`` agent throws ``GymnazoError/invalidConfiguration(_:)`` when a
/// setting is out of range.
public struct PPOConfig: Sendable, Codable, Equatable {
    /// Number of environment steps to collect per rollout before each update.
    public let nSteps: Int
    /// Mini-batch size used when iterating over the rollout buffer. At least 2 with
    /// ``normalizeAdvantage``.
    ///
    /// A rollout holds ``nSteps`` transitions per environment. A larger batch size uses all of them
    /// in one batch.
    public let batchSize: Int
    /// Number of optimization epochs per rollout.
    public let nEpochs: Int
    /// Discount factor, from 0 to 1.
    public let gamma: Double
    /// GAE lambda for advantage estimation, from 0 to 1.
    public let gaeLambda: Double
    /// PPO clipping coefficient for the surrogate objective.
    public let clipRange: Double
    /// Optional clipping range for value-function loss. `nil` disables clipping.
    public let clipRangeVf: Double?
    /// Whether to normalize advantages within each mini-batch.
    public let normalizeAdvantage: Bool
    /// Entropy coefficient added to the loss to encourage exploration.
    public let entCoef: Double
    /// Value-function loss coefficient.
    public let vfCoef: Double
    /// Maximum gradient norm for gradient clipping. `0` disables clipping.
    public let maxGradNorm: Double
    /// Optional KL-divergence threshold for early stopping within an epoch.
    public let targetKL: Double?
    /// Whether to use State-Dependent Exploration (SDE).
    public let useSDE: Bool
    /// Frequency at which SDE noise is re-sampled. `-1` samples only at the start of each rollout.
    public let sdeSampleFreq: Int
    /// Whether the agent only chooses actions that the environment's ``EnvInfoKey/actionMask`` allows.
    ///
    /// This has no effect in an environment that reports no mask. A mask needs a ``Discrete`` action
    /// space, and training on another one that reports a mask throws.
    public let usesActionMasks: Bool

    /// Creates a configuration. Each parameter sets the property of the same name.
    public init(
        nSteps: Int = 2048,
        batchSize: Int = 64,
        nEpochs: Int = 10,
        gamma: Double = 0.99,
        gaeLambda: Double = 0.95,
        clipRange: Double = 0.2,
        clipRangeVf: Double? = nil,
        normalizeAdvantage: Bool = true,
        entCoef: Double = 0.0,
        vfCoef: Double = 0.5,
        maxGradNorm: Double = 0.5,
        targetKL: Double? = nil,
        useSDE: Bool = false,
        sdeSampleFreq: Int = -1,
        usesActionMasks: Bool = true
    ) {
        self.nSteps = nSteps
        self.batchSize = batchSize
        self.nEpochs = nEpochs
        self.gamma = gamma
        self.gaeLambda = gaeLambda
        self.clipRange = clipRange
        self.clipRangeVf = clipRangeVf
        self.normalizeAdvantage = normalizeAdvantage
        self.entCoef = entCoef
        self.vfCoef = vfCoef
        self.maxGradNorm = maxGradNorm
        self.targetKL = targetKL
        self.useSDE = useSDE
        self.sdeSampleFreq = sdeSampleFreq
        self.usesActionMasks = usesActionMasks
    }

    public init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            nSteps: try values.decode(Int.self, forKey: .nSteps),
            batchSize: try values.decode(Int.self, forKey: .batchSize),
            nEpochs: try values.decode(Int.self, forKey: .nEpochs),
            gamma: try values.decode(Double.self, forKey: .gamma),
            gaeLambda: try values.decode(Double.self, forKey: .gaeLambda),
            clipRange: try values.decode(Double.self, forKey: .clipRange),
            clipRangeVf: try values.decodeIfPresent(Double.self, forKey: .clipRangeVf),
            normalizeAdvantage: try values.decode(Bool.self, forKey: .normalizeAdvantage),
            entCoef: try values.decode(Double.self, forKey: .entCoef),
            vfCoef: try values.decode(Double.self, forKey: .vfCoef),
            maxGradNorm: try values.decode(Double.self, forKey: .maxGradNorm),
            targetKL: try values.decodeIfPresent(Double.self, forKey: .targetKL),
            useSDE: try values.decode(Bool.self, forKey: .useSDE),
            sdeSampleFreq: try values.decode(Int.self, forKey: .sdeSampleFreq),
            // Checkpoints from v0.18 and earlier don't have this setting.
            usesActionMasks: try values.decodeIfPresent(Bool.self, forKey: .usesActionMasks)
                ?? true)
    }

    /// Throws when a setting would stop the process or keep the agent from training.
    func validate() throws {
        try requireSetting(nSteps > 0, "nSteps must be positive, got \(nSteps).")
        try requireSetting(batchSize > 0, "batchSize must be positive, got \(batchSize).")
        try requireSetting(
            batchSize > 1 || !normalizeAdvantage,
            "normalizeAdvantage needs a batchSize above 1. Turn it off to use a batchSize of 1.")
        try requireSetting(nEpochs > 0, "nEpochs must be positive, got \(nEpochs).")
        try requireSetting(
            (0...1).contains(gamma), "gamma must be between 0 and 1, got \(gamma).")
        try requireSetting(
            (0...1).contains(gaeLambda), "gaeLambda must be between 0 and 1, got \(gaeLambda).")
        try requireSetting(clipRange >= 0, "clipRange can't be negative, got \(clipRange).")
        if let clipRangeVf {
            try requireSetting(
                clipRangeVf > 0,
                "clipRangeVf must be positive, got \(clipRangeVf). Use nil to turn clipping off.")
        }
        try requireSetting(entCoef >= 0, "entCoef can't be negative, got \(entCoef).")
        try requireSetting(vfCoef >= 0, "vfCoef can't be negative, got \(vfCoef).")
        try requireSetting(
            maxGradNorm >= 0,
            "maxGradNorm can't be negative, got \(maxGradNorm). Use 0 to turn clipping off.")
        if let targetKL {
            try requireSetting(
                targetKL > 0,
                "targetKL must be positive, got \(targetKL). Use nil to turn early stopping off.")
        }
        if useSDE {
            try requireSetting(
                sdeSampleFreq > 0 || sdeSampleFreq == -1,
                "sdeSampleFreq must be positive or -1, got \(sdeSampleFreq).")
        }
    }
}

/// Network architecture and initialization configuration for ``PPO``.
public struct PPOPolicyConfig: Sendable, Codable, Equatable {
    /// MLP network architecture shared between actor and critic heads.
    public let netArch: NetArch
    /// Feature extractor applied before the MLP.
    public let featuresExtractor: FeaturesExtractorConfig
    /// Activation function used between MLP layers.
    public let activation: ActivationConfig
    /// Whether to normalize uint8 image observations to `[0, 1]`.
    public let normalizeImages: Bool
    /// Whether the actor and critic share the same feature extractor.
    public let shareFeaturesExtractor: Bool
    /// Whether to apply orthogonal initialization to the network weights.
    public let orthoInit: Bool
    /// Initial value for the log-standard-deviation parameter (continuous actions).
    public let logStdInit: Float
    /// If `true`, uses a full-covariance SDE noise matrix; otherwise uses a diagonal.
    public let fullStd: Bool

    /// Creates a configuration. Each parameter sets the property of the same name.
    public init(
        netArch: NetArch = .shared([64, 64]),
        featuresExtractor: FeaturesExtractorConfig = .auto,
        activation: ActivationConfig = .tanh,
        normalizeImages: Bool = true,
        shareFeaturesExtractor: Bool = true,
        orthoInit: Bool = true,
        logStdInit: Float = 0.0,
        fullStd: Bool = true
    ) {
        self.netArch = netArch
        self.featuresExtractor = featuresExtractor
        self.activation = activation
        self.normalizeImages = normalizeImages
        self.shareFeaturesExtractor = shareFeaturesExtractor
        self.orthoInit = orthoInit
        self.logStdInit = logStdInit
        self.fullStd = fullStd
    }
}
