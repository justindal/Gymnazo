import MLX
import MLXNN

private let logStdMax: Float = 2.0
private let logStdMin: Float = -20.0

/// Actor (Policy) Network for SAC
public final class SACActor: Module, Policy {
    public let observationSpace: any Space
    private let _actionSpace: any Space
    public var actionSpace: any Space { _actionSpace }
    /// The hidden layer sizes of the networks.
    public let netArch: NetArch

    /// The network that extracts features from observations.
    public let featuresExtractor: any FeaturesExtractor
    /// Whether image observations are divided by 255.
    public let normalizeImages: Bool

    private let actionDim: Int
    /// Whether the policy uses generalized State-Dependent Exploration (gSDE).
    public let useSDE: Bool
    private let fullStd: Bool
    private let clipMean: Float

    @ModuleInfo private var latentPi: Sequential
    @ModuleInfo private var mu: Linear
    @ModuleInfo private var logStdLayer: Linear
    @ParameterInfo private var sdeLogStd: MLXArray

    private let sdeDist: StateDependentNoiseDistribution

    /// Creates the SAC actor.
    ///
    /// - Parameters:
    ///   - observationSpace: The observation space.
    ///   - actionSpace: The action space. Must be a ``Box``.
    ///   - netArch: The hidden layer sizes.
    ///   - featuresExtractor: The features extractor, or `nil` to build one for the observation space.
    ///   - normalizeImages: Whether image observations are divided by 255.
    ///   - activation: Creates the activation placed after each hidden layer.
    ///   - useSDE: Whether to use gSDE.
    ///   - logStdInit: The initial log standard deviation.
    ///   - fullStd: Whether gSDE uses one standard deviation per feature and action.
    ///   - clipMean: The bound the mean action is clipped to.
    ///   - initializationKey: The PRNG key for weight initialization, or `nil` for a random one.
    /// - Throws: ``GymnazoError`` when the spaces are unsupported.
    public init(
        observationSpace: any Space,
        actionSpace: any Space,
        netArch: NetArch = .shared([256, 256]),
        featuresExtractor: (any FeaturesExtractor)? = nil,
        normalizeImages: Bool = true,
        activation: () -> any UnaryLayer = { ReLU() },
        useSDE: Bool = false,
        logStdInit: Float = -3.0,
        fullStd: Bool = true,
        clipMean: Float = 2.0,
        initializationKey: MLXArray? = nil
    ) throws {
        try requireFiniteActionBounds(actionSpace)
        self.observationSpace = observationSpace
        self._actionSpace = actionSpace
        self.netArch = netArch
        let resolvedExtractor: any FeaturesExtractor
        if let featuresExtractor {
            resolvedExtractor = featuresExtractor
        } else {
            resolvedExtractor = try FeaturesExtractorConfig.auto.make(
                observationSpace: observationSpace,
                normalizeImages: normalizeImages
            )
        }
        self.featuresExtractor = resolvedExtractor
        self.normalizeImages = normalizeImages
        self.useSDE = useSDE
        self.fullStd = fullStd
        self.clipMean = clipMean

        self.actionDim = getActionDim(actionSpace)

        let featureDim = resolvedExtractor.featuresDim
        let hidden = netArch.actor
        let lastLayerDim = hidden.last ?? featureDim

        self.latentPi = MLPFactory.make(
            inputDim: featureDim,
            outputDim: 0,
            hiddenLayers: hidden,
            activation: activation
        )

        self.mu = Linear(lastLayerDim, actionDim)

        self.logStdLayer = Linear(lastLayerDim, actionDim)

        self.sdeDist = Self.makeSDEDistribution(
            actionDim: actionDim, latentDim: lastLayerDim, fullStd: fullStd)

        let logStdShape: [Int] = fullStd ? [lastLayerDim, actionDim] : [lastLayerDim, 1]
        self.sdeLogStd = MLX.zeros(logStdShape) + logStdInit

        super.init()
        if var initializationKey {
            try initializeModuleWeights(self, key: &initializationKey)
        }
        try freezeUnusedParameters()
    }

    /// Creates the SAC actor from a configuration.
    public convenience init(
        observationSpace: any Space,
        actionSpace: any Space,
        config: SACActorConfig = SACActorConfig(),
        initializationKey: MLXArray? = nil
    ) throws {
        let extractor = try withInitializationKey(initializationKey) {
            try config.featuresExtractor.make(
                observationSpace: observationSpace,
                normalizeImages: config.normalizeImages
            )
        }

        try self.init(
            observationSpace: observationSpace,
            actionSpace: actionSpace,
            netArch: config.netArch,
            featuresExtractor: extractor,
            normalizeImages: config.normalizeImages,
            activation: { config.activation.make() },
            useSDE: config.useSDE,
            logStdInit: config.logStdInit,
            fullStd: config.fullStd,
            clipMean: config.clipMean,
            initializationKey: initializationKey
        )
    }

    /// Keeps the log standard deviation that the actor never reads out of training, because MLX
    /// would compute zero gradients for it at every update.
    private func freezeUnusedParameters() throws {
        if useSDE {
            logStdLayer.freeze()
        } else {
            try freeze(recursive: false, keys: ["sdeLogStd"], strict: true)
        }
    }

    public func makeFeatureExtractor() -> any FeaturesExtractor {
        FlattenExtractor(featuresDim: observationSpace.shape?.reduce(1, *) ?? 1)
    }

    public var squashOutput: Bool { true }

    public func callAsFunction(_ observation: MLXArray, deterministic: Bool) -> MLXArray {
        let (actions, _) = actionLogProbFromFeatures(observation, deterministic: deterministic)
        return actions
    }

    /// Resets exploration noise for SDE.
    ///
    /// - Parameters:
    ///   - batchSize: Number of environments.
    ///   - key: Optional RNG key for reproducible noise sampling.
    public func resetNoise(batchSize: Int = 1, key: MLXArray? = nil) {
        guard useSDE else { return }
        sdeDist.sampleWeights(logStd: sdeLogStd, batchSize: batchSize, key: key)
    }

    /// The gSDE standard deviation, or `nil` when gSDE is off.
    public func getStd() -> MLXArray? {
        guard useSDE else { return nil }
        return sdeDist.getStd(logStd: sdeLogStd)
    }

    /// Computes action and log probability from observation.
    ///
    /// - Parameters:
    ///   - obs: Observation tensor.
    ///   - deterministic: If true, returns the mode; otherwise samples.
    ///   - key: Optional RNG key for reproducible sampling.
    /// - Returns: Tuple of (actions, log_prob).
    public func actionLogProb(
        obs: MLXArray,
        deterministic: Bool = false,
        key: MLXArray? = nil
    ) -> (MLXArray, MLXArray) {
        let features = extractFeatures(obs: obs, featuresExtractor: featuresExtractor)
        return actionLogProbFromFeatures(features, deterministic: deterministic, key: key)
    }

    /// Computes action and log probability from dictionary observation.
    ///
    /// - Parameters:
    ///   - obs: Dictionary observation.
    ///   - deterministic: If true, returns the mode; otherwise samples.
    ///   - key: Optional RNG key for reproducible sampling.
    /// - Returns: Tuple of (actions, log_prob).
    public func actionLogProb(
        obs: [String: MLXArray],
        deterministic: Bool = false,
        key: MLXArray? = nil
    ) -> (MLXArray, MLXArray) {
        guard let dictExtractor = featuresExtractor as? any DictFeaturesExtractor else {
            preconditionFailure(
                "actionLogProb(obs: [String: MLXArray]) requires a DictFeaturesExtractor")
        }
        let features = extractFeatures(obs: obs, featuresExtractor: dictExtractor)
        return actionLogProbFromFeatures(features, deterministic: deterministic, key: key)
    }

    /// Samples actions and their log probabilities for a loss.
    ///
    /// With gSDE every call draws its own noise matrix from `key`, so gradients reach the noise
    /// scale and two passes of one update never share noise. The matrix used for rollouts is left
    /// alone.
    func sampleActionLogProb(obs: MLXArray, key: MLXArray) -> (MLXArray, MLXArray) {
        let features = extractFeatures(obs: obs, featuresExtractor: featuresExtractor)
        return actionLogProbFromFeatures(
            features,
            deterministic: false,
            key: key,
            sdeDistribution: Self.makeSDEDistribution(
                actionDim: actionDim, latentDim: sdeLogStd.dim(0), fullStd: fullStd)
        )
    }

    private static func makeSDEDistribution(
        actionDim: Int, latentDim: Int, fullStd: Bool
    ) -> StateDependentNoiseDistribution {
        StateDependentNoiseDistribution(
            actionDim: actionDim,
            fullStd: fullStd,
            squashOutput: true,
            learnFeatures: true,
            latentSDEDim: latentDim
        )
    }

    private func actionLogProbFromFeatures(
        _ features: MLXArray,
        deterministic: Bool,
        key: MLXArray? = nil,
        sdeDistribution: StateDependentNoiseDistribution? = nil
    ) -> (MLXArray, MLXArray) {
        let latent = latentPi(features)

        var meanActions = mu(latent)

        if useSDE {
            if clipMean > 0 {
                meanActions = MLX.clip(meanActions, min: -clipMean, max: clipMean)
            }
            let distribution = sdeDistribution ?? sdeDist
            distribution.probaDistribution(
                meanActions: meanActions, logStd: sdeLogStd, latentSDE: latent)
            let actions = distribution.getActions(deterministic: deterministic, key: key)
            let logProb = distribution.logProb(actions)
            return (actions, logProb)
        }

        var logStd = logStdLayer(latent)
        logStd = MLX.clip(logStd, min: logStdMin, max: logStdMax)

        let distribution = SquashedDiagGaussianDistribution()
            .probaDistribution(meanActions: meanActions, logStd: logStd)
        return deterministic
            ? distribution.modeAndLogProb() : distribution.sampleAndLogProb(key: key)
    }
}
