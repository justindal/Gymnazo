import MLX
import MLXNN

/// The deterministic actor network for ``TD3``.
///
/// Outputs a tanh-squashed action in `[-1, 1]` for each action dimension.
final class TD3Actor: Module, Policy {
    let observationSpace: any Space
    let actionSpace: any Space
    /// The hidden layer sizes of the networks.
    let netArch: NetArch
    /// The network that extracts features from observations.
    let featuresExtractor: any FeaturesExtractor
    let featuresDim: Int
    /// Whether image observations are divided by 255.
    let normalizeImages: Bool

    @ModuleInfo private var mu: Sequential

    /// Creates the TD3 actor.
    ///
    /// - Parameters:
    ///   - observationSpace: The observation space.
    ///   - actionSpace: The action space. Must be a ``Box``.
    ///   - netArch: The hidden layer sizes.
    ///   - featuresExtractor: The features extractor, or `nil` to build one for the observation space.
    ///   - normalizeImages: Whether image observations are divided by 255.
    ///   - activation: Creates the activation placed after each hidden layer.
    /// - Throws: ``GymnazoError`` when the spaces are unsupported.
    init(
        observationSpace: any Space,
        actionSpace: any Space,
        netArch: NetArch = .shared([400, 300]),
        featuresExtractor: (any FeaturesExtractor)? = nil,
        normalizeImages: Bool = true,
        activation: @escaping () -> any UnaryLayer = { ReLU() }
    ) throws {
        self.observationSpace = observationSpace
        self.actionSpace = actionSpace
        self.netArch = netArch
        self.normalizeImages = normalizeImages

        let extractor: any FeaturesExtractor
        if let featuresExtractor {
            extractor = featuresExtractor
        } else {
            extractor = try FeaturesExtractorConfig.auto.make(
                observationSpace: observationSpace,
                normalizeImages: normalizeImages
            )
        }
        self.featuresExtractor = extractor
        self.featuresDim = extractor.featuresDim
        let actionDim = getActionDim(actionSpace)

        self.mu = MLPFactory.make(
            inputDim: featuresDim,
            outputDim: actionDim,
            hiddenLayers: netArch.actor,
            activation: activation
        )

        super.init()
    }

    /// Creates the TD3 actor from a configuration.
    convenience init(
        observationSpace: any Space,
        actionSpace: any Space,
        config: TD3ActorConfig = TD3ActorConfig()
    ) throws {
        try self.init(
            observationSpace: observationSpace,
            actionSpace: actionSpace,
            netArch: config.netArch,
            featuresExtractor: try config.featuresExtractor.make(
                observationSpace: observationSpace,
                normalizeImages: config.normalizeImages
            ),
            normalizeImages: config.normalizeImages,
            activation: { config.activation.make() }
        )
    }

    var squashOutput: Bool { true }

    func callAsFunction(_ observation: MLXArray, deterministic _: Bool)
        -> MLXArray
    {
        MLX.tanh(mu(observation))
    }

    func makeFeatureExtractor() -> any FeaturesExtractor {
        FlattenExtractor(featuresDim: observationSpace.shape?.reduce(1, *) ?? 1)
    }
}
