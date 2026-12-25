import MLX
import MLXNN
import MLXOptimizers

/// The combined actor-critic policy for ``TD3``.
///
/// Owns the actor, target actor, critic, and target critic networks, along with their
/// optimizers. Target networks are initialised as copies of the online networks.
public final class TD3Policy: Module, Policy {
    public let observationSpace: any Space
    public let actionSpace: any Space
    /// The learning rate schedule of both optimizers.
    public let learningRateSchedule: any LearningRateSchedule
    /// The hidden layer sizes of the networks.
    public let netArch: NetArch
    /// The activation placed after each hidden layer.
    public let activation: ActivationConfig
    /// How the features extractors are built.
    public let featuresExtractorConfig: FeaturesExtractorConfig
    /// Whether image observations are divided by 255.
    public let normalizeImages: Bool
    /// The number of Q-networks.
    public let nCritics: Int
    /// Whether the actor and critic share one features extractor.
    public let shareFeaturesExtractor: Bool
    /// The actor optimizer settings.
    public let actorOptimizerConfig: OptimizerConfig
    /// The critic optimizer settings.
    public let criticOptimizerConfig: OptimizerConfig

    /// The actor.
    @ModuleInfo public var actor: TD3Actor
    /// The target actor.
    @ModuleInfo public var actorTarget: TD3Actor
    /// The critic.
    @ModuleInfo public var critic: SACCritic
    /// The target critic.
    @ModuleInfo public var criticTarget: SACCritic

    /// The actor optimizer.
    public var actorOptimizer: Adam
    /// The critic optimizer.
    public var criticOptimizer: Adam

    /// The network that extracts features from observations.
    public var featuresExtractor: any FeaturesExtractor { actor.featuresExtractor }
    public var squashOutput: Bool { true }

    /// Creates the TD3 actor, critic and their targets.
    ///
    /// - Parameters:
    ///   - observationSpace: The observation space.
    ///   - actionSpace: The action space. Must be a ``Box``.
    ///   - learningRateSchedule: The learning rate schedule of both optimizers.
    ///   - netArch: The hidden layer sizes, or `nil` for the default of the features extractor.
    ///   - activation: The activation placed after each hidden layer.
    ///   - featuresExtractor: How the features extractors are built.
    ///   - normalizeImages: Whether image observations are divided by 255.
    ///   - nCritics: The number of Q-networks.
    ///   - shareFeaturesExtractor: Whether the actor and critic share one features extractor.
    ///   - actorOptimizer: The actor optimizer settings.
    ///   - criticOptimizer: The critic optimizer settings.
    ///   - initializationSeed: The seed for weight initialization, or `nil` for a random one.
    /// - Throws: ``GymnazoError`` when the spaces are unsupported.
    public init(
        observationSpace: any Space,
        actionSpace: any Space,
        learningRateSchedule: any LearningRateSchedule = ConstantLearningRate(1e-3),
        netArch: NetArch? = nil,
        activation: ActivationConfig = .relu,
        featuresExtractor: FeaturesExtractorConfig = .auto,
        normalizeImages: Bool = true,
        nCritics: Int = 2,
        shareFeaturesExtractor: Bool = false,
        actorOptimizer: OptimizerConfig = .adam(),
        criticOptimizer: OptimizerConfig = .adam(),
        initializationSeed: UInt64? = nil
    ) throws {
        try requireFiniteActionBounds(actionSpace)
        let resolvedNetArch =
            netArch
            ?? Self.defaultNetArch(
                observationSpace: observationSpace,
                featuresExtractor: featuresExtractor
            )
        let resolvedNCritics = max(1, nCritics)
        let setup = try withInitializationKey(initializationSeed.map(MLX.key)) {
            try Self.buildSetup(
                observationSpace: observationSpace,
                actionSpace: actionSpace,
                netArch: resolvedNetArch,
                activation: activation,
                featuresExtractor: featuresExtractor,
                normalizeImages: normalizeImages,
                nCritics: resolvedNCritics,
                shareFeaturesExtractor: shareFeaturesExtractor,
                actorOptimizerConfig: actorOptimizer,
                criticOptimizerConfig: criticOptimizer,
                learningRateSchedule: learningRateSchedule
            )
        }

        self.observationSpace = observationSpace
        self.actionSpace = actionSpace
        self.learningRateSchedule = learningRateSchedule
        self.netArch = resolvedNetArch
        self.activation = activation
        self.featuresExtractorConfig = featuresExtractor
        self.normalizeImages = normalizeImages
        self.nCritics = resolvedNCritics
        self.shareFeaturesExtractor = shareFeaturesExtractor
        self.actorOptimizerConfig = actorOptimizer
        self.criticOptimizerConfig = criticOptimizer
        self.actor = setup.actor
        self.actorTarget = setup.actorTarget
        self.critic = setup.critic
        self.criticTarget = setup.criticTarget
        self.actorOptimizer = setup.actorOptimizer
        self.criticOptimizer = setup.criticOptimizer

        super.init()

        if let initializationSeed {
            var initializationKey = MLX.key(initializationSeed)
            try initializeModuleWeights(actor, key: &initializationKey)
            try initializeModuleWeights(critic, key: &initializationKey)
        }

        try syncTargetsFromOnline()
    }

    /// Creates the TD3 networks from a configuration.
    public convenience init(
        observationSpace: any Space,
        actionSpace: any Space,
        learningRateSchedule: any LearningRateSchedule = ConstantLearningRate(1e-3),
        config: TD3PolicyConfig = TD3PolicyConfig(),
        initializationSeed: UInt64? = nil
    ) throws {
        try self.init(
            observationSpace: observationSpace,
            actionSpace: actionSpace,
            learningRateSchedule: learningRateSchedule,
            netArch: config.netArch,
            activation: config.activation,
            featuresExtractor: config.featuresExtractor,
            normalizeImages: config.normalizeImages,
            nCritics: config.nCritics,
            shareFeaturesExtractor: config.shareFeaturesExtractor,
            actorOptimizer: config.actorOptimizer,
            criticOptimizer: config.criticOptimizer,
            initializationSeed: initializationSeed
        )
    }

    public func callAsFunction(_ observation: MLXArray, deterministic: Bool) -> MLXArray {
        actor(observation, deterministic: deterministic)
    }

    /// Returns the actor's actions for an observation.
    public func predict(observation: MLXArray, deterministic: Bool = true) -> MLXArray {
        actor.predict(observation: observation, deterministic: deterministic)
    }

    /// Returns the actor's actions for a dictionary observation.
    public func predict(observation: [String: MLXArray], deterministic: Bool = true) -> MLXArray {
        actor.predict(observation: observation, deterministic: deterministic)
    }

    public func makeFeatureExtractor() -> any FeaturesExtractor {
        (try? featuresExtractorConfig.make(
            observationSpace: observationSpace,
            normalizeImages: normalizeImages
        )) ?? FlattenExtractor(featuresDim: observationSpace.shape?.reduce(1, *) ?? 1)
    }

    /// Puts every network in training or evaluation mode.
    public func setTrainingMode(_ mode: Bool) {
        actor.train(mode)
        critic.train(mode)
        actorTarget.train(false)
        criticTarget.train(false)
    }

    /// Sets both optimizers' learning rates for the remaining training progress.
    public func updateOptimizers(progressRemaining: Double) {
        let lr = Float(learningRateSchedule.value(at: progressRemaining))
        actorOptimizer.learningRate = lr
        criticOptimizer.learningRate = lr
    }

    /// Copies the actor and critic weights into their targets.
    public func syncTargetsFromOnline() throws {
        do {
            try actorTarget.update(parameters: actor.parameters(), verify: .noUnusedKeys)
            try criticTarget.update(parameters: critic.parameters(), verify: .noUnusedKeys)
        } catch {
            throw GymnazoError.operationFailed(
                "Failed to synchronize TD3 target networks: \(error)"
            )
        }
        actorTarget.train(false)
        criticTarget.train(false)
    }

    private static func defaultNetArch(
        observationSpace: any Space,
        featuresExtractor: FeaturesExtractorConfig
    ) -> NetArch {
        let useCnnDefault: Bool
        switch featuresExtractor {
        case .natureCNN:
            useCnnDefault = true
        case .auto:
            if let box = boxSpace(from: observationSpace), let shape = box.shape {
                useCnnDefault = shape.count == 3
            } else {
                useCnnDefault = false
            }
        default:
            useCnnDefault = false
        }

        return .shared(useCnnDefault ? [256, 256] : [400, 300])
    }

    private struct PolicySetup {
        let actor: TD3Actor
        let actorTarget: TD3Actor
        let critic: SACCritic
        let criticTarget: SACCritic
        let actorOptimizer: Adam
        let criticOptimizer: Adam
    }

    private static func buildSetup(
        observationSpace: any Space,
        actionSpace: any Space,
        netArch: NetArch,
        activation: ActivationConfig,
        featuresExtractor: FeaturesExtractorConfig,
        normalizeImages: Bool,
        nCritics: Int,
        shareFeaturesExtractor: Bool,
        actorOptimizerConfig: OptimizerConfig,
        criticOptimizerConfig: OptimizerConfig,
        learningRateSchedule: any LearningRateSchedule
    ) throws -> PolicySetup {
        let actor = try TD3Actor(
            observationSpace: observationSpace,
            actionSpace: actionSpace,
            netArch: .shared(netArch.actor),
            featuresExtractor: try featuresExtractor.make(
                observationSpace: observationSpace,
                normalizeImages: normalizeImages
            ),
            normalizeImages: normalizeImages,
            activation: { activation.make() }
        )

        let actorTarget = try TD3Actor(
            observationSpace: observationSpace,
            actionSpace: actionSpace,
            netArch: .shared(netArch.actor),
            featuresExtractor: try featuresExtractor.make(
                observationSpace: observationSpace,
                normalizeImages: normalizeImages
            ),
            normalizeImages: normalizeImages,
            activation: { activation.make() }
        )

        let criticExtractor: (any FeaturesExtractor)? =
            shareFeaturesExtractor
            ? actor.featuresExtractor
            : try featuresExtractor.make(
                observationSpace: observationSpace,
                normalizeImages: normalizeImages
            )

        let critic = try SACCritic(
            observationSpace: observationSpace,
            actionSpace: actionSpace,
            normalizeImages: normalizeImages,
            netArch: netArch.critic,
            featuresExtractor: criticExtractor,
            nCritics: nCritics,
            shareFeaturesExtractor: shareFeaturesExtractor,
            activation: { activation.make() }
        )

        let criticTargetExtractor: (any FeaturesExtractor)? =
            shareFeaturesExtractor
            ? actorTarget.featuresExtractor
            : try featuresExtractor.make(
                observationSpace: observationSpace,
                normalizeImages: normalizeImages
            )

        let criticTarget = try SACCritic(
            observationSpace: observationSpace,
            actionSpace: actionSpace,
            normalizeImages: normalizeImages,
            netArch: netArch.critic,
            featuresExtractor: criticTargetExtractor,
            nCritics: nCritics,
            shareFeaturesExtractor: shareFeaturesExtractor,
            activation: { activation.make() }
        )

        let lr = Float(learningRateSchedule.value(at: 1.0))
        let actorOptimizer = actorOptimizerConfig.makeScheduled(
            learningRate: lr, schedule: learningRateSchedule)
        let criticOptimizer = criticOptimizerConfig.makeScheduled(
            learningRate: lr, schedule: learningRateSchedule)

        return PolicySetup(
            actor: actor,
            actorTarget: actorTarget,
            critic: critic,
            criticTarget: criticTarget,
            actorOptimizer: actorOptimizer,
            criticOptimizer: criticOptimizer
        )
    }
}
