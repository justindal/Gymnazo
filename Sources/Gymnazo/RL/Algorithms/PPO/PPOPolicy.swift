import MLX
import MLXNN

/// The actor-critic neural network policy used by ``PPO``.
///
/// `PPOPolicy` owns the MLP feature extractor, action distribution, and value head.
/// It supports discrete, continuous (Gaussian / SDE), multi-discrete, and multi-binary
/// action spaces.
final class PPOPolicy: Module, ActorCriticPolicy {
    let observationSpace: any Space
    let actionSpace: any Space
    /// The hidden layer sizes of the networks.
    let netArch: NetArch
    /// Whether image observations are divided by 255.
    let normalizeImages: Bool
    /// Whether the actor and critic share one features extractor.
    let shareFeatureExtractor: Bool
    let featuresDim: Int
    /// The network that extracts features from observations.
    let featuresExtractor: any FeaturesExtractor
    /// The features extractor of the actor.
    let piFeatureExtractor: any FeaturesExtractor
    /// The features extractor of the critic.
    let vfFeatureExtractor: any FeaturesExtractor

    private let activation: ActivationConfig
    private let featuresExtractorConfig: FeaturesExtractorConfig
    private let orthoInitValue: Bool
    private let useSDEValue: Bool
    private let logStdInitValue: Float
    private let fullStdValue: Bool
    private let actionSpaceKind: ActionSpaceKind

    @ModuleInfo private var mlpExtractorModule: MLPExtractor
    @ModuleInfo private var actionLinear: Linear
    @ModuleInfo private var valueLinear: Linear
    @ParameterInfo private var diagLogStd: MLXArray
    @ParameterInfo private var sdeLogStd: MLXArray

    /// The action distribution of the latest forward pass.
    ///
    /// Training leaves it alone, except when it collects steps with gSDE.
    let actionDist: any Distribution

    /// Whether layers use orthogonal initialization.
    var orthoInit: Bool { orthoInitValue }
    /// Whether the policy uses generalized State-Dependent Exploration (gSDE).
    var useSDE: Bool { useSDEValue }
    /// The initial log standard deviation of continuous actions.
    var logStdInit: Float { logStdInitValue }
    /// Whether gSDE uses one standard deviation per feature and action.
    var fullStd: Bool { fullStdValue }
    /// The hidden layers of the actor and critic.
    var mlpExtractor: MLPExtractor { mlpExtractorModule }
    /// The layer that outputs action distribution parameters.
    var actionNet: any UnaryLayer { actionLinear }
    /// The layer that outputs the state value.
    var valueNet: Linear { valueLinear }

    /// The log standard deviation of continuous actions, or `nil` for discrete action spaces.
    ///
    /// A new value must have the shape of the current one. Setting it on a policy with a discrete
    /// action space does nothing.
    var logStd: MLXArray? {
        get {
            guard case .box = actionSpaceKind else { return nil }
            return useSDE ? sdeLogStd : diagLogStd
        }
        set {
            guard let current = logStd, let newValue else { return }
            precondition(
                newValue.shape == current.shape,
                "logStd must have shape \(current.shape), got \(newValue.shape)")
            let name = useSDE ? "sdeLogStd" : "diagLogStd"
            update(parameters: ModuleParameters.unflattened([name: newValue.asType(current.dtype)]))
        }
    }

    /// Creates a `PPOPolicy` with fine-grained control over all options.
    ///
    /// - Parameters:
    ///   - observationSpace: The environment observation space.
    ///   - actionSpace: The environment action space.
    ///   - netArch: MLP architecture for actor and critic. Defaults to `[64, 64]`.
    ///   - featuresExtractor: Feature extractor configuration.
    ///   - activation: Activation function used between MLP layers.
    ///   - normalizeImages: Whether to normalize uint8 observations to `[0, 1]`.
    ///   - shareFeatureExtractor: Whether actor and critic share the same extractor.
    ///   - orthoInit: Whether to apply orthogonal weight initialization.
    ///   - useSDE: Whether to use State-Dependent Exploration.
    ///   - logStdInit: Initial log-std for continuous distributions.
    ///   - fullStd: Whether to use a full-covariance SDE noise matrix.
    init(
        observationSpace: any Space,
        actionSpace: any Space,
        netArch: NetArch = .shared([64, 64]),
        featuresExtractor: FeaturesExtractorConfig = .auto,
        activation: ActivationConfig = .tanh,
        normalizeImages: Bool = true,
        shareFeatureExtractor: Bool = true,
        orthoInit: Bool = true,
        useSDE: Bool = false,
        logStdInit: Float = 0.0,
        fullStd: Bool = true,
        initializationKey: MLXArray? = nil
    ) throws {
        let resolvedKind = try Self.makeActionSpaceKind(actionSpace)
        if useSDE {
            if case .box = resolvedKind {
            } else {
                throw GymnazoError.invalidConfiguration(
                    "PPOPolicy useSDE requires a Box action space."
                )
            }
        }

        let extractors = try withInitializationKey(initializationKey) {
            try Self.makeFeatureExtractors(
                observationSpace: observationSpace,
                config: featuresExtractor,
                normalizeImages: normalizeImages,
                shareFeatureExtractor: shareFeatureExtractor
            )
        }
        let piFeaturesDim = extractors.pi.featuresDim
        let vfFeaturesDim = extractors.vf.featuresDim
        guard piFeaturesDim == vfFeaturesDim else {
            throw GymnazoError.invalidConfiguration(
                "PPOPolicy requires equal actor/critic feature dimensions."
            )
        }

        let mlp = MLPExtractor(
            featureDim: piFeaturesDim,
            netArch: netArch,
            activation: { activation.make() }
        )
        let actionOutDim = resolvedKind.actionOutputDim
        let actionLayer = Linear(mlp.latentDimPi, actionOutDim)
        let valueLayer = Linear(mlp.latentDimVf, 1)

        let diagLogStdShape: [Int]
        let sdeLogStdShape: [Int]
        switch resolvedKind {
        case .box(let actionDim):
            diagLogStdShape = useSDE ? [1] : [actionDim]
            if useSDE {
                sdeLogStdShape =
                    fullStd
                    ? [mlp.latentDimPi, actionDim]
                    : [mlp.latentDimPi, 1]
            } else {
                sdeLogStdShape = [1, 1]
            }
        default:
            diagLogStdShape = [1]
            sdeLogStdShape = [1, 1]
        }
        let diagLogStdParam = MLX.zeros(diagLogStdShape) + logStdInit
        let sdeLogStdParam = MLX.zeros(sdeLogStdShape) + logStdInit

        self.observationSpace = observationSpace
        self.actionSpace = actionSpace
        self.netArch = netArch
        self.normalizeImages = normalizeImages
        self.shareFeatureExtractor = shareFeatureExtractor
        self.featuresExtractor = extractors.shared
        self.piFeatureExtractor = extractors.pi
        self.vfFeatureExtractor = extractors.vf
        self.featuresDim = piFeaturesDim
        self.activation = activation
        self.featuresExtractorConfig = featuresExtractor
        self.orthoInitValue = orthoInit
        self.useSDEValue = useSDE
        self.logStdInitValue = logStdInit
        self.fullStdValue = fullStd
        self.actionSpaceKind = resolvedKind
        self.mlpExtractorModule = mlp
        self.actionLinear = actionLayer
        self.valueLinear = valueLayer
        self.diagLogStd = diagLogStdParam
        self.sdeLogStd = sdeLogStdParam
        self.actionDist = Self.makeDistribution(
            kind: resolvedKind,
            useSDE: useSDE,
            fullStd: fullStd,
            latentSDEDim: mlp.latentDimPi
        )

        super.init()

        if orthoInit {
            if shareFeatureExtractor {
                try applyActorCriticOrthoInit(
                    featuresExtractor: self.featuresExtractor,
                    mlpExtractor: mlpExtractorModule,
                    actionNet: actionLinear,
                    valueNet: valueLinear,
                    shareFeatureExtractor: true,
                    key: initializationKey
                )
            } else {
                try applyActorCriticOrthoInit(
                    featuresExtractor: self.piFeatureExtractor,
                    mlpExtractor: mlpExtractorModule,
                    actionNet: actionLinear,
                    valueNet: valueLinear,
                    shareFeatureExtractor: false,
                    piFeatureExtractor: self.piFeatureExtractor,
                    vfFeatureExtractor: self.vfFeatureExtractor,
                    key: initializationKey
                )
            }
        } else if var initializationKey {
            try initializeModuleWeights(self, key: &initializationKey)
        }
        try freezeUnusedParameters()
    }

    /// Creates the policy from a configuration.
    convenience init(
        observationSpace: any Space,
        actionSpace: any Space,
        config: PPOPolicyConfig,
        useSDE: Bool,
        initializationKey: MLXArray? = nil
    ) throws {
        try self.init(
            observationSpace: observationSpace,
            actionSpace: actionSpace,
            netArch: config.netArch,
            featuresExtractor: config.featuresExtractor,
            activation: config.activation,
            normalizeImages: config.normalizeImages,
            shareFeatureExtractor: config.shareFeaturesExtractor,
            orthoInit: config.orthoInit,
            useSDE: useSDE,
            logStdInit: config.logStdInit,
            fullStd: config.fullStd,
            initializationKey: initializationKey
        )
    }

    /// Keeps parameters that get no gradients out of training, because MLX would compute zeros for
    /// them at every update.
    private func freezeUnusedParameters() throws {
        let unused: [String]
        if case .box = actionSpaceKind {
            unused = [useSDE ? "diagLogStd" : "sdeLogStd"]
        } else {
            unused = ["diagLogStd", "sdeLogStd"]
        }
        try freeze(recursive: false, keys: unused, strict: true)

        // A shared extractor has three names, and MLX gives its gradients to only one of them.
        // Strict freezing accepts only arrays, not modules.
        freeze(
            recursive: false,
            keys: shareFeatureExtractor
                ? ["piFeatureExtractor", "vfFeatureExtractor"] : ["featuresExtractor"])
    }

    func makeFeatureExtractor() -> any FeaturesExtractor {
        (try? featuresExtractorConfig.make(
            observationSpace: observationSpace,
            normalizeImages: normalizeImages
        )) ?? FlattenExtractor(featuresDim: observationSpace.shape?.reduce(1, *) ?? 1)
    }

    /// Runs a forward pass and returns actions, values, and log-probabilities.
    ///
    /// - Parameters:
    ///   - obs: The current observation.
    ///   - deterministic: If `true`, returns the mode action.
    /// - Returns: A tuple of `(actions, values, logProbs)`.
    func callAsFunction(obs: MLXArray, deterministic: Bool) -> (MLXArray, MLXArray, MLXArray)
    {
        let output = forward(obs: obs, deterministic: deterministic, key: nil)
        return (output.actions, output.values, output.logProb)
    }

    /// Evaluates the log-probability and entropy of the given actions under the current policy.
    ///
    /// - Parameters:
    ///   - obs: The observations at which actions were taken.
    ///   - actions: The actions to evaluate.
    ///   - actionMasks: The masks the actions were chosen with, or `nil` when all were allowed.
    /// - Returns: A tuple of `(values, logProbs, entropy)` where `entropy` may be `nil`.
    func evaluateActions(
        obs: MLXArray, actions: MLXArray, actionMasks: MLXArray? = nil
    ) -> (MLXArray, MLXArray, MLXArray?) {
        let (latentPi, latentVf) = latentFeatures(obs: obs)
        let distribution = Self.makeDistribution(
            kind: actionSpaceKind,
            useSDE: useSDE,
            fullStd: fullStd,
            latentSDEDim: mlpExtractorModule.latentDimPi
        )
        prepare(distribution, latentPi: latentPi, actionMasks: actionMasks)
        let preparedActions = prepareActionsForDistribution(actions)
        let values = valueLinear(latentVf)
        let logProb = distribution.logProb(preparedActions)
        let entropy = distribution.entropy()
        return (values, logProb, entropy)
    }

    /// Returns the action distribution conditioned on the given observation.
    ///
    /// - Parameter obs: The current observation.
    /// - Returns: The parameterized action distribution.
    func getDistribution(obs: MLXArray) -> any Distribution {
        let (latentPi, _) = latentFeatures(obs: obs)
        prepare(actionDist, latentPi: latentPi)
        return actionDist
    }

    /// Predicts the estimated state value for the given observation without computing actions.
    ///
    /// - Parameter obs: The current observation.
    /// - Returns: The estimated state value.
    func predictValues(obs: MLXArray) -> MLXArray {
        let (_, latentVf) = latentFeatures(obs: obs)
        return valueLinear(latentVf)
    }

    /// Resets the SDE exploration noise using an internally generated key.
    ///
    /// - Parameter nEnvs: Number of parallel environments.
    func resetNoise(nEnvs: Int) {
        resetNoise(nEnvs: nEnvs, key: nil)
    }

    /// Resets the SDE exploration noise using the provided key.
    ///
    /// - Parameters:
    ///   - nEnvs: Number of parallel environments.
    ///   - key: Optional PRNG key. Passes `nil` to use a random key.
    func resetNoise(nEnvs: Int, key: MLXArray?) {
        guard useSDE, let sde = actionDist as? StateDependentNoiseDistribution else {
            return
        }
        sde.sampleWeights(logStd: sdeLogStd, batchSize: nEnvs, key: key)
    }

    /// Runs the actor and critic on an observation.
    ///
    /// - Parameters:
    ///   - obs: The observation.
    ///   - actionMasks: One row of allowed actions per observation, or `nil` for all of them. Only
    ///     a discrete action space has masks.
    ///   - deterministic: Whether to return the mode action instead of a sample.
    ///   - key: The PRNG key for sampling, or `nil` for a random one.
    /// - Returns: The actions, the value estimates and the actions' log probabilities.
    func forward(
        obs: MLXArray,
        actionMasks: MLXArray? = nil,
        deterministic: Bool = false,
        key: MLXArray? = nil
    ) -> ActorCriticOutput {
        forward(
            obs: obs, actionMasks: actionMasks, deterministic: deterministic, key: key,
            distribution: actionDist)
    }

    /// Samples actions without changing ``actionDist``, so training can compile it.
    ///
    /// This does not support gSDE, whose noise matrix is part of ``actionDist``.
    func sample(
        obs: MLXArray, actionMasks: MLXArray? = nil, key: MLXArray
    ) -> ActorCriticOutput {
        let distribution = Self.makeDistribution(
            kind: actionSpaceKind,
            useSDE: false,
            fullStd: fullStd,
            latentSDEDim: mlpExtractorModule.latentDimPi
        )
        return forward(
            obs: obs, actionMasks: actionMasks, deterministic: false, key: key,
            distribution: distribution)
    }

    private func forward(
        obs: MLXArray,
        actionMasks: MLXArray?,
        deterministic: Bool,
        key: MLXArray?,
        distribution: any Distribution
    ) -> ActorCriticOutput {
        let (latentPi, latentVf) = latentFeatures(obs: obs)
        prepare(distribution, latentPi: latentPi, actionMasks: actionMasks)
        let actions = distribution.getActions(deterministic: deterministic, key: key)
        let preparedActions = prepareActionsForDistribution(actions)
        let logProb = distribution.logProb(preparedActions)
        let values = valueLinear(latentVf)
        return ActorCriticOutput(actions: actions, values: values, logProb: logProb)
    }

    private func latentFeatures(obs: MLXArray) -> (MLXArray, MLXArray) {
        let (piFeatures, vfFeatures) = extractActorCriticFeatures(obs: obs)
        if shareFeatureExtractor {
            return mlpExtractorModule(piFeatures)
        } else {
            return (
                mlpExtractorModule.actor(piFeatures),
                mlpExtractorModule.critic(vfFeatures)
            )
        }
    }

    private func prepare(
        _ distribution: any Distribution, latentPi: MLXArray, actionMasks: MLXArray? = nil
    ) {
        switch actionSpaceKind {
        case .box:
            let meanActions = actionLinear(latentPi)
            if useSDE {
                guard let sde = distribution as? StateDependentNoiseDistribution else {
                    preconditionFailure("Expected StateDependentNoiseDistribution.")
                }
                sde.probaDistribution(
                    meanActions: meanActions,
                    logStd: sdeLogStd,
                    latentSDE: latentPi
                )
                return
            }
            guard let gaussian = distribution as? DiagGaussianDistribution else {
                preconditionFailure("Expected DiagGaussianDistribution.")
            }
            gaussian.probaDistribution(meanActions: meanActions, logStd: diagLogStd)
        case .discrete:
            guard let categorical = distribution as? CategoricalDistribution else {
                preconditionFailure("Expected CategoricalDistribution.")
            }
            categorical.probaDistribution(
                actionLogits: actionLinear(latentPi), actionMask: actionMasks)
        case .multiDiscrete:
            guard let multiCategorical = distribution as? MultiCategoricalDistribution else {
                preconditionFailure("Expected MultiCategoricalDistribution.")
            }
            multiCategorical.probaDistribution(actionLogits: actionLinear(latentPi))
        case .multiBinary:
            guard let bernoulli = distribution as? BernoulliDistribution else {
                preconditionFailure("Expected BernoulliDistribution.")
            }
            bernoulli.probaDistribution(actionLogits: actionLinear(latentPi))
        }
    }

    private func prepareActionsForDistribution(_ actions: MLXArray) -> MLXArray {
        switch actionSpaceKind {
        case .box:
            return actions.asType(.float32)
        case .discrete:
            var prepared = actions
            if prepared.ndim > 1 {
                prepared = prepared.reshaped([-1])
            }
            return prepared.asType(.int32)
        case .multiDiscrete:
            var prepared = actions
            if prepared.ndim == 1 {
                prepared = prepared.reshaped([1, prepared.shape[0]])
            }
            return prepared.asType(.int32)
        case .multiBinary:
            var prepared = actions
            if prepared.ndim == 1 {
                prepared = prepared.reshaped([1, prepared.shape[0]])
            }
            return prepared.asType(.float32)
        }
    }

    private static func makeFeatureExtractors(
        observationSpace: any Space,
        config: FeaturesExtractorConfig,
        normalizeImages: Bool,
        shareFeatureExtractor: Bool
    ) throws -> (
        shared: any FeaturesExtractor, pi: any FeaturesExtractor, vf: any FeaturesExtractor
    ) {
        let shared = try config.make(
            observationSpace: observationSpace,
            normalizeImages: normalizeImages
        )
        if shareFeatureExtractor {
            return (shared, shared, shared)
        }
        let pi = try config.make(
            observationSpace: observationSpace,
            normalizeImages: normalizeImages
        )
        let vf = try config.make(
            observationSpace: observationSpace,
            normalizeImages: normalizeImages
        )
        return (shared, pi, vf)
    }

    private static func makeDistribution(
        kind: ActionSpaceKind,
        useSDE: Bool,
        fullStd: Bool,
        latentSDEDim: Int
    ) -> any Distribution {
        switch kind {
        case .box(let actionDim):
            if useSDE {
                return StateDependentNoiseDistribution(
                    actionDim: actionDim,
                    fullStd: fullStd,
                    squashOutput: false,
                    learnFeatures: false,
                    latentSDEDim: latentSDEDim
                )
            }
            return DiagGaussianDistribution(actionDim: actionDim)
        case .discrete(let actionDim):
            return CategoricalDistribution(actionDim: actionDim)
        case .multiDiscrete(let actionDims, _):
            return MultiCategoricalDistribution(actionDims: actionDims)
        case .multiBinary(let actionDim):
            return BernoulliDistribution(actionDim: actionDim)
        }
    }

    private static func makeActionSpaceKind(_ actionSpace: any Space) throws -> ActionSpaceKind {
        if let box = boxSpace(from: actionSpace) {
            return .box(actionDim: box.shape?.reduce(1, *) ?? 1)
        }
        if let discrete = actionSpace as? Discrete {
            return .discrete(actionDim: discrete.n)
        }
        if let multiDiscrete = actionSpace as? MultiDiscrete {
            let dims = multiDiscrete.nvec.asType(.int32).reshaped([-1]).asArray(Int32.self).map(
                Int.init)
            return .multiDiscrete(actionDims: dims, actionDim: dims.reduce(0, +))
        }
        if let multiBinary = actionSpace as? MultiBinary {
            return .multiBinary(actionDim: multiBinary.shape?.reduce(1, *) ?? 1)
        }
        throw GymnazoError.invalidActionType(
            expected: "Box | Discrete | MultiDiscrete | MultiBinary",
            actual: String(describing: type(of: actionSpace))
        )
    }
}

private enum ActionSpaceKind {
    case box(actionDim: Int)
    case discrete(actionDim: Int)
    case multiDiscrete(actionDims: [Int], actionDim: Int)
    case multiBinary(actionDim: Int)

    var actionOutputDim: Int {
        switch self {
        case .box(let actionDim):
            return actionDim
        case .discrete(let actionDim):
            return actionDim
        case .multiDiscrete(_, let actionDim):
            return actionDim
        case .multiBinary(let actionDim):
            return actionDim
        }
    }
}
