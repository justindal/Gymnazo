import MLX
import MLXNN

/// Policy protocol for actor-critic algorithms (A2C, PPO, etc.).
///
/// Has both policy (actor) and value (critic) prediction capabilities.
protocol ActorCriticPolicy: Policy {
    /// The hidden layer sizes of the policy and value networks.
    var netArch: NetArch { get }
    /// Whether layers use orthogonal initialization.
    var orthoInit: Bool { get }
    /// Whether the policy uses generalized State-Dependent Exploration (gSDE).
    var useSDE: Bool { get }
    /// The initial log standard deviation of continuous actions.
    var logStdInit: Float { get }
    /// Whether gSDE uses one standard deviation per feature and action.
    var fullStd: Bool { get }
    /// Whether the actor and critic share one features extractor.
    var shareFeatureExtractor: Bool { get }

    /// The number of features the extractors output.
    var featuresDim: Int { get }
    /// The features extractor of the actor.
    var piFeatureExtractor: any FeaturesExtractor { get }
    /// The features extractor of the critic.
    var vfFeatureExtractor: any FeaturesExtractor { get }

    /// The hidden layers of the actor and critic.
    var mlpExtractor: MLPExtractor { get }
    /// The layer that outputs action distribution parameters.
    var actionNet: any UnaryLayer { get }
    /// The layer that outputs the state value.
    var valueNet: Linear { get }

    /// The action distribution for the action space.
    var actionDist: any Distribution { get }
    /// The log standard deviation of continuous actions, or `nil` for discrete action spaces.
    var logStd: MLXArray? { get set }

    /// Computes actions, values, and log probabilities from both actor and critic networks.
    ///
    /// - Parameters:
    ///   - obs: Observation tensor.
    ///   - deterministic: Whether to use deterministic actions.
    /// - Returns: Tuple of (actions, values, log_prob).
    func callAsFunction(obs: MLXArray, deterministic: Bool) -> (MLXArray, MLXArray, MLXArray)

    /// Evaluates actions given observations.
    ///
    /// - Parameters:
    ///   - obs: Observation tensor.
    ///   - actions: Actions to evaluate.
    ///   - actionMasks: The masks the actions were chosen with, or `nil` when all were allowed.
    /// - Returns: Tuple of (values, log_prob, entropy).
    func evaluateActions(
        obs: MLXArray, actions: MLXArray, actionMasks: MLXArray?
    ) -> (MLXArray, MLXArray, MLXArray?)

    /// Gets the current policy distribution for given observations.
    ///
    /// - Parameter obs: Observation tensor.
    /// - Returns: The action distribution.
    func getDistribution(obs: MLXArray) -> any Distribution

    /// Predicts values for given observations.
    ///
    /// - Parameter obs: Observation tensor.
    /// - Returns: Predicted values.
    func predictValues(obs: MLXArray) -> MLXArray

    /// Samples new exploration weights for gSDE.
    ///
    /// - Parameter nEnvs: Number of environments.
    func resetNoise(nEnvs: Int)
}

extension ActorCriticPolicy {
    /// Whether layers use orthogonal initialization.
    var orthoInit: Bool { true }
    /// Whether the policy uses generalized State-Dependent Exploration (gSDE).
    var useSDE: Bool { false }
    /// The initial log standard deviation of continuous actions.
    var logStdInit: Float { 0.0 }
    /// Whether gSDE uses one standard deviation per feature and action.
    var fullStd: Bool { true }
    /// Whether the actor and critic share one features extractor.
    var shareFeatureExtractor: Bool { true }

    /// The features extractor of the actor.
    var piFeatureExtractor: any FeaturesExtractor {
        featuresExtractor
    }

    /// The features extractor of the critic.
    var vfFeatureExtractor: any FeaturesExtractor {
        featuresExtractor
    }

    /// Extracts features from observations for actor and critic.
    ///
    /// - Parameter obs: Observation tensor.
    /// - Returns: Features for actor and critic (may be the same if shared).
    func extractActorCriticFeatures(obs: MLXArray) -> (MLXArray, MLXArray) {
        if shareFeatureExtractor {
            let features = extractFeatures(obs: obs, featuresExtractor: featuresExtractor)
            return (features, features)
        } else {
            let piFeatures = extractFeatures(obs: obs, featuresExtractor: piFeatureExtractor)
            let vfFeatures = extractFeatures(obs: obs, featuresExtractor: vfFeatureExtractor)
            return (piFeatures, vfFeatures)
        }
    }

    func callAsFunction(_ observation: MLXArray, deterministic: Bool) -> MLXArray {
        return getDistribution(obs: observation).getActions(deterministic: deterministic)
    }

    /// Returns actions for an observation, clipped to a ``Box`` action space.
    ///
    /// Unlike other policies, an actor-critic policy extracts the features itself when called.
    func predict(observation: MLXArray, deterministic: Bool = false) -> MLXArray {
        setTrainingMode(false)
        return actionsInSpace(self(observation, deterministic: deterministic))
    }

    /// Resamples the gSDE noise for `nEnvs` environments. Does nothing when gSDE is off.
    func resetNoise(nEnvs: Int) {
        guard useSDE, let sdeDist = actionDist as? StateDependentNoiseDistribution else {
            return
        }
        sdeDist.sampleWeights(batchSize: nEnvs)
    }
}

/// Result of an actor-critic pass through the networks.
struct ActorCriticOutput {
    /// The sampled or mode actions.
    let actions: MLXArray
    /// The value estimates.
    let values: MLXArray
    /// The log probability of the actions.
    let logProb: MLXArray

    /// Creates a value from its fields.
    init(actions: MLXArray, values: MLXArray, logProb: MLXArray) {
        self.actions = actions
        self.values = values
        self.logProb = logProb
    }
}

/// Result of action evaluation.
struct ActionEvaluation {
    /// The value estimates.
    let values: MLXArray
    /// The log probability of the actions.
    let logProb: MLXArray
    /// The distribution entropy, or `nil` when it has no closed form.
    let entropy: MLXArray?

    /// Creates a value from its fields.
    init(values: MLXArray, logProb: MLXArray, entropy: MLXArray?) {
        self.values = values
        self.logProb = logProb
        self.entropy = entropy
    }
}

/// Standard gains for orthogonal initialization in actor-critic methods.
enum ActorCriticInitGains {
    /// Gain for the features extractor, √2.
    static let featuresExtractor: Float = Float(2).squareRoot()
    /// Gain for the hidden layers, √2.
    static let mlpExtractor: Float = Float(2).squareRoot()
    /// Gain for the action layer.
    static let actionNet: Float = 0.01
    /// Gain for the value layer.
    static let valueNet: Float = 1.0
}

/// Helper to apply orthogonal initialization to actor-critic components.
///
/// - Parameters:
///   - featuresExtractor: The features extractor module.
///   - mlpExtractor: The MLP extractor module.
///   - actionNet: The action output network.
///   - valueNet: The value output network.
///   - shareFeatureExtractor: Whether the feature extractor is shared.
///   - piFeatureExtractor: Policy feature extractor (if not shared).
///   - vfFeatureExtractor: Value feature extractor (if not shared).
func applyActorCriticOrthoInit(
    featuresExtractor: Module,
    mlpExtractor: Module,
    actionNet: Module,
    valueNet: Module,
    shareFeatureExtractor: Bool = true,
    piFeatureExtractor: Module? = nil,
    vfFeatureExtractor: Module? = nil,
    key: MLXArray? = nil
) throws {
    var key = key
    if shareFeatureExtractor {
        try applyOrthoInit(
            to: featuresExtractor, gain: ActorCriticInitGains.featuresExtractor, key: &key)
    } else {
        if let pi = piFeatureExtractor {
            try applyOrthoInit(to: pi, gain: ActorCriticInitGains.featuresExtractor, key: &key)
        }
        if let vf = vfFeatureExtractor {
            try applyOrthoInit(to: vf, gain: ActorCriticInitGains.featuresExtractor, key: &key)
        }
    }

    try applyOrthoInit(to: mlpExtractor, gain: ActorCriticInitGains.mlpExtractor, key: &key)
    try applyOrthoInit(to: actionNet, gain: ActorCriticInitGains.actionNet, key: &key)
    try applyOrthoInit(to: valueNet, gain: ActorCriticInitGains.valueNet, key: &key)
}

/// Recursively applies orthogonal initialization to a module and its children.
private func applyOrthoInit(to module: Module, gain: Float, key: inout MLXArray?) throws {
    let moduleKey: MLXArray?
    if let currentKey = key {
        let (next, updatedKey) = MLX.split(key: currentKey, stream: .cpu)
        moduleKey = next
        key = updatedKey
    } else {
        moduleKey = nil
    }
    try initWeightsOrthogonal(module, gain: gain, key: moduleKey)

    let children = module.children()
    for name in children.keys.sorted() {
        guard let item = children[name] else { continue }
        try applyOrthoInit(item: item, gain: gain, key: &key)
    }
}

private func applyOrthoInit(
    item: NestedItem<String, Module>,
    gain: Float,
    key: inout MLXArray?
) throws {
    switch item {
    case .none:
        return
    case .value(let module):
        try applyOrthoInit(to: module, gain: gain, key: &key)
    case .array(let items):
        for i in items {
            try applyOrthoInit(item: i, gain: gain, key: &key)
        }
    case .dictionary(let dict):
        for name in dict.keys.sorted() {
            guard let item = dict[name] else { continue }
            try applyOrthoInit(item: item, gain: gain, key: &key)
        }
    }
}
