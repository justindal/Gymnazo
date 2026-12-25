import Foundation

/// Identifies the type of algorithm stored in a checkpoint.
public enum AlgorithmKind: String, Codable, Sendable {
    case sac
    case td3
    case dqn
    case ppo
    case qLearning
    case sarsa
}

/// Metadata stored alongside model weights in a checkpoint directory.
public struct AlgorithmCheckpoint: Codable, Sendable {
    /// The checkpoint format version.
    public let version: String
    /// The algorithm that wrote the checkpoint.
    public let algorithmKind: AlgorithmKind
    /// Timesteps taken when the checkpoint was written.
    public let numTimesteps: Int
    /// The training run's total timesteps.
    public let totalTimesteps: Int
    /// The remaining training progress, from 1 to 0.
    public let currentProgressRemaining: Double

    /// The learning rate schedule, if it can be serialized.
    public let learningRateSchedule: LearningRateScheduleData?

    /// SAC and TD3 replay settings.
    public let offPolicyConfig: OffPolicyConfig?
    /// DQN hyperparameters.
    public let dqnConfig: DQNConfig?
    /// DQN network settings.
    public let dqnPolicyConfig: DQNPolicyConfig?
    /// DQN optimizer settings.
    public let dqnOptimizerConfig: DQNOptimizerConfig?
    /// DQN's observation space.
    public let dqnObservationSpace: SpaceDescriptor?
    /// DQN's action space.
    public let dqnActionSpace: SpaceDescriptor?
    /// TD3 network settings.
    public let td3PolicyConfig: TD3PolicyConfig?
    /// TD3 hyperparameters.
    public let td3AlgorithmConfig: TD3AlgorithmConfig?
    /// TD3's observation space.
    public let td3ObservationSpace: SpaceDescriptor?
    /// TD3's action space.
    public let td3ActionSpace: SpaceDescriptor?
    /// PPO hyperparameters.
    public let ppoConfig: PPOConfig?
    /// PPO network settings.
    public let ppoPolicyConfig: PPOPolicyConfig?
    /// PPO's observation space.
    public let ppoObservationSpace: SpaceDescriptor?
    /// PPO's action space.
    public let ppoActionSpace: SpaceDescriptor?
    /// Tabular agent settings.
    public let tabularConfig: TabularConfig?

    /// The exploration rate when the checkpoint was written.
    public let explorationRate: Double?
    /// Gradient steps taken when the checkpoint was written.
    public let numGradientSteps: Int?

    /// SAC's target entropy.
    public let targetEntropy: Float?
    /// SAC's entropy coefficient setting.
    public let entCoefConfig: EntropyCoef?
    /// SAC network settings.
    public let sacNetworksConfig: SACNetworksConfig?
    /// SAC optimizer settings.
    public let sacOptimizerConfig: SACOptimizerConfig?
    /// SAC's observation space.
    public let sacObservationSpace: SpaceDescriptor?
    /// SAC's action space.
    public let sacActionSpace: SpaceDescriptor?

    /// The tabular agent's number of states.
    public let nStates: Int?
    /// The number of discrete actions.
    public let nActions: Int?
    /// The tabular agent's state strides.
    public let stateStrides: [Int]?
    /// The PRNG seed, if one was set.
    public let seed: UInt64?

    /// Creates checkpoint metadata. Fields for other algorithms stay `nil`.
    public init(
        version: String = "1.0",
        algorithmKind: AlgorithmKind,
        numTimesteps: Int,
        totalTimesteps: Int,
        currentProgressRemaining: Double,
        learningRateSchedule: LearningRateScheduleData?,
        offPolicyConfig: OffPolicyConfig? = nil,
        dqnConfig: DQNConfig? = nil,
        dqnPolicyConfig: DQNPolicyConfig? = nil,
        dqnOptimizerConfig: DQNOptimizerConfig? = nil,
        dqnObservationSpace: SpaceDescriptor? = nil,
        dqnActionSpace: SpaceDescriptor? = nil,
        td3PolicyConfig: TD3PolicyConfig? = nil,
        td3AlgorithmConfig: TD3AlgorithmConfig? = nil,
        td3ObservationSpace: SpaceDescriptor? = nil,
        td3ActionSpace: SpaceDescriptor? = nil,
        ppoConfig: PPOConfig? = nil,
        ppoPolicyConfig: PPOPolicyConfig? = nil,
        ppoObservationSpace: SpaceDescriptor? = nil,
        ppoActionSpace: SpaceDescriptor? = nil,
        tabularConfig: TabularConfig? = nil,
        explorationRate: Double? = nil,
        numGradientSteps: Int? = nil,
        targetEntropy: Float? = nil,
        entCoefConfig: EntropyCoef? = nil,
        sacNetworksConfig: SACNetworksConfig? = nil,
        sacOptimizerConfig: SACOptimizerConfig? = nil,
        sacObservationSpace: SpaceDescriptor? = nil,
        sacActionSpace: SpaceDescriptor? = nil,
        nStates: Int? = nil,
        nActions: Int? = nil,
        stateStrides: [Int]? = nil,
        seed: UInt64? = nil
    ) {
        self.version = version
        self.algorithmKind = algorithmKind
        self.numTimesteps = numTimesteps
        self.totalTimesteps = totalTimesteps
        self.currentProgressRemaining = currentProgressRemaining
        self.learningRateSchedule = learningRateSchedule
        self.offPolicyConfig = offPolicyConfig
        self.dqnConfig = dqnConfig
        self.dqnPolicyConfig = dqnPolicyConfig
        self.dqnOptimizerConfig = dqnOptimizerConfig
        self.dqnObservationSpace = dqnObservationSpace
        self.dqnActionSpace = dqnActionSpace
        self.td3PolicyConfig = td3PolicyConfig
        self.td3AlgorithmConfig = td3AlgorithmConfig
        self.td3ObservationSpace = td3ObservationSpace
        self.td3ActionSpace = td3ActionSpace
        self.ppoConfig = ppoConfig
        self.ppoPolicyConfig = ppoPolicyConfig
        self.ppoObservationSpace = ppoObservationSpace
        self.ppoActionSpace = ppoActionSpace
        self.tabularConfig = tabularConfig
        self.explorationRate = explorationRate
        self.numGradientSteps = numGradientSteps
        self.targetEntropy = targetEntropy
        self.entCoefConfig = entCoefConfig
        self.sacNetworksConfig = sacNetworksConfig
        self.sacOptimizerConfig = sacOptimizerConfig
        self.sacObservationSpace = sacObservationSpace
        self.sacActionSpace = sacActionSpace
        self.nStates = nStates
        self.nActions = nActions
        self.stateStrides = stateStrides
        self.seed = seed
    }

    static let metadataFilename = "metadata.json"

    /// Writes the metadata as `metadata.json` in `directory`.
    public func write(to directory: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        // The bounds of a space can be infinite.
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        let data = try encoder.encode(self)
        try data.write(to: directory.appendingPathComponent(Self.metadataFilename))
    }

    /// Reads the `metadata.json` in `directory`.
    public static func read(from directory: URL) throws -> AlgorithmCheckpoint {
        let data = try Data(contentsOf: directory.appendingPathComponent(metadataFilename))
        let decoder = JSONDecoder()
        decoder.nonConformingFloatDecodingStrategy = .convertFromString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return try decoder.decode(AlgorithmCheckpoint.self, from: data)
    }
}
