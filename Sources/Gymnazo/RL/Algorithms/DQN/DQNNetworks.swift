import MLX
import MLXNN

/// Container for DQN networks (Q-network and target network).
public struct DQNNetworks {
    /// The online Q-network.
    public let qNet: DQNPolicy
    /// The target Q-network.
    public let qNetTarget: DQNPolicy

    /// Creates DQN networks from an existing policy.
    ///
    /// - Parameters:
    ///   - qNet: The Q-network policy.
    ///   - qNetTarget: The target Q-network policy.
    public init(qNet: DQNPolicy, qNetTarget: DQNPolicy) {
        self.qNet = qNet
        self.qNetTarget = qNetTarget
    }

    /// Synchronizes the target network parameters from the Q-network.
    public func syncTargetFromQNet() throws {
        do {
            try qNetTarget.update(parameters: qNet.parameters(), verify: .noUnusedKeys)
        } catch {
            throw GymnazoError.operationFailed(
                "Failed to synchronize DQN target network: \(error)"
            )
        }
        qNetTarget.train(false)
    }

    /// Creates DQN networks from observation space and action count.
    ///
    /// - Parameters:
    ///   - observationSpace: The observation space.
    ///   - nActions: Number of discrete actions.
    ///   - config: Configuration for the Q-network.
    public init(
        observationSpace: any Space,
        nActions: Int,
        config: DQNPolicyConfig = DQNPolicyConfig(),
        initializationSeed: UInt64? = nil
    ) throws {
        self.qNet = try DQNPolicy(
            observationSpace: observationSpace,
            nActions: nActions,
            config: config,
            initializationKey: initializationSeed.map(MLX.key)
        )

        self.qNetTarget = try DQNPolicy(
            observationSpace: observationSpace,
            nActions: nActions,
            config: config
        )

        try syncTargetFromQNet()
    }

    /// Creates DQN networks from observation space and Discrete action space.
    ///
    /// - Parameters:
    ///   - observationSpace: The observation space.
    ///   - actionSpace: The discrete action space.
    ///   - config: Configuration for the Q-network.
    public init(
        observationSpace: any Space,
        actionSpace: Discrete,
        config: DQNPolicyConfig = DQNPolicyConfig(),
        initializationSeed: UInt64? = nil
    ) throws {
        try self.init(
            observationSpace: observationSpace,
            nActions: actionSpace.n,
            config: config,
            initializationSeed: initializationSeed
        )
    }

    /// Creates DQN networks from an existing Q-network.
    ///
    /// - Parameter qNet: The Q-network to use and create a target from.
    public init(qNet: DQNPolicy) throws {
        self.qNet = qNet

        self.qNetTarget = try DQNPolicy(
            observationSpace: qNet.observationSpace,
            nActions: qNet.nActions,
            netArch: qNet.netArch,
            featuresExtractor: nil,
            normalizeImages: qNet.normalizeImages
        )

        try syncTargetFromQNet()
    }
}
