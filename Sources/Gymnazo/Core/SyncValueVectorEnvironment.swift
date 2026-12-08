/// Batched reset output for a typed vector environment.
public struct ValueVectorReset<Observation: Sendable>: Sendable {
    /// The observations, in slot order.
    public let observations: [Observation]
    /// Typed metadata, in slot order.
    public let infos: [ValueInfo]

    /// Creates a batched reset result in environment order.
    ///
    /// - Parameters:
    ///   - observations: Initial observations in slot order.
    ///   - infos: Reset metadata in slot order.
    public init(observations: [Observation], infos: [ValueInfo]) {
        self.observations = observations
        self.infos = infos
    }
}

/// Batched step output with separate terminal and reset metadata.
public struct ValueVectorStep<Observation: Sendable>: Sendable {
    /// The observations, in slot order.
    public let observations: [Observation]
    /// The rewards, in slot order.
    public let rewards: [Double]
    /// Whether each slot's episode reached a terminal state.
    public let terminations: [Bool]
    /// Whether each slot's episode was truncated.
    public let truncations: [Bool]
    /// Typed metadata, in slot order.
    public let infos: [ValueInfo]
    /// The last observation of each slot whose episode ended, or `nil`.
    public let finalObservations: [Observation?]
    /// The last info of each slot whose episode ended, or `nil`.
    public let finalInfos: [ValueInfo?]
    /// The reset info of each slot that was reset automatically, or `nil`.
    public let resetInfos: [ValueInfo?]

    /// Creates a batched step result in environment order.
    ///
    /// - Parameters:
    ///   - observations: Current observations in slot order.
    ///   - rewards: Rewards in slot order.
    ///   - terminations: True for terminated slots.
    ///   - truncations: True for truncated slots.
    ///   - infos: Step metadata in slot order.
    ///   - finalObservations: Terminal observations when a slot finished.
    ///   - finalInfos: Metadata associated with terminal observations.
    ///   - resetInfos: Metadata from same-step or next-step autoresets.
    public init(
        observations: [Observation],
        rewards: [Double],
        terminations: [Bool],
        truncations: [Bool],
        infos: [ValueInfo],
        finalObservations: [Observation?],
        finalInfos: [ValueInfo?],
        resetInfos: [ValueInfo?]
    ) {
        self.observations = observations
        self.rewards = rewards
        self.terminations = terminations
        self.truncations = truncations
        self.infos = infos
        self.finalObservations = finalObservations
        self.finalInfos = finalInfos
        self.resetInfos = resetInfos
    }
}

/// Runs typed value environments sequentially with autoreset support.
public struct SyncValueVectorEnvironment<Environment: ValueEnvironment> {
    /// The number of sub-environments.
    public let numEnvs: Int
    /// When finished sub-environments are reset.
    public let autoresetMode: AutoresetMode
    /// Whether the vector has been closed.
    public private(set) var isClosed = false

    private var environments: [Environment]
    private var needsReset: [Bool]
    private var hasReset = false
    private var isInvalid = false

    /// Creates a non-empty synchronous typed vector.
    ///
    /// - Parameters:
    ///   - environments: Environment instances in stable slot order.
    ///   - autoresetMode: How completed slots are reset.
    /// - Throws: If environments is empty.
    public init(
        environments: [Environment],
        autoresetMode: AutoresetMode = .nextStep
    ) throws {
        guard !environments.isEmpty else {
            throw GymnazoError.invalidNumEnvs(environments.count)
        }
        self.numEnvs = environments.count
        self.environments = environments
        self.autoresetMode = autoresetMode
        self.needsReset = Array(repeating: true, count: environments.count)
    }

    /// Resets all slots using deterministic slot-derived seeds.
    ///
    /// - Parameters:
    ///   - seed: Optional base seed; each slot receives a derived seed.
    ///   - options: Reset options passed to every slot.
    /// - Returns: Batched observations and reset metadata.
    /// - Throws: If a slot reset fails or the vector is closed.
    public mutating func reset(
        seed: UInt64? = nil,
        options: ValueResetOptions? = nil
    ) throws -> ValueVectorReset<Environment.Observation> {
        try ensureOpen()

        do {
            var observations: [Environment.Observation] = []
            var infos: [ValueInfo] = []
            observations.reserveCapacity(numEnvs)
            infos.reserveCapacity(numEnvs)

            for index in environments.indices {
                let environmentSeed = try derivedSeed(for: index, base: seed)
                let result = try environments[index].resetValue(
                    seed: environmentSeed, options: options)
                observations.append(result.observation)
                infos.append(result.info)
                needsReset[index] = false
            }

            isInvalid = false
            hasReset = true
            return ValueVectorReset(observations: observations, infos: infos)
        } catch {
            isInvalid = true
            throw error
        }
    }

    /// Steps all slots with one action per environment.
    ///
    /// - Parameter actions: One action for each environment slot.
    /// - Returns: Batched observations, rewards, terminal flags, and metadata.
    /// - Throws: If reset is required, action count is wrong, or a slot fails.
    public mutating func step(_ actions: [Environment.Action]) throws -> ValueVectorStep<
        Environment.Observation
    > {
        try ensureOpen()
        guard hasReset else {
            throw GymnazoError.stepBeforeReset
        }
        guard !isInvalid else {
            throw GymnazoError.invalidState(
                "Reset every vector environment after a failed vector operation.")
        }
        guard actions.count == numEnvs else {
            throw GymnazoError.vectorEnvActionCountMismatch(
                expected: numEnvs, actual: actions.count)
        }

        do {
            var observations: [Environment.Observation] = []
            var rewards: [Double] = []
            var terminations: [Bool] = []
            var truncations: [Bool] = []
            var infos: [ValueInfo] = []
            var finalObservations: [Environment.Observation?] = []
            var finalInfos: [ValueInfo?] = []
            var resetInfos: [ValueInfo?] = []

            observations.reserveCapacity(numEnvs)
            rewards.reserveCapacity(numEnvs)
            terminations.reserveCapacity(numEnvs)
            truncations.reserveCapacity(numEnvs)
            infos.reserveCapacity(numEnvs)
            finalObservations.reserveCapacity(numEnvs)
            finalInfos.reserveCapacity(numEnvs)
            resetInfos.reserveCapacity(numEnvs)

            for index in environments.indices {
                if needsReset[index] {
                    guard autoresetMode == .nextStep else {
                        throw GymnazoError.vectorEnvNeedsReset(index: index)
                    }
                    let reset = try environments[index].resetValue(seed: nil, options: nil)
                    needsReset[index] = false
                    observations.append(reset.observation)
                    rewards.append(0)
                    terminations.append(false)
                    truncations.append(false)
                    infos.append(reset.info)
                    finalObservations.append(nil)
                    finalInfos.append(nil)
                    resetInfos.append(reset.info)
                    continue
                }

                let result = try environments[index].stepValue(actions[index])
                let finished = result.terminated || result.truncated

                rewards.append(result.reward)
                terminations.append(result.terminated)
                truncations.append(result.truncated)
                infos.append(result.info)

                guard finished else {
                    observations.append(result.observation)
                    finalObservations.append(nil)
                    finalInfos.append(nil)
                    resetInfos.append(nil)
                    continue
                }

                finalObservations.append(result.observation)
                finalInfos.append(result.info)

                switch autoresetMode {
                case .sameStep:
                    let reset = try environments[index].resetValue(seed: nil, options: nil)
                    observations.append(reset.observation)
                    resetInfos.append(reset.info)
                case .nextStep:
                    needsReset[index] = true
                    observations.append(result.observation)
                    resetInfos.append(nil)
                case .disabled:
                    needsReset[index] = true
                    observations.append(result.observation)
                    resetInfos.append(nil)
                }
            }

            return ValueVectorStep(
                observations: observations,
                rewards: rewards,
                terminations: terminations,
                truncations: truncations,
                infos: infos,
                finalObservations: finalObservations,
                finalInfos: finalInfos,
                resetInfos: resetInfos
            )
        } catch {
            isInvalid = true
            throw error
        }
    }

    /// Closes every slot and prevents further operations.
    public mutating func close() {
        guard !isClosed else { return }
        for index in environments.indices {
            environments[index].close()
        }
        isClosed = true
    }

    private func derivedSeed(for index: Int, base: UInt64?) throws -> UInt64? {
        guard let base else { return nil }
        let result = base.addingReportingOverflow(UInt64(index))
        guard !result.overflow else {
            throw GymnazoError.invalidConfiguration("Vector environment seed overflowed UInt64.")
        }
        return result.partialValue
    }

    private func ensureOpen() throws {
        guard !isClosed else {
            throw GymnazoError.vectorEnvClosed
        }
    }
}
