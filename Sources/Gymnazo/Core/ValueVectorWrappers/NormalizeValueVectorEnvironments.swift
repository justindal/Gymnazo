/// Normalizes box observations with per-element running statistics.
///
/// Each element is updated with Welford's algorithm (``RunningMeanStd``) from
/// every observation returned by reset and step, then mapped to
/// `(x - mean) / sqrt(variance + epsilon)`. Terminal observations are
/// normalized with the same statistics but never update them.
public actor NormalizeObservationValueVectorEnvironment: ValueVectorEnvironment {
    /// The number of sub-environments.
    public nonisolated let numEnvs: Int
    /// The type-erased observation space.
    public nonisolated let observationSpace: AnyValueSpace
    /// The type-erased action space.
    public nonisolated let actionSpace: AnyValueSpace
    /// When finished sub-environments are reset.
    public nonisolated let autoresetMode: AutoresetMode
    /// Added to the variance to avoid division by zero.
    public nonisolated let epsilon: Double

    /// Whether reset and step observations update the running statistics.
    public private(set) var updateRunningMean: Bool

    private let base: any ValueVectorEnvironment
    private let source: BoxValueSpace
    private let runningStatistics: [RunningMeanStd<Double>]
    private var gate = ValueVectorWrapperGate()

    /// Wraps a vector whose observations are a box.
    ///
    /// - Parameters:
    ///   - base: The vector to wrap.
    ///   - epsilon: Stability term added to the variance.
    ///   - updateRunningMean: Whether observations update the running statistics.
    /// - Throws: If the observation space is not a box or epsilon is negative.
    public init(
        _ base: any ValueVectorEnvironment,
        epsilon: Double = 1e-8,
        updateRunningMean: Bool = true
    ) throws {
        let source = try ValueVectorWrapperSupport.box(
            base.observationSpace, operation: "normalize observations"
        )
        guard epsilon >= 0, epsilon.isFinite else {
            throw GymnazoError.invalidConfiguration("Normalization epsilon must be non-negative.")
        }
        self.base = base
        self.source = source
        self.numEnvs = base.numEnvs
        self.observationSpace = AnyValueSpace(
            try ValueVectorWrapperSupport.unboundedBox(shape: source.shape)
        )
        self.actionSpace = base.actionSpace
        self.autoresetMode = base.autoresetMode
        self.epsilon = epsilon
        self.updateRunningMean = updateRunningMean
        self.runningStatistics = (0..<source.low.count).map { _ in RunningMeanStd<Double>() }
    }

    /// Per-element running means.
    public var mean: [Double] { runningStatistics.map(\.mean) }
    /// Per-element unbiased running variances.
    public var variance: [Double] { runningStatistics.map(\.variance) }
    /// Number of observations folded into the statistics.
    public var count: Double { runningStatistics.first?.count ?? 0 }

    /// A snapshot of the running statistics, with elements in row-major order.
    public var statistics: NormalizationStatistics {
        NormalizationStatistics(
            mean: runningStatistics.map(\.mean),
            varSum: runningStatistics.map(\.varSum),
            count: count
        )
    }

    /// Replaces the running statistics.
    ///
    /// - Parameter statistics: A snapshot with one element for each observation element.
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` if the element count differs.
    public func setStatistics(_ statistics: NormalizationStatistics) throws {
        try statistics.validate(elementCount: runningStatistics.count)
        for (index, element) in runningStatistics.enumerated() {
            element.restore(
                mean: statistics.mean[index],
                varSum: statistics.varSum[index],
                count: statistics.count
            )
        }
    }

    /// Enables or freezes running-statistics updates.
    ///
    /// - Parameter value: Whether observations update the running statistics.
    public func setUpdateRunningMean(_ value: Bool) {
        updateRunningMean = value
    }

    /// Resets the wrapped vector and normalizes its observations.
    ///
    /// - Parameters:
    ///   - seed: Optional base seed.
    ///   - options: Reset options passed to the base vector.
    /// - Returns: The normalized reset result.
    /// - Throws: If the base reset fails or an observation is not a box tensor.
    public func reset(
        seed: UInt64? = nil,
        options: ValueResetOptions? = nil
    ) async throws -> ValueVectorReset<SpaceValue> {
        try gate.begin()
        defer { gate.end() }
        let result = try await base.reset(seed: seed, options: options)
        let tensors = try result.observations.map(tensor)
        update(tensors)
        return ValueVectorReset(
            observations: try tensors.map(normalize),
            infos: result.infos
        )
    }

    /// Steps the wrapped vector and normalizes its observations.
    ///
    /// - Parameter actions: One action for each environment slot.
    /// - Returns: The step result with normalized observations and terminal observations.
    /// - Throws: If the base step fails or an observation is not a box tensor.
    public func step(_ actions: [SpaceValue]) async throws -> ValueVectorStep<SpaceValue> {
        try gate.begin()
        defer { gate.end() }
        let result = try await base.step(actions)
        update(try result.observations.map(tensor))
        return try ValueVectorWrapperSupport.replacingObservations(result) { value in
            try normalize(tensor(value))
        }
    }

    /// Closes the wrapped vector.
    public func close() async throws {
        try gate.begin()
        defer { gate.end() }
        try await base.close()
    }

    private func tensor(_ value: SpaceValue) throws -> TensorValue<Float> {
        try ValueVectorWrapperSupport.tensor(value, in: source, role: "observation")
    }

    private func update(_ tensors: [TensorValue<Float>]) {
        guard updateRunningMean else { return }
        for tensor in tensors {
            for (statistic, element) in zip(runningStatistics, tensor.elements) {
                statistic.update(Double(element))
            }
        }
    }

    private func normalize(_ tensor: TensorValue<Float>) throws -> SpaceValue {
        let elements = zip(runningStatistics, tensor.elements).map { statistic, element in
            Float((Double(element) - statistic.mean) / (statistic.variance + epsilon).squareRoot())
        }
        return .floatTensor(try TensorValue(elements, shape: tensor.shape))
    }
}

/// Scales rewards by the running standard deviation of a discounted return.
///
/// Each slot keeps `G = gamma * G + reward`, which is zeroed when the slot
/// finishes. Every `G` updates a shared ``RunningMeanStd`` and rewards are
/// divided by `sqrt(variance + epsilon)`. Next-step autoreset entries carry no
/// reward and are skipped.
public actor NormalizeRewardValueVectorEnvironment: ValueVectorEnvironment {
    /// The number of sub-environments.
    public nonisolated let numEnvs: Int
    /// The type-erased observation space.
    public nonisolated let observationSpace: AnyValueSpace
    /// The type-erased action space.
    public nonisolated let actionSpace: AnyValueSpace
    /// When finished sub-environments are reset.
    public nonisolated let autoresetMode: AutoresetMode
    /// The discount factor of the tracked return.
    public nonisolated let gamma: Double
    /// Added to the variance to avoid division by zero.
    public nonisolated let epsilon: Double

    /// Whether discounted returns update the running statistics.
    public private(set) var updateRunningMean: Bool
    /// Per-slot discounted returns.
    public private(set) var discountedReturns: [Double]

    private let base: any ValueVectorEnvironment
    private let runningStatistics = RunningMeanStd<Double>()
    private var gate = ValueVectorWrapperGate()

    /// Wraps a vector with reward normalization.
    ///
    /// - Parameters:
    ///   - base: The vector to wrap.
    ///   - gamma: Discount factor for the running return.
    ///   - epsilon: Stability term added to the variance.
    ///   - updateRunningMean: Whether returns update the running statistics.
    /// - Throws: If gamma is outside zero through one or epsilon is negative.
    public init(
        _ base: any ValueVectorEnvironment,
        gamma: Double = 0.99,
        epsilon: Double = 1e-8,
        updateRunningMean: Bool = true
    ) throws {
        guard gamma >= 0, gamma <= 1 else {
            throw GymnazoError.invalidConfiguration("Reward discount must be between zero and one.")
        }
        guard epsilon >= 0, epsilon.isFinite else {
            throw GymnazoError.invalidConfiguration("Normalization epsilon must be non-negative.")
        }
        self.base = base
        self.numEnvs = base.numEnvs
        self.observationSpace = base.observationSpace
        self.actionSpace = base.actionSpace
        self.autoresetMode = base.autoresetMode
        self.gamma = gamma
        self.epsilon = epsilon
        self.updateRunningMean = updateRunningMean
        self.discountedReturns = Array(repeating: 0, count: base.numEnvs)
    }

    /// Running mean of the discounted return.
    public var mean: Double { runningStatistics.mean }
    /// Unbiased running variance of the discounted return.
    public var variance: Double { runningStatistics.variance }

    /// A snapshot of the running statistics.
    public var statistics: NormalizationStatistics { runningStatistics.statistics }

    /// Replaces the running statistics.
    ///
    /// - Parameter statistics: A snapshot with one element.
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` if the element count differs.
    public func setStatistics(_ statistics: NormalizationStatistics) throws {
        try runningStatistics.setStatistics(statistics)
    }

    /// Enables or freezes running-statistics updates.
    ///
    /// - Parameter value: Whether returns update the running statistics.
    public func setUpdateRunningMean(_ value: Bool) {
        updateRunningMean = value
    }

    /// Resets the wrapped vector and every slot's discounted return.
    ///
    /// - Parameters:
    ///   - seed: Optional base seed.
    ///   - options: Reset options passed to the base vector.
    /// - Returns: The base reset result.
    /// - Throws: If the base reset fails.
    public func reset(
        seed: UInt64? = nil,
        options: ValueResetOptions? = nil
    ) async throws -> ValueVectorReset<SpaceValue> {
        try gate.begin()
        defer { gate.end() }
        let result = try await base.reset(seed: seed, options: options)
        discountedReturns = Array(repeating: 0, count: numEnvs)
        return result
    }

    /// Steps the wrapped vector and normalizes its rewards.
    ///
    /// - Parameter actions: One action for each environment slot.
    /// - Returns: The step result with normalized rewards.
    /// - Throws: If the base step fails.
    public func step(_ actions: [SpaceValue]) async throws -> ValueVectorStep<SpaceValue> {
        try gate.begin()
        defer { gate.end() }
        let result = try await base.step(actions)
        for index in 0..<numEnvs
        where !ValueVectorWrapperSupport.isAutoresetEntry(result, at: index) {
            discountedReturns[index] = discountedReturns[index] * gamma + result.rewards[index]
            if updateRunningMean { runningStatistics.update(discountedReturns[index]) }
        }
        let scale = (runningStatistics.variance + epsilon).squareRoot()
        for index in 0..<numEnvs where ValueVectorWrapperSupport.isDone(result, at: index) {
            discountedReturns[index] = 0
        }
        return ValueVectorStep(
            observations: result.observations,
            rewards: result.rewards.map { $0 / scale },
            terminations: result.terminations,
            truncations: result.truncations,
            infos: result.infos,
            finalObservations: result.finalObservations,
            finalInfos: result.finalInfos,
            resetInfos: result.resetInfos
        )
    }

    /// Closes the wrapped vector.
    public func close() async throws {
        try gate.begin()
        defer { gate.end() }
        try await base.close()
    }
}
