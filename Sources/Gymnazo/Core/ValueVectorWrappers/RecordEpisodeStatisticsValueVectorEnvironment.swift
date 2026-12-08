import Foundation

/// Records per-slot episode returns, lengths, and durations.
///
/// When a slot finishes, an `episode` dictionary with `r` (return), `l`
/// (length), and `t` (seconds) is written into that slot's `infos` entry and
/// its `finalInfos` entry. Under ``AutoresetMode/nextStep`` the following
/// autoreset entry, which carries a zero reward, starts the next episode and is
/// not counted.
public actor RecordEpisodeStatisticsValueVectorEnvironment: ValueVectorEnvironment {
    /// The number of sub-environments.
    public nonisolated let numEnvs: Int
    /// The type-erased observation space.
    public nonisolated let observationSpace: AnyValueSpace
    /// The type-erased action space.
    public nonisolated let actionSpace: AnyValueSpace
    /// When finished sub-environments are reset.
    public nonisolated let autoresetMode: AutoresetMode
    /// How many recent episodes the queues keep.
    public nonisolated let bufferLength: Int
    /// The info key that receives the statistics.
    public nonisolated let statsKey: String

    /// Completed episodes since creation.
    public private(set) var episodeCount = 0
    /// Durations of the most recent episodes, oldest first.
    public private(set) var timeQueue: [Double] = []
    /// Returns of the most recent episodes, oldest first.
    public private(set) var returnQueue: [Double] = []
    /// Lengths of the most recent episodes, oldest first.
    public private(set) var lengthQueue: [Int] = []

    private let base: any ValueVectorEnvironment
    private var episodeReturns: [Double]
    private var episodeLengths: [Int]
    private var episodeStartTimes: [TimeInterval]
    private var gate = ValueVectorWrapperGate()

    /// Wraps a vector with episode statistics.
    ///
    /// - Parameters:
    ///   - base: The vector to wrap.
    ///   - bufferLength: Maximum number of completed episodes retained in each queue.
    ///   - statsKey: Info key used for the statistics dictionary.
    /// - Throws: If bufferLength is not positive.
    public init(
        _ base: any ValueVectorEnvironment,
        bufferLength: Int = 100,
        statsKey: String = EnvInfoKey.episode
    ) throws {
        guard bufferLength > 0 else {
            throw GymnazoError.invalidRecordBufferLength(bufferLength)
        }
        self.base = base
        self.numEnvs = base.numEnvs
        self.observationSpace = base.observationSpace
        self.actionSpace = base.actionSpace
        self.autoresetMode = base.autoresetMode
        self.bufferLength = bufferLength
        self.statsKey = statsKey
        self.episodeReturns = Array(repeating: 0, count: base.numEnvs)
        self.episodeLengths = Array(repeating: 0, count: base.numEnvs)
        self.episodeStartTimes = Array(
            repeating: ProcessInfo.processInfo.systemUptime,
            count: base.numEnvs
        )
    }

    /// Resets the wrapped vector and every slot's running statistics.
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
        let now = ProcessInfo.processInfo.systemUptime
        for index in 0..<numEnvs { startEpisode(index, at: now) }
        return result
    }

    /// Steps the wrapped vector and records finished episodes.
    ///
    /// - Parameter actions: One action for each environment slot.
    /// - Returns: The base step result with episode statistics in finished slots.
    /// - Throws: If the base step fails or a finished slot already uses the stats key.
    public func step(_ actions: [SpaceValue]) async throws -> ValueVectorStep<SpaceValue> {
        try gate.begin()
        defer { gate.end() }
        let result = try await base.step(actions)
        let now = ProcessInfo.processInfo.systemUptime
        var infos = result.infos
        var finalInfos = result.finalInfos

        for index in 0..<numEnvs {
            if ValueVectorWrapperSupport.isAutoresetEntry(result, at: index) {
                startEpisode(index, at: now)
                continue
            }
            episodeReturns[index] += result.rewards[index]
            episodeLengths[index] += 1
            guard ValueVectorWrapperSupport.isDone(result, at: index) else { continue }
            guard infos[index][statsKey] == nil, finalInfos[index]?[statsKey] == nil else {
                throw GymnazoError.invalidStatsKey(statsKey)
            }

            let elapsed = Self.rounded(now - episodeStartTimes[index])
            let episode = SpaceValue.dictionary([
                "r": .double(episodeReturns[index]),
                "l": .discrete(episodeLengths[index]),
                "t": .double(elapsed),
            ])
            infos[index][statsKey] = episode
            finalInfos[index]?[statsKey] = episode
            append(elapsed, to: &timeQueue)
            append(episodeReturns[index], to: &returnQueue)
            append(episodeLengths[index], to: &lengthQueue)
            episodeCount += 1
            startEpisode(index, at: now)
        }

        return ValueVectorStep(
            observations: result.observations,
            rewards: result.rewards,
            terminations: result.terminations,
            truncations: result.truncations,
            infos: infos,
            finalObservations: result.finalObservations,
            finalInfos: finalInfos,
            resetInfos: result.resetInfos
        )
    }

    /// Closes the wrapped vector.
    public func close() async throws {
        try gate.begin()
        defer { gate.end() }
        try await base.close()
    }

    private func startEpisode(_ index: Int, at time: TimeInterval) {
        episodeReturns[index] = 0
        episodeLengths[index] = 0
        episodeStartTimes[index] = time
    }

    private func append<T>(_ value: T, to queue: inout [T]) {
        queue.append(value)
        if queue.count > bufferLength {
            queue.removeFirst(queue.count - bufferLength)
        }
    }

    private static func rounded(_ value: Double) -> Double {
        (value * 1_000_000).rounded() / 1_000_000
    }
}
