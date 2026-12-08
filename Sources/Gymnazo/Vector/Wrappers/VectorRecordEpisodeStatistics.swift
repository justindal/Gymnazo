import Foundation
import MLX

extension VectorWrappers {
    /// Tracks each sub-environment's episode return, length, and elapsed time.
    ///
    /// When a slot's episode terminates or truncates, its info gains an `"episode"` entry
    /// (`statsKey`) holding `"r"` (return), `"l"` (length), and `"t"` (seconds), and the values are
    /// appended to ``returnQueue``, ``lengthQueue``, and ``timeQueue``, which keep the last
    /// `bufferLength` episodes across all slots.
    ///
    /// Under ``AutoresetMode/nextStep`` the step after an episode end only resets that slot, so it
    /// isn't counted toward the next episode. Under ``AutoresetMode/sameStep`` the next episode
    /// starts counting on the following step.
    ///
    /// Mirrors Gymnasium's vector `RecordEpisodeStatistics`, except that statistics are written
    /// into the per-slot infos rather than a batched `info["episode"]` dictionary.
    @MainActor
    public final class RecordEpisodeStatistics: VectorWrapper {
        public let env: any VectorEnv

        /// How many recent episodes the queues keep.
        public let bufferLength: Int
        /// The info key that receives the statistics.
        public let statsKey: String

        /// The number of completed episodes across all slots.
        public private(set) var episodeCount: Int = 0
        /// Durations in seconds of the most recent episodes.
        public private(set) var timeQueue: [Double] = []
        /// Returns of the most recent episodes.
        public private(set) var returnQueue: [Double] = []
        /// Lengths of the most recent episodes.
        public private(set) var lengthQueue: [Int] = []

        /// The running return of each slot's current episode.
        public private(set) var episodeReturns: [Double]
        /// The running length of each slot's current episode.
        public private(set) var episodeLengths: [Int]

        private var episodeStartTimes: [TimeInterval]
        private var previousDones: [Bool]

        /// Wraps `env` to record episode statistics.
        ///
        /// - Throws: ``GymnazoError/invalidRecordBufferLength(_:)`` when `bufferLength` is not positive.
        public init(
            env: any VectorEnv,
            bufferLength: Int = 100,
            statsKey: String = EnvInfoKey.episode
        ) throws {
            guard bufferLength > 0 else {
                throw GymnazoError.invalidRecordBufferLength(bufferLength)
            }
            self.env = env
            self.bufferLength = bufferLength
            self.statsKey = statsKey
            let count = env.numEnvs
            self.episodeReturns = Array(repeating: 0, count: count)
            self.episodeLengths = Array(repeating: 0, count: count)
            self.episodeStartTimes = Array(repeating: Self.now(), count: count)
            self.previousDones = Array(repeating: false, count: count)
        }

        public func reset(seed: UInt64?, options: EnvOptions?) throws -> VectorResetResult {
            let result = try env.reset(seed: seed, options: options)
            let now = Self.now()
            episodeReturns = Array(repeating: 0, count: numEnvs)
            episodeLengths = Array(repeating: 0, count: numEnvs)
            episodeStartTimes = Array(repeating: now, count: numEnvs)
            previousDones = Array(repeating: false, count: numEnvs)
            return result
        }

        public func step(_ actions: [MLXArray]) throws -> VectorStepResult {
            let result = try env.step(actions)
            let rewards = result.rewards.asType(.float32).asArray(Float.self)
            let dones = vectorDones(result)
            let now = Self.now()
            let skipsResetStep = autoresetMode == .nextStep

            var infos = result.infos
            for index in rewards.indices {
                if skipsResetStep && previousDones[index] {
                    episodeReturns[index] = 0
                    episodeLengths[index] = 0
                    episodeStartTimes[index] = now
                    continue
                }

                episodeReturns[index] += Double(rewards[index])
                episodeLengths[index] += 1

                guard dones[index] else { continue }
                if infos[index][statsKey] != nil {
                    throw GymnazoError.invalidStatsKey(statsKey)
                }
                let elapsed = Self.roundTime(now - episodeStartTimes[index])
                infos[index][statsKey] = .object([
                    "r": .double(episodeReturns[index]),
                    "l": .int(episodeLengths[index]),
                    "t": .double(elapsed),
                ])
                append(elapsed, to: &timeQueue)
                append(episodeReturns[index], to: &returnQueue)
                append(episodeLengths[index], to: &lengthQueue)
                episodeCount += 1

                if !skipsResetStep {
                    episodeReturns[index] = 0
                    episodeLengths[index] = 0
                    episodeStartTimes[index] = now
                }
            }
            previousDones = dones

            return VectorStepResult(
                observations: result.observations,
                rewards: result.rewards,
                terminations: result.terminations,
                truncations: result.truncations,
                infos: infos
            )
        }

        private func append<T>(_ value: T, to queue: inout [T]) {
            queue.append(value)
            if queue.count > bufferLength {
                queue.removeFirst(queue.count - bufferLength)
            }
        }

        private static func now() -> TimeInterval {
            ProcessInfo.processInfo.systemUptime
        }

        private static func roundTime(_ value: Double) -> Double {
            let precision = 1_000_000.0
            return (value * precision).rounded() / precision
        }
    }
}
