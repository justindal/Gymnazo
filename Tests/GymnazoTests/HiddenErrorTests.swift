import Foundation
import MLX
import Testing

@testable import Gymnazo

private struct EvaluationFailure: Error, Equatable {}

private struct FailingEnvironment: Env {
    let observationSpace: any Space = Box(low: -1, high: 1, shape: [4])
    let actionSpace: any Space = Discrete(n: 2)
    var spec: EnvSpec?
    var renderMode: RenderMode?

    mutating func reset(seed _: UInt64?, options _: EnvOptions?) throws -> Reset {
        throw EvaluationFailure()
    }

    mutating func step(_: MLXArray) throws -> Step { throw EvaluationFailure() }
}

private final class ErrorStore: @unchecked Sendable {
    private let lock = NSLock()
    private var value: [any Error] = []

    var count: Int { lock.withLock { value.count } }
    func record(_ error: any Error) { lock.withLock { value.append(error) } }
}

@Suite("Hidden errors", .serialized)
struct HiddenErrorTests {
    private func temporaryFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder
    }

    // MARK: Evaluation

    @Test
    func learnThrowsWhenAnEvaluationFails() async throws {
        let dqn = try DQN(
            env: SeededDiscreteTrainingEnvironment(),
            policyConfig: DQNPolicyConfig(netArch: [8]),
            config: DQNConfig(bufferSize: 64, learningStarts: 100, batchSize: 4), seed: 1)
        let evaluation = EvalCallback(
            evalEnv: FailingEnvironment(),
            config: EvalCallbackConfig(evalFreq: 5, nEvalEpisodes: 1, verbose: 0))
        await #expect(throws: EvaluationFailure()) {
            try await dqn.learn(totalTimesteps: 20, callbacks: [evaluation])
        }
        #expect(await dqn.numTimesteps == 5)
    }

    @Test
    func typedLearnThrowsWhenAnEvaluationFails() async throws {
        let ppo = try PPO(
            env: SeededDiscreteTrainingEnvironment(),
            config: PPOConfig(nSteps: 8, batchSize: 4, nEpochs: 1), seed: 1)
        let evaluation = EvalCallback(
            evalEnv: FailingEnvironment(),
            config: EvalCallbackConfig(evalFreq: 5, nEvalEpisodes: 1, verbose: 0))
        await #expect(throws: EvaluationFailure()) {
            try await ppo.learn(totalTimesteps: 16, callbacks: [evaluation])
        }
    }

    // MARK: Logger

    @Test
    func loggerReportsEachUnwritableFileOnce() throws {
        let folder = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let missing = folder.appending(path: "missing")
        let errors = ErrorStore()
        let logger = StandardLogger(
            outputs: [
                .csv(missing.appending(path: "log.csv")), .json(missing.appending(path: "log.json")),
            ],
            onError: { errors.record($0) })
        for step in 1...3 {
            logger.record("loss", value: 1)
            logger.dump(step: step)
        }
        #expect(errors.count == 2)
        #expect(logger.getHistory("loss").count == 3)
    }

    @Test
    func loggerWritesNonFiniteNumbersToJSON() throws {
        let folder = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appending(path: "log.json")
        let errors = ErrorStore()
        let logger = StandardLogger(outputs: [.json(url)], onError: { errors.record($0) })
        for value in [Double.nan, .infinity, -.infinity, 0.5] {
            logger.record("loss", value: value)
            logger.dump(step: 1)
        }
        let values = try String(contentsOf: url, encoding: .utf8).split(separator: "\n").map {
            try #require(
                JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any])["loss"]
        }
        #expect(errors.count == 0)
        #expect(values.prefix(3).map { $0 as? String } == ["nan", "inf", "-inf"])
        #expect(values.last.flatMap { $0 as? Double } == 0.5)
    }

    // MARK: Observations

    @Test
    func imagePoliciesReadFloatPixelsAsBytes() throws {
        let space = Box(low: 0, high: 255, shape: [2, 2, 1], dtype: .uint8)
        let pixels: [Float] = [0, 64, 128, 255]
        let single = try policyInput(MLXArray(pixels), for: space)
        let batch = try policyInput([TensorValue(pixels, shape: [2, 2, 1])], for: space)
        for input in [single, batch] {
            #expect(input.dtype == .uint8)
            #expect(input.reshaped([-1]).asArray(UInt8.self) == [0, 64, 128, 255])
        }
        #expect(batch.shape == [1, 2, 2, 1])
    }

    @Test
    func multiDiscreteStartsSurviveFlattening() throws {
        let space = MultiDiscrete([2, 3], start: [1, -2])
        let sample = MLXArray([2, 0] as [Int32])
        let flat = try #require(try flatten(space: space, sample: sample) as? MLXArray)
        #expect(flat.asArray(Float.self) == [0, 1, 0, 0, 1])
        let restored = try #require(try unflatten(space: space, flattened: flat) as? MLXArray)
        #expect(restored.shape == [2])
        #expect(restored.asArray(Int32.self) == [2, 0])
    }

    @Test
    func descriptorsKeepMultiDiscreteStarts() throws {
        let descriptor = try SpaceDescriptor.from(space: MultiDiscrete([2, 3], start: [1, -2]))
        let decoded = try JSONDecoder().decode(
            SpaceDescriptor.self, from: JSONEncoder().encode(descriptor))
        let space = try #require(try decoded.makeSpace() as? MultiDiscrete)
        #expect(space.start.asArray(Int32.self) == [1, -2])

        let plain = try SpaceDescriptor.from(space: MultiDiscrete([2, 3]))
        #expect(plain.starts == nil)
        let restored = try #require(try plain.makeSpace() as? MultiDiscrete)
        #expect(restored.start.asArray(Int32.self) == [0, 0])
    }
}
