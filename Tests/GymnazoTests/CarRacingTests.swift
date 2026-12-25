import CoreGraphics
import MLX
import Testing

@testable import Gymnazo

@Suite("CarRacing environment")
struct CarRacingTests {
    func makeCarRacing(
        renderMode: RenderMode? = nil,
        lapCompletePercent: Float? = nil,
        domainRandomize: Bool? = nil
    ) async throws -> CarRacing {
        var options: EnvOptions = [:]
        if let renderMode {
            options["render_mode"] = renderMode.rawValue
        }
        if let lapCompletePercent {
            options["lap_complete_percent"] = lapCompletePercent
        }
        if let domainRandomize {
            options["domain_randomize"] = domainRandomize
        }
        let env = try await Gymnazo.make("CarRacing", options: options)
        guard let carRacing = env.unwrapped as? CarRacing else {
            throw GymnazoError.invalidEnvironmentType(
                expected: "CarRacing",
                actual: String(describing: type(of: env.unwrapped))
            )
        }
        return carRacing
    }

    func makeCarRacingDiscrete(
        renderMode: RenderMode? = nil,
        lapCompletePercent: Float? = nil,
        domainRandomize: Bool? = nil
    ) async throws -> CarRacingDiscrete {
        var options: EnvOptions = [:]
        if let renderMode {
            options["render_mode"] = renderMode.rawValue
        }
        if let lapCompletePercent {
            options["lap_complete_percent"] = lapCompletePercent
        }
        if let domainRandomize {
            options["domain_randomize"] = domainRandomize
        }
        let env = try await Gymnazo.make(
            "CarRacingDiscrete",
            options: options
        )
        guard let carRacing = env.unwrapped as? CarRacingDiscrete else {
            throw GymnazoError.invalidEnvironmentType(
                expected: "CarRacingDiscrete",
                actual: String(describing: type(of: env.unwrapped))
            )
        }
        return carRacing
    }

    @Test
    func testContinuousInitialization() async throws {
        let env = try await makeCarRacing()

        #expect(env.lapCompletePercent == 0.95)
        #expect(env.domainRandomize == false)
    }

    @Test
    func testContinuousActionSpace() async throws {
        let env = try await makeCarRacing()

        guard let actionSpace = env.actionSpace as? Box else {
            Issue.record("Action space is not Box")
            return
        }

        #expect(actionSpace.shape == [3])

        let low = actionSpace.low.asArray(Float.self)
        let high = actionSpace.high.asArray(Float.self)

        #expect(low[0] == -1.0)
        #expect(low[1] == 0.0)
        #expect(low[2] == 0.0)
        #expect(high[0] == 1.0)
        #expect(high[1] == 1.0)
        #expect(high[2] == 1.0)
    }

    @Test
    func testContinuousObservationSpace() async throws {
        let env = try await makeCarRacing()

        guard let observationSpace = env.observationSpace as? Box else {
            Issue.record("Observation space is not Box")
            return
        }

        #expect(observationSpace.shape == [96, 96, 3])
        #expect(observationSpace.dtype == .uint8)

        let low = observationSpace.low.asArray(Float.self)
        let high = observationSpace.high.asArray(Float.self)

        #expect(low[0] == 0.0)
        #expect(high[0] == 255.0)
    }

    @Test
    func testDiscreteInitialization() async throws {
        let env = try await makeCarRacingDiscrete()

        #expect(env.lapCompletePercent == 0.95)
        #expect(env.domainRandomize == false)
    }

    @Test
    func testDiscreteActionSpace() async throws {
        let env = try await makeCarRacingDiscrete()

        guard let actionSpace = env.actionSpace as? Discrete else {
            Issue.record("Action space is not Discrete")
            return
        }

        #expect(actionSpace.n == 5)
        #expect(actionSpace.start == 0)
        #expect(actionSpace.contains(MLXArray(Int32(0))))
        #expect(actionSpace.contains(MLXArray(Int32(1))))
        #expect(actionSpace.contains(MLXArray(Int32(2))))
        #expect(actionSpace.contains(MLXArray(Int32(3))))
        #expect(actionSpace.contains(MLXArray(Int32(4))))
        #expect(!actionSpace.contains(MLXArray(Int32(5))))
    }

    @Test
    func testDiscreteObservationSpace() async throws {
        let env = try await makeCarRacingDiscrete()

        #expect(env.observationSpace.shape == [96, 96, 3])
        #expect(env.observationSpace.dtype == .uint8)
    }

    @Test
    func testContinuousResetReturnsObservation() async throws {
        var env = try await makeCarRacing()
        let result = try env.reset(seed: 42)
        let obs = result.obs

        #expect(obs.shape == [96, 96, 3])
        #expect(obs.dtype == .uint8)
    }

    @Test
    func testDiscreteResetReturnsObservation() async throws {
        var env = try await makeCarRacingDiscrete()
        let result = try env.reset(seed: 42)
        let obs = result.obs

        #expect(obs.shape == [96, 96, 3])
        #expect(obs.dtype == .uint8)
    }

    @Test
    func testContinuousStepReturnsCorrectShape() async throws {
        var env = try await makeCarRacing()
        _ = try env.reset(seed: 42)

        let action = MLXArray([0.0, 0.5, 0.0] as [Float32])
        let result = try env.step(action)

        #expect(result.obs.shape == [96, 96, 3])
        #expect(result.obs.dtype == .uint8)
        #expect(result.truncated == false)
    }

    @Test
    func testDiscreteStepReturnsCorrectShape() async throws {
        var env = try await makeCarRacingDiscrete()
        _ = try env.reset(seed: 42)

        let result = try env.step(MLXArray(Int32(0)))

        #expect(result.obs.shape == [96, 96, 3])
        #expect(result.obs.dtype == .uint8)
        #expect(result.truncated == false)
    }

    @Test
    func testContinuousRewardIsNegativePerFrame() async throws {
        var env = try await makeCarRacing()
        _ = try env.reset(seed: 42)

        let action = MLXArray([0.0, 0.0, 0.0] as [Float32])
        let first = try env.step(action)
        let result = try env.step(action)

        #expect(first.reward > 0)
        #expect(abs(result.reward + 0.1) < 1e-4)
    }

    @Test
    func testDiscreteRewardIsNegativePerFrame() async throws {
        var env = try await makeCarRacingDiscrete()
        _ = try env.reset(seed: 42)

        let first = try env.step(MLXArray(Int32(0)))
        let result = try env.step(MLXArray(Int32(0)))

        #expect(first.reward > 0)
        #expect(abs(result.reward + 0.1) < 1e-4)
    }

    @Test
    @MainActor
    func testRegistryContainsCarRacing() async throws {
        let specs = await Gymnazo.registry()
        let hasCarRacing = specs.keys.contains("CarRacing")
        let hasCarRacingDiscrete = specs.keys.contains("CarRacingDiscrete")

        #expect(hasCarRacing)
        #expect(hasCarRacingDiscrete)
    }

    @Test
    @MainActor
    func testMakeCarRacing() async throws {
        let env = try await Gymnazo.make("CarRacing")

        #expect(env.spec != nil)
        #expect(env.spec?.id == "CarRacing")
        #expect(env.spec?.maxEpisodeSteps == 1000)
        #expect(env.spec?.rewardThreshold == 900)
    }

    @Test
    @MainActor
    func testMakeCarRacingDiscrete() async throws {
        let env = try await Gymnazo.make("CarRacingDiscrete")

        #expect(env.spec != nil)
        #expect(env.spec?.id == "CarRacingDiscrete")
        #expect(env.spec?.maxEpisodeSteps == 1000)
        #expect(env.spec?.rewardThreshold == 900)
    }

    @Test
    func testDomainRandomize() async throws {
        var env = try await makeCarRacing(domainRandomize: true)
        _ = try env.reset(seed: 42)

        #expect(env.domainRandomize == true)
    }

    @Test
    func testLapCompletePercent() async throws {
        let env = try await makeCarRacing(lapCompletePercent: 0.8)

        #expect(env.lapCompletePercent == 0.8)
    }

    @Test
    func testClose() async throws {
        var env = try await makeCarRacing()
        _ = try env.reset(seed: 42)
        env.close()
    }

    @Test
    func testDiscreteClose() async throws {
        var env = try await makeCarRacingDiscrete()
        _ = try env.reset(seed: 42)
        env.close()
    }

    @Test
    func testMultipleResets() async throws {
        var env = try await makeCarRacing()

        for i in 0..<3 {
            let result = try env.reset(seed: UInt64(i + 100))
            #expect(result.obs.shape == [96, 96, 3])
        }
    }

    @Test
    func testDiscreteMultipleResets() async throws {
        var env = try await makeCarRacingDiscrete()

        for i in 0..<3 {
            let result = try env.reset(seed: UInt64(i + 100))
            #expect(result.obs.shape == [96, 96, 3])
        }
    }

    @Test
    func testSteeringCausesDirectionChange() async throws {
        var env = try await makeCarRacing()
        _ = try env.reset(seed: 42)

        for _ in 0..<50 {
            let action = MLXArray([0.0, 1.0, 0.0] as [Float32])
            _ = try env.step(action)
        }

        let snapshot1 = env.currentSnapshot!
        let initialAngle = snapshot1.carAngle
        let initialSpeed = snapshot1.trueSpeed

        #expect(initialSpeed > 1.0, "Car should have built up speed")

        for _ in 0..<100 {
            let action = MLXArray([-1.0, 0.5, 0.0] as [Float32])
            _ = try env.step(action)
        }

        let snapshot2 = env.currentSnapshot!
        let finalAngle = snapshot2.carAngle

        let angleDiff = abs(finalAngle - initialAngle)

        #expect(
            angleDiff > 0.1,
            "Car should turn when steering is applied. Angle only changed by \(angleDiff)")
    }

    @Test
    func testDiscreteSteeringCausesDirectionChange() async throws {
        var env = try await makeCarRacingDiscrete()
        _ = try env.reset(seed: 42)

        for _ in 0..<100 {
            _ = try env.step(MLXArray(Int32(3)))
        }

        let snapshot1 = env.currentSnapshot!
        let initialAngle = snapshot1.carAngle
        let initialSpeed = snapshot1.trueSpeed

        #expect(initialSpeed > 1.0, "Car should have built up speed")

        for i in 0..<200 {
            if i % 2 == 0 {
                _ = try env.step(MLXArray(Int32(1)))
            } else {
                _ = try env.step(MLXArray(Int32(3)))
            }
        }

        let snapshot2 = env.currentSnapshot!
        let finalAngle = snapshot2.carAngle

        let angleDiff = abs(finalAngle - initialAngle)

        #expect(
            angleDiff > 0.1,
            "Car should turn when steering is applied. Angle only changed by \(angleDiff)")
    }

    /// Gymnasium's control for each discrete action, as steering, gas and brake.
    private static let discreteControls: [[Float]] = [
        [0, 0, 0], [0.6, 0, 0], [-0.6, 0, 0], [0, 0.2, 0], [0, 0, 0.8],
    ]

    @Test
    func discreteActionsApplyGymnasiumControls() throws {
        var discrete = CarRacingDiscrete()
        var continuous = CarRacing()
        defer {
            discrete.close()
            continuous.close()
        }
        _ = try discrete.resetValues(seed: 42)
        _ = try continuous.resetValues(seed: 42)

        let actions = [Int](repeating: 3, count: 20) + [1, 1, 0, 2, 2, 3, 4, 4, 1, 3, 0]
        for action in actions {
            _ = try discrete.stepValues(action)
            _ = try continuous.stepValues(Self.discreteControls[action])
        }

        let actual = try #require(discrete.currentSnapshot)
        let expected = try #require(continuous.currentSnapshot)
        #expect(actual.carX == expected.carX)
        #expect(actual.carY == expected.carY)
        #expect(actual.carAngle == expected.carAngle)
        #expect(actual.steeringAngle == expected.steeringAngle)
        #expect(actual.wheelPositions.map { $0.omega } == expected.wheelPositions.map { $0.omega })
    }

    @Test(arguments: [(1, Float(-1)), (2, Float(1))])
    func discreteSteeringTurnsTheNamedWay(action: Int, direction: Float) throws {
        var env = CarRacingDiscrete()
        defer { env.close() }
        _ = try env.resetValues(seed: 42)
        for _ in 0..<50 { _ = try env.stepValues(3) }
        for _ in 0..<10 { _ = try env.stepValues(action) }

        // Angles grow counterclockwise, so a right turn is negative.
        let snapshot = try #require(env.currentSnapshot)
        #expect(snapshot.steeringAngle * direction > 0.1)
        #expect(snapshot.gyro * direction > 0)
    }

    @Test
    func steeringReachesFullLockGradually() throws {
        var env = CarRacing()
        defer { env.close() }
        _ = try env.resetValues(seed: 42)
        var angles: [Float] = []
        for _ in 0..<12 {
            _ = try env.stepValues([-1, 0, 0])
            angles.append(try #require(env.currentSnapshot).steeringAngle)
        }

        // Gymnasium caps the motor at 3 rad/s, which is 0.06 rad per frame.
        #expect(angles[0] > 0.03 && angles[0] < 0.07)
        #expect(angles[3] < 0.3)
        #expect(angles[11] > 0.35)
    }

    @Test
    func smallSteeringTargetIsReached() throws {
        var env = CarRacing()
        defer { env.close() }
        _ = try env.resetValues(seed: 42)
        for _ in 0..<10 { _ = try env.stepValues([-0.08, 0, 0]) }

        let angle = try #require(env.currentSnapshot).steeringAngle
        #expect(abs(angle - 0.08) < 0.01)
    }

    private static func framePixels(discrete: Bool) throws -> [UInt8] {
        if discrete {
            var env = CarRacingDiscrete()
            defer { env.close() }
            _ = try env.reset(seed: 42)
            return try env.step(MLXArray(Int32(3))).obs.asArray(UInt8.self)
        }
        var env = CarRacing()
        defer { env.close() }
        _ = try env.reset(seed: 42)
        return try env.step(MLXArray([0, 1, 0] as [Float])).obs.asArray(UInt8.self)
    }

    @Test(arguments: [false, true])
    func observationsRenderOffTheMainActor(discrete: Bool) async throws {
        let background = try await Task.detached {
            try Self.framePixels(discrete: discrete)
        }.value
        let main = try await MainActor.run { try Self.framePixels(discrete: discrete) }

        #expect(background.count == 96 * 96 * 3)
        #expect(Set(background).count > 2)
        #expect(background == main)
    }

    @Test(arguments: [RenderMode.rgbArray, .statePixels])
    func framesRenderOffTheMainActor(mode: RenderMode) async throws {
        let width = try await Task.detached { () -> Int? in
            var env = CarRacing(renderMode: mode)
            defer { env.close() }
            _ = try env.reset(seed: 42)
            return try env.render()?.image?.width
        }.value
        #expect(width == (mode == .rgbArray ? 600 : 96))
    }

    @Test
    func onlyPolygonsOutsideTheViewAreSkipped() {
        let size = CGSize(width: 600, height: 400)
        func square(_ x: CGFloat, _ y: CGFloat, side: CGFloat) -> [CGPoint] {
            [(0, 0), (side, 0), (side, side), (0, side)].map { CGPoint(x: x + $0.0, y: y + $0.1) }
        }

        #expect(CarRacingRenderer.mayBeVisible(square(300, 200, side: 10), in: size))
        #expect(CarRacingRenderer.mayBeVisible(square(-5, -5, side: 10), in: size))
        #expect(CarRacingRenderer.mayBeVisible(square(-10, 200, side: 10), in: size))
        // Covers the whole view, with every corner outside it.
        #expect(CarRacingRenderer.mayBeVisible(square(-500, -500, side: 2_000), in: size))

        #expect(!CarRacingRenderer.mayBeVisible(square(-20, 200, side: 10), in: size))
        #expect(!CarRacingRenderer.mayBeVisible(square(610, 200, side: 10), in: size))
        #expect(!CarRacingRenderer.mayBeVisible(square(300, -20, side: 10), in: size))
        #expect(!CarRacingRenderer.mayBeVisible(square(300, 410, side: 10), in: size))
    }
}
