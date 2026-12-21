import Foundation

/// Physics and rules for a drone with two rotors, seen from the side.
struct DroneModel: Sendable {
    static let arenaHalfWidth = 2.0
    static let gravity = 9.81
    static let armLength = 0.25
    static let inertia = 0.1
    static let linearDrag = 0.1
    static let angularDrag = 1.0
    /// How far a full command moves a rotor's thrust from its hover value.
    static let thrustRange = 0.6
    static let timeStep = 0.02
    static let substeps = 2
    static let maxTilt = Double.pi / 2
    static let targetHalfWidth = 1.2
    static let targetPathRadius = 0.5
    static let targetPathPeriod = 5.0
    static let crashReward = -10.0
    static let actionCount = 2
    static let observationCount = 9

    let enableWind: Bool
    let windPower: Double
    let movingTarget: Bool

    private(set) var x = 0.0
    private(set) var y = 0.0
    private(set) var velocityX = 0.0
    private(set) var velocityY = 0.0
    /// Tilt in radians, counterclockwise.
    private(set) var angle = 0.0
    private(set) var angularVelocity = 0.0
    private(set) var targetX = 0.0
    private(set) var targetY = 0.0

    private var lastAction = [0.0, 0.0]
    private var stepCount = 0
    private var windOffset = 0.0
    private var targetCenter = (x: 0.0, y: 0.0)
    private var targetPhase = 0.0
    private var generator: SeededGenerator?
    private var needsReset = true

    init(enableWind: Bool, windPower: Double, movingTarget: Bool) throws {
        guard windPower.isFinite, windPower >= 0 else {
            throw GymnazoError.invalidConfiguration(
                "Drone wind_power must be finite and non-negative.")
        }
        self.enableWind = enableWind
        self.windPower = windPower
        self.movingTarget = movingTarget
    }

    mutating func reset(seed: UInt64?) -> [Float] {
        var generator =
            seed.map(SeededGenerator.init(seed:)) ?? self.generator
            ?? SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))
        func uniform(_ halfWidth: Double) -> Double {
            Double(generator.uniform(in: -1...1)) * halfWidth
        }
        x = uniform(1)
        y = uniform(1)
        angle = uniform(0.1)
        targetCenter = (uniform(Self.targetHalfWidth), uniform(Self.targetHalfWidth))
        targetPhase = uniform(.pi)
        windOffset = uniform(1_000)
        self.generator = generator

        velocityX = 0
        velocityY = 0
        angularVelocity = 0
        lastAction = [0, 0]
        stepCount = 0
        needsReset = false
        updateTarget()
        return observation
    }

    /// Advances the drone with one command per rotor, left then right.
    mutating func step(action: [Float]) throws -> Result {
        guard action.count == Self.actionCount, action.allSatisfy(\.isFinite) else {
            throw GymnazoError.invalidAction("Drone requires two finite rotor commands.")
        }
        guard !needsReset else {
            throw GymnazoError.stepBeforeReset
        }

        lastAction = action.map { min(max(Double($0), -1), 1) }
        let hover = Self.gravity / 2
        let left = hover * (1 + Self.thrustRange * lastAction[0])
        let right = hover * (1 + Self.thrustRange * lastAction[1])
        let wind = currentWind
        for _ in 0..<Self.substeps {
            advance(left: left, right: right, wind: wind)
        }
        stepCount += 1
        updateTarget()

        let crashed =
            abs(x) > Self.arenaHalfWidth || abs(y) > Self.arenaHalfWidth
            || abs(angle) > Self.maxTilt
        needsReset = crashed
        let distance = targetDistance
        return Result(
            observation: observation,
            reward: crashed ? Self.crashReward : reward(distance: distance),
            terminated: crashed,
            distance: distance
        )
    }

    var targetDistance: Double {
        hypot(targetX - x, targetY - y)
    }

    var snapshot: DroneSnapshot {
        DroneSnapshot(
            x: x,
            y: y,
            angle: angle,
            targetX: targetX,
            targetY: targetY,
            leftCommand: lastAction[0],
            rightCommand: lastAction[1],
            arenaHalfWidth: Self.arenaHalfWidth
        )
    }

    private func reward(distance: Double) -> Double {
        let effort = lastAction.reduce(0) { $0 + $1 * $1 } / Double(Self.actionCount)
        return max(0, 1 - distance / 2) - 0.1 * abs(angle) / Self.maxTilt - 0.05 * effort
    }

    private mutating func advance(left: Double, right: Double, wind: Double) {
        let dt = Self.timeStep
        let thrust = left + right
        let torque = (right - left) * Self.armLength / Self.inertia
        angularVelocity += dt * (torque - Self.angularDrag * angularVelocity)
        velocityX += dt * (-thrust * sin(angle) - Self.linearDrag * velocityX + wind)
        velocityY += dt * (thrust * cos(angle) - Self.gravity - Self.linearDrag * velocityY)
        x += dt * velocityX
        y += dt * velocityY
        angle += dt * angularVelocity
    }

    /// Sideways acceleration from a smooth gust that never quite repeats.
    private var currentWind: Double {
        guard enableWind else { return 0 }
        let time = windOffset + Double(stepCount)
        return windPower * tanh(sin(0.04 * time) + sin(0.02 * .pi * time))
    }

    private mutating func updateTarget() {
        targetX = targetCenter.x
        targetY = targetCenter.y
        guard movingTarget else { return }
        let time = Double(stepCount * Self.substeps) * Self.timeStep
        let phase = targetPhase + 2 * .pi * time / Self.targetPathPeriod
        targetX += Self.targetPathRadius * cos(phase)
        targetY += Self.targetPathRadius * sin(phase)
    }

    private var observation: [Float] {
        func scaled(_ value: Double, by limit: Double) -> Float {
            Float(min(max(value / limit, -1), 1))
        }
        let width = Self.arenaHalfWidth
        return [
            scaled(x, by: width),
            scaled(y, by: width),
            scaled(velocityX, by: 5),
            scaled(velocityY, by: 5),
            Float(sin(angle)),
            Float(cos(angle)),
            scaled(angularVelocity, by: 10),
            scaled(targetX - x, by: 2 * width),
            scaled(targetY - y, by: 2 * width),
        ]
    }

    struct Result: Sendable {
        let observation: [Float]
        let reward: Double
        let terminated: Bool
        let distance: Double
    }
}
