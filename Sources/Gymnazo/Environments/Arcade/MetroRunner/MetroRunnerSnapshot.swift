import Foundation

/// Geometry and pickup types represented by Metro Run.
public enum MetroRunnerEntityKind: String, Sendable, CaseIterable, Codable {
    case train, movingTrain = "moving_train", jump, roll, gate, ramp, coin
    case magnet, sneakers, multiplier, jetpack, mystery, key, platform
    case pillar, signal, dumpster, bush, powerbox, pogo, unknown
    case pickupAnchor = "pickup_anchor"

    var isHazard: Bool {
        [.train, .movingTrain, .jump, .roll, .gate, .platform, .pillar, .signal, .dumpster, .bush, .powerbox].contains(self)
    }
    var isSupport: Bool { [.train, .movingTrain, .platform].contains(self) }
    var isPower: Bool { [.magnet, .sneakers, .multiplier, .jetpack].contains(self) }
}

/// Immutable geometry suitable for rendering outside an environment actor.
public struct MetroRunnerEntitySnapshot: Sendable, Equatable {
    /// What the entity is.
    public let kind: MetroRunnerEntityKind
    /// The lateral position.
    public let x: Double
    /// The height of the entity's base.
    public let y: Double
    /// The position along the track.
    public let z: Double
    /// The lateral size.
    public let width: Double
    /// The size along the track.
    public let depth: Double
    /// The vertical size.
    public let height: Double
    /// The speed along the track, for moving trains.
    public let velocity: Double
    /// The length of a ramp's slope, or 0 when not a ramp.
    public let rampRun: Double
}

/// A render-safe state snapshot in simulator world units.
public struct MetroRunnerSnapshot: Sendable, Equatable {
    /// The runner's lateral position.
    public let x: Double
    /// The runner's height.
    public let y: Double
    /// The height of the surface under the runner.
    public let surface: Double
    /// The distance travelled along the track.
    public let distance: Double
    /// The forward speed.
    public let speed: Double
    /// Whether the runner is on a surface.
    public let grounded: Bool
    /// Whether the runner is rolling.
    public let rolling: Bool
    /// Whether the runner is diving down from a jump.
    public let diving: Bool
    /// Whether the pogo stick is active.
    public let pogo: Bool
    /// Coins collected.
    public let coins: Int
    /// The score.
    public let score: Int
    /// Mystery boxes collected.
    public let mysteryBoxes: Int
    /// Seconds left on each active power-up.
    public let powers: [MetroRunnerEntityKind: Double]
    /// Whether the runner crashed.
    public let dead: Bool
    /// The entities near the runner.
    public let entities: [MetroRunnerEntitySnapshot]
}

struct MetroRunnerEntity: Sendable, Equatable {
    var kind: MetroRunnerEntityKind
    var x: Double
    var y: Double
    var z: Double
    var width = 14.0
    var depth = 9.0
    var height = 12.0
    var velocity = 0.0
    var alive = true
    var rampRun = 0.0
    var carrierZ: Double?
    var motionFactor = 0.0
    var source = ""
    var contacted = false
    var spawnGroup = 0
    var disableOnFlyover = false
    var preserveFlyoverDistance = 600.0
    var curveSpawner = ""
    var curveT = 0.0
    var spawnOrigin: SIMD3<Double>?
    var inAir = false

    var collisionBottom: Double { y + (kind == .roll ? 5 : 0) }
    var collisionTop: Double { y + (kind == .roll ? 24 : height) }

    func surface(at position: Double) -> Double {
        kind == .ramp ? y + height * max(0, min(1, (position - z) / (rampRun > 0 ? rampRun : depth))) : y + height
    }

    var snapshot: MetroRunnerEntitySnapshot {
        MetroRunnerEntitySnapshot(kind: kind, x: x, y: y, z: z, width: width, depth: depth,
                                  height: height, velocity: velocity, rampRun: rampRun)
    }
}
