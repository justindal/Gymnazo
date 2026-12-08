import Box2D
import Foundation

/// Constants for the car physics simulation matching Gymnasium's car_dynamics.py.
public enum CarConstants {
    /// The scale from Gymnasium car units to world units.
    public static let size: Float = 0.02
    /// The engine force applied to driven wheels.
    public static let enginePower: Float = 100_000_000 * size * size
    /// The rotational inertia of each wheel.
    public static let wheelMomentOfInertia: Float = 4000 * size * size
    /// The largest friction force a wheel can apply.
    public static let frictionLimit: Float = 1_000_000 * size * size
    /// The wheel radius, in car units.
    public static let wheelR: Float = 27
    /// The wheel width, in car units.
    public static let wheelW: Float = 14

    /// The wheel positions relative to the hull, in car units.
    public static let wheelPositions: [(Float, Float)] = [
        (-55, +80), (+55, +80), (-55, -82), (+55, -82),
    ]

    /// The first hull polygon, in car units.
    public static let hullPoly1: [(Float, Float)] = [
        (-60, +130), (+60, +130), (+60, +110), (-60, +110),
    ]
    /// The second hull polygon, in car units.
    public static let hullPoly2: [(Float, Float)] = [
        (-15, +120), (+15, +120), (+20, +20), (-20, 20),
    ]
    /// The third hull polygon, in car units.
    public static let hullPoly3: [(Float, Float)] = [
        (+25, +20), (+50, -10), (+50, -40), (+20, -90),
        (-20, -90), (-50, -40), (-50, -10), (-25, +20),
    ]
    /// The fourth hull polygon, in car units.
    public static let hullPoly4: [(Float, Float)] = [
        (-50, -120), (+50, -120), (+50, -90), (-50, -90),
    ]

    /// The wheel color.
    public static let wheelColor: (UInt8, UInt8, UInt8) = (0, 0, 0)
    /// The color of the wheel rotation marks.
    public static let wheelWhite: (UInt8, UInt8, UInt8) = (77, 77, 77)
    /// The color of skid marks on grass.
    public static let mudColor: (UInt8, UInt8, UInt8) = (102, 102, 0)

    /// The Box2D collision category of wheels.
    public static let wheelCategory: UInt64 = 0x0020
    /// The Box2D collision mask of wheels.
    public static let wheelMask: UInt64 = 0x001
}

/// State for a single wheel of the car.
public struct WheelState {
    /// The wheel body.
    public var bodyId: b2BodyId
    /// The joint that attaches the wheel to the hull.
    public var jointId: b2JointId
    /// The wheel radius, in world units.
    public var wheelRadius: Float
    /// The throttle, from 0 to 1.
    public var gas: Float = 0
    /// The brake, from 0 to 1.
    public var brake: Float = 0
    /// The steering input, from -1 to 1.
    public var steer: Float = 0
    /// The wheel's rotation angle.
    public var phase: Float = 0
    /// The wheel's angular velocity.
    public var omega: Float = 0
    /// Where the current skid mark started, or `nil` when not skidding.
    public var skidStart: b2Vec2?
    /// The indices of the road tiles under the wheel.
    public var tiles: Set<Int> = []

    /// Creates the state of a wheel.
    public init(bodyId: b2BodyId, jointId: b2JointId, wheelRadius: Float) {
        self.bodyId = bodyId
        self.jointId = jointId
        self.wheelRadius = wheelRadius
    }
}

/// A skid particle for visual trail effects.
public struct SkidParticle {
    /// The particle color.
    public var color: (UInt8, UInt8, UInt8)
    /// The remaining lifetime, in seconds.
    public var ttl: Float
    /// The trail points.
    public var poly: [(Float, Float)]
    /// Whether the skid is on grass.
    public var grass: Bool

    /// Creates a particle.
    public init(color: (UInt8, UInt8, UInt8), ttl: Float, poly: [(Float, Float)], grass: Bool) {
        self.color = color
        self.ttl = ttl
        self.poly = poly
        self.grass = grass
    }
}

/// The car physics model matching Gymnasium's Car class from car_dynamics.py.
public struct Car {
    /// The Box2D world the car lives in.
    public private(set) var worldId: b2WorldId
    /// The hull body.
    public private(set) var hullId: b2BodyId
    /// The four wheels.
    public var wheels: [WheelState]
    /// The fuel used so far.
    public private(set) var fuelSpent: Float = 0
    /// The skid particles.
    public private(set) var particles: [SkidParticle] = []

    /// The hull color.
    public var hullColor: (Float, Float, Float) = (0.8, 0.0, 0.0)

    /// Creates a car in `worldId`.
    ///
    /// - Parameters:
    ///   - worldId: The Box2D world.
    ///   - initAngle: The starting heading, in radians.
    ///   - initX: The starting x position.
    ///   - initY: The starting y position.
    public init(worldId: b2WorldId, initAngle: Float, initX: Float, initY: Float) {
        self.worldId = worldId
        self.wheels = []

        var hullBodyDef = b2DefaultBodyDef()
        hullBodyDef.type = b2_dynamicBody
        hullBodyDef.position = b2Vec2(x: initX, y: initY)
        hullBodyDef.rotation = b2MakeRot(initAngle)
        self.hullId = b2CreateBody(worldId, &hullBodyDef)

        Self.createHullFixtures(hullId: hullId)
        createWheels(initAngle: initAngle, initX: initX, initY: initY)
    }

    private static func createHullFixtures(hullId: b2BodyId) {
        let polys: [[(Float, Float)]] = [
            CarConstants.hullPoly1,
            CarConstants.hullPoly2,
            CarConstants.hullPoly3,
            CarConstants.hullPoly4,
        ]

        for poly in polys {
            var verts = poly.map {
                b2Vec2(x: $0.0 * CarConstants.size, y: $0.1 * CarConstants.size)
            }
            var hull = verts.withUnsafeMutableBufferPointer { ptr in
                b2ComputeHull(ptr.baseAddress, Int32(ptr.count))
            }
            var polygon = b2MakePolygon(&hull, 0)

            var shapeDef = b2DefaultShapeDef()
            shapeDef.density = 1.0
            _ = b2CreatePolygonShape(hullId, &shapeDef, &polygon)
        }
    }

    private mutating func createWheels(initAngle: Float, initX: Float, initY: Float) {
        let wheelPoly: [(Float, Float)] = [
            (-CarConstants.wheelW, +CarConstants.wheelR),
            (+CarConstants.wheelW, +CarConstants.wheelR),
            (+CarConstants.wheelW, -CarConstants.wheelR),
            (-CarConstants.wheelW, -CarConstants.wheelR),
        ]

        for (wx, wy) in CarConstants.wheelPositions {
            let frontK: Float = 1.0

            var wheelBodyDef = b2DefaultBodyDef()
            wheelBodyDef.type = b2_dynamicBody
            wheelBodyDef.position = b2Vec2(
                x: initX + wx * CarConstants.size,
                y: initY + wy * CarConstants.size
            )
            wheelBodyDef.rotation = b2MakeRot(initAngle)
            let wheelId = b2CreateBody(worldId, &wheelBodyDef)

            var verts = wheelPoly.map {
                b2Vec2(x: $0.0 * frontK * CarConstants.size, y: $0.1 * frontK * CarConstants.size)
            }
            var hull = verts.withUnsafeMutableBufferPointer { ptr in
                b2ComputeHull(ptr.baseAddress, Int32(ptr.count))
            }
            var polygon = b2MakePolygon(&hull, 0)

            var shapeDef = b2DefaultShapeDef()
            shapeDef.density = 0.1
            shapeDef.filter.categoryBits = CarConstants.wheelCategory
            shapeDef.filter.maskBits = CarConstants.wheelMask
            shapeDef.material.restitution = 0.0
            shapeDef.enableSensorEvents = true
            _ = b2CreatePolygonShape(wheelId, &shapeDef, &polygon)

            var jointDef = b2DefaultRevoluteJointDef()
            jointDef.bodyIdA = hullId
            jointDef.bodyIdB = wheelId
            jointDef.localAnchorA = b2Vec2(x: wx * CarConstants.size, y: wy * CarConstants.size)
            jointDef.localAnchorB = b2Vec2(x: 0, y: 0)
            jointDef.enableMotor = true
            jointDef.enableLimit = true
            jointDef.maxMotorTorque = 180 * 900 * CarConstants.size * CarConstants.size
            jointDef.motorSpeed = 0
            jointDef.lowerAngle = -0.4
            jointDef.upperAngle = +0.4
            let jointId = b2CreateRevoluteJoint(worldId, &jointDef)

            let wheelRadius = frontK * CarConstants.wheelR * CarConstants.size
            wheels.append(WheelState(bodyId: wheelId, jointId: jointId, wheelRadius: wheelRadius))
        }
    }

    /// Apply gas to rear wheels (indices 2 and 3).
    public mutating func gas(_ gasInput: Float) {
        let clampedGas = min(max(gasInput, 0), 1)
        for i in 2...3 {
            let diff = min(clampedGas - wheels[i].gas, 0.1)
            if diff > 0 {
                wheels[i].gas += diff
            } else {
                wheels[i].gas = clampedGas
            }
        }
    }

    /// Apply brakes to all wheels.
    public mutating func brake(_ brakeInput: Float) {
        for i in 0..<wheels.count {
            wheels[i].brake = brakeInput
        }
    }

    /// Set steering target for front wheels (indices 0 and 1).
    public mutating func steer(_ steerInput: Float) {
        wheels[0].steer = steerInput
        wheels[1].steer = steerInput
    }

    /// Perform one physics step for the car dynamics.
    public mutating func step(dt: Float, tileFrictions: [Int: Float]) {
        for i in 0..<wheels.count {
            let jointAngle = b2RevoluteJoint_GetAngle(wheels[i].jointId)
            let diff = wheels[i].steer - jointAngle
            let motorSpeed: Float
            if diff > 0.1 {
                motorSpeed = 35.0
            } else if diff < -0.1 {
                motorSpeed = -35.0
            } else {
                motorSpeed = 0.0
            }
            b2RevoluteJoint_SetMotorSpeed(wheels[i].jointId, motorSpeed)

            var grass = true
            var frictionLimit = CarConstants.frictionLimit * 0.6
            for tileIdx in wheels[i].tiles {
                if let tileFriction = tileFrictions[tileIdx] {
                    frictionLimit = max(frictionLimit, CarConstants.frictionLimit * tileFriction)
                    grass = false
                }
            }

            let wheelBodyId = wheels[i].bodyId
            let forw = b2Body_GetWorldVector(wheelBodyId, b2Vec2(x: 0, y: 1))
            let side = b2Body_GetWorldVector(wheelBodyId, b2Vec2(x: 1, y: 0))
            let v = b2Body_GetLinearVelocity(wheelBodyId)

            let vf = forw.x * v.x + forw.y * v.y
            let vs = side.x * v.x + side.y * v.y

            wheels[i].omega +=
                dt * CarConstants.enginePower * wheels[i].gas / CarConstants.wheelMomentOfInertia
                / (abs(wheels[i].omega) + 5.0)
            fuelSpent += dt * CarConstants.enginePower * wheels[i].gas

            if wheels[i].brake >= 0.9 {
                wheels[i].omega = 0
            } else if wheels[i].brake > 0 {
                let brakeForce: Float = 15
                let brakeDir: Float = wheels[i].omega >= 0 ? -1 : 1
                var brakeVal = brakeForce * wheels[i].brake
                if abs(brakeVal) > abs(wheels[i].omega) {
                    brakeVal = abs(wheels[i].omega)
                }
                wheels[i].omega += brakeDir * brakeVal
            }

            wheels[i].phase += wheels[i].omega * dt

            let vr = wheels[i].omega * wheels[i].wheelRadius
            var fForce = (-vf + vr) * 205000 * CarConstants.size * CarConstants.size
            var pForce = -vs * 205000 * CarConstants.size * CarConstants.size

            var force = sqrt(fForce * fForce + pForce * pForce)

            if abs(force) > 2.0 * frictionLimit {
                handleSkid(wheelIndex: i, grass: grass)
            } else {
                wheels[i].skidStart = nil
            }

            if abs(force) > frictionLimit {
                fForce = fForce / force * frictionLimit
                pForce = pForce / force * frictionLimit
                force = frictionLimit
            }

            wheels[i].omega -=
                dt * fForce * wheels[i].wheelRadius / CarConstants.wheelMomentOfInertia

            let forceVec = b2Vec2(
                x: pForce * side.x + fForce * forw.x,
                y: pForce * side.y + fForce * forw.y
            )
            let wheelCenterOfMass = b2Body_GetWorldCenterOfMass(wheelBodyId)
            b2Body_ApplyForce(wheelBodyId, forceVec, wheelCenterOfMass, true)
        }
    }

    private mutating func handleSkid(wheelIndex: Int, grass: Bool) {
        let pos = b2Body_GetPosition(wheels[wheelIndex].bodyId)
        let currentPos = (pos.x, pos.y)

        if wheels[wheelIndex].skidStart == nil {
            wheels[wheelIndex].skidStart = pos
        } else if let start = wheels[wheelIndex].skidStart {
            let color = grass ? CarConstants.mudColor : CarConstants.wheelColor
            let particle = SkidParticle(
                color: color,
                ttl: 1,
                poly: [(start.x, start.y), currentPos],
                grass: grass
            )
            particles.append(particle)
            wheels[wheelIndex].skidStart = nil

            while particles.count > 30 {
                particles.removeFirst()
            }
        }
    }

    /// Destroy all car bodies from the world.
    public mutating func destroy() {
        for i in 0..<wheels.count {
            if b2Body_IsValid(wheels[i].bodyId) {
                b2DestroyBody(wheels[i].bodyId)
            }
            wheels[i].bodyId = b2_nullBodyId
            wheels[i].jointId = b2_nullJointId
        }
        wheels.removeAll()

        if b2Body_IsValid(hullId) {
            b2DestroyBody(hullId)
        }
        hullId = b2_nullBodyId
    }
}
