import Box2D
import Foundation
import MLX

/// The state needed to draw a LunarLander frame.
public struct LunarLanderSnapshot: Equatable, Sendable {
    /// The lander's x position.
    public let x: Float
    /// The lander's y position.
    public let y: Float
    /// The lander's angle, in radians.
    public let angle: Float
    /// The left leg's x position.
    public let leftLegX: Float
    /// The left leg's y position.
    public let leftLegY: Float
    /// The left leg's angle.
    public let leftLegAngle: Float
    /// The right leg's x position.
    public let rightLegX: Float
    /// The right leg's y position.
    public let rightLegY: Float
    /// The right leg's angle.
    public let rightLegAngle: Float
    /// Whether the left leg touches the ground.
    public let leftLegContact: Bool
    /// Whether the right leg touches the ground.
    public let rightLegContact: Bool
    /// The main engine throttle of the last step.
    public let mainEnginePower: Float
    /// The side engine throttle of the last step.
    public let sideEnginePower: Float
    /// The x coordinates of the terrain outline.
    public let terrainX: [Float]
    /// The y coordinates of the terrain outline.
    public let terrainY: [Float]
    /// The left edge of the helipad.
    public let helipadX1: Float
    /// The right edge of the helipad.
    public let helipadX2: Float
    /// The height of the helipad.
    public let helipadY: Float
    /// Whether the lander crashed or left the screen.
    public let gameOver: Bool

    /// Creates a snapshot.
    public init(
        x: Float, y: Float, angle: Float,
        leftLegX: Float, leftLegY: Float, leftLegAngle: Float,
        rightLegX: Float, rightLegY: Float, rightLegAngle: Float,
        leftLegContact: Bool, rightLegContact: Bool,
        mainEnginePower: Float, sideEnginePower: Float,
        terrainX: [Float], terrainY: [Float],
        helipadX1: Float, helipadX2: Float, helipadY: Float,
        gameOver: Bool
    ) {
        self.x = x
        self.y = y
        self.angle = angle
        self.leftLegX = leftLegX
        self.leftLegY = leftLegY
        self.leftLegAngle = leftLegAngle
        self.rightLegX = rightLegX
        self.rightLegY = rightLegY
        self.rightLegAngle = rightLegAngle
        self.leftLegContact = leftLegContact
        self.rightLegContact = rightLegContact
        self.mainEnginePower = mainEnginePower
        self.sideEnginePower = sideEnginePower
        self.terrainX = terrainX
        self.terrainY = terrainY
        self.helipadX1 = helipadX1
        self.helipadX2 = helipadX2
        self.helipadY = helipadY
        self.gameOver = gameOver
    }

    /// An empty snapshot.
    public static var zero: LunarLanderSnapshot {
        LunarLanderSnapshot(
            x: 0, y: 0, angle: 0,
            leftLegX: 0, leftLegY: 0, leftLegAngle: 0,
            rightLegX: 0, rightLegY: 0, rightLegAngle: 0,
            leftLegContact: false, rightLegContact: false,
            mainEnginePower: 0, sideEnginePower: 0,
            terrainX: [], terrainY: [],
            helipadX1: 0, helipadX2: 0, helipadY: 0,
            gameOver: false
        )
    }
}

/// The LunarLander environment from Gymnasium's Box2D suite.
///
/// ## Description
///
/// This environment is a classic rocket trajectory optimization problem. According to Pontryagin's
/// maximum principle, it is optimal to fire the engine at full throttle or turn it off. This is
/// the reason why this environment has discrete actions: engine on or off.
///
/// There are two environment versions: discrete or continuous. The landing pad is always at
/// coordinates (0, 0). The coordinates are the first two numbers in the state vector. Landing
/// outside of the landing pad is possible. Fuel is infinite, so an agent can learn to fly and
/// then land on its first attempt.
///
/// ## Action Space
///
/// There are four discrete actions available:
///
/// | Action | Description                    |
/// |--------|--------------------------------|
/// | 0      | Do nothing                     |
/// | 1      | Fire left orientation engine   |
/// | 2      | Fire main engine               |
/// | 3      | Fire right orientation engine  |
///
/// ## Observation Space
///
/// The observation is an `MLXArray` with shape `(8,)` containing:
///
/// | Index | Observation               | Min    | Max   |
/// |-------|---------------------------|--------|-------|
/// | 0     | X position                | -2.5   | 2.5   |
/// | 1     | Y position                | -2.5   | 2.5   |
/// | 2     | X velocity                | -10.0  | 10.0  |
/// | 3     | Y velocity                | -10.0  | 10.0  |
/// | 4     | Angle                     | -2π    | 2π    |
/// | 5     | Angular velocity          | -10.0  | 10.0  |
/// | 6     | Left leg contact          | 0.0    | 1.0   |
/// | 7     | Right leg contact         | 0.0    | 1.0   |
///
/// ## Rewards
///
/// After every step a reward is granted. The total reward of an episode is the sum of the
/// rewards for all the steps within that episode.
///
/// For each step, the reward:
/// - Is increased/decreased the closer/further the lander is to the landing pad
/// - Is increased/decreased the slower/faster the lander is moving
/// - Is decreased the more the lander is tilted (angle not horizontal)
/// - Is increased by 10 points for each leg that is in contact with the ground
/// - Is decreased by 0.03 points each frame a side engine is firing
/// - Is decreased by 0.3 points each frame the main engine is firing
///
/// The episode receives an additional reward of -100 or +100 points for crashing or landing
/// safely respectively.
///
/// An episode is considered a solution if it scores at least 200 points.
///
/// ## Starting State
///
/// The lander starts at the top center of the viewport with a random initial force applied
/// to its center of mass.
///
/// ## Episode End
///
/// The episode finishes if:
/// 1. The lander crashes (the lander body gets in contact with the moon)
/// 2. The lander gets outside of the viewport (|x| >= 1.0 in normalized coordinates)
/// 3. The lander is not awake (body has come to rest after landing)
///
/// ## Arguments
///
/// - `render_mode`: The render mode (`"human"` or `"rgb_array"`).
/// - `gravity`: Gravitational constant (must be between -12.0 and 0.0). Default is `-10.0`.
/// - `enable_wind`: Whether to enable wind effects. Default is `false`.
/// - `wind_power`: Maximum wind magnitude (recommended 0.0 to 20.0). Default is `15.0`.
/// - `turbulence_power`: Maximum turbulence magnitude (recommended 0.0 to 2.0). Default is `1.5`.
///
/// ## Version History
///
/// - v3: Swift port using Box2D physics engine.
public struct LunarLander: Env {

    private static let fps: Float = 50.0
    private static let scale: Float = 30.0
    private static let mainEnginePower: Float = 13.0
    private static let sideEnginePower: Float = 0.6
    private static let initialRandom: Float = 1000.0
    private static let legAway: Float = 20
    private static let legDown: Float = 18
    private static let legW: Float = 2
    private static let legH: Float = 8
    private static let legSpringTorque: Float = 40
    private static let sideEngineHeight: Float = 14
    private static let sideEngineAway: Float = 12
    private static let mainEngineYLocation: Float = 4
    private static let viewportW: Float = 600
    private static let viewportH: Float = 400
    private static let chunks: Int = 11
    private static let landerDensity: Float = 5.0

    private static let landerCategory: UInt64 = 0x0010
    private static let groundCategory: UInt64 = 0x0001
    private static let legsCategory: UInt64 = 0x0020

    /// The gravitational acceleration.
    public let gravity: Float
    /// Whether wind and turbulence push the lander.
    public let enableWind: Bool
    /// The largest wind force.
    public let windPower: Float
    /// The largest rotational turbulence.
    public let turbulencePower: Float

    private var worldId: b2WorldId?
    private var landerId: b2BodyId?
    private var leftLegId: b2BodyId?
    private var rightLegId: b2BodyId?
    private var groundShapeIds: [b2ShapeId] = []

    private var terrainX: [Float] = []
    private var terrainY: [Float] = []
    private var helipadX1: Float = 0
    private var helipadX2: Float = 0
    private var helipadY: Float = 0
    private var gameOver: Bool = false
    private var prevShaping: Float?
    private var windIdx: Int = 0
    private var torqueIdx: Int = 0
    private var leftLegContact: Bool = false
    private var rightLegContact: Bool = false

    private var landingStableTime: Float = 0

    private var lastMainPower: Float = 0
    private var lastSidePower: Float = 0

    public let actionSpace: any Space
    public let observationSpace: any Space

    public var spec: EnvSpec? = nil
    public var renderMode: RenderMode? = nil

    private var generator: SeededGenerator?

    /// Rendering metadata, keyed like Gymnasium's `metadata` dictionary.
    public static var metadata: [String: Any] {
        [
            "render_modes": ["human", "rgb_array"],
            "render_fps": Int(fps),
        ]
    }

    /// Creates the environment.
    ///
    /// - Parameters:
    ///   - renderMode: The render mode, or `nil` for none.
    ///   - gravity: The gravitational acceleration, between -12 and 0.
    ///   - enableWind: Whether wind and turbulence push the lander.
    ///   - windPower: The largest wind force.
    ///   - turbulencePower: The largest rotational turbulence.
    /// - Throws: ``GymnazoError`` when a parameter is out of range.
    public init(
        renderMode: RenderMode? = nil,
        gravity: Float = -10.0,
        enableWind: Bool = false,
        windPower: Float = 15.0,
        turbulencePower: Float = 1.5
    ) throws {
        guard gravity > -12.0 && gravity < 0.0 else {
            throw GymnazoError.invalidConfiguration(
                "gravity must be between -12.0 and 0.0, got \(gravity)"
            )
        }

        self.renderMode = renderMode
        self.gravity = gravity
        self.enableWind = enableWind
        self.windPower = windPower
        self.turbulencePower = turbulencePower

        self.actionSpace = Discrete(n: 4)

        let low = MLXArray(
            [
                -2.5,
                -2.5,
                -10.0,
                -10.0,
                -2 * Float.pi,
                -10.0,
                0.0,
                0.0,
            ] as [Float32])
        let high = MLXArray(
            [
                2.5,
                2.5,
                10.0,
                10.0,
                2 * Float.pi,
                10.0,
                1.0,
                1.0,
            ] as [Float32])
        self.observationSpace = Box(low: low, high: high, dtype: .float32)
    }

    private func toInt(_ action: MLXArray) -> Int {
        Int(action.singletonValue(Int32.self))
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        let a = toInt(action)
        let result = try stepValues(a)
        return Step(
            obs: MLXArray(result.observation.elements).reshaped(result.observation.shape),
            reward: result.reward,
            terminated: result.terminated,
            truncated: result.truncated,
            info: Info(valueInfo: result.info)
        )
    }

    mutating func stepValues(_ a: Int) throws -> ValueStep<TensorValue<Float>> {
        guard let worldId = worldId, let landerId = landerId else {
            throw GymnazoError.stepBeforeReset
        }

        guard (0..<4).contains(a) else {
            throw GymnazoError.invalidAction("Invalid action: \(a)")
        }

        if enableWind && !leftLegContact && !rightLegContact {
            let windMag =
                tanh(sin(0.02 * Float(windIdx)) + sin(Float.pi * 0.01 * Float(windIdx))) * windPower
            windIdx += 1

            let torqueMag =
                tanh(sin(0.02 * Float(torqueIdx)) + sin(Float.pi * 0.01 * Float(torqueIdx)))
                * turbulencePower
            torqueIdx += 1

            let windForce = b2Vec2(x: windMag, y: 0)
            b2Body_ApplyForceToCenter(landerId, windForce, true)
            b2Body_ApplyTorque(landerId, torqueMag, true)
        }

        let angle = b2Rot_GetAngle(b2Body_GetRotation(landerId))
        let tip = (sin(angle), cos(angle))
        let side = (-tip.1, tip.0)

        guard var generator else {
            throw GymnazoError.invalidState("Missing random generator")
        }
        let dispersion0 = generator.uniform(in: -1...1) / Self.scale
        let dispersion1 = generator.uniform(in: -1...1) / Self.scale
        self.generator = generator

        var mPower: Float = 0.0
        if a == 2 {
            mPower = 1.0

            let ox =
                tip.0 * (Self.mainEngineYLocation / Self.scale + 2 * dispersion0) + side.0
                * dispersion1
            let oy =
                -tip.1 * (Self.mainEngineYLocation / Self.scale + 2 * dispersion0) - side.1
                * dispersion1

            let impulseX = -ox * Self.mainEnginePower * mPower
            let impulseY = -oy * Self.mainEnginePower * mPower

            let pos = b2Body_GetPosition(landerId)
            let impulsePoint = b2Vec2(x: pos.x, y: pos.y)
            b2Body_ApplyLinearImpulse(
                landerId, b2Vec2(x: impulseX, y: impulseY), impulsePoint, true)
        }
        lastMainPower = mPower

        var sPower: Float = 0.0
        if a == 1 || a == 3 {
            let direction: Float = Float(a - 2)
            sPower = 1.0

            let ox =
                tip.0 * dispersion0 + side.0
                * (3 * dispersion1 + direction * Self.sideEngineAway / Self.scale)
            let oy =
                -tip.1 * dispersion0 - side.1
                * (3 * dispersion1 + direction * Self.sideEngineAway / Self.scale)

            let impulseX = -ox * Self.sideEnginePower * sPower
            let impulseY = -oy * Self.sideEnginePower * sPower

            let pos = b2Body_GetPosition(landerId)
            let impulsePointX = pos.x + ox - tip.0 * 17 / Self.scale
            let impulsePointY = pos.y + oy + tip.1 * Self.sideEngineHeight / Self.scale
            b2Body_ApplyLinearImpulse(
                landerId, b2Vec2(x: impulseX, y: impulseY),
                b2Vec2(x: impulsePointX, y: impulsePointY), true)
        }
        lastSidePower = (a == 1 ? -1.0 : (a == 3 ? 1.0 : 0.0)) * sPower

        b2World_Step(worldId, 1.0 / Self.fps, 8)

        updateLegContacts()
        checkBodyContact()
        maybeForceSleepForLanding(timeStep: 1.0 / Self.fps)

        let stateArray = try observationValues()
        let shaping =
            -100.0 * sqrt(stateArray[0] * stateArray[0] + stateArray[1] * stateArray[1])
            - 100.0 * sqrt(stateArray[2] * stateArray[2] + stateArray[3] * stateArray[3])
            - 100.0 * abs(stateArray[4])
            + 10.0 * stateArray[6]
            + 10.0 * stateArray[7]

        var reward: Float = 0.0
        if let prev = prevShaping {
            reward = shaping - prev
        }
        prevShaping = shaping

        reward -= mPower * 0.30
        reward -= sPower * 0.03

        var terminated = false
        let crashed = gameOver || abs(stateArray[0]) >= 1.0

        if crashed {
            terminated = true
            reward = -100
        }

        let isAwake = b2Body_IsAwake(landerId)
        if !isAwake && !crashed {
            terminated = true
            reward = 100
        }

        return ValueStep(
            observation: try TensorValue(stateArray, shape: [8]),
            reward: Double(reward),
            terminated: terminated,
            truncated: false,
            info: renderMode == nil
                ? [:]
                : [
                    "lander_awake": .bool(isAwake),
                    "left_leg_contact": .bool(leftLegContact),
                    "right_leg_contact": .bool(rightLegContact),
                    "landing_stable_time": .double(Double(landingStableTime)),
                ]
        )
    }

    public mutating func reset(seed: UInt64? = nil, options: EnvOptions? = nil) throws -> Reset {
        let result = try resetValues(seed: seed, options: nil)
        return Reset(
            obs: MLXArray(result.observation.elements).reshaped(result.observation.shape),
            info: Info(valueInfo: result.info)
        )
    }

    mutating func resetValues(
        seed: UInt64? = nil,
        options: ValueResetOptions? = nil
    ) throws -> ValueReset<TensorValue<Float>> {
        guard options == nil || options?.isEmpty == true else {
            throw GymnazoError.invalidConfiguration("LunarLander does not support reset options.")
        }
        if let seed = seed {
            generator = SeededGenerator(seed: seed)
        } else if generator == nil {
            generator = SeededGenerator(seed: UInt64.random(in: 0..<UInt64.max))
        }

        destroyWorld()

        var worldDef = b2DefaultWorldDef()
        worldDef.gravity = b2Vec2(x: 0, y: gravity)
        worldId = b2CreateWorld(&worldDef)

        gameOver = false
        prevShaping = nil
        leftLegContact = false
        rightLegContact = false
        landingStableTime = 0

        let W = Self.viewportW / Self.scale
        let H = Self.viewportH / Self.scale

        guard var generator else {
            throw GymnazoError.invalidState("Missing random generator")
        }

        var heights = (0...Self.chunks).map { _ in generator.uniform(in: 0...(H / 2)) }

        var chunkX = [Float](repeating: 0, count: Self.chunks)
        for i in 0..<Self.chunks {
            chunkX[i] = W / Float(Self.chunks - 1) * Float(i)
        }

        helipadX1 = chunkX[Self.chunks / 2 - 1]
        helipadX2 = chunkX[Self.chunks / 2 + 1]
        helipadY = H / 4

        heights[Self.chunks / 2 - 2] = helipadY
        heights[Self.chunks / 2 - 1] = helipadY
        heights[Self.chunks / 2] = helipadY
        heights[Self.chunks / 2 + 1] = helipadY
        heights[Self.chunks / 2 + 2] = helipadY

        var smoothY = [Float](repeating: 0, count: Self.chunks)
        for i in 0..<Self.chunks {
            let prev = i > 0 ? heights[i - 1] : heights[i]
            let curr = heights[i]
            let next = i < Self.chunks ? heights[i + 1] : heights[i]
            smoothY[i] = 0.33 * (prev + curr + next)
        }

        terrainX = chunkX
        terrainY = smoothY

        createTerrain()
        createLander()

        let forceX = generator.uniform(in: -Self.initialRandom...Self.initialRandom)
        let forceY = generator.uniform(in: -Self.initialRandom...Self.initialRandom)

        if let landerId = landerId {
            b2Body_ApplyForceToCenter(landerId, b2Vec2(x: forceX, y: forceY), true)
        }

        if enableWind {
            windIdx = Int.random(in: -9999..<9999, using: &generator)
            torqueIdx = Int.random(in: -9999..<9999, using: &generator)
        }
        self.generator = generator

        lastMainPower = 0
        lastSidePower = 0

        b2World_Step(worldId!, 1.0 / Self.fps, 8)
        updateLegContacts()
        checkBodyContact()
        let values = try observationValues()
        prevShaping = computeShaping(from: values)

        return ValueReset(observation: try TensorValue(values, shape: [8]))
    }

    @discardableResult
    public func render() throws -> RenderOutput? {
        guard let mode = renderMode else { return nil }

        switch mode {
        case .human:
            if let snapshot = currentSnapshot {
                return .other(snapshot)
            }
            return nil
        case .rgbArray:
            return currentSnapshot.flatMap { .frame(LunarLanderImageRenderer.image(snapshot: $0)) }
        case .ansi, .statePixels, .rgbArrayList, .depthArray, .depthArrayList:
            return nil
        }
    }

    public var unwrapped: any Env { self }

    public mutating func close() {
        destroyWorld()
    }

    /// The state needed to draw the current frame.
    public var currentSnapshot: LunarLanderSnapshot? {
        guard let landerId = landerId,
            let leftLegId = leftLegId,
            let rightLegId = rightLegId
        else { return nil }

        let pos = b2Body_GetPosition(landerId)
        let rot = b2Body_GetRotation(landerId)

        let leftLegPos = b2Body_GetPosition(leftLegId)
        let leftLegRot = b2Body_GetRotation(leftLegId)
        let rightLegPos = b2Body_GetPosition(rightLegId)
        let rightLegRot = b2Body_GetRotation(rightLegId)

        return LunarLanderSnapshot(
            x: pos.x,
            y: pos.y,
            angle: b2Rot_GetAngle(rot),
            leftLegX: leftLegPos.x,
            leftLegY: leftLegPos.y,
            leftLegAngle: b2Rot_GetAngle(leftLegRot),
            rightLegX: rightLegPos.x,
            rightLegY: rightLegPos.y,
            rightLegAngle: b2Rot_GetAngle(rightLegRot),
            leftLegContact: leftLegContact,
            rightLegContact: rightLegContact,
            mainEnginePower: lastMainPower,
            sideEnginePower: lastSidePower,
            terrainX: terrainX,
            terrainY: terrainY,
            helipadX1: helipadX1,
            helipadX2: helipadX2,
            helipadY: helipadY,
            gameOver: gameOver
        )
    }

    private mutating func destroyWorld() {
        if let worldId = worldId, b2World_IsValid(worldId) {
            b2DestroyWorld(worldId)
        }
        self.worldId = nil
        landerId = nil
        leftLegId = nil
        rightLegId = nil
        groundShapeIds = []
    }

    private mutating func createTerrain() {
        guard let worldId = worldId else { return }

        var groundBodyDef = b2DefaultBodyDef()
        groundBodyDef.type = b2_staticBody
        let groundBodyId = b2CreateBody(worldId, &groundBodyDef)

        var shapeDef = b2DefaultShapeDef()
        shapeDef.material.friction = 0.1
        shapeDef.filter.categoryBits = Self.groundCategory

        for i in 0..<(terrainX.count - 1) {
            var segment = b2Segment()
            segment.point1 = b2Vec2(x: terrainX[i], y: terrainY[i])
            segment.point2 = b2Vec2(x: terrainX[i + 1], y: terrainY[i + 1])
            let shapeId = b2CreateSegmentShape(groundBodyId, &shapeDef, &segment)
            groundShapeIds.append(shapeId)
        }
    }

    private mutating func createLander() {
        guard let worldId = worldId else { return }

        let initialX = Self.viewportW / Self.scale / 2
        let initialY = Self.viewportH / Self.scale

        var bodyDef = b2DefaultBodyDef()
        bodyDef.type = b2_dynamicBody
        bodyDef.position = b2Vec2(x: initialX, y: initialY)
        landerId = b2CreateBody(worldId, &bodyDef)

        var landerVerts: [b2Vec2] = [
            b2Vec2(x: -14 / Self.scale, y: 17 / Self.scale),
            b2Vec2(x: -17 / Self.scale, y: 0 / Self.scale),
            b2Vec2(x: -17 / Self.scale, y: -10 / Self.scale),
            b2Vec2(x: 17 / Self.scale, y: -10 / Self.scale),
            b2Vec2(x: 17 / Self.scale, y: 0 / Self.scale),
            b2Vec2(x: 14 / Self.scale, y: 17 / Self.scale),
        ]

        var hull = landerVerts.withUnsafeMutableBufferPointer { ptr in
            b2ComputeHull(ptr.baseAddress, Int32(ptr.count))
        }
        var landerPoly = b2MakePolygon(&hull, 0)

        var landerShapeDef = b2DefaultShapeDef()
        landerShapeDef.density = Self.landerDensity
        landerShapeDef.material.friction = 0.1
        landerShapeDef.material.restitution = 0.0
        landerShapeDef.filter.categoryBits = Self.landerCategory
        landerShapeDef.filter.maskBits = Self.groundCategory

        _ = b2CreatePolygonShape(landerId!, &landerShapeDef, &landerPoly)

        createLegs()
    }

    private mutating func createLegs() {
        guard let worldId = worldId, let landerId = landerId else { return }

        let landerPos = b2Body_GetPosition(landerId)

        for i in [-1, 1] {
            let sign: Float = Float(i)

            var legBodyDef = b2DefaultBodyDef()
            legBodyDef.type = b2_dynamicBody
            legBodyDef.position = b2Vec2(
                x: landerPos.x - sign * Self.legAway / Self.scale,
                y: landerPos.y - Self.legDown / Self.scale
            )
            legBodyDef.rotation = b2MakeRot(sign * 0.05)

            let legId = b2CreateBody(worldId, &legBodyDef)

            var legBox = b2MakeBox(Self.legW / Self.scale, Self.legH / Self.scale)

            var legShapeDef = b2DefaultShapeDef()
            legShapeDef.density = 1.0
            legShapeDef.material.restitution = 0.0
            legShapeDef.filter.categoryBits = Self.legsCategory
            legShapeDef.filter.maskBits = Self.groundCategory

            _ = b2CreatePolygonShape(legId, &legShapeDef, &legBox)

            var jointDef = b2DefaultRevoluteJointDef()
            jointDef.bodyIdA = landerId
            jointDef.bodyIdB = legId
            jointDef.localAnchorA = b2Vec2(x: 0, y: 0)
            jointDef.localAnchorB = b2Vec2(
                x: sign * Self.legAway / Self.scale, y: Self.legDown / Self.scale)
            jointDef.enableLimit = true
            if i == -1 {
                jointDef.lowerAngle = 0.9 - 0.5
                jointDef.upperAngle = 0.9
            } else {
                jointDef.lowerAngle = -0.9
                jointDef.upperAngle = -0.9 + 0.5
            }
            jointDef.enableMotor = true
            jointDef.maxMotorTorque = Self.legSpringTorque
            jointDef.motorSpeed = 0.3 * sign

            _ = b2CreateRevoluteJoint(worldId, &jointDef)

            if i == -1 {
                leftLegId = legId
            } else {
                rightLegId = legId
            }
        }
    }

    private mutating func updateLegContacts() {
        guard let leftLegId = leftLegId, let rightLegId = rightLegId else { return }

        leftLegContact = checkBodyGroundContact(leftLegId)
        rightLegContact = checkBodyGroundContact(rightLegId)
    }

    private func approximateSleepVelocity(bodyId: b2BodyId) -> Float {
        let v = b2Body_GetLinearVelocity(bodyId)
        let w = b2Body_GetAngularVelocity(bodyId)

        let aabb = b2Body_ComputeAABB(bodyId)
        let width = aabb.upperBound.x - aabb.lowerBound.x
        let height = aabb.upperBound.y - aabb.lowerBound.y
        let maxExtent = 0.5 * sqrt(width * width + height * height)

        let linearSpeed = sqrt(v.x * v.x + v.y * v.y)
        return linearSpeed + abs(w) * maxExtent
    }

    private mutating func maybeForceSleepForLanding(timeStep dt: Float) {
        guard gameOver == false else {
            landingStableTime = 0
            return
        }

        guard leftLegContact || rightLegContact else {
            landingStableTime = 0
            return
        }

        guard let landerId = landerId, let leftLegId = leftLegId, let rightLegId = rightLegId else {
            landingStableTime = 0
            return
        }

        let ids: [b2BodyId] = [landerId, leftLegId, rightLegId]
        let isSleepy = ids.allSatisfy { id in
            let threshold = b2Body_GetSleepThreshold(id)
            return approximateSleepVelocity(bodyId: id) <= threshold
        }

        if isSleepy {
            landingStableTime += dt
        } else {
            landingStableTime = 0
        }

        if landingStableTime >= 0.5 {
            b2Body_SetAwake(landerId, false)
            b2Body_SetAwake(leftLegId, false)
            b2Body_SetAwake(rightLegId, false)
        }
    }

    private func checkBodyGroundContact(_ bodyId: b2BodyId) -> Bool {
        let capacity = b2Body_GetContactCapacity(bodyId)
        guard capacity > 0 else { return false }

        var contactData = [b2ContactData](repeating: b2ContactData(), count: Int(capacity))
        let count = contactData.withUnsafeMutableBufferPointer { ptr in
            b2Body_GetContactData(bodyId, ptr.baseAddress, capacity)
        }

        for i in 0..<Int(count) {
            let contact = contactData[i]

            guard contact.manifold.pointCount > 0 else { continue }

            let shapeA = contact.shapeIdA
            let shapeB = contact.shapeIdB

            let filterA = b2Shape_GetFilter(shapeA)
            let filterB = b2Shape_GetFilter(shapeB)

            if filterA.categoryBits == Self.groundCategory
                || filterB.categoryBits == Self.groundCategory
            {
                return true
            }
        }
        return false
    }

    private mutating func checkBodyContact() {
        guard let landerId = landerId else { return }

        let capacity = b2Body_GetContactCapacity(landerId)
        guard capacity > 0 else { return }

        var contactData = [b2ContactData](repeating: b2ContactData(), count: Int(capacity))
        let count = contactData.withUnsafeMutableBufferPointer { ptr in
            b2Body_GetContactData(landerId, ptr.baseAddress, capacity)
        }

        for i in 0..<Int(count) {
            let contact = contactData[i]

            guard contact.manifold.pointCount > 0 else { continue }

            let shapeA = contact.shapeIdA
            let shapeB = contact.shapeIdB

            let filterA = b2Shape_GetFilter(shapeA)
            let filterB = b2Shape_GetFilter(shapeB)

            if filterA.categoryBits == Self.groundCategory
                || filterB.categoryBits == Self.groundCategory
            {
                gameOver = true
                return
            }
        }
    }

    private func observationValues() throws -> [Float] {
        guard let landerId = landerId else {
            throw GymnazoError.invalidState("State is nil - call reset() first")
        }

        let pos = b2Body_GetPosition(landerId)
        let vel = b2Body_GetLinearVelocity(landerId)
        let rot = b2Body_GetRotation(landerId)
        let angVel = b2Body_GetAngularVelocity(landerId)

        let W = Self.viewportW / Self.scale
        let H = Self.viewportH / Self.scale

        let normX = (pos.x - W / 2) / (W / 2)
        let normY = (pos.y - (helipadY + Self.legDown / Self.scale)) / (H / 2)

        let normVx = vel.x * (W / 2) / Self.fps
        let normVy = vel.y * (H / 2) / Self.fps

        let angle = b2Rot_GetAngle(rot)
        let normAngVel = 20.0 * angVel / Self.fps

        return [
            normX,
            normY,
            normVx,
            normVy,
            angle,
            normAngVel,
            leftLegContact ? 1.0 : 0.0,
            rightLegContact ? 1.0 : 0.0,
        ]
    }

    private func computeShaping(from s: [Float]) -> Float {
        return -100.0 * sqrt(s[0] * s[0] + s[1] * s[1])
            - 100.0 * sqrt(s[2] * s[2] + s[3] * s[3])
            - 100.0 * abs(s[4])
            + 10.0 * s[6]
            + 10.0 * s[7]
    }
}
