import MLX

/// A grid world where the agent must fetch a key before it can reach the goal.
///
/// A wall splits the room in two. The only way through is a locked door, which opens once the
/// agent has walked over the key.
///
/// ```
/// @ . . # . .
/// . . . # . .
/// . . . # . .
/// . . . D . .
/// . . . # . .
/// K . . # . G
/// ```
///
/// ## Action Space
///
/// | Action | Direction |
/// |--------|-----------|
/// | 0      | Up        |
/// | 1      | Right     |
/// | 2      | Down      |
/// | 3      | Left      |
///
/// Moving into a wall, the locked door or the edge of the room leaves the agent in place.
///
/// ## Observation Space
///
/// One integer: `row * size + column`, plus `size * size` once the agent holds the key. The
/// default 8-by-8 room has 128 states.
///
/// ## Rewards
///
/// - `1` for reaching the goal, which ends the episode
/// - `-0.01` for every other step
/// - `keyReward` is added when the key is picked up (default `0`)
public struct KeyDoor: Env {
    public let actionSpace: any Space
    public let observationSpace: any Space

    public var spec: EnvSpec?
    public var renderMode: RenderMode?

    private var model: KeyDoorModel

    /// Creates a Key and Door room.
    ///
    /// - Parameters:
    ///   - renderMode: Optional rendering mode.
    ///   - size: Cells along each side of the room, 6 or 8.
    ///   - keyReward: Extra reward for picking up the key.
    /// - Throws: If the size is unsupported or the reward is not finite.
    public init(
        renderMode: RenderMode? = nil,
        size: Int = 8,
        keyReward: Double = 0
    ) throws {
        let model = try KeyDoorModel(size: size, keyReward: keyReward)
        self.renderMode = renderMode
        self.model = model
        self.actionSpace = Discrete(n: KeyDoorModel.actionCount)
        self.observationSpace = Discrete(n: model.stateCount)
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        let result = try model.step(action: Int(action.singletonValue(Int32.self)))
        return Step(
            obs: MLXArray([Int32(result.observation)]),
            reward: result.reward,
            terminated: result.terminated,
            truncated: false,
            info: ["has_key": InfoValue(result.hasKey)]
        )
    }

    public mutating func reset(
        seed: UInt64? = nil,
        options: EnvOptions? = nil
    ) throws -> Reset {
        guard options?.isEmpty != false else {
            throw GymnazoError.invalidConfiguration("KeyDoor does not support reset options.")
        }
        return Reset(
            obs: MLXArray([Int32(model.reset())]),
            info: ["has_key": false]
        )
    }

    public func render() throws -> RenderOutput? {
        guard let renderMode else { return nil }
        switch renderMode {
        case .human:
            return .other(currentSnapshot)
        case .ansi:
            return .ansi(currentSnapshot.text)
        case .rgbArray:
            #if canImport(CoreGraphics)
                guard let image = KeyDoorRenderer.image(snapshot: currentSnapshot) else {
                    throw GymnazoError.invalidState("KeyDoor could not create a render frame.")
                }
                return .rgbArray(image)
            #else
                return nil
            #endif
        case .statePixels, .rgbArrayList, .depthArray, .depthArrayList:
            return nil
        }
    }

    /// The immutable state used by renderers.
    public var currentSnapshot: KeyDoorSnapshot {
        model.snapshot
    }
}

/// A position in a ``KeyDoor`` room, counted from the top-left corner.
public struct KeyDoorCell: Sendable, Hashable {
    public let row: Int
    public let column: Int

    /// Creates a room position.
    public init(row: Int, column: Int) {
        self.row = row
        self.column = column
    }
}

/// A render-safe snapshot of a ``KeyDoor`` episode.
public struct KeyDoorSnapshot: Sendable, Equatable {
    public let size: Int
    public let player: KeyDoorCell
    public let key: KeyDoorCell
    public let door: KeyDoorCell
    public let goal: KeyDoorCell
    public let hasKey: Bool

    /// Whether a cell is part of the dividing wall. The door is not.
    public func isWall(_ cell: KeyDoorCell) -> Bool {
        cell.column == door.column && cell != door
    }

    /// The room as text, one line per row.
    var text: String {
        (0..<size).map { row in
            (0..<size).map { column in
                symbol(for: KeyDoorCell(row: row, column: column))
            }.joined(separator: " ")
        }.joined(separator: "\n")
    }

    private func symbol(for cell: KeyDoorCell) -> String {
        if cell == player { return "@" }
        if cell == door { return hasKey ? "/" : "D" }
        if isWall(cell) { return "#" }
        if cell == key, !hasKey { return "K" }
        if cell == goal { return "G" }
        return "."
    }
}
