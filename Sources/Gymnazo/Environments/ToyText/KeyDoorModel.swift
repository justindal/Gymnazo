struct KeyDoorModel: Sendable {
    static let supportedSizes = [6, 8]
    static let actionCount = 4
    static let stepReward = -0.01
    static let goalReward = 1.0

    let size: Int
    let keyReward: Double

    private(set) var player = KeyDoorCell(row: 0, column: 0)
    private(set) var hasKey = false
    private var needsReset = true

    init(size: Int, keyReward: Double) throws {
        guard Self.supportedSizes.contains(size) else {
            throw GymnazoError.invalidConfiguration("KeyDoor size must be 6 or 8.")
        }
        guard keyReward.isFinite else {
            throw GymnazoError.invalidConfiguration("KeyDoor key_reward must be finite.")
        }
        self.size = size
        self.keyReward = keyReward
    }

    var stateCount: Int { size * size * 2 }
    var start: KeyDoorCell { KeyDoorCell(row: 0, column: 0) }
    var key: KeyDoorCell { KeyDoorCell(row: size - 1, column: 0) }
    var door: KeyDoorCell { KeyDoorCell(row: size / 2, column: size / 2) }
    var goal: KeyDoorCell { KeyDoorCell(row: size - 1, column: size - 1) }

    var observation: Int {
        player.row * size + player.column + (hasKey ? size * size : 0)
    }

    mutating func reset() -> Int {
        player = start
        hasKey = false
        needsReset = false
        return observation
    }

    mutating func step(action: Int) throws -> Result {
        guard (0..<Self.actionCount).contains(action) else {
            throw GymnazoError.invalidAction("KeyDoor actions must be 0, 1, 2, or 3.")
        }
        guard !needsReset else {
            throw GymnazoError.stepBeforeReset
        }

        let next = neighbor(of: player, action: action)
        if canEnter(next) {
            player = next
        }

        let pickedUpKey = !hasKey && player == key
        if pickedUpKey {
            hasKey = true
        }

        let reachedGoal = player == goal
        needsReset = reachedGoal
        return Result(
            observation: observation,
            reward: (reachedGoal ? Self.goalReward : Self.stepReward)
                + (pickedUpKey ? keyReward : 0),
            terminated: reachedGoal,
            hasKey: hasKey
        )
    }

    var snapshot: KeyDoorSnapshot {
        KeyDoorSnapshot(
            size: size,
            player: player,
            key: key,
            door: door,
            goal: goal,
            hasKey: hasKey
        )
    }

    private func neighbor(of cell: KeyDoorCell, action: Int) -> KeyDoorCell {
        switch action {
        case 0: KeyDoorCell(row: cell.row - 1, column: cell.column)
        case 1: KeyDoorCell(row: cell.row, column: cell.column + 1)
        case 2: KeyDoorCell(row: cell.row + 1, column: cell.column)
        default: KeyDoorCell(row: cell.row, column: cell.column - 1)
        }
    }

    private func canEnter(_ cell: KeyDoorCell) -> Bool {
        guard (0..<size).contains(cell.row), (0..<size).contains(cell.column) else {
            return false
        }
        if cell == door { return hasKey }
        return cell.column != door.column
    }

    struct Result: Sendable {
        let observation: Int
        let reward: Double
        let terminated: Bool
        let hasKey: Bool
    }
}
