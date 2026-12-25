struct FallingBlocksModel: Sendable {
    static let turnCount = 4
    static let supportedWidths = 4...20
    static let supportedHeights = 4...40
    /// The reward for clearing zero to four lines with one piece.
    static let lineRewards = [0, 1, 3, 5, 8]

    let width: Int
    let height: Int
    let observesBoard: Bool

    /// The board row by row from the top, with `nil` for empty cells.
    private(set) var cells: [FallingBlocksPiece?]
    private(set) var piece = FallingBlocksPiece.i
    private(set) var nextPiece = FallingBlocksPiece.i
    private(set) var score = 0
    private(set) var lines = 0
    /// Whether each action places the piece.
    private(set) var actionMask: [Bool]

    private var generator: SeededGenerator?
    private var needsReset = true

    init(width: Int, height: Int, observesBoard: Bool) throws {
        guard Self.supportedWidths.contains(width) else {
            throw GymnazoError.invalidConfiguration("FallingBlocks width must be 4 to 20.")
        }
        guard Self.supportedHeights.contains(height) else {
            throw GymnazoError.invalidConfiguration("FallingBlocks height must be 4 to 40.")
        }
        self.width = width
        self.height = height
        self.observesBoard = observesBoard
        self.cells = [FallingBlocksPiece?](repeating: nil, count: width * height)
        self.actionMask = [Bool](repeating: false, count: Self.turnCount * width)
    }

    var actionCount: Int { Self.turnCount * width }

    var observationCount: Int {
        (observesBoard ? width * height : 2 * width) + 2 * FallingBlocksPiece.allCases.count
    }

    var isGameOver: Bool { !actionMask.contains(true) }

    mutating func reset(seed: UInt64?) -> [Float] {
        if let seed {
            generator = SeededGenerator(seed: seed)
        } else if generator == nil {
            generator = SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))
        }

        cells = [FallingBlocksPiece?](repeating: nil, count: width * height)
        score = 0
        lines = 0
        piece = randomPiece()
        nextPiece = randomPiece()
        actionMask = allowedActions()
        needsReset = false
        return observation
    }

    /// Drops the piece, or changes nothing when the action doesn't place it.
    mutating func step(action: Int) throws -> Result {
        guard !needsReset else {
            throw GymnazoError.stepBeforeReset
        }
        guard (0..<actionCount).contains(action) else {
            throw GymnazoError.invalidAction(
                "FallingBlocks actions must be 0 to \(actionCount - 1).")
        }

        var reward = 0
        if let placed = landingCells(action: action, tops: columnTops) {
            for index in placed {
                cells[index] = piece
            }
            let cleared = clearFullLines()
            reward = Self.lineRewards[cleared]
            lines += cleared
            score += reward
            piece = nextPiece
            nextPiece = randomPiece()
            actionMask = allowedActions()
        }

        let terminated = isGameOver
        needsReset = terminated
        return Result(
            observation: observation,
            reward: Double(reward) + (terminated ? -1 : 0),
            terminated: terminated,
            score: score,
            lines: lines
        )
    }

    var snapshot: FallingBlocksSnapshot {
        FallingBlocksSnapshot(
            width: width,
            height: height,
            cells: cells,
            piece: piece,
            nextPiece: nextPiece,
            score: score,
            lines: lines,
            isGameOver: isGameOver
        )
    }

    /// The first filled row of each column, or `height` for an empty column.
    private var columnTops: [Int] {
        (0..<width).map { column in
            (0..<height).first { cells[$0 * width + column] != nil } ?? height
        }
    }

    private var observation: [Float] {
        var values: [Float] = []
        values.reserveCapacity(observationCount)
        if observesBoard {
            values += cells.map { $0 == nil ? 0 : 1 }
        } else {
            let tops = columnTops
            let scale = Float(height)
            values += tops.map { Float(height - $0) / scale }
            values += tops.enumerated().map { column, top in
                let holes = (top..<height).count { cells[$0 * width + column] == nil }
                return Float(holes) / scale
            }
        }
        for shown in [piece, nextPiece] {
            values += FallingBlocksPiece.allCases.map { $0 == shown ? 1 : 0 }
        }
        return values
    }

    private func allowedActions() -> [Bool] {
        let tops = columnTops
        return (0..<actionCount).map { landingCells(action: $0, tops: tops) != nil }
    }

    /// The cells the piece fills when it drops straight down, or `nil` when it doesn't fit there or
    /// the turn repeats an earlier one.
    private func landingCells(action: Int, tops: [Int]) -> [Int]? {
        let turns = piece.turns
        let turn = action / width
        let column = action % width
        guard turn < turns.count, column + turns[turn].width <= width else { return nil }

        let shape = turns[turn]
        let row = shape.cells.map { tops[column + $0.column] - 1 - $0.row }.min() ?? -1
        guard row >= 0 else { return nil }
        return shape.cells.map { (row + $0.row) * width + column + $0.column }
    }

    /// Removes the full lines and returns how many there were.
    private mutating func clearFullLines() -> Int {
        let kept = (0..<height)
            .map { cells[($0 * width)..<(($0 + 1) * width)] }
            .filter { $0.contains(nil) }
        let cleared = height - kept.count
        guard cleared > 0 else { return 0 }
        cells = [FallingBlocksPiece?](repeating: nil, count: cleared * width) + kept.joined()
        return cleared
    }

    private mutating func randomPiece() -> FallingBlocksPiece {
        guard var generator else { return .i }
        let index = Int.random(in: 0..<FallingBlocksPiece.allCases.count, using: &generator)
        self.generator = generator
        return FallingBlocksPiece.allCases[index]
    }

    struct Result: Sendable {
        let observation: [Float]
        let reward: Double
        let terminated: Bool
        let score: Int
        let lines: Int
    }
}

/// The cells a piece covers in one turn, counted from its top-left corner.
struct FallingBlocksShape: Sendable, Equatable {
    struct Cell: Sendable, Equatable {
        let row: Int
        let column: Int
    }

    let cells: [Cell]

    var width: Int { (cells.map(\.column).max() ?? -1) + 1 }
    var height: Int { (cells.map(\.row).max() ?? -1) + 1 }

    /// Creates a shape from rows of text, where `#` marks a covered cell.
    init(_ rows: String...) {
        cells = rows.enumerated().flatMap { row, line in
            line.enumerated().compactMap { column, mark in
                mark == "#" ? Cell(row: row, column: column) : nil
            }
        }
    }
}

extension FallingBlocksPiece {
    /// The different shapes the piece takes as it turns clockwise.
    var turns: [FallingBlocksShape] { Self.shapes[rawValue] }

    private static let shapes: [[FallingBlocksShape]] = allCases.map { piece in
        switch piece {
        case .i:
            [FallingBlocksShape("####"), FallingBlocksShape("#", "#", "#", "#")]
        case .o:
            [FallingBlocksShape("##", "##")]
        case .t:
            [
                FallingBlocksShape(".#.", "###"), FallingBlocksShape("#.", "##", "#."),
                FallingBlocksShape("###", ".#."), FallingBlocksShape(".#", "##", ".#"),
            ]
        case .s:
            [FallingBlocksShape(".##", "##."), FallingBlocksShape("#.", "##", ".#")]
        case .z:
            [FallingBlocksShape("##.", ".##"), FallingBlocksShape(".#", "##", "#.")]
        case .j:
            [
                FallingBlocksShape("#..", "###"), FallingBlocksShape("##", "#.", "#."),
                FallingBlocksShape("###", "..#"), FallingBlocksShape(".#", ".#", "##"),
            ]
        case .l:
            [
                FallingBlocksShape("..#", "###"), FallingBlocksShape("#.", "#.", "##"),
                FallingBlocksShape("###", "#.."), FallingBlocksShape("##", ".#", ".#"),
            ]
        }
    }
}
