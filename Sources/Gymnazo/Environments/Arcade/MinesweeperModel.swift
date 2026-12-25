struct MinesweeperModel: Sendable {
    static let sideRange = 2...30

    let width: Int
    let height: Int
    let mineCount: Int

    /// Empty until the first cell is opened, so that the first cell is never a mine.
    private var isMine: [Bool] = []
    private var neighborMines: [Int] = []
    private var isOpen: [Bool]
    private(set) var safeCellsLeft: Int
    private var openedMine: Int?

    private var generator: SeededGenerator?
    private var needsReset = true

    init(width: Int, height: Int, mineCount: Int) throws {
        guard Self.sideRange.contains(width), Self.sideRange.contains(height) else {
            throw GymnazoError.invalidConfiguration(
                "Minesweeper width and height must be between 2 and 30.")
        }
        guard (1..<(width * height)).contains(mineCount) else {
            throw GymnazoError.invalidConfiguration(
                "A \(width) by \(height) Minesweeper board needs between 1 and "
                    + "\(width * height - 1) mines, got \(mineCount).")
        }
        self.width = width
        self.height = height
        self.mineCount = mineCount
        self.isOpen = [Bool](repeating: false, count: width * height)
        self.safeCellsLeft = width * height - mineCount
    }

    var cellCount: Int { width * height }
    var observationCount: Int { cellCount * 2 }
    var isWon: Bool { safeCellsLeft == 0 }
    var isOver: Bool { isWon || openedMine != nil }

    mutating func reset(seed: UInt64?) {
        if let seed {
            generator = SeededGenerator(seed: seed)
        } else if generator == nil {
            generator = SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))
        }
        isMine = []
        neighborMines = []
        isOpen = [Bool](repeating: false, count: cellCount)
        safeCellsLeft = cellCount - mineCount
        openedMine = nil
        needsReset = false
    }

    mutating func step(action: Int) throws -> Result {
        guard !needsReset else {
            throw GymnazoError.stepBeforeReset
        }
        guard isOpen.indices.contains(action) else {
            throw GymnazoError.invalidAction(
                "Minesweeper actions must be between 0 and \(cellCount - 1).")
        }
        guard !isOpen[action] else {
            return Result(reward: 0, terminated: false)
        }
        if isMine.isEmpty {
            placeMines(avoiding: action)
        }
        guard !isMine[action] else {
            openedMine = action
            needsReset = true
            return Result(reward: -1, terminated: true)
        }

        let opened = open(from: action)
        safeCellsLeft -= opened
        needsReset = isWon
        return Result(
            reward: Double(opened) / Double(cellCount - mineCount) + (isWon ? 1 : 0),
            terminated: isWon
        )
    }

    /// For each cell, whether it is open and its number divided by 8.
    var observation: [Float] {
        var values = [Float](repeating: 0, count: observationCount)
        for cell in 0..<cellCount where isOpen[cell] {
            values[cell * 2] = 1
            values[cell * 2 + 1] = Float(neighborMines[cell]) / 8
        }
        return values
    }

    /// Whether each cell can still be opened.
    var actionMask: [Bool] {
        isOver ? [Bool](repeating: false, count: cellCount) : isOpen.map { !$0 }
    }

    var snapshot: MinesweeperSnapshot {
        MinesweeperSnapshot(
            width: width,
            height: height,
            mineCount: mineCount,
            safeCellsLeft: safeCellsLeft,
            cells: (0..<cellCount).map { cell in
                if isOpen[cell] { return .open(neighborMines[cell]) }
                if cell == openedMine { return .openedMine }
                return isOver && isMine[cell] ? .mine : .closed
            },
            isGameOver: isOver
        )
    }

    private mutating func placeMines(avoiding first: Int) {
        guard var generator else { return }
        var cells = (0..<cellCount).filter { $0 != first }
        isMine = [Bool](repeating: false, count: cellCount)
        neighborMines = [Int](repeating: 0, count: cellCount)
        for index in 0..<mineCount {
            cells.swapAt(index, Int.random(in: index..<cells.count, using: &generator))
            isMine[cells[index]] = true
            for neighbor in neighbors(of: cells[index]) {
                neighborMines[neighbor] += 1
            }
        }
        self.generator = generator
    }

    /// Opens a safe cell, and everything around each opened cell that touches no mine.
    ///
    /// - Returns: The number of cells opened.
    private mutating func open(from start: Int) -> Int {
        isOpen[start] = true
        var opened = 1
        var pending = [start]
        while let cell = pending.popLast() {
            guard neighborMines[cell] == 0 else { continue }
            for neighbor in neighbors(of: cell) where !isOpen[neighbor] {
                isOpen[neighbor] = true
                opened += 1
                pending.append(neighbor)
            }
        }
        return opened
    }

    private func neighbors(of cell: Int) -> [Int] {
        let row = cell / width
        let column = cell % width
        var result: [Int] = []
        result.reserveCapacity(8)
        for y in max(0, row - 1)...min(height - 1, row + 1) {
            for x in max(0, column - 1)...min(width - 1, column + 1) where x != column || y != row {
                result.append(y * width + x)
            }
        }
        return result
    }

    struct Result: Sendable {
        let reward: Double
        let terminated: Bool
    }
}
